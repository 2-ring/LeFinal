"""Offline handoff tests. All hardware and model calls are fakes."""
import sys
import time
import tempfile
import numpy as np
import unittest
from pathlib import Path
from threading import Event, Lock, Thread
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import astra_control as astra
import rollout_molmo as rollout


def move(degrees):
    return {**dict.fromkeys(astra.ARM, degrees), "gripper_open_pct": 50}


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.pose = {name + ".pos": 0.0 for name in astra.ARM}
        self.pose[astra.GRIP] = 50.0
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        self.robot = Mock(cameras={name: Mock(peek_for_coaching=lambda: frame, read_latest=lambda: frame)
                                  for name in ("stand", "wrist")})
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        key = patch.object(rollout.astra_coach, "api_key", return_value="offline-test")
        key.start()
        self.addCleanup(key.stop)
        self.robot.get_observation.side_effect = lambda: dict(self.pose, stand=None, wrist=None)
        self.robot.send_action.side_effect = self.pose.update
        self.robot.inner.bus.calibration = dict.fromkeys(astra.ARM, NS(range_min=100, range_max=3900))
        self.robot.inner.bus.motors = dict.fromkeys(astra.ARM, NS(model="sts3215"))
        self.robot.inner.bus.resolution.return_value = 4096
        self.engine = Mock(failed=False, task="pick up tape", config=NS(chunk_merge="aligned"))
        self.engine.runtime.held = False
        self.engine.dispatch_allowed.return_value = False
        self.stop = Event()
        self.cfg = NS(duration=0, fps=30, interpolation_multiplier=1, strategy=NS(coach=None))
        self.ctx = NS(runtime=NS(cfg=self.cfg, shutdown_event=self.stop), policy=NS(inference=self.engine),
                      hardware=NS(robot_wrapper=self.robot), data=NS(ordered_action_keys=tuple(self.pose)),
                      processors=NS(robot_observation_processor=lambda obs: obs))
        self.strategy = rollout.MeasuredRollout(rollout.MeasuredRolloutConfig())
        self.strategy._require_interpolator = Mock()
        self.strategy.reference = []
        self.strategy.astra = astra.AstraControl()
        self.strategy.selection = ("molmo", 0)
        self.strategy.stall_lock = Lock()
        self.strategy.recording = Mock()
        self.strategy.stall = Event()
        self.session = NS(strategy=self.strategy, controller=NS(running=True), _print=Mock())
        self.errors = []

    def select(self, name):
        rollout.HandoffSession.select(self.session, NS(name=name))

    def start(self, request):
        def run():
            try:
                self.strategy.run_handoff(self.ctx, self.folder, None, [])
            except Exception as exc:
                self.errors.append(exc)

        patcher = patch.object(astra, "request_action", side_effect=request)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.thread = Thread(target=run, daemon=True)
        self.thread.start()
        self.addCleanup(self.finish)

    def finish(self):
        self.stop.set()
        self.thread.join(1)
        self.assertFalse(self.thread.is_alive())
        self.assertEqual(self.errors, [])

    def wait_for(self, condition):
        deadline = time.monotonic() + 2
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.002)
        self.assertTrue(condition(), self.errors)

    def test_direct_astra_starts_without_molmo_actions(self):
        direct = rollout.MeasuredRolloutConfig(handoff=True, astra_only=True)
        self.strategy.selection = direct.initial_selection
        self.assertEqual(self.strategy.selection, ("astra", 0))
        self.assertEqual(rollout.MeasuredRolloutConfig().initial_selection, ("molmo", 0))
        self.start(lambda *args: move(5))
        self.wait_for(lambda: self.pose["elbow_flex.pos"] > 0)
        self.finish()
        self.engine.notify_observation.assert_not_called()

    def test_revoke_pending_reply_then_interrupt_new_move(self):
        entered, release = Event(), Event()

        def request(*args):
            if not entered.is_set():
                entered.set()
                release.wait(2)
                return move(-5)
            return move(5)

        self.start(request)
        self.wait_for(lambda: self.engine.notify_observation.call_count == 1)
        self.select("astra")
        self.assertTrue(entered.wait(1))
        self.select("molmo")
        self.wait_for(lambda: self.engine.notify_observation.call_count == 2)
        self.select("astra")
        release.set()
        self.wait_for(lambda: self.pose["elbow_flex.pos"] > 0)
        self.select("molmo")
        self.wait_for(lambda: self.engine.notify_observation.call_count == 3)
        angle = self.pose["elbow_flex.pos"]
        self.assertLess(angle, 5)
        self.assertEqual(self.engine.notify_observation.call_args.args[0]["elbow_flex.pos"], angle)
        self.assertTrue(all(c.args[0]["elbow_flex.pos"] >= 0 for c in self.robot.send_action.call_args_list))
        time.sleep(0.05)
        self.assertEqual(self.pose["elbow_flex.pos"], angle)

    def test_deadline_during_pending_reply(self):
        entered, release = Event(), Event()

        def slow(*args):
            entered.set()
            release.wait(2)
            return move(5)

        self.cfg.duration = 0.15
        self.select("astra")
        self.start(slow)
        self.assertTrue(entered.wait(1))
        self.thread.join(0.5)
        self.assertFalse(self.thread.is_alive())
        release.set()
        self.strategy.astra.pending.result(timeout=1)
        self.assertEqual(self.pose["elbow_flex.pos"], 0)

    def test_stop_during_pending_reply(self):
        entered, release = Event(), Event()

        def slow(*args):
            entered.set()
            release.wait(2)
            return move(5)

        self.select("astra")
        self.start(slow)
        self.assertTrue(entered.wait(1))
        self.finish()
        release.set()
        self.strategy.astra.pending.result(timeout=1)
        self.assertEqual(self.pose["elbow_flex.pos"], 0)

    def test_switch_from_playing_molmo_to_repeated_astra_actions(self):
        tick = Event()
        self.engine.dispatch_allowed.return_value = True
        self.engine.runtime.queue.qsize.return_value = 16

        def molmo_tick(*args):
            self.robot.send_action(dict(self.pose, **{"elbow_flex.pos": -1}))
            tick.set()
            return True

        def request(goal, obs, pose, previous, limits):
            if previous is None:
                # Simulate the elbow settling while Astra considers the snapshot.
                self.pose["elbow_flex.pos"] = pose["elbow_flex.pos"] + 2
                return dict(move(1), gripper_open_pct=55)
            return {"hold": True}

        with patch.object(rollout, "send_next_action", side_effect=molmo_tick) as send:
            self.start(request)
            self.assertTrue(tick.wait(1))
            self.select("astra")
            sent_at_switch = send.call_count
            self.wait_for(lambda: self.pose[astra.GRIP] == 55)
            self.wait_for(lambda: any(c.kwargs.get("action") == {"hold": True}
                                      for c in self.strategy.recording.event.call_args_list))
            self.assertEqual(send.call_count, sent_at_switch)
            self.assertEqual(self.pose["elbow_flex.pos"], 2)
            self.assertEqual(self.strategy.selection[0], "astra")
            self.finish()

    def test_stuck_applies_prompt_then_resumes_goal(self):
        self.engine.dispatch_allowed.return_value = True
        self.engine.runtime.queue.qsize.return_value = 1

        def set_task(text):
            self.engine.task = text
            return True

        self.engine.set_task.side_effect = set_task
        with (patch.object(rollout, "send_next_action", return_value=True),
              patch.object(rollout.astra_coach, "request_correction", return_value="Move left.") as correct):
            self.start(Mock())
            self.wait_for(lambda: self.engine.notify_observation.called)
            rollout.HandoffSession.flag_stall(self.session, NS(name="stuck"))
            self.wait_for(lambda: self.engine.task == "Current subgoal: Move left.")
            self.wait_for(lambda: self.engine.task == "pick up tape")
            self.finish()
            correct.assert_called_once()
            self.assertEqual(self.strategy.selection[0], "molmo")

    def test_limits_and_hold(self):
        limits = astra.joint_limits(self.robot)
        self.assertIsNone(astra.targets({"hold": True}, self.pose, limits))
        for bound in limits["elbow_flex.pos"]:
            action = dict(move(0), elbow_flex=bound)
            self.assertEqual(astra.targets(action, self.pose, limits)["elbow_flex.pos"], bound)
        for start, end in ((0, 100), (100, 0)):
            self.pose[astra.GRIP] = start
            action = dict(move(0), gripper_open_pct=end)
            self.assertEqual(astra.targets(action, self.pose, limits)[astra.GRIP], end)
        for action in ({"hold": 1}, move(float("nan")), move(True), {},
                       dict(move(0), gripper_open_pct=-1), dict(move(0), gripper_open_pct=101)):
            with self.subTest(action=action), self.assertRaises(ValueError):
                astra.targets(action, self.pose, limits)
        self.pose["elbow_flex.pos"] = limits["elbow_flex.pos"][1]
        with self.assertRaises(ValueError):
            astra.targets(move(1), self.pose, limits)


if __name__ == "__main__":
    unittest.main()
