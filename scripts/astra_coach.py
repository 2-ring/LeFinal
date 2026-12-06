"""Keyframe inputs for the pick-and-place recovery experiment."""
import base64
import json
import os
import time
from collections import deque
from urllib.request import Request, urlopen

import cv2

from setup_config import ROOT, read_value

MODEL = "gpt-6.2-astra"
TASK = "Pick up the red object and place it in the clear plastic bin."
DEMO_INDICES = (30, 92, 119, 134, 149, 182)
HISTORY_SECONDS = 2.0
VIEWS = ("stand", "wrist")
ATTEMPT = (
    "You are coaching an SO-101 robot arm that has paused during a task. "
    "Your reply will be sent directly to its movement policy.\n\n"
    "The labeled stand and wrist images show the attempt from oldest to newest. "
    "Choose the next movement from the final pair. Use earlier frames to judge what moved."
)
REFERENCE = "These stand-camera reference images show a successful pickup from a different starting pose."
QUESTION = (
    "Use the stand view for workspace context and the wrist view for local detail. "
    "Gripper targets are commands. Measured openings are observations. "
    "Use the recent history to judge what was attempted and what changed. "
    "If the outcome is unclear, choose a small movement with an observable result.\n\n"
    "When a movement should preserve an existing contact, say what to maintain and what should move. "
    "Return one imperative sentence of at most 16 words. Name one movement and a visible endpoint. "
    "Use an object or gripper landmark for direction. Return only the instruction."
)


def api_key():
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    config = ROOT / "config.env"
    return read_value(config.read_text(), "OPENAI_API_KEY") if config.is_file() else ""


def jpeg(bgr):
    ok, encoded = cv2.imencode(".jpg", bgr)
    if not ok:
        raise ValueError("Could not encode camera frame")
    return encoded.tobytes()


def demo_frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        frames = []
        for index in DEMO_INDICES:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (1080, 1920):
                raise ValueError(f"Missing approved demo frame {index} in {path}")
            crop = frame[270:1000, 420:1470]
            frames.append(jpeg(cv2.resize(crop, (525, 365), interpolation=cv2.INTER_AREA)))
        return frames
    finally:
        capture.release()


class AttemptFrames:
    def __init__(self):
        self.samples = deque(maxlen=3)

    def observe(self, now, cameras):
        if self.samples and now - self.samples[-1][0] < HISTORY_SECONDS / 3:
            return
        pair = {name: cameras[name].peek_for_coaching() for name in VIEWS}
        if all(frame is not None for frame in pair.values()):
            self.samples.append((now, {name: frame.copy() for name, frame in pair.items()}))

    def at_stall(self, now, cameras):
        pairs = [(t, pair) for t, pair in self.samples if 0.1 <= now - t <= HISTORY_SECONDS]
        pairs.append((now, {name: cameras[name].read_latest() for name in VIEWS}))
        return [
            (t - now, {name: jpeg(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)) for name, rgb in pair.items()})
            for t, pair in pairs
        ]


def request_correction(attempt, reference, folder, event, *, goal=TASK, gripper=()):
    content = [{"type": "input_text", "text": f"{ATTEMPT}\n\nOverall goal: {goal}"}]

    def add_image(filename, frame):
        (folder / filename).write_bytes(frame)
        image = base64.b64encode(frame).decode("ascii")
        content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{image}"})

    for index, (offset, pair) in enumerate(attempt, start=1):
        for name in VIEWS:
            content.append({"type": "input_text", "text": f"{offset:.3f} s relative to pause, {name} camera"})
            add_image(f"attempt-{index}-{name}.jpg", pair[name])
    if gripper:
        readings = ["Seconds relative to pause, gripper event, opening (%)"]
        readings.extend(f"{offset:.3f}, {kind}, {value:.1f}" for offset, kind, value in gripper)
        content.append({"type": "input_text", "text": "\n".join(readings)})
    if reference:
        content.append({"type": "input_text", "text": REFERENCE})
        for index, frame in enumerate(reference, start=1):
            add_image(f"demo-{index}.jpg", frame)
    content.append({"type": "input_text", "text": QUESTION})
    payload = {"model": MODEL, "store": False, "reasoning": {"effort": "low"},
               "input": [{"role": "user", "content": content}]}
    req = Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key()})
    counts = dict(attempt_pairs=len(attempt), attempt_frames=len(attempt) * len(VIEWS), demo_frames=len(reference))
    event("astra_request_sent", model=MODEL, frame_offsets_s=[t for t, _ in attempt],
          gripper_events=gripper, **counts)
    try:
        with urlopen(req, timeout=45) as response:
            body = response.read()
            received = time.perf_counter()
        data = json.loads(body)
    except Exception as exc:
        event("astra_request_failed", error=type(exc).__name__)
        raise
    if data.get("status") != "completed":
        event("astra_request_failed", at=received, status=data.get("status"))
        raise RuntimeError(f"Astra response status: {data.get('status')}")
    correction = " ".join(part["text"].strip() for item in data["output"] if item["type"] == "message"
                          for part in item["content"] if part["type"] == "output_text").strip()
    if not correction:
        event("astra_request_failed", at=received, error="empty correction")
        raise RuntimeError("Astra returned no correction")
    event("astra_reply_received", at=received, subgoal=correction, response_id=data["id"])
    (folder / "correction.json").write_text(json.dumps({
        "model": data["model"], "response_id": data["id"], "correction": correction,
        "usage": data.get("usage"), **counts
    }, indent=2))
    return correction
