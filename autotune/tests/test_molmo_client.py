"""Exercise transport setup without opening a session on the robot or Oscar."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from autotune.policies.vla.client import MolmoClient
from autotune.policies.vla.controller import VLAConfig, VLAController


def test_remote_handshake_and_chunk_deadlines(monkeypatch):
    from lerobot.remote_inference.client import RemoteClient

    connect = Mock()
    monkeypatch.setattr(RemoteClient, "connect", connect)
    cfg = replace(VLAConfig.load(), connect_timeout_s=77, infer_timeout_s=2.5)
    client = MolmoClient(cfg)
    remote, = connect.call_args.args
    assert remote.handshake_timeout_s == 77
    assert remote.action_timeout_s == 2.5
    client.close()
    connect.return_value.close.assert_called_once()
    connect.return_value.admit.side_effect = TimeoutError("admission")
    with pytest.raises(TimeoutError, match="admission"):
        MolmoClient(cfg)
    assert connect.return_value.close.call_count == 2


def test_timeout_identifies_connect_before_any_motion():
    controller = VLAController()
    controller.connect = AsyncMock(side_effect=TimeoutError("discovery"))
    session = SimpleNamespace(lease=Mock(), arm="arm", robot=Mock(), log=Mock())
    result = asyncio.run(controller.attempt(session, "test"))
    assert result.stopped_by == "error" and result.details["error_phase"] == "connect"
    assert "discovery" in result.report and result.details["streamed_steps"] == 0
    session.lease.send.assert_not_called()
