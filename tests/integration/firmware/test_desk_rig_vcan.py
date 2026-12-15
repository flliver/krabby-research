"""The desk rig's vcan0 form (P2 B2): the rig CLI in its own process, the SDK on ``vcan0``.

The rig runs as ``python -m firmware.sim.desk_rig_cli run`` with a time limit, and the test
injects through the same CLI's socket client, as the runbook does. It shows on the kernel's
own loopback what the in-process unit tests show on python-can's virtual bus: a duty moves
the counts by the model's amount, and a fault, a frozen board and IMU samples show in B1's
robot state.

Uses an existing ``vcan0`` only: it never creates an interface and opens no other name, so
it never touches ``can0`` or ``can1``. It isn't run by the gating CI (``tests/unit``). A skip
here is not a pass: create ``vcan0`` (needs sudo) and run it again.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pytest

from firmware.sim.desk_rig import JointModel
from firmware.stm.mcu_can import KrabbyMCUCANSDK
from firmware.stm.robot_state import robot_state

pytestmark = pytest.mark.socketcan

CHANNEL = "vcan0"
REPO_ROOT = Path(__file__).resolve().parents[3]
RIG_SECONDS = 40


def _env() -> dict[str, str]:
    env = dict(os.environ, KRABBY_CAN_BRS="0", KRABBY_CAN_INTERFACES=CHANNEL)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")])
    return env


@pytest.fixture
def vcan0(monkeypatch) -> str:
    if platform.system() != "Linux":
        pytest.skip("SocketCAN tests require Linux")
    link = subprocess.run(["ip", "-details", "link", "show", CHANNEL], capture_output=True, text=True, check=False)
    if link.returncode != 0 or " vcan " not in link.stdout or "UP" not in link.stdout:
        pytest.skip(f"{CHANNEL} is not an up vcan interface (create it: needs sudo)")
    assert CHANNEL == "vcan0"  # the only interface this test may open
    monkeypatch.setenv("KRABBY_CAN_BRS", "0")
    return CHANNEL


def _cli(socket_path: Path, *args: str) -> dict:
    out = subprocess.run(
        ["timeout", "20", sys.executable, "-m", "firmware.sim.desk_rig_cli", "--socket", str(socket_path), *args],
        cwd=REPO_ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    reply = json.loads(out.stdout)
    assert reply.get("ok"), reply
    return reply


def _wait(predicate, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met before timeout")


@pytest.fixture
def rig(vcan0: str, tmp_path: Path):
    socket_path = tmp_path / "rig.sock"
    proc = subprocess.Popen(
        [
            "timeout", str(RIG_SECONDS + 10), sys.executable, "-m", "firmware.sim.desk_rig_cli",
            "--socket", str(socket_path), "run", "--layout", "six", "--iface", vcan0,
            "--duration", str(RIG_SECONDS),
        ],
        cwd=REPO_ROOT,
        env=_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        _wait(lambda: socket_path.exists() or proc.poll() is not None, timeout_s=15)
        assert proc.poll() is None, proc.stdout.read()
        yield proc, socket_path
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    assert proc.returncode == 0, proc.stdout.read()
    assert not socket_path.exists()


def _board(sdk: KrabbyMCUCANSDK, leg: int) -> dict:
    return robot_state(sdk)["boards"][leg - 1]


def test_rig_on_vcan0_drives_and_injects(rig, vcan0: str) -> None:
    _proc, socket_path = rig
    sdk = KrabbyMCUCANSDK(interfaces=(vcan0,))
    sdk.connect()
    try:
        assert sdk.rig_imu_accepted
        _wait(lambda: all(b["present"] and not b["stale"] for b in robot_state(sdk)["boards"]))
        status = _cli(socket_path, "status")
        assert status["ok"]

        # Drive: node 1 joint 1 at 0.5 for 1 s moves the counts by the model's amount.
        model = JointModel()
        hall0 = _board(sdk, 1)["joints"][0]["hall"]
        start = time.monotonic()
        while time.monotonic() - start < 1.0:
            sdk.set_duty(1, 0.5, 0.0, 0.0)
            time.sleep(0.02)
        sdk.stop()
        seconds = time.monotonic() - start
        time.sleep(0.15)
        hall1 = _board(sdk, 1)["joints"][0]["hall"]
        expected = model.speed(0.5) * seconds * model.params.counts_per_stroke
        assert hall1 - hall0 == pytest.approx(expected, rel=0.15)
        # Inside the deadband nothing moves.
        start = time.monotonic()
        while time.monotonic() - start < 0.5:
            sdk.set_duty(1, 0.04, 0.0, 0.0)
            time.sleep(0.02)
        sdk.stop()
        time.sleep(0.15)
        assert _board(sdk, 1)["joints"][0]["hall"] == hall1

        # Fault on node 2 joint 1: latched once the driver is awake.
        _cli(socket_path, "inject", "fault", "--node", "2", "--joint", "1")
        for _ in range(10):
            sdk.set_duty(2, 0.2, 0.0, 0.0)
            time.sleep(0.02)
        sdk.stop()
        _wait(lambda: _board(sdk, 2)["node_flags"]["FAULT_LATCHED"])
        assert _board(sdk, 2)["joints"][0]["driver_fault"]

        # Frozen node 3: stale while node 4 stays fresh; fresh again once resumed.
        _cli(socket_path, "inject", "freeze", "--node", "3")
        _wait(lambda: _board(sdk, 3)["stale"])
        assert not _board(sdk, 4)["stale"]
        _cli(socket_path, "inject", "freeze", "--node", "3", "--off")
        _wait(lambda: not _board(sdk, 3)["stale"])

        # IMU samples into the zed slot, then invalid.
        _cli(socket_path, "inject", "imu", "--slot", "zed", "--roll", "0.1", "--rate", "100")
        _wait(lambda: robot_state(sdk)["imu"]["zed"]["valid"] is True)
        zed = robot_state(sdk)["imu"]["zed"]
        assert zed["frame"] == "rig_body"
        assert zed["values"]["roll_rad"] == pytest.approx(0.1)
        _cli(socket_path, "inject", "imu", "--slot", "zed", "--invalid")
        _wait(lambda: robot_state(sdk)["imu"]["zed"]["valid"] is False)
        _cli(socket_path, "inject", "imu-stop", "--slot", "zed")
    finally:
        sdk.close()
