"""The control core on ``vcan0`` (P2 B4a): the HAL with ``--control-core`` as its own process,
the desk rig as another, and the capture and a second sender in this one.

- another socket's SET_DUTY latches Stopped, NOT CONFIRMED while it keeps sending, confirmed
  after it stops;
- a SIGTERM during the camera's stall ends the stream within 40 ms, then one closing zero;
- a HAL restarted after SIGKILL comes up Stopped and sends nothing.

Uses an existing ``vcan0`` only: it never creates an interface and opens no other name, and it
fails at once if a real CAN interface is up. It isn't run by the gating CI (``tests/unit``). A
skip here is not a pass: create ``vcan0`` (needs sudo, ``scripts/desk-rig/RUNBOOK.md``) and run
it again.
"""

from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from firmware.stm import codec, ids
from tests.unit.hal.server.jetson.test_control_core_hal import BOUND_S, Child, is_zero, stream_end

can = pytest.importorskip("can")

pytestmark = [pytest.mark.socketcan, pytest.mark.timeout(180)]

CHANNEL = "vcan0"
REPO_ROOT = Path(__file__).resolve().parents[3]
RIG_SECONDS = 90


def _foreign_payload() -> bytes:
    """A SET_DUTY from another sender: a tiny duty on board 6, which the ``one`` rig hasn't got."""
    values = [0.0] * 18
    values[17] = -0.007
    _, data = codec.encode_set_duty(codec.set_duty_values_flat(tuple(values)))
    return bytes(data)


FOREIGN = _foreign_payload()


def _env() -> dict[str, str]:
    env = dict(os.environ, KRABBY_CAN_BRS="0", KRABBY_CAN_INTERFACES=CHANNEL)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")])
    return env


def _no_real_can_up() -> None:
    out = subprocess.run(["ip", "-details", "-json", "link"], capture_output=True, text=True, check=True)
    for link in json.loads(out.stdout):
        kind = (link.get("linkinfo") or {}).get("info_kind")
        if link.get("link_type") == "can" and kind != "vcan" and "UP" in link.get("flags", []):
            pytest.fail(f"a real CAN interface is up ({link['ifname']}): stop and tell Nick")


@pytest.fixture
def vcan0(monkeypatch) -> str:
    if platform.system() != "Linux":
        pytest.skip("SocketCAN tests require Linux")
    link = subprocess.run(["ip", "-details", "link", "show", CHANNEL], capture_output=True, text=True, check=False)
    if link.returncode != 0 or " vcan " not in link.stdout or "UP" not in link.stdout:
        pytest.skip(f"{CHANNEL} is not an up vcan interface (create it: needs sudo)")
    _no_real_can_up()
    assert CHANNEL == "vcan0"  # the only interface this test may open
    monkeypatch.setenv("KRABBY_CAN_BRS", "0")
    return CHANNEL


@dataclass(frozen=True)
class Row:
    mono: float
    data: bytes


def _is_foreign(row: Row) -> bool:
    # The kernel pads a CAN FD payload to the next valid length (36 → 48 bytes).
    return row.data[: len(FOREIGN)] == FOREIGN


class BusCapture:
    """Every SET_DUTY on ``vcan0``, stamped with ``time.monotonic()`` as it is received."""

    def __init__(self, channel: str) -> None:
        self.bus = can.Bus(interface="socketcan", channel=channel, fd=True)
        self.rows: list[Row] = []
        self.frames = 0  # every frame, of any id
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            msg = self.bus.recv(0.05)
            if msg is not None:
                self.frames += 1
            if msg is not None and msg.arbitration_id == ids.CAN_ID_SET_DUTY:
                self.rows.append(Row(time.monotonic(), bytes(msg.data)))

    def ours(self) -> list[Row]:
        return [r for r in self.rows if not _is_foreign(r)]

    def foreign(self) -> list[Row]:
        return [r for r in self.rows if _is_foreign(r)]

    def close(self) -> None:
        self._stop.set()
        self._thread.join(1.0)
        self.bus.shutdown()


@pytest.fixture
def rig(vcan0: str, tmp_path: Path):
    """The desk rig (``one``: board 1) on ``vcan0``, and a capture that started on a quiet bus."""
    capture = BusCapture(vcan0)
    time.sleep(1.0)
    if capture.frames:
        capture.close()
        pytest.fail(f"{vcan0} is busy (another sender is on it): run this with nothing else on {vcan0}")
    socket_path = tmp_path / "rig.sock"
    proc = subprocess.Popen(
        [
            "timeout", str(RIG_SECONDS + 10), sys.executable, "-m", "firmware.sim.desk_rig_cli",
            "--socket", str(socket_path), "run", "--layout", "one", "--iface", vcan0,
            "--duration", str(RIG_SECONDS),
        ],
        cwd=REPO_ROOT,
        env=_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15
        while not socket_path.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert proc.poll() is None and socket_path.exists(), proc.stdout.read()
        yield capture
    finally:
        capture.close()
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _sigterm(hal: Child) -> float:
    stamp = time.monotonic()
    hal.proc.send_signal(signal.SIGTERM)
    assert hal.wait(25.0) == 0, hal.tail()
    return stamp


def test_another_sockets_set_duty_latches_stopped(rig, tmp_path):
    hal = Child(tmp_path, layout="vcan0").ready()
    hal.zero_hold()
    time.sleep(0.3)
    sender = can.Bus(interface="socketcan", channel=CHANNEL, fd=True)
    stop = threading.Event()

    def send() -> None:
        while not stop.is_set():
            sender.send(
                can.Message(
                    arbitration_id=ids.CAN_ID_SET_DUTY, data=FOREIGN, is_fd=True,
                    bitrate_switch=False, is_extended_id=False,
                )
            )
            time.sleep(0.02)

    thread = threading.Thread(target=send, daemon=True)
    thread.start()
    try:
        time.sleep(0.8)
        status = hal.call("status")["status"]
        assert status["mode"] == "stopped"
        assert status["latch"]["reason"] == f"second sender: SET_DUTY on {CHANNEL}"
        assert status["confirmed_off"]["state"] == "not_confirmed"
        assert not hal.call("release")["ack"]["ok"], "release is refused while it keeps sending"
    finally:
        stop.set()
        thread.join(1.0)
        sender.shutdown()
    deadline = time.monotonic() + 1.5
    while hal.call("status")["status"]["confirmed_off"]["state"] != "confirmed":
        assert time.monotonic() < deadline, "never confirmed off after the other sender stopped"
        time.sleep(0.05)
    stamp = _sigterm(hal)

    (latch,) = [e for e in hal.run().events() if e["kind"] == "stop" and e["source"] == "second sender"]
    assert latch["sent"] <= latch["arrival"] + BOUND_S, latch["sent"] - latch["arrival"]
    # The external capture: our stream ended within the bound of the first foreign frame, with
    # one zero, and nothing of ours went out after it until the SIGTERM.
    first_foreign = rig.foreign()[0].mono
    ours = rig.ours()
    assert [r for r in ours if r.mono < first_foreign], "zero-hold streamed before the other sender"
    end = stream_end([r for r in ours if r.mono < stamp], first_foreign - 0.1, first_foreign)
    assert end.mono <= first_foreign + BOUND_S and is_zero(end), end.mono - first_foreign
    late = [r for r in ours if first_foreign + BOUND_S < r.mono < stamp]
    assert late == [], "nothing of ours while it keeps sending, until the SIGTERM"


def test_sigterm_mid_stall_ends_the_stream_then_one_closing_zero(rig, tmp_path):
    hal = Child(tmp_path, layout="vcan0", camera="block_ms=33,stall_at_s=2.5,stall_s=1.5").ready()
    hal.zero_hold()
    hal.wait_for(lambda: hal.said("stand-in camera stall begins"), 10.0)
    time.sleep(0.3)  # the main thread is in the camera's C wait
    stamp = _sigterm(hal)
    ours = rig.ours()
    after = [r for r in ours if r.mono > stamp + BOUND_S]
    assert len(after) == 1 and is_zero(after[0]), "after the latch, only the close's zero"
    latch = [r for r in ours if r.mono <= stamp + BOUND_S][-1]
    assert stamp <= latch.mono and is_zero(latch), "the latch's zero went out after the signal"
    (stop,) = [e for e in hal.run().events() if e["kind"] == "stop" and e["reason"] == "signal SIGTERM"]
    assert stop["sent"] <= stamp + BOUND_S, stop["sent"] - stamp


def test_a_hal_restarted_after_sigkill_comes_up_stopped(rig, tmp_path):
    hal = Child(tmp_path, layout="vcan0").ready()
    hal.zero_hold()
    time.sleep(0.3)
    stamp = time.monotonic()
    hal.proc.send_signal(signal.SIGKILL)
    hal.wait(10.0)
    assert not [r for r in rig.ours() if r.mono > stamp + 0.025], "the stream stops at the kill"

    again = Child(tmp_path, layout="vcan0").ready()
    try:
        up = time.monotonic()
        status = again.call("status")["status"]
        assert status["mode"] == "stopped" and status["latch"]["reason"] == "HAL started"
        assert status["confirmed_off"]["state"] == "nothing_sent"
        ack = again.call("start", name="zero_hold", args={"hold_s": 5}, limit_s=10.0)["ack"]
        assert not ack["ok"] and "only in teleop" in ack["reason"]
        time.sleep(1.0)
        assert not [r for r in rig.ours() if r.mono > up], "nothing on the bus"
    finally:
        _sigterm(again)
