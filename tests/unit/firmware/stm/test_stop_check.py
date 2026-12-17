"""``scripts/desk-rig/stop_check.py`` (P2 B5): the listen-only capture and the report that turns a
capture and a run log into each stop's time from the HAL's stamp to the stream's last SET_DUTY.
Never on ``vcan0`` here: the capture runs on python-can's virtual bus, the report on files.
The report on a run recorded through the tool is in
``tests/unit/hal/server/jetson/test_control_tool_link.py``."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

from firmware.stm import codec, ids
from tests.unit.firmware.stm.run_log_helpers import CapRow, cap_line, direction_of, parse_cap_line, repo_env

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / "scripts" / "desk-rig" / "stop_check.py"


def load_stop_check():
    """The script as a module (its folder's name isn't importable)."""
    spec = importlib.util.spec_from_file_location("stop_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("stop_check", module)
    spec.loader.exec_module(module)
    return sys.modules["stop_check"]


# --- the capture ------------------------------------------------------------------------------


def test_capture_lines_are_run_log_helpers_format():
    stop_check = load_stop_check()
    samples = [
        (1.5, "vcan0", ids.CAN_ID_SET_DUTY, bytes(range(8))),
        (2.25, "can1", ids.CAN_ID_CALIBRATE_BASE + 1, b"\x01"),
        (3.0, "vcan0", ids.CAN_ID_TELEMETRY_BASE + 2, b"\xff" * 12),
        (4.0, "vcan0", ids.CAN_ID_CONFIG_REQUEST_BASE + 3, b"\x00\x01"),
    ]
    for mono, bus, can_id, data in samples:
        want = cap_line(CapRow(mono, bus, direction_of(can_id), can_id, data))
        assert stop_check.cap_line(mono, bus, can_id, data) == want
        row = parse_cap_line(want)
        assert (row.mono, row.bus, row.can_id, row.data) == (mono, bus, can_id, data)


def test_capture_is_listen_only_and_stamps_with_the_monotonic_clock(tmp_path):
    can = pytest.importorskip("can")
    from firmware.sim.desk_rig import _open_virtual

    stop_check = load_stop_check()
    channel = f"stop-check-{uuid.uuid4().hex[:8]}"
    receiver = _open_virtual(channel)
    sender = _open_virtual(channel)

    class ListenOnly:
        """What the capture is given: any send is a failure."""

        sent = 0

        def recv(self, timeout=None):
            return receiver.recv(timeout)

        def send(self, *a, **k):
            ListenOnly.sent += 1
            raise AssertionError("the capture sent a frame")

        def shutdown(self):
            receiver.shutdown()

    out = tmp_path / "cap.txt"
    result: list = []
    thread = threading.Thread(
        target=lambda: result.append(stop_check.capture("vcan0", out, 1.0, bus_factory=lambda _iface: ListenOnly())),
        daemon=True,
    )
    t0 = time.monotonic()
    thread.start()
    time.sleep(0.2)
    sent_at = []
    for n in range(5):
        sender.send(can.Message(arbitration_id=ids.CAN_ID_SET_DUTY, data=bytes([n] * 8), is_extended_id=False, is_fd=True))
        sent_at.append(time.monotonic())
        time.sleep(0.05)
    thread.join(5.0)
    sender.shutdown()
    assert not thread.is_alive() and ListenOnly.sent == 0
    lines = out.read_text().splitlines()
    assert lines[-1].startswith(stop_check.END_MARK + " ")  # the capture's end, for the report's quiet
    assert float(lines[-1].split()[2]) >= sent_at[-1]
    rows = [parse_cap_line(l) for l in lines[:-1]]
    assert result == [5] and len(rows) == 5
    for n, (row, sent) in enumerate(zip(rows, sent_at)):
        assert row.data == bytes([n] * 8) and row.can_id == ids.CAN_ID_SET_DUTY
        assert row.bus == "vcan0" and row.direction == "tx"
        assert sent <= row.mono <= sent + 0.1, (row.mono, sent)  # the monotonic clock, not the wall clock
    assert time.monotonic() - t0 < 5.0


def test_capture_never_calls_send_in_the_script():
    text = SCRIPT.read_text()
    assert ".send(" not in text and "send_periodic" not in text


# --- the report -------------------------------------------------------------------------------


def duty(value: float) -> bytes:
    _, data = codec.encode_set_duty(codec.set_duty_values_flat((value,) * 18))
    return data


def cap_rows(start: float, end: float, last_value: float = 0.0, period: float = 0.02):
    """SET_DUTY rows every *period* from *start* to *end* (the last at *end*, with *last_value*)."""
    rows = []
    t = start
    while t < end - 1e-9:
        rows.append(CapRow(t, "vcan0", "tx", ids.CAN_ID_SET_DUTY, duty(0.0)))
        t += period
    rows.append(CapRow(end, "vcan0", "tx", ids.CAN_ID_SET_DUTY, duty(last_value)))
    return rows


def write_run(
    tmp_path: Path, events: list[dict], rows: list[CapRow], tail_s: float | None = 1.0
) -> tuple[Path, Path]:
    """The run log and the capture. The capture goes on *tail_s* past its last row with one board
    telemetry frame, as a real one does (the boards keep sending): None for no tail."""
    log = tmp_path / "run"
    log.mkdir()
    with open(log / "events.jsonl", "w") as f:
        for seq, event in enumerate(events, start=1):
            f.write(json.dumps({"seq": seq, **event}) + "\n")
    rows = sorted(rows, key=lambda r: r.mono)
    if tail_s is not None and rows:
        rows.append(CapRow(rows[-1].mono + tail_s, "vcan0", "rx", ids.CAN_ID_TELEMETRY_BASE + 1, b"\x00" * 8))
    cap = tmp_path / "cap.txt"
    cap.write_text("".join(cap_line(r) for r in rows))
    return cap, log


def test_report_gives_each_streams_figures_for_the_three_causes(tmp_path):
    stop_check = load_stop_check()
    events = [
        # 1: a silent tool; the stamp is the liveness deadline, last on-time + 0.5 s.
        {"kind": "liveness", "owner": "tool:1", "reason": "silent for 0.5 s", "last_on_time": 1000.0, "gone_at": 1000.5},
        {"kind": "owner", "owner": "tool:1", "what": "gone", "reason": "silent for 0.5 s", "arrival": 1000.5},
        {"kind": "stop", "reason": "owner gone: tool:1 (silent for 0.5 s)", "source": "routine", "arrival": 1000.5, "sent": 1000.505},
        # 2: a closed socket; the last frame is 45 ms after the stamp, over the bound.
        {"kind": "owner", "owner": "tool:2", "what": "gone", "reason": "socket closed", "arrival": 2000.0},
        {"kind": "stop", "reason": "owner gone: tool:2 (socket closed)", "source": "routine", "arrival": 2000.0, "sent": 2000.001},
        # 3: the time limit; fast enough, but the last frame isn't zero.
        {"kind": "stop", "reason": "time limit (7 s)", "source": "routine", "arrival": 3000.0, "sent": 3000.001},
        # 4: a STOP command, exactly at the bound's edge.
        {"kind": "stop", "reason": "stop from tool:3", "source": "tool:3", "arrival": 4000.0, "sent": 4000.001},
    ]
    rows = (
        cap_rows(999.0, 1000.512)
        + cap_rows(1999.0, 2000.045)
        + cap_rows(2999.0, 3000.010, last_value=0.1)
        + cap_rows(3999.0, 4000.040)
    )
    cap, log = write_run(tmp_path, events, rows)
    reports = stop_check.report(cap, log)
    assert [r.kind for r in reports] == ["owner silent", "owner socket closed", "time limit", "stop"]
    first, second, third, fourth = reports
    assert first.stamp == 1000.5 and first.elapsed_s == pytest.approx(0.012, abs=1e-6)
    assert first.last_is_zero and first.bound_s == pytest.approx(0.040) and first.passed
    assert "last on-time" in first.stamp_how and "0.5" in first.stamp_how
    assert second.elapsed_s == pytest.approx(0.045, abs=1e-6) and not second.passed
    assert third.elapsed_s == pytest.approx(0.010, abs=1e-6) and not third.last_is_zero and not third.passed
    assert "start + limit" in third.stamp_how
    assert fourth.elapsed_s == pytest.approx(0.040, abs=1e-6) and fourth.passed


def test_report_cli_prints_the_figures_and_exits_1_when_a_stop_fails(tmp_path):
    events = [
        {"kind": "stop", "reason": "stop from tool:1", "source": "tool:1", "arrival": 10.0, "sent": 10.001},
        {"kind": "stop", "reason": "routine_stop from tool:2", "source": "routine", "arrival": 20.0, "sent": 20.001},
    ]
    cap, log = write_run(tmp_path, events, cap_rows(9.0, 10.015) + cap_rows(19.0, 20.075))
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "report", "--capture", str(cap), "--run-log", str(log)],
        cwd=REPO_ROOT, env=repo_env(), capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 1, proc
    assert "15.0 ms" in proc.stdout and "75.0 ms" in proc.stdout
    assert "PASS" in proc.stdout and "FAIL" in proc.stdout
    assert "40 ms" in proc.stdout and "zero" in proc.stdout


def test_report_with_no_stop_or_no_frames_does_not_pass(tmp_path):
    stop_check = load_stop_check()
    cap, log = write_run(tmp_path, [{"kind": "mode", "old": "a", "new": "b"}], cap_rows(1.0, 2.0))
    assert stop_check.report(cap, log) == []
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "report", "--capture", str(cap), "--run-log", str(log)],
        cwd=REPO_ROOT, env=repo_env(), capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 1 and "no stop" in proc.stdout.lower()

    tmp2 = tmp_path / "b"
    tmp2.mkdir()
    cap, log = write_run(tmp2, [{"kind": "stop", "reason": "stop from tool:1", "source": "tool:1", "arrival": 50.0}], cap_rows(1.0, 2.0))
    (r,) = stop_check.report(cap, log)
    assert r.elapsed_s is None and not r.passed


def stall_case(tmp_path: Path, name: str, rows, sent: float | None):
    """One silent-owner stop at S = 1000.5, its stream recorded by *rows*."""
    stop_check = load_stop_check()
    d = tmp_path / name
    d.mkdir()
    stop = {"kind": "stop", "reason": "owner gone: tool:1 (silent for 0.5 s)", "source": "routine", "arrival": 1000.5}
    if sent is not None:
        stop["sent"] = sent
    events = [
        {"kind": "liveness", "owner": "tool:1", "reason": "silent for 0.5 s", "last_on_time": 1000.0, "gone_at": 1000.5},
        stop,
    ]
    cap, log = write_run(d, events, rows)
    (r,) = stop_check.report(cap, log)
    return r


@pytest.mark.parametrize("late_s", [0.3, 0.7, 1.5])
def test_a_hal_stall_around_the_trigger_cannot_pass_for_the_streams_end(tmp_path, late_s):
    """Round 1, M2: the stream stops 20 ms before the stamp because the HAL stalls, and its stop's
    zero goes out *late_s* after the stamp (the event's ``sent``). A gap of 0.6 s or more used to
    be taken for the stream's end, at -20 ms: PASS. It's measured to the zero now: FAIL."""
    stamp = 1000.5
    rows = cap_rows(999.0, stamp - 0.02) + cap_rows(stamp + late_s, stamp + late_s)
    r = stall_case(tmp_path, f"late{late_s}", rows, sent=stamp + late_s)
    assert r.elapsed_s == pytest.approx(late_s, abs=1e-6) and not r.passed, r


def test_a_stream_that_comes_back_after_a_hole_is_measured_to_its_real_end(tmp_path):
    stamp = 1000.5
    rows = cap_rows(999.0, stamp - 0.02) + cap_rows(stamp + 0.63, stamp + 5.63)
    r = stall_case(tmp_path, "hole", rows, sent=stamp + 5.63)
    assert r.elapsed_s == pytest.approx(5.63, abs=1e-6) and not r.passed, r


def test_a_last_frame_before_the_stamp_fails(tmp_path):
    """With no ``sent`` (a second sender's stop) the search starts at the stamp; a stream that
    ended before the stamp means the stop's own zero isn't on the capture: FAIL, not PASS."""
    stamp = 1000.5
    rows = cap_rows(999.0, stamp - 0.02) + cap_rows(stamp + 0.7, stamp + 0.7)
    r = stall_case(tmp_path, "nosent", rows, sent=None)
    assert r.elapsed_s == pytest.approx(-0.02, abs=1e-6) and not r.passed, r
    text = load_stop_check().format_report(r, 1, 1)
    assert "before the stamp" in text and "FAIL" in text


def test_a_capture_that_ends_too_soon_does_not_show_the_streams_end(tmp_path):
    """Round 1, m1: the capture stops 10 ms after the stamp; nothing shows the stream ended there.
    With the zero logged 300 ms on (the reviewer's case), no stream is found near it at all."""
    stop_check = load_stop_check()
    for sent, name in ((10.005, "prompt"), (10.3, "late")):
        d = tmp_path / name
        d.mkdir()
        events = [{"kind": "stop", "reason": "stop from tool:1", "source": "tool:1", "arrival": 10.0, "sent": sent}]
        cap, log = write_run(d, events, cap_rows(9.0, 10.010), tail_s=None)
        (r,) = stop_check.report(cap, log)
        assert not r.passed, r
    assert r.elapsed_s is None, r  # the late one
    cap = tmp_path / "prompt" / "cap.txt"
    log = tmp_path / "prompt" / "run"
    (r,) = stop_check.report(cap, log)
    assert r.quiet_s == pytest.approx(0.0) and r.elapsed_s == pytest.approx(0.010, abs=1e-6), r
    assert "NOT SHOWN" in stop_check.format_report(r, 1, 1)
    # The same capture with capture's end line 0.7 s on shows the quiet, and passes.
    cap.write_text(cap.read_text() + f"{stop_check.END_MARK} 10.710000\n")
    (r,) = stop_check.report(cap, log)
    assert r.quiet_s == pytest.approx(0.7, abs=1e-6) and r.passed, r


def test_a_stop_the_hal_logged_as_late_fails_even_if_the_capture_missed_its_zero(tmp_path):
    """B5 round 2, item 4: the capture misses the stop's zero, and the stream's last frame on it
    lies between the stamp and a ``sent`` 100 ms on. That frame is in bound and zero (zero-hold
    streams zeros), so it used to PASS. The HAL's own ``sent`` says the zero went out late: FAIL."""
    stamp = 1000.5
    r = stall_case(tmp_path, "missed", cap_rows(999.0, stamp + 0.010), sent=stamp + 0.100)
    assert r.elapsed_s == pytest.approx(0.010, abs=1e-6) and r.last_is_zero and r.quiet_s >= 0.6, r
    assert r.sent_late and not r.passed, r
    text = load_stop_check().format_report(r, 1, 1)
    assert "100.0 ms after the stamp): later than the bound" in text and "FAIL" in text, text
    # The same capture with the zero logged in bound passes.
    r = stall_case(tmp_path, "prompt", cap_rows(999.0, stamp + 0.010), sent=stamp + 0.005)
    assert not r.sent_late and r.passed, r
