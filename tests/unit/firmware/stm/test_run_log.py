"""The run log (P2 B3), in-process: a session on the rig reads back decoded and matches what was
sent and received; events; the floor, the cap, write failures and the pending bound; syncing;
never blocking or raising into callers.

The SIGTERM and SIGKILL cases need the log in a process of its own: ``test_run_log_signals.py``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from types import SimpleNamespace

import can
import pytest

from firmware.sim.desk_rig import _open_virtual, in_process_rig
from firmware.stm import codec, ids, run_log
from firmware.stm.mcu_can import KrabbyMCUCANSDK
from firmware.stm.robot_state import robot_state
from firmware.stm.run_log import RunLog, census_of, filtered_environment, open_run_log
from firmware.stm.run_log_reader import main as reader_main
from firmware.stm.run_log_reader import parse_frame_line, read_run, summary
from tests.unit.firmware.stm.run_log_helpers import Capture, match_log_to_capture, wait_for

FOREIGN_PAYLOAD = bytes([0xA5]) * 64  # a SET_DUTY another sender puts on the bus (kept out of matching)


def _kinds(events, kind):
    return [e for e in events if e["kind"] == kind]


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    """The 10 GB floor must not depend on the test machine's free space (tests set their own)."""
    monkeypatch.setattr(run_log, "_statvfs", lambda _path: SimpleNamespace(f_bavail=10**15, f_frsize=1))


# --- the whole session on the rig --------------------------------------------------------


def test_a_session_on_the_rig_reads_back_decoded_and_matches_the_bus(tmp_path) -> None:
    with in_process_rig("bench") as rig:
        cap = Capture(rig, exclude=[FOREIGN_PAYLOAD])
        log = open_run_log(tmp_path, argv=["test-session"], extra={"duty_scale": 0.3})
        assert log.state == "up", log.health()
        log.install_log_handler()
        sdk = KrabbyMCUCANSDK(interfaces=("can0", "can1"))
        log.attach_sdk(sdk)
        sdk.connect()
        log.sdk_connected(("can0", "can1"))
        try:
            wait_for(lambda: all(robot_state(sdk)["boards"][n - 1]["present"] for n in (1, 2)))
            sent = []
            for k in range(40):
                duties = tuple(round(0.001 * (k + 1) + 0.0001 * j, 4) for j in range(18))
                sdk.set_duties(duties)
                sent.append(duties)
                time.sleep(0.02)
            sdk.set_duties((0.0,) * 18)
            reply = sdk.config_get(1, 0, ids.CONFIG_FIELD_WATCHDOG_TIMEOUT, timeout_s=1.0)
            assert reply.ok
            # Board changes, a foreign frame and a HAL warning, each to become an event.
            t_freeze = time.monotonic()
            rig.boards.freeze(1)
            wait_for(lambda: robot_state(sdk)["boards"][0]["stale"])
            time.sleep(0.45)  # stale for longer than two of the log's 0.2 s reads
            rig.boards.freeze(1, False)
            wait_for(lambda: not robot_state(sdk)["boards"][0]["stale"])
            rig.boards.reboot(2)
            wait_for(lambda: robot_state(sdk)["boards"][1]["rebooted"])
            rig.boards.set_sensor_error(1)
            wait_for(lambda: robot_state(sdk)["boards"][0]["node_flags"]["SENSOR_ERROR"])
            other = _open_virtual(rig.channels["can0"])
            other.send(can.Message(arbitration_id=ids.CAN_ID_SET_DUTY, data=FOREIGN_PAYLOAD,
                                   is_fd=True, is_extended_id=False))
            other.shutdown()
            logging.getLogger("hal.test").warning("hello from the HAL")
            time.sleep(1.5)  # telemetry; and every 0.2 s read sees the changes settle
        finally:
            sdk.close()
            log.close()
            cap.stop()

    run = read_run(log.dir)
    frames = run.frames(decode_rows=True)
    logged = [f for f in frames if f.data != FOREIGN_PAYLOAD]
    matched = match_log_to_capture(logged, cap.snapshot())
    assert set(matched) == {("can0", "rx"), ("can1", "rx"), ("can0", "tx"), ("can1", "tx")}
    assert matched[("can0", "tx")] >= 41 + 1  # 41 SET_DUTY + the CONFIG_REQUEST (leg 1 on can0)

    # Decoded SET_DUTY rows on each bus carry the grids sent, after the codec's round trip.
    for bus in ("can0", "can1"):
        duty_rows = [f for f in frames if f.bus == bus and f.direction == "tx" and f.name == "SET_DUTY"]
        assert len(duty_rows) == 41
        for row, duties in zip(duty_rows, sent):
            expected = codec.decode_frame(*codec.encode_set_duty(codec.set_duty_values_flat(duties)))[1]
            assert row.fields == expected
            assert abs(row.fields["L1_J1"] - duties[0]) < 1e-3
    assert any(f.name and f.name.startswith("CONFIG_REPLY") for f in frames)
    assert any(f.name and f.name.startswith("TELEMETRY") for f in frames)

    # python-can's stock reader reads every row, with the direction.
    stock = list(can.LogReader(str(log.dir / "frames.log")))
    raw = [parse_frame_line(t) for t in (log.dir / "frames.log").read_text().splitlines()]
    assert len(stock) == len(raw)
    assert all(m.is_rx == (r.direction == "rx") for m, r in zip(stock, raw))

    events = run.events()
    assert run.event_gaps() == []
    assert not run.torn.get("events") and not run.torn.get("frames")
    assert events[0]["kind"] == "start" and events[-1]["kind"] == "closed"
    board = _kinds(events, "board")
    # (The boards may first show up after the log's first read: that start-up stale -> fresh is
    # also an event, so look from the freeze on.)
    stale = [e["new"] for e in board if e["leg_id"] == 1 and e["what"] == "stale" and e["mono"] >= t_freeze]
    assert stale[:2] == [True, False]
    assert any(e["leg_id"] == 2 and e["what"] == "reboot" for e in board)
    assert any(e["leg_id"] == 1 and e.get("flag") == "SENSOR_ERROR" and e["new"] is True for e in board)
    foreign = _kinds(events, "foreign_frame")
    assert any(e.get("frame") == "SET_DUTY" and e.get("bus") == "can0" for e in foreign)
    assert any(e["message"] == "hello from the HAL" for e in _kinds(events, "log"))
    for event in events:
        assert set(("seq", "mono", "wall", "ntp_synced", "kind")) <= set(event)

    manifest = run.manifest
    assert manifest["argv"] == ["test-session"] and manifest["duty_scale"] == 0.3
    assert manifest["interfaces"] == ["can0", "can1"]
    census = manifest["census"]
    assert {b["leg_id"] for b in census["boards"]} == {1, 2}
    assert all(b["firmware"] is not None and b["missing"] == [] for b in census["boards"])
    assert _kinds(events, "census")
    closed = events[-1]
    assert closed["frames_dropped"] == 0 and closed["state"] == "up"
    assert log.health()["frames_written"] == len(frames)

    s = summary(run)
    assert s["closed"] and s["event_seq_gaps"] == [] and 1 in s["telemetry_gaps"]


def test_rows_keep_their_own_stamps_even_out_of_order(tmp_path) -> None:
    log = open_run_log(tmp_path)
    log.frame_sink("rx", "can0", 0x123, b"\x01", True, False, False, 5.0)
    log.frame_sink("tx", "can0", 0x100, b"\x02", True, True, False, 4.9)
    log.frame_sink("rx", "can1", 0x081, b"\x03\x04", False, False, True, 4.95)  # an error frame
    log.close()
    text = (log.dir / "frames.log").read_text().splitlines()
    assert text[0].startswith("(5.000000) can0 123##0") and text[0].endswith(" R")
    assert text[1].startswith("(4.900000) can0 100##1") and text[1].endswith(" T")
    assert text[2] == "(4.950000) can1 20000081#0304"
    rows = read_run(log.dir).frames()
    assert [r.mono for r in rows] == [4.9, 4.95, 5.0]
    assert rows[1].is_error and rows[1].can_id == 0x081


# --- floor, cap, failures, the pending bound ----------------------------------------------


def _fake_statvfs(free_bytes):
    return lambda _path: SimpleNamespace(f_bavail=free_bytes, f_frsize=1)


def _feed(log: RunLog, n: int, start: float = 100.0) -> None:
    for i in range(n):
        log.frame_sink("rx", "can0", 0x200, i.to_bytes(4, "big") * 16, True, False, False, start + i * 1e-4)


def test_the_floor_pauses_frames_and_events_with_an_event_and_puts_the_log_down(tmp_path, monkeypatch) -> None:
    log = open_run_log(tmp_path, floor_bytes=10_000)
    _feed(log, 50)
    wait_for(lambda: log.health()["frames_written"] == 50)
    monkeypatch.setattr(run_log, "_statvfs", _fake_statvfs(9_999))
    _feed(log, 50, start=200.0)
    wait_for(lambda: log.health()["state"] == "down")
    size = (log.dir / "frames.log").stat().st_size
    _feed(log, 50, start=300.0)
    log.event("after_pause")
    time.sleep(0.3)
    health = log.health()
    assert health["frames_dropped"] == 100 and "floor" in health["reason"]
    assert (log.dir / "frames.log").stat().st_size == size
    monkeypatch.setattr(run_log, "_statvfs", _fake_statvfs(10**12))  # space comes back
    _feed(log, 50, start=400.0)
    time.sleep(0.3)
    assert (log.dir / "frames.log").stat().st_size == size, "the pause latches for the session"
    assert log.health()["state"] == "down"
    log.close()
    events = read_run(log.dir).events()
    paused = _kinds(events, "frames_paused")
    assert len(paused) == 1 and "floor" in paused[0]["reason"]
    # Events respect the floor too (B4a, Nick 12-16): one events_paused line, then only closed.
    events_paused = _kinds(events, "events_paused")
    assert len(events_paused) == 1 and "floor" in events_paused[0]["reason"]
    assert not _kinds(events, "after_pause"), "events pause at the floor"
    assert events[-1]["kind"] == "closed" and events[-1]["frames_dropped"] == 150


def _lines_with_offsets(path):
    """Each events.jsonl line as (end byte offset, event)."""
    out, offset = [], 0
    with open(path, "rb") as f:
        for raw in f:
            offset += len(raw)
            out.append((offset, json.loads(raw)))
    return out


def test_events_stop_at_their_cap_with_log_events_first(tmp_path) -> None:
    cap = 64_000
    log = open_run_log(tmp_path, events_cap_bytes=cap, floor_bytes=0)
    log.install_log_handler()
    hal = logging.getLogger("hal.flood")
    try:
        for k in range(400):
            hal.warning("tick %d overran: %s", k, "w" * 200)
            log.event("stop", reason="STOP", pad="s" * 200)
            if k % 50 == 0:
                time.sleep(0.01)
        wait_for(lambda: log.health()["events_paused"] and "events cap" in log.health()["events_paused"])
        time.sleep(0.3)
        health = log.health()
        before_close = (log.dir / "events.jsonl").stat().st_size
        log.event("after_cap")
    finally:
        log.close()
    assert health["state"] == "down" and health["events_bytes"] == before_close
    rows = _lines_with_offsets(log.dir / "events.jsonl")
    paused = [(end, e) for end, e in rows if e["kind"] == "events_paused"]
    assert [e["scope"] for _end, e in paused] == ["log", "all"]
    cap_line = len(json.dumps(paused[-1][1]).encode()) + 1
    assert before_close <= cap + cap_line, "the file stops at the cap, plus the one paused line"
    last_log = max(end for end, e in rows if e["kind"] == "log")
    assert last_log <= cap * 7 / 8, "log events stop at 7/8 of the cap"
    stops_after = [end for end, e in rows if e["kind"] == "stop" and end > last_log]
    assert stops_after and max(stops_after) > cap * 7 / 8, "stop events go on into the reserve"
    assert rows[-1][1]["kind"] == "closed"
    assert not [e for _end, e in rows if e["kind"] == "after_cap"]
    final = log.health()
    seqs = {e["seq"] for _end, e in rows}
    missing = sum(1 for n in range(1, max(seqs) + 1) if n not in seqs)
    assert final["events_dropped"] == missing > 0, "every dropped event is counted"
    assert rows[-1][1]["events_dropped"] == missing, "and the closed row counts them too"


def test_events_pause_at_the_floor_read_once_a_second(tmp_path, monkeypatch) -> None:
    log = open_run_log(tmp_path, floor_bytes=10_000)
    log.event("before")
    wait_for(lambda: log.health()["events_written"] >= 2)
    monkeypatch.setattr(run_log, "_statvfs", _fake_statvfs(9_999))
    t0 = time.monotonic()
    # No frames are fed, so only the once-a-second read can see the floor.
    while not log.health()["events_paused"]:
        log.event("stop", reason="STOP")
        assert time.monotonic() - t0 < 2.5, "the floor wasn't read within a second or so"
        time.sleep(0.05)
    log.event("after")
    time.sleep(0.2)
    health = log.health()
    log.close()
    assert health["state"] == "down" and "floor" in health["events_paused"]
    events = read_run(log.dir).events()
    assert len(_kinds(events, "events_paused")) == 1 and not _kinds(events, "after")
    assert events[-1]["kind"] == "closed"


def test_the_cap_pauses_frames_within_one_batch(tmp_path) -> None:
    cap = 64 * 1024
    log = open_run_log(tmp_path, cap_bytes=cap)
    for k in range(20):
        _feed(log, 40, start=100.0 + k)
        time.sleep(0.05)
    wait_for(lambda: log.health()["state"] == "down")
    log.close()
    size = (log.dir / "frames.log").stat().st_size
    assert size <= cap
    health = log.health()
    assert health["frames_written"] + health["frames_dropped"] == 800
    assert health["frames_dropped"] > 0 and "cap" in health["reason"]
    assert len(_kinds(read_run(log.dir).events(), "frames_paused")) == 1


def test_a_failing_frames_write_puts_the_log_down_and_receiving_goes_on(tmp_path, monkeypatch) -> None:
    with in_process_rig("one") as _rig:
        log = open_run_log(tmp_path)
        sdk = KrabbyMCUCANSDK(interfaces=("vcan0",))
        log.attach_sdk(sdk)
        sdk.connect()
        try:
            wait_for(lambda: log.health()["frames_written"] > 10)
            real = run_log._file_write
            frames_fd = log._frames_fd  # noqa: SLF001

            def failing(fd, data):
                if fd == frames_fd:
                    raise OSError(28, "No space left on device")
                return real(fd, data)

            monkeypatch.setattr(run_log, "_file_write", failing)
            wait_for(lambda: log.health()["state"] == "down")
            count = sdk.rx_snapshot().stamps[(1, "telemetry")].count
            wait_for(lambda: sdk.rx_snapshot().stamps[(1, "telemetry")].count > count + 5)
            assert all(sdk.rx_snapshot().receive_alive.values())
            assert sdk.rx_snapshot().sink_errors == 0
        finally:
            sdk.close()
            log.close()
    events = read_run(log.dir).events()
    assert [e["reason"] for e in _kinds(events, "frames_paused")][0].startswith("frames write failed")
    assert events[-1]["kind"] == "closed" and events[-1]["frames_dropped"] > 0


def test_the_pending_bound_drops_with_a_count_and_an_event(tmp_path, monkeypatch) -> None:
    real = run_log._file_write
    gate = threading.Event()

    def slow(fd, data):
        gate.wait(5.0)
        return real(fd, data)

    log = open_run_log(tmp_path, max_pending_frames=100)
    monkeypatch.setattr(run_log, "_file_write", slow)
    _feed(log, 500)
    stuck = log.health()
    assert stuck["state"] == "down" and "queue full" in stuck["reason"], "down while the writer is stuck"
    gate.set()
    wait_for(lambda: _kinds(read_run(log.dir).events(), "frames_paused"))
    log.close()
    health = log.health()
    assert health["frames_written"] + health["frames_dropped"] == 500
    assert health["frames_written"] >= 100, "rows queued before the bound are still written"
    run = read_run(log.dir)
    assert len(run.frames()) == health["frames_written"]
    assert len(_kinds(run.events(), "frames_paused")) == 1


def test_a_slow_disk_never_blocks_the_callers(tmp_path, monkeypatch) -> None:
    real = run_log._file_write

    def slow_write(fd, data):
        time.sleep(0.5)
        return real(fd, data)

    def slow_sync(_fd):
        time.sleep(0.5)

    log = open_run_log(tmp_path)
    log.install_log_handler()
    monkeypatch.setattr(run_log, "_file_write", slow_write)
    monkeypatch.setattr(run_log, "_fdatasync", slow_sync)
    monkeypatch.setattr(run_log, "_fsync", slow_sync)
    durations: list[float] = []
    noisy = logging.getLogger("hal.test.slow")

    def caller() -> None:
        end = time.monotonic() + 1.5
        i = 0
        while time.monotonic() < end:
            for call in (
                lambda: log.frame_sink("rx", "can0", 0x200, b"\x00" * 8, True, False, False, time.monotonic()),
                lambda: log.event("tick", sync=(i % 7 == 0), i=i),
                lambda: noisy.warning("warn %d", i),
            ):
                t0 = time.perf_counter()
                call()
                durations.append(time.perf_counter() - t0)
            i += 1
            time.sleep(0.002)

    thread = threading.Thread(target=caller)
    thread.start()
    thread.join()
    monkeypatch.setattr(run_log, "_file_write", real)
    log.close()
    durations.sort()
    assert durations[len(durations) // 2] < 0.001
    assert durations[-1] < 0.005, f"a call blocked {durations[-1] * 1000:.1f} ms behind the disk"


# --- syncing --------------------------------------------------------------------------


def test_sync_events_sync_at_once_and_the_period_syncs_without_events(tmp_path, monkeypatch) -> None:
    calls: list[tuple[float, int]] = []
    monkeypatch.setattr(run_log, "_fdatasync", lambda fd: calls.append((time.monotonic(), fd)))
    log = open_run_log(tmp_path, sync_period_s=0.3)
    time.sleep(1.05)
    quiet = [c for c in calls if c[1] == log._frames_fd]  # noqa: SLF001
    assert len(quiet) >= 3, "the periodic sync runs with no event to trigger it"
    calls.clear()
    t0 = time.monotonic()
    log.event("stop", sync=True, reason="test")
    wait_for(lambda: calls, timeout_s=1.0)
    assert calls[0][0] - t0 < 0.1
    assert {fd for _, fd in calls} >= {log._frames_fd, log._events_fd}  # noqa: SLF001
    log.close()


# --- opening, off, a bad folder ------------------------------------------------------------


def test_no_folder_configured_is_off_and_writes_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(run_log.ENV_DIR, raising=False)
    log = run_log.from_env()
    assert log.health()["state"] == "off" and log.wakeup_fd is None
    log.frame_sink("rx", "can0", 1, b"", True, False, False, 1.0)
    assert log.event("x") == 1
    log.close()
    assert list(tmp_path.iterdir()) == []


def test_a_bad_root_gives_a_down_log_and_never_raises(tmp_path) -> None:
    afile = tmp_path / "not-a-dir"
    afile.write_text("x")
    log = open_run_log(afile)
    assert log.state == "down" and "not opened" in log.health()["reason"]
    log.frame_sink("rx", "can0", 1, b"", True, False, False, 1.0)
    log.event("x", sync=True)
    log.install_log_handler()
    log.close()
    assert log.health()["frames_dropped"] == 1 and log.health()["events_dropped"] == 1


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores permissions")
def test_an_unwritable_root_gives_a_down_log(tmp_path) -> None:
    root = tmp_path / "ro"
    root.mkdir(mode=0o500)
    try:
        log = open_run_log(root)
        assert log.state == "down"
        log.close()
    finally:
        root.chmod(0o700)


def test_folders_are_numbered_with_the_commit_and_never_collide(tmp_path) -> None:
    (tmp_path / "000007-somethingelse").mkdir()
    first = open_run_log(tmp_path)
    second = open_run_log(tmp_path)
    first.close()
    second.close()
    assert first.dir.name.startswith("000008-") and second.dir.name.startswith("000009-")
    commit = json.loads((first.dir / "manifest.json").read_text())["commit"]["commit"]
    assert commit == "unknown" or first.dir.name.split("-")[1] == commit[:12]


def test_the_environment_leaves_secrets_out() -> None:
    env, dropped = filtered_environment(
        {
            "AWS_ACCESS_KEY_ID": "AKIA",
            "AWS_SECRET_ACCESS_KEY": "s",
            "KRABBY_FLEET_TOKEN": "t",
            "SLACK_WEBHOOK_URL": "w",
            "SENTRY_DSN": "d",
            "PROXY": "http://user:pw@host:3128",
            "KRABBY_CAN_INTERFACES": "can0",
        }
    )
    assert env == {"KRABBY_CAN_INTERFACES": "can0", "PROXY": "http://***@host:3128"}
    assert set(dropped) == {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "KRABBY_FLEET_TOKEN",
        "SLACK_WEBHOOK_URL",
        "SENTRY_DSN",
    }


# --- signals, NTP, the census --------------------------------------------------------------


@pytest.mark.parametrize("via", ["wakeup_fd", "handler"])
def test_a_signal_is_written_synced_and_flushes_the_frames_at_once(tmp_path, monkeypatch, via) -> None:
    synced: list[float] = []
    monkeypatch.setattr(run_log, "_fdatasync", lambda fd: synced.append(time.monotonic()))
    # Long flush window and sync period: only the signal can make these happen in time.
    log = open_run_log(tmp_path, flush_window_s=30.0, sync_period_s=30.0)
    wait_for(lambda: _kinds(read_run(log.dir).events(), "start"))
    time.sleep(0.1)
    _feed(log, 20)
    sent = time.monotonic()
    if via == "wakeup_fd":
        os.write(log.wakeup_fd, bytes([15]))
    else:
        log.note_signal(15)
        os.write(log._wake_w, b"\0")  # noqa: SLF001 - any wake, as the HAL's next event gives
    wait_for(lambda: _kinds(read_run(log.dir).events(), "signal"), timeout_s=0.3)
    wait_for(lambda: len(read_run(log.dir).frames()) == 20, timeout_s=0.3)
    wait_for(lambda: any(t > sent for t in synced), timeout_s=0.3)
    log.close()
    (signal_event,) = _kinds(read_run(log.dir).events(), "signal")
    assert signal_event["via"] == via


def test_one_signal_by_both_routes_is_one_event_and_a_second_signal_is_another(tmp_path) -> None:
    log = open_run_log(tmp_path)
    log.note_signal(15)  # the handler first, then its wakeup byte: once
    os.write(log.wakeup_fd, bytes([15]))
    wait_for(lambda: _kinds(read_run(log.dir).events(), "signal"), timeout_s=0.3)
    time.sleep(0.1)
    os.write(log.wakeup_fd, bytes([2]))  # the wakeup byte first, then the handler: once
    time.sleep(0.05)
    log.note_signal(2)
    os.write(log.wakeup_fd, bytes([15]))  # a second SIGTERM: its own event
    time.sleep(0.05)
    log.note_signal(15)
    time.sleep(0.3)
    log.close()
    signals = _kinds(read_run(log.dir).events(), "signal")
    assert [e["signum"] for e in signals] == [15, 2, 15]


def test_ntp_sync_is_an_event(tmp_path, monkeypatch) -> None:
    state = {"synced": False}
    monkeypatch.setattr(run_log, "ntp_synced", lambda: state["synced"])
    log = open_run_log(tmp_path)
    time.sleep(1.1)
    state["synced"] = True
    wait_for(lambda: _kinds(read_run(log.dir).events(), "ntp_sync"), timeout_s=2.5)
    log.event("after")
    log.close()
    events = read_run(log.dir).events()
    assert events[0]["ntp_synced"] is False
    assert _kinds(events, "after")[0]["ntp_synced"] is True


def test_the_census_names_what_it_did_not_see() -> None:
    state = {
        "boards": [
            {"leg_id": 1, "present": True, "bus": "can0", "firmware": None, "node_flags": {},
             "uptime_ms": 900, "stale": False, "counts": {"telemetry": 18, "status": 18, "board_info": 0}},
            {"leg_id": 2, "present": False, "counts": {}},
        ],
        "buses": {"can0": {}},
    }
    census = census_of(state)
    assert census["boards"] == [
        {"leg_id": 1, "bus": "can0", "firmware": None, "node_flags": {}, "uptime_ms": 900,
         "stale": False, "missing": ["board_info"]}
    ]


# --- the reader --------------------------------------------------------------------------


def test_the_reader_reports_a_torn_last_line_and_its_cli_runs(tmp_path, capsys) -> None:
    log = open_run_log(tmp_path)
    _feed(log, 3)
    log.event("x")
    log.close()
    with open(log.dir / "frames.log", "a") as f:
        f.write("(9.000000) can0 100##1AB")  # killed mid-write
    with open(log.dir / "events.jsonl", "a") as f:
        f.write('{"seq": 99, "kin')
    run = read_run(log.dir)
    assert len(run.frames()) == 3 and run.torn["frames"]
    assert run.event_gaps() == [] and run.torn["events"]
    assert reader_main([str(log.dir), "summary"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["torn"] == {"frames": True, "events": True} and out["frames"] == 3
    assert reader_main([str(log.dir), "frames", "--decode"]) == 0
    assert reader_main([str(log.dir), "events", "--since", "0"]) == 0


# --- never dying, never raising, never losing count -------------------------------------------


def test_events_json_cant_hold_are_kept_and_the_writer_lives_on(tmp_path) -> None:
    log = open_run_log(tmp_path)
    loop: dict = {}
    loop["self"] = loop
    log.event("cmd", grid={(1, 2): 0.5})
    log.event("cmd", tree=loop)
    log.event("mode", kind="stand")  # a field named like the envelope
    log.update_manifest(odd={1: "a", "b": 2})
    log.event("after")
    wait_for(lambda: _kinds(read_run(log.dir).events(), "after"))
    assert log.health()["state"] == "up"
    log.close()
    run = read_run(log.dir)
    events = run.events()
    assert run.event_gaps() == [] and events[-1]["kind"] == "closed"
    cmds = _kinds(events, "cmd")
    assert len(cmds) == 2 and all(("grid" in e) or e.get("serialization_failed") for e in cmds)
    assert _kinds(events, "mode")[0]["field_kind"] == "stand"
    assert run.manifest["odd"]


def test_the_pending_events_bound_puts_the_log_down_with_an_event(tmp_path, monkeypatch) -> None:
    real = run_log._file_write
    gate = threading.Event()
    log = open_run_log(tmp_path, max_pending_events=10)
    wait_for(lambda: _kinds(read_run(log.dir).events(), "start"))
    monkeypatch.setattr(run_log, "_file_write", lambda fd, data: (gate.wait(5.0), real(fd, data))[1])
    for i in range(50):
        log.event("tick", i=i)
    assert log.health()["state"] == "down" and "events queue full" in log.health()["reason"]
    gate.set()
    log.close()
    events = read_run(log.dir).events()
    trouble = [e for e in _kinds(events, "log_trouble") if "events queue full" in e["reason"]]
    assert len(trouble) == 1 and trouble[0]["events_dropped"] > 0
    closed = events[-1]
    assert closed["kind"] == "closed" and closed["events_dropped"] > 0
    assert len(_kinds(events, "tick")) + closed["events_dropped"] == 50, "every lost event counted"


def test_a_failing_sync_goes_down_once_without_a_loop(tmp_path, monkeypatch) -> None:
    calls = []

    def failing(fd):
        calls.append(fd)
        raise OSError(5, "Input/output error")

    log = open_run_log(tmp_path, sync_period_s=0.2)
    monkeypatch.setattr(run_log, "_fdatasync", failing)
    log.event("stop", sync=True)
    time.sleep(1.0)
    log.close()
    trouble = [e for e in _kinds(read_run(log.dir).events(), "log_trouble") if "sync failed" in e["reason"]]
    assert len(trouble) == 1
    assert log.health()["state"] == "down"
    assert len(calls) < 30, f"{len(calls)} syncs in 1 s: a sync loop"


def test_rows_arriving_during_close_are_written_or_counted_and_closed_is_exact(tmp_path) -> None:
    log = open_run_log(tmp_path)
    fed = {"frames": 0, "events": 0}
    stop = threading.Event()

    def feeder() -> None:
        i = 0
        while not stop.is_set():
            log.frame_sink("rx", "can0", 0x200, i.to_bytes(8, "big"), True, False, False, 100.0 + i * 1e-4)
            log.event("tick", i=i)
            fed["frames"] += 1
            fed["events"] += 1
            i += 1

    thread = threading.Thread(target=feeder)
    thread.start()
    time.sleep(0.3)
    log.close()
    time.sleep(0.05)
    stop.set()
    thread.join()
    run = read_run(log.dir)
    health = log.health()
    on_disk = len(run.frames())
    assert on_disk == health["frames_written"]
    assert on_disk + health["frames_dropped"] == fed["frames"]
    events = run.events()
    closed = events[-1]
    assert closed["kind"] == "closed" and closed["frames_written"] == on_disk
    ticks = len(_kinds(events, "tick"))
    assert ticks + log.health()["events_dropped"] == fed["events"]


def test_sink_errors_and_a_dead_receive_thread_are_events(tmp_path) -> None:
    log = open_run_log(tmp_path)
    errors = {"n": 0}
    state = {"boards": [], "buses": {"can0": {"receive_alive": True}}}
    log._sink_errors_fn = lambda: errors["n"]  # noqa: SLF001
    log._state_fn = lambda: state  # noqa: SLF001
    time.sleep(0.5)
    errors["n"] = 3
    state = {"boards": [], "buses": {"can0": {"receive_alive": False}}}
    wait_for(lambda: _kinds(read_run(log.dir).events(), "sink_error")
             and _kinds(read_run(log.dir).events(), "receive_dead"), timeout_s=2.0)
    log.close()
    events = read_run(log.dir).events()
    assert _kinds(events, "sink_error")[0]["sink_errors"] == 3
    assert _kinds(events, "receive_dead")[0]["bus"] == "can0"


def test_the_summary_names_a_board_that_went_quiet_and_never_came_back(tmp_path) -> None:
    log = open_run_log(tmp_path)
    tel = ids.telemetry_can_id(1)
    for k in range(10):
        log.frame_sink("rx", "can0", tel, bytes(64), True, False, False, 100.0 + k * 0.02)
    log.frame_sink("rx", "can0", 0x7FF, bytes(8), False, False, False, 105.0)  # the log goes on
    log.close()
    gaps = summary(read_run(log.dir))["telemetry_gaps"]
    assert gaps[1][-1]["gap_s"] > 4.0
