"""P3a PR 1 on the in-process desk rig (the boards' real firmware core): config through the bus
owner (A1, A2), the two caps, the commissioned-joint mask (A4) and the calibration file (A5).

The harness is ``test_bus_owner_rig``'s: the bench SAVEs every board before the owner starts
(unless a test says not to) and gives the owner a calibration file listing every joint at the
boards' default 100 mV. Times are ``time.monotonic()``, the clock the SDK and the owner stamp
with; the capture sees each frame a little after it was sent.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import pytest

from firmware.stm import calibration_file as calfile
from firmware.stm import codec, ids
from firmware.stm.bus_owner import CONFIG_REPLY_WITHIN_S, CONFIG_SEND_WITHIN_S, VREF_FIELD
from firmware.stm.robot_state import robot_state
from firmware.stm.routines import ZERO_GRID, Routine

from tests.unit.firmware.stm.run_log_helpers import wait_for
from tests.unit.firmware.stm.test_bus_owner_rig import (
    BOUND_S,
    CAP,
    STEP_S,
    all_joints,
    bench,
    calibration_doc,
    grid,
    is_zero,
    log_events,
    log_frames,
)

TICK_S = 0.020
SET, GET = ids.CONFIG_OP_SET, ids.CONFIG_OP_GET


def latch(b) -> str:
    return b.owner.status()["latch"]["reason"]


def config_after(b, since: float) -> list:
    return [r for r in b.config_rows() if r.mono >= since]


def duties_after(b, since: float) -> list:
    return [r for r in b.duty_rows() if r.mono >= since]


def near(a: float, b: float) -> bool:
    return abs(a - b) <= STEP_S


class TwoBoards(Routine):
    """Sets VREF on joint 1 of boards 1 and 2, drives +1.0 on both, and 0.3 s later asks board 2
    for its VREF (GET), recording when it queued and when the reply came."""

    name = "two_boards"
    max_limit_s = 60.0

    def __init__(self, args) -> None:
        super().__init__(args)
        self.mem: dict[str, Any] = {}

    def tick(self, now, elapsed, state):
        ctx, m = self.ctx, self.mem
        if "vref" not in m:
            m["vref"] = [ctx.config(leg, SET, 1, VREF_FIELD, 100) for leg in (1, 2)]
        if not all(ctx.reply(h) is not None for h in m["vref"]) or not all(
            ctx.vref_ready(leg, 1) for leg in (1, 2)
        ):
            return ZERO_GRID
        m.setdefault("drove_at", now)
        if now - m["drove_at"] >= 0.3 and "get" not in m:
            m["get"], m["get_at"] = ctx.config(2, GET, 1, VREF_FIELD), now
        if "get" in m and "got_at" not in m and ctx.reply(m["get"]) is not None:
            m["got_at"] = now
        return [(1.0, 0.0, 0.0), (1.0, 0.0, 0.0)] + [(0.0, 0.0, 0.0)] * 4


# --- config through the owner ----------------------------------------------------------------


def test_vref_set_then_drive_and_the_dac_code_the_board_shows(tmp_path):
    with bench(tmp_path, "one") as b:
        b.release_and_override()
        start = time.monotonic()
        ack, _ = b.start("pulse", {"vref_mv": 150, "hold_s": 30.0})
        assert ack.ok, ack
        wait_for(lambda: b.routine().drove_at is not None, 1.0)
        time.sleep(0.1)
        state = robot_state(b.sdk)["boards"][0]
        rows = b.config_rows()
        first_zero = min(r.mono for r in duties_after(b, start))
        log_dir = b.log.dir
    # The board's own code for 150 mV (its integer formula) is the one the owner waits for.
    assert [j["dac_code"] for j in state["joints"][:2]] == [calfile.vref_dac_code(150)] * 2
    reqs = [codec.decode_config_request(1, r.data) for r in rows]
    assert [(q["op"], q["page"], q["field"], q["value"]) for q in reqs] == [(SET, 1, VREF_FIELD, 150), (SET, 2, VREF_FIELD, 150)]
    assert rows[0].mono > first_zero, "after a zero row"
    replies = log_events(log_dir, "config_reply")
    assert [(e["result"], e["reply_value"]) for e in replies] == [("OK", 150), ("OK", 150)]
    sent = [e for e in log_events(log_dir, "config_request") if e["what"] == "sent"]
    assert len(sent) == 2


def test_the_zero_row_while_a_request_is_pending(tmp_path):
    with bench(tmp_path, "six", allowed=("two_boards",), registry={"two_boards": TwoBoards}) as b:
        b.release_and_override()
        ack, _ = b.start("two_boards", {})
        assert ack.ok, ack
        wait_for(lambda: "got_at" in b.routine().mem, 2.0)
        time.sleep(0.2)
        m = dict(b.routine().mem)
        rows = duties_after(b, m["drove_at"])
        get_rows = [r for r in b.config_rows() if r.can_id == ids.config_request_can_id(2)][-1:]
        tel2 = [r for r in b.cap.snapshot() if r.can_id == ids.telemetry_can_id(2)]
        status2 = [r for r in b.cap.snapshot() if r.can_id == ids.status_can_id(2)]
    pending = [r for r in rows if m["get_at"] <= r.mono < m["got_at"]]
    before = [r for r in rows if r.mono < m["get_at"]]
    after = [r for r in rows if r.mono >= m["got_at"] + BOUND_S]
    assert pending and before and after
    for r in before + after:
        g = grid(r)
        assert near(g[0][0], CAP) and near(g[1][0], CAP), g
    for r in pending:
        g = grid(r)
        assert near(g[0][0], CAP) and g[1] == (0.0, 0.0, 0.0), ("board 2's row is zero while its request waits", g)
    # The GET went out only after board 2's TELEMETRY and STATUS, both after its first zero row,
    # showed duty 0.
    (get_row,) = get_rows
    first_zero = pending[0].mono
    tel = [r for r in tel2 if first_zero < r.mono < get_row.mono]
    assert tel and [r for r in status2 if first_zero < r.mono < get_row.mono]
    _, fields = codec.decode_frame(tel[-1].can_id, tel[-1].data)
    assert fields["J1_DUTY"] == 0


# --- each refusal ----------------------------------------------------------------------------


def test_nonzero_applied_duty_refuses_config(tmp_path):
    with bench(tmp_path, "one") as b:
        b.rig.boards.report_duty(1, 0, 0.2)
        b.release_and_override()
        ack, arrival = b.start("pulse", {})
        assert ack.ok, ack
        wait_for(lambda: b.mode() == "stopped", 2.0)
        assert "not sent within 0.5 s: applied duty not 0" in latch(b)
        assert b.config_rows() == [], "never sent"
        log_dir = b.log.dir
    (stop,) = log_events(log_dir, "stop")
    assert arrival + CONFIG_SEND_WITHIN_S <= stop["arrival"] <= arrival + CONFIG_SEND_WITHIN_S + 0.1
    assert stop["sent"] - stop["arrival"] <= BOUND_S
    assert log_events(log_dir, "routine_end")[-1]["latched"] is True


@pytest.mark.parametrize("injection", ["sensor_error", "driver_fault"])
def test_a_latch_holds_config_back_and_ends_the_routine(tmp_path, injection):
    with bench(tmp_path, "one") as b:
        b.rig.boards.report_duty(1, 0, 0.2)  # holds the request back while the latch comes
        b.release_and_override()
        ack, _ = b.start("pulse", {})
        assert ack.ok, ack
        time.sleep(0.15)
        assert b.mode() == "routine" and b.config_rows() == []
        if injection == "sensor_error":
            b.rig.boards.set_sensor_error(1)
        else:
            b.rig.boards.set_driver_fault(1, 0)
        b.rig.boards.report_duty(1, 0, None)
        wait_for(lambda: b.mode() == "stopped", 1.0)
        assert "board 1 faulted" in latch(b)
        time.sleep(0.3)
        assert b.config_rows() == [], "a write would have cleared the latch"
        log_dir = b.log.dir
    dropped = [e for e in log_events(log_dir, "config_request") if e["what"] == "dropped"]
    assert len(dropped) == 2


def test_pot_stuck_latches_on_a_driven_joint_and_ends_the_routine(tmp_path):
    with bench(tmp_path, "one") as b:
        b.release_and_override()
        ack, _ = b.start("pulse", {})
        assert ack.ok, ack
        wait_for(lambda: b.routine().drove_at is not None, 1.0)
        b.rig.boards.set_pot(1, 0, 0)  # the pot reads 0 while joint 1 drives
        wait_for(lambda: b.mode() == "stopped", 3.0)
        assert "board 1 faulted" in latch(b) and "pot_stuck" in latch(b)
        n = len(b.config_rows())
        time.sleep(0.3)
        assert len(b.config_rows()) == n == 2, "only the VREF writes before the drive"


def test_no_config_refuses_config_at_once_and_zero_hold_still_runs(tmp_path):
    with bench(tmp_path, "one", save=False) as b:
        assert robot_state(b.sdk)["boards"][0]["node_flags"]["NO_CONFIG"] is True
        b.release_and_override()
        ack, _ = b.start(args={"hold_s": 0.3}, limit_s=2.0)  # P2's gate routine: no config
        assert ack.ok, ack
        wait_for(lambda: b.mode() == "teleop", 1.0)
        b.owner.teleop_override(False)
        ack, arrival = b.start("pulse", {})
        assert ack.ok, ack
        wait_for(lambda: b.mode() == "stopped", 1.0)
        assert "the board shows NO_CONFIG" in latch(b)
        time.sleep(0.2)
        assert b.config_rows() == []
        log_dir = b.log.dir
    (stop,) = log_events(log_dir, "stop")
    assert stop["arrival"] - arrival <= 0.2, "at once, not after the 0.5 s wait"


def test_no_reply_within_half_a_second_ends_the_routine(tmp_path):
    with bench(tmp_path, "one") as b:
        b.rig.boards.mute_config_replies(1)
        b.release_and_override()
        ack, _ = b.start("pulse", {})
        assert ack.ok, ack
        wait_for(lambda: b.mode() == "stopped", 2.0)
        assert latch(b) == "no CONFIG_REPLY from board 1 to SET page 1 field 4 within 0.5 s"
        time.sleep(0.2)
        (row,) = b.config_rows()
        assert b.rig.boards.config_replies_muted(1) == 1
        assert not b.sdk.config_in_flight(1)
        log_dir = b.log.dir
    (stop,) = log_events(log_dir, "stop")
    assert row.mono + CONFIG_REPLY_WITHIN_S - 0.01 <= stop["arrival"] <= row.mono + CONFIG_REPLY_WITHIN_S + 0.1
    whats = [e["what"] for e in log_events(log_dir, "config_request")]
    assert whats[-2:] == ["abandoned in flight", "dropped"]


# --- STOP, owner gone and the time limit while a request is pending --------------------------


@pytest.mark.parametrize("pending", ["in_flight", "waiting"])
@pytest.mark.parametrize("end", ["stop", "owner_gone", "time_limit"])
def test_config_pending_at_a_latching_end(tmp_path, end, pending):
    with bench(tmp_path, "one") as b:
        if pending == "in_flight":
            b.rig.boards.mute_config_replies(1)
        else:
            b.rig.boards.report_duty(1, 0, 0.2)
        b.release_and_override()
        ack, start = b.start("pulse", {}, limit_s=0.3 if end == "time_limit" else 5.0, owner="page-1")
        assert ack.ok, ack
        if end == "time_limit":
            wait_for(lambda: b.mode() == "stopped", 1.0)
            arrival = start + 0.3
        else:
            time.sleep(0.2)
            assert b.owner.status()["routine"]["config_pending"] == {"1": 2}
            assert len(b.config_rows()) == (1 if pending == "in_flight" else 0)
            if end == "stop":
                arrival = b.stop()
            else:
                arrival = time.monotonic()
                assert b.owner.owner_gone("page-1", "channel closed", arrival=arrival).result(timeout=1.0).ok
        time.sleep(0.7)
        rows = b.duty_rows()
        assert config_after(b, arrival) == [], "no CONFIG_REQUEST after the end"
        assert not b.sdk.config_in_flight(1)
        log_dir = b.log.dir
    # One zero frame, then silence: the stop's own zero is the last SET_DUTY the SDK sent by the
    # stop's "sent" stamp, and the capture holds nothing after it. A cut at the trigger's stamp
    # misjudges both ways: the limit is checked once a tick, so a tick that starts just before it
    # sends the routine's row just after it; and a STOP's zero can reach the capture within 0.1 ms.
    (stop,) = log_events(log_dir, "stop")
    n = len([r for r in log_frames(log_dir, "SET_DUTY", "tx") if r.mono <= stop["sent"]])
    assert len(rows) == n and is_zero(rows[-1]) and arrival < rows[-1].mono <= arrival + BOUND_S, (
        "one zero frame, then silence",
        len(rows) - n,
        [r.mono - arrival for r in rows if r.mono > arrival],
    )
    whats = [e["what"] for e in log_events(log_dir, "config_request")][-2:]
    assert whats == (["abandoned in flight", "dropped"] if pending == "in_flight" else ["dropped", "dropped"])
    assert log_events(log_dir, "routine_end")[-1]["latched"] is True


# --- the mask (A4) ---------------------------------------------------------------------------


def test_zero_to_an_uncommissioned_joint_from_teleop_and_from_a_routine(tmp_path):
    with bench(tmp_path, "one", calibration=calibration_doc([(1, 1)])) as b:
        b.teleop["cmd"] = (0.2,) * 18
        b.release_and_override()
        time.sleep(0.2)
        g = grid(b.duty_rows()[-1])
        assert near(g[0][0], 0.2) and g[0][1:] == (0.0, 0.0), g
        assert b.owner.status()["calibration"]["masked"] == {"1.2": "not commissioned", "1.3": "not commissioned"}
        b.teleop["cmd"] = None
        time.sleep(0.3)
        ack, _ = b.start("pulse", {})
        assert ack.ok, ack
        wait_for(lambda: b.routine().drove_at is not None, 1.0)
        time.sleep(0.1)
        g = grid(b.duty_rows()[-1])
        assert near(g[0][0], CAP) and g[0][1:] == (0.0, 0.0), ("joint 2's -1.0 masked", g)
        assert all(grid(r)[0][1:] == (0.0, 0.0) for r in b.duty_rows()), "never anything on 1.2 or 1.3"


def test_no_config_masks_teleop(tmp_path):
    with bench(tmp_path, "one", save=False) as b:
        b.teleop["cmd"] = (0.2,) * 18
        b.release_and_override()
        time.sleep(0.2)
        assert b.duty_rows() and all(is_zero(r) for r in b.duty_rows())
        assert b.owner.status()["calibration"]["masked"] == {f"1.{j}": "board shows NO_CONFIG" for j in (1, 2, 3)}


def test_a_dac_code_that_doesnt_match_the_saved_vref_masks_teleop(tmp_path):
    doc = calibration_doc([(1, 2), (1, 3)])
    doc["joints"]["1.1"] = {**doc["joints"]["1.2"], "saved_vref_mv": 150}
    with bench(tmp_path, "one", calibration=doc) as b:
        b.teleop["cmd"] = (0.2,) * 18
        b.release_and_override()
        time.sleep(0.2)
        g = grid(b.duty_rows()[-1])
        assert g[0][0] == 0.0 and near(g[0][1], 0.2) and near(g[0][2], 0.2), g
        want, have = calfile.vref_dac_code(150), calfile.vref_dac_code(100)
        assert b.owner.status()["calibration"]["masked"] == {
            "1.1": f"DAC code {have}, not {want} (the 150 mV commissioning saved)"
        }
        log_dir = b.log.dir
    masks = log_events(log_dir, "mask")
    assert masks and masks[-1]["masked"] == {"1.1": f"DAC code {have}, not {want} (the 150 mV commissioning saved)"}


# --- the two caps ----------------------------------------------------------------------------


def test_the_sticks_cap_and_the_routine_ceiling(tmp_path):
    with bench(tmp_path, "one", routine_cap=0.6) as b:
        b.teleop["cmd"] = (0.5,) * 18
        b.release_and_override()
        time.sleep(0.2)
        g = grid(b.duty_rows()[-1])
        assert all(near(v, CAP) for v in g[0]), ("the sticks' 0.5 at 0.3", g)
        b.teleop["cmd"] = None
        time.sleep(0.3)
        ack, _ = b.start("pulse", {})
        assert ack.ok, ack
        wait_for(lambda: b.routine().drove_at is not None, 1.0)
        time.sleep(0.1)
        g = grid(b.duty_rows()[-1])
        assert near(g[0][0], 0.6) and near(g[0][1], -0.6), ("a routine's 1.0 at 0.6", g)
        status = b.owner.status()
        assert status["cap"] == CAP and status["routine_cap"] == 0.6


# --- the calibration file (A5) ---------------------------------------------------------------


@pytest.mark.parametrize("which", ["missing", "bad"])
def test_a_missing_or_bad_file_masks_every_joint(tmp_path, which):
    path = tmp_path / "calibration.json"
    if which == "bad":
        path.write_text('{"schema": 1, "joints": {"1.1": {"saved_vref_mv": 100}}, "types": {}, "units": {}}')
    with bench(tmp_path, "one", calibration=calfile.CalibrationStore(str(path))) as b:
        b.teleop["cmd"] = (0.2,) * 18
        b.release_and_override()
        time.sleep(0.2)
        assert b.duty_rows() and all(is_zero(r) for r in b.duty_rows())
        calibration = b.owner.status()["calibration"]
        log_dir = b.log.dir
    assert calibration["state"] == which and calibration["commissioned"] == []
    assert set(calibration["masked"].values()) == {"not commissioned"}
    if which == "bad":
        assert "no 'date'" in calibration["warning"]
    assert log_events(log_dir, "calibration")[0]["state"] == which


def test_a_confirmed_write_unmasks_at_the_next_tick_and_nothing_is_written_before(tmp_path):
    path = tmp_path / "calibration.json"
    store = calfile.CalibrationStore(str(path), provenance=lambda: {"commit": "rig", "run_log": None})
    with bench(tmp_path, "one", calibration=store) as b:
        b.teleop["cmd"] = (0.2,) * 18
        b.release_and_override()
        time.sleep(0.2)
        assert all(is_zero(r) for r in b.duty_rows())
        pid = store.propose(
            [calfile.Change("joints", calfile.joint_key(1, j), {"saved_vref_mv": 100}) for j in ids.JOINT_IDS],
            what="commission leg 1",
            source="test",
        )
        time.sleep(0.1)
        assert not path.exists(), "no write without a confirm"
        result = store.confirm(pid).result(timeout=2.0)
        written = time.monotonic()
        assert result.ok and result.backup is None, result
        wait_for(lambda: not is_zero(b.duty_rows()[-1]), 1.0)
        first = min(r.mono for r in b.duty_rows() if r.mono >= written - 0.05 and not is_zero(r))
        assert first <= written + BOUND_S
        log_dir = b.log.dir
    assert json.loads(path.read_text())["joints"]["1.1"]["commit"] == "rig"
    states = [e["state"] for e in log_events(log_dir, "calibration")]
    assert states == ["missing", "ok"]
    assert not [n for n in os.listdir(tmp_path) if ".tmp-" in n]
