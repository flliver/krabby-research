"""P3a A7 and A8 on the in-process desk rig: the tool's ``stroke`` (and ``stroke --seek``) and
``record``, through the HAL's control socket, commanders and bus owner, to the boards' own
firmware core and the rig's joint model (A9), and the run log's trace summary.

An SLA08 on M1 and a YH8 on M2, both with a switch at each end, unless a test says otherwise. The
SLA08 is the rig's measured one (``PRESETS["sla08"]``): its pot reads 0 in a dead zone at the - end
and 594 at the + end, and it runs at its measured 0.6 strokes a second at full duty. At the YH8's
FAST a reading would move 22 to 44 of its 594 counts, past the dead zone's 30-count rule (answer
20). The YH8 (hall, 1083 counts) runs at 2 strokes a second at full duty (the preset's 0.25
would make a stroke take seconds). The calibration file lists both as
commissioned at the board's default 100 mV, the VREF the boards boot with, so a stroke's LOAD puts
that back; ``test_rehearsal_on_the_rig`` commissions them from the tool instead, as sitting 1 does.
"""

from __future__ import annotations

import contextlib
import gc
import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from firmware.sim.desk_rig import PRESETS
from firmware.stm import calibration_file as calfile
from firmware.stm import control_tool as tool
from firmware.stm import run_log_reader
from firmware.stm.control_link import Commanders
from firmware.stm.control_socket import ControlSocket
from firmware.stm.robot_state import robot_state
from firmware.stm.routines import Stroke

from tests.unit.firmware.stm.run_log_helpers import wait_for
from tests.unit.firmware.stm.test_bus_owner_rig import bench, grid

STAMP = {"date": "2026-12-17T00:00:00Z", "commit": "rig", "run_log": None}
FAST = 2.0  # strokes a second at full duty
SLA08 = PRESETS["sla08"]  # the measured SLA08, at its own speed
YH8 = replace(PRESETS["yh8"], vmax_stroke_s=FAST)
POT_SPAN = SLA08.pot_low + SLA08.pot_span  # 594 end to end: the - end reads 0 (the dead zone), the + end 594
HALL_SPAN = YH8.counts_per_stroke  # 1083
# (joint, type, the rig's model, end to end in counts, a VREF that moves it)
PATHS = {"pot": (1, "sla08", SLA08, POT_SPAN, 700), "hall": (2, "yh8", YH8, HALL_SPAN, 500)}


def joint_record(type_name: str, vref_mv: int = 100) -> dict[str, Any]:
    return {**STAMP, "saved_vref_mv": vref_mv, "type": type_name, "feedback": "pot" if type_name == "sla08" else "hall"}


def doc(types: dict[str, Any] | None = None, units: dict[str, Any] | None = None, commissioned: bool = True) -> dict[str, Any]:
    joints = {"1.1": joint_record("sla08"), "1.2": joint_record("yh8")} if commissioned else {}
    return {"schema": calfile.SCHEMA, "joints": joints, "types": types or {}, "units": units or {}}


@contextlib.contextmanager
def hal(
    tmp_path: Path, calibration: Any = None, *, x: float = 0.5, models: dict[int, Any] | None = None,
    routine_cap: float | None = 1.0,
) -> Iterator[Any]:
    """The bench behind the HAL's commanders and control socket, released to teleop, with
    the routine ceiling at 1.0 (the bench unit's; None is the code's default); ``b.path`` is the
    socket. The garbage is collected and frozen first (``test_commission_rig.hal`` says why)."""
    gc.collect()
    gc.freeze()
    try:
        with bench(
            tmp_path, "one", allowed=("commission", "stroke", "zero_hold"), routine_cap=routine_cap,
            calibration=doc() if calibration is None else calibration,
        ) as b:
            commanders = Commanders(b.owner, robot_state=lambda: robot_state(b.sdk), run_log=b.log).start()
            folder = tempfile.mkdtemp(prefix="krs-")  # a socket path must be short
            server = ControlSocket(os.path.join(folder, "c.sock"), commanders).start()
            b.path = server.path
            for joint, params in {1: SLA08, 2: YH8, **(models or {})}.items():
                b.rig.boards.set_joint(1, joint - 1, params, x=x)
            b.release_and_override()
            try:
                yield b
            finally:
                server.close()
                commanders.close()
                shutil.rmtree(folder, ignore_errors=True)
    finally:
        gc.unfreeze()


def with_tool(b, fn) -> Any:
    link = tool.Link.open_socket(b.path)
    try:
        return fn(link)
    finally:
        link.close()


def stroke(b, joint: int, vref: int, duty: float, **kw: Any) -> int:
    return with_tool(b, lambda link: tool.cmd_stroke(link, 1, joint, vref, duty, **kw))


def seek(b, joint: int, ref_run: int, limit_s: float = tool.SEEK_LIMIT_S) -> int:
    return with_tool(b, lambda link: tool.cmd_seek(link, 1, joint, ref_run, limit_s))


def last(b) -> dict[str, Any]:
    return b.owner.routine_results()[-1]


def dac(b, joint: int) -> int:
    return robot_state(b.sdk)["boards"][0]["joints"][joint - 1]["dac_code"]


def masked(b) -> dict[str, str]:
    return b.owner.status()["calibration"]["masked"]


def file_doc(b) -> dict[str, Any]:
    return calfile.plain(b.owner.calibration.current.calibration.doc)


def yes(_prompt: str) -> str:
    return "y"


# --- the routine's argument check (no rig) ---------------------------------------------------


def test_the_argument_check():
    ok = {"mode": "stroke", "leg": 1, "joint": 2, "vref_mv": 1000, "duty": 0.3}
    Stroke(ok)  # Nick's first M2 stroke, at P1's dose
    for bad, why in (
        ({**ok, "vref_mv": 1001}, "vref_mv must be an integer 1..1000"),
        ({**ok, "vref_mv": 1000.0}, "vref_mv must be an integer"),
        ({**ok, "duty": 0.0}, "duty must be"),
        ({**ok, "duty": 1.01}, "duty must be"),
        ({**ok, "duty": True}, "duty must be"),
        ({**ok, "to_count": 5, "minus_only": True}, "exclude each other"),
        ({**ok, "span_counts": 0}, "span_counts"),
        ({**ok, "ref": {}}, "unknown argument"),
        ({"mode": "seek", "leg": 1, "joint": 2}, "ref must be"),
        ({"mode": "seek", "leg": 1, "joint": 2, "vref_mv": 500, "ref": {}}, "unknown argument"),
        ({"mode": "seek", "leg": 1, "joint": 2, "ref": {"run": 1, "travel": 0, "high_count": 5, "low_class": "switch", "high_class": "switch"}}, "travel must be above 0"),
        ({"mode": "seek", "leg": 1, "joint": 2, "ref": {"run": 1, "travel": 9, "high_count": 5, "low_class": "stuck", "high_class": "switch"}}, "low_class"),
        ({**ok, "mode": "sweep"}, "mode must be"),
    ):
        with pytest.raises(ValueError, match=why):
            Stroke(bad)
    with pytest.raises(SystemExit):
        tool.parse_args(["--local", "stroke", "1", "2", "--vref", "1001", "--duty", "0.3"])
    with pytest.raises(SystemExit):
        tool.parse_args(["--local", "stroke", "1", "2", "--seek", "--ref-run", "3", "--vref", "500"])
    args = tool.parse_args(["--local", "stroke", "1", "2", "--vref", "1000", "--duty", "0.3"])
    assert args.limit == tool.STROKE_LIMIT_S
    assert tool.parse_args(["--local", "stroke", "1", "2", "--seek", "--ref-run", "3"]).limit == tool.SEEK_LIMIT_S


def test_a_vref_over_1000_is_refused_at_the_start(tmp_path):
    with hal(tmp_path) as b:
        ack = b.start("stroke", {"mode": "stroke", "leg": 1, "joint": 2, "vref_mv": 1100, "duty": 0.3})[0]
        assert not ack.ok and "1..1000" in ack.reason
        assert b.mode() == "teleop"
        assert all(not any(grid(r)[0]) for r in b.duty_rows() if r.mono >= b.t0), "nothing driven"


def test_an_uncommissioned_joint_is_refused(tmp_path):
    with hal(tmp_path, doc(commissioned=False)) as b:
        ack = b.start("stroke", {"mode": "stroke", "leg": 1, "joint": 2, "vref_mv": 500, "duty": 0.3})[0]
        assert not ack.ok and "isn't commissioned" in ack.reason


# --- ends ------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["pot", "hall"])
def test_switch_ends_end_to_end(tmp_path, capsys, path):
    joint, type_name, params, span, vref = PATHS[path]
    with hal(tmp_path) as b:
        code_before = dac(b, joint)
        assert stroke(b, joint, vref, 0.5) == 0
        out = capsys.readouterr().out
        end = last(b)
        wait_for(lambda: dac(b, joint) == code_before, 1.0)
        x = b.rig.boards.joint(1, joint - 1).x
        # The VREF was put back, so the sticks have the joint again.
        assert wait_for(lambda: f"1.{joint}" not in masked(b), 1.0)
        assert b.mode() == "teleop"
        log_dir = b.log.dir
    result = end["result"]
    assert end["planned"] and result["ok"] and result["reason"] == "end to end"
    assert result["low_class"] == result["high_class"] == "switch"
    assert result["travel"] == pytest.approx(span, abs=2)
    assert result["low_dead_zone"] is (path == "pot"), "an SLA08's - end reads 0, in its pot's dead zone"
    assert result["floor_ma"] == 0 and result["threshold_ma"] == 150
    assert result["put_back"] == "OK"
    assert [leg["outcome"] for leg in result["legs"]] == ["end", "end"]
    assert all(leg["end_ma"] == 0 and leg["speed_cps"] > 0 for leg in result["legs"])
    assert x == 1.0, "it ends at the + end"
    assert "floor 0.0 mA, switch threshold 150.0 mA" in out
    assert "ends: - " in out and "(switch)" in out and "run log:" in out
    # The trace summary reads the same ends back from the frames.
    strokes = run_log_reader.stroke_summary(run_log_reader.read_run(log_dir), end["run"])
    assert len(strokes) == 1
    legs = strokes[0]["legs"]
    assert [leg["end_class"] for leg in legs] == ["switch", "switch"]
    assert [leg["end"] for leg in legs] == [result["low_end"], result["high_end"]]
    assert all(leg["agrees"] for leg in legs)
    assert all(leg["max_duty_sent"] == pytest.approx(0.5) for leg in legs), "the routine ceiling, not the sticks' 0.3"
    lines = run_log_reader.stroke_lines(strokes)
    assert "agrees" in lines[1] and "DIFFERS" not in "\n".join(lines)
    assert run_log_reader.main([str(log_dir), "stroke", "--run", str(end["run"])]) == 0


def test_the_trace_summary_checks_the_duty_sent(tmp_path):
    joint, _type, params, span, vref = PATHS["hall"]
    with hal(tmp_path, routine_cap=None) as b:  # the code's default routine ceiling, 0.3
        stroke(b, joint, vref, 0.5)
        end = last(b)
        log_dir = b.log.dir
    strokes = run_log_reader.stroke_summary(run_log_reader.read_run(log_dir), end["run"])
    legs = strokes[0]["legs"]
    assert all(leg["max_duty_sent"] == pytest.approx(0.3) for leg in legs), "the routine asked 0.5, the ceiling sent 0.3"
    assert not any(leg["duty_agrees"] or leg["agrees"] for leg in legs)
    assert "NOT the duty the routine asked for" in "\n".join(run_log_reader.stroke_lines(strokes))


def test_mechanical_ends(tmp_path):
    joint, _type, params, span, vref = PATHS["hall"]
    mech = replace(params, low_end="mechanical", high_end="mechanical")
    with hal(tmp_path, models={joint: mech}) as b:
        assert stroke(b, joint, vref, 0.5) == 0
        result = last(b)["result"]
    assert result["low_class"] == result["high_class"] == "mechanical"
    limit = vref * mech.ma_per_vref_mv
    assert all(leg["end_ma"] == pytest.approx(limit, abs=2) for leg in result["legs"]), "held at the VREF limit"
    assert result["travel"] == pytest.approx(span, abs=2)


def test_stuck_mid_stroke_is_the_routines_end_with_its_result(tmp_path, capsys):
    joint, _type, params, span, vref = PATHS["hall"]
    with hal(tmp_path) as b:
        b.rig.boards.jam(1, joint - 1, 0.6)
        code_before = dac(b, joint)
        assert stroke(b, joint, vref, 0.5, expect_counts=span) == 1
        end = last(b)
        out = capsys.readouterr().out
        wait_for(lambda: dac(b, joint) == code_before, 1.0)
        assert b.mode() == "teleop", "not latched"
    result = end["result"]
    assert end["planned"] and not result["ok"]
    assert result["reason"] == "+ leg: stuck"
    plus = result["legs"][1]
    assert plus["outcome"] == "stuck" and plus["stall_class"] == "mechanical" and plus["end_class"] is None
    assert plus["travel"] == pytest.approx(0.6 * span, abs=3)
    assert plus["stalled_s"] == pytest.approx(1.0, abs=0.05), "driven at the stall to the 1 s dwell limit, no longer"
    assert result["put_back"] == "OK"
    assert "STUCK" in out


@pytest.mark.parametrize("path, vref, duty, stall_class", [
    ("pot", 300, 0.5, "mechanical"),  # an SLA08 needs 1.8 A, 545 mV: 300 mV holds it at the VREF limit
    ("hall", 40, 0.5, "switch"),  # 132 mA, under a YH8's 300 mA: under the switch threshold too
    ("hall", 500, 0.04, "switch"),  # inside the rig's deadband: no current at all (a blown fuse reads so)
])
def test_a_joint_that_does_not_move_is_not_an_end(tmp_path, capsys, path, vref, duty, stall_class):
    joint, _type, params, span, _vref = PATHS[path]
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, duty, expect_counts=span) == 1
        end = last(b)
        out = capsys.readouterr().out
        assert b.mode() == "teleop"
    result = end["result"]
    assert end["planned"] and not result["ok"]
    assert result["reason"] == "did not move: neither leg left its start"
    assert result["low_end"] is None and result.get("travel") is None and result["ends"] == 0
    minus, plus = result["legs"]
    assert minus["at_start"] and minus["end_class"] == stall_class, "a provisional - end"
    assert plus["outcome"] == "did not move" and plus["stall_class"] == stall_class
    assert plus["stalled_s"] == pytest.approx(1.0, abs=0.05), "driven to the 1 s dwell limit"
    assert all(abs(leg["travel"]) <= 3 for leg in result["legs"])
    assert "DID NOT MOVE" in out.upper()


def test_a_stroke_from_the_minus_switch_end_is_at_that_end(tmp_path):
    joint, _type, params, span, vref = PATHS["hall"]
    with hal(tmp_path, x=0.0) as b:
        assert stroke(b, joint, vref, 0.5) == 0
        result = last(b)["result"]
    minus, plus = result["legs"]
    assert minus["outcome"] == "end" and minus["end_class"] == "switch" and minus["travel"] == 0
    assert minus["at_start"], "an end confirmed by the + leg"
    assert result["ok"] and result["reason"] == "end to end" and result["ends"] == 2
    assert plus["travel"] == pytest.approx(span, abs=2)


def test_a_to_count_already_reached_does_not_confirm_a_minus_end(tmp_path):
    joint, _type, params, span, _vref = PATHS["hall"]
    with hal(tmp_path) as b:  # 40 mV doesn't move a YH8; count 1 is below where it starts
        assert stroke(b, joint, 40, 0.5, to_count=1) == 1
        result = last(b)["result"]
    minus, plus = result["legs"]
    assert minus["at_start"] and plus["outcome"] == "to count" and plus["travel"] == 0
    assert not result["ok"] and result["reason"] == "did not move: neither leg left its start"
    assert result["low_end"] is None and result["ends"] == 0


def test_a_plus_leg_that_moved_then_stuck_confirms_the_minus_end(tmp_path):
    joint, _type, params, span, vref = PATHS["hall"]
    with hal(tmp_path, x=0.0) as b:
        b.rig.boards.jam(1, joint - 1, 0.6)
        assert stroke(b, joint, vref, 0.5, expect_counts=span) == 1
        result = last(b)["result"]
    minus, plus = result["legs"]
    assert minus["at_start"] and result["reason"] == "+ leg: stuck"
    assert result["ends"] == 1 and result["low_end"] == minus["end"] and result["low_class"] == "switch"


def test_a_stroke_from_a_mechanical_minus_end(tmp_path):
    joint, _type, params, span, vref = PATHS["hall"]
    mech = replace(params, low_end="mechanical", high_end="mechanical")
    with hal(tmp_path, x=0.0, models={joint: mech}) as b:
        assert stroke(b, joint, vref, 0.5) == 0
        result = last(b)["result"]
        assert stroke(b, joint, vref, 0.5, minus_only=True) == 0
        back = last(b)["result"]
        # From that stop, --minus-only can't tell the end from a joint that isn't driving.
        assert stroke(b, joint, vref, 0.5, minus_only=True) == 1
        again = last(b)["result"]
        assert stroke(b, joint, vref, 0.5, to_count=result["low_end"] + span // 2) == 0
    minus = result["legs"][0]
    assert minus["at_start"] and minus["end_class"] == "mechanical" and minus["stalled_s"] >= 1.0
    assert result["reason"] == "end to end" and result["travel"] == pytest.approx(span, abs=2)
    assert back["reason"] == "at the - end" and back["low_class"] == "mechanical"
    assert not again["ok"] and "didn't leave its start" in again["reason"]


# --- limits ----------------------------------------------------------------------------------


def test_the_distance_limit_latches(tmp_path, capsys):
    joint, _type, params, span, vref = PATHS["hall"]
    with hal(tmp_path) as b:
        code_before = dac(b, joint)
        assert stroke(b, joint, vref, 0.5, expect_counts=400) == 1  # the - leg runs past 440
        end = last(b)
        out = capsys.readouterr()
        assert b.mode() == "stopped"
        assert dac(b, joint) != code_before, "a latched end doesn't put the VREF back"
        assert masked(b).get(f"1.{joint}"), "so the sticks don't get the joint"
    assert end["latched"] and end["reason"].startswith("distance limit") and "counts -," in end["reason"]
    assert "confirmed off:" in out.out and "masked to the sticks" in out.err


def test_the_distance_limit_latches_on_the_plus_leg(tmp_path):
    joint, _type, params, span, vref = PATHS["hall"]
    with hal(tmp_path, x=0.0) as b:  # at the - end: the - leg doesn't move, the + leg runs past 440
        assert stroke(b, joint, vref, 0.5, expect_counts=400) == 1
        end = last(b)
        assert b.mode() == "stopped"
    assert end["latched"] and "counts +," in end["reason"]
    assert [leg["outcome"] for leg in end["result"]["legs"]] == ["end"], "the + leg never ended"


def test_the_time_limit_latches(tmp_path):
    joint, _type, params, span, vref = PATHS["hall"]
    slow = replace(params, vmax_stroke_s=0.1)
    with hal(tmp_path, models={joint: slow}) as b:
        assert stroke(b, joint, vref, 0.3, limit_s=1.5) == 1
        end = last(b)
        assert b.mode() == "stopped"
    assert end["latched"] and end["reason"].startswith("time limit")
    assert end["result"]["legs"] == [] or end["result"]["legs"][0]["outcome"] is None


def test_a_pot_reading_0_ends_the_stroke(tmp_path):
    joint, _type, params, span, vref = PATHS["pot"]
    with hal(tmp_path) as b:
        def wiper_off() -> None:
            wait_for(lambda: b.routine() is not None and abs(b.rig.boards.joint(1, joint - 1).duty) > 0, 5.0)
            b.rig.boards.set_pot(1, joint - 1, 0)

        threading.Thread(target=wiper_off, daemon=True).start()
        stroke(b, joint, vref, 0.5)
        end = last(b)
        b.rig.boards.set_pot(1, joint - 1, None)
    # Whichever sees it first: the routine (its planned end) or the board's POT_STUCK latch.
    if end["planned"]:
        assert end["result"]["legs"][-1]["outcome"] == "pot reads 0"
    else:
        assert "POT_STUCK" in end["reason"] or "faulted" in end["reason"]


@pytest.mark.parametrize("plus_reading, reason, outcome, left_start", [
    # the pot reads 0 on the + leg's first reading (the rig's POT_STUCK latch can win that race)
    (lambda n: 0, "+ leg: pot reads 0", "pot reads 0", False),
    # one reading 5 counts off on a still + leg (second look, finding 1)
    (lambda n: 605 if n == 5 else 600, "did not move: neither leg left its start", "end", True),
])
def test_a_plus_leg_that_does_not_move_confirms_no_end(plus_reading, reason, outcome, left_start):
    """No rig: a stub board whose joint never moves, at a stop's current; *plus_reading* gives
    the pot on the + leg's n-th reading."""
    class Reply:
        ok, result_name = True, "OK"

        def __init__(self, value):
            self.value = value

    class Ctx:
        boards = (1,)
        calibration = SimpleNamespace(joints={(1, 1): SimpleNamespace(record={"type": "sla08"})}, doc={"types": {}})

        def config(self, leg, op, page=0, field=0, value=0):
            return value

        def reply(self, handle):
            return Reply(handle)

        def vref_ready(self, leg, joint):
            return True

    routine = Stroke({"mode": "stroke", "leg": 1, "joint": 1, "vref_mv": 500, "duty": 0.5})
    routine.bind(Ctx())
    now, duty, n = 0.0, 0.0, 0
    for _ in range(1000):
        n += duty > 0
        joint = {"pot": plus_reading(n) if duty > 0 else 600, "current_ma": 900.0 if duty else 0.0}
        grid = routine.tick(now, now, {"boards": [{"leg_id": 1, "joints": [joint, {}, {}]}]})
        if grid is None:
            break
        duty, now = grid[0][0], now + 0.02
    result = routine.result()
    assert result["low_end"] is None and result["ends"] == 0, "no - end confirmed"
    assert not result["ok"] and result["reason"] == reason
    minus, plus = result["legs"]
    assert minus["at_start"] and plus["outcome"] == outcome and plus["left_start"] is left_start


# --- the SLA08's pot dead zone (answer 20, P3a PR 4) -----------------------------------------


@pytest.mark.parametrize("duty", [0.3, 0.5])
def test_a_stroke_reaches_the_minus_switch_through_the_pot_dead_zone(tmp_path, capsys, duty):
    """The measured SLA08's pot reads 0 over the rod's last 3 mm before the - switch: the - leg
    reads 0 from a reading under 30 counts, goes on, and ends at the switch's current."""
    joint, _type, params, span, vref = PATHS["pot"]
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, duty) == 0
        out = capsys.readouterr().out
        result = last(b)["result"]
    minus, plus = result["legs"]
    assert result["ok"] and result["reason"] == "end to end" and result["ends"] == 2
    assert minus["outcome"] == "end" and minus["end"] == 0 and minus["dead_zone"] is True
    assert minus["end_class"] == "switch" and minus["end_ma"] == 0, "at the switch, not short of it"
    assert "at_start" not in minus, "it moved into the zone: an end of its own, not a provisional one"
    assert result["low_end"] == 0 and result["low_class"] == "switch" and result["low_dead_zone"] is True
    assert "dead_zone" not in plus and plus["end"] == span and result["travel"] == span
    assert "in the pot's dead zone" in out


def test_a_stroke_that_starts_at_pot_0_has_its_minus_end_confirmed(tmp_path):
    joint, _type, params, span, vref = PATHS["pot"]
    with hal(tmp_path, x=0.0) as b:  # at the - switch, in the dead zone
        assert b.rig.boards.joint(1, joint - 1).pot == 0
        assert stroke(b, joint, vref, 0.5) == 0
        result = last(b)["result"]
    minus, plus = result["legs"]
    assert minus["at_start"] and minus["end"] == 0 and minus["end_class"] == "switch" and minus["dead_zone"]
    assert plus["start"] == 0 and plus["left_start"] and plus["end"] == span, "the + leg leaves 0: the - end is confirmed"
    assert result["ok"] and result["reason"] == "end to end" and result["ends"] == 2
    assert result["low_end"] == 0 and result["low_dead_zone"] is True


def test_to_count_runs_from_the_minus_end_through_the_dead_zone(tmp_path):
    joint, _type, params, span, vref = PATHS["pot"]
    target = span // 2  # sitting 1's mid point was --to-count 298
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, 0.5, to_count=target) == 0
        result = last(b)["result"]
    minus, plus = result["legs"]
    assert minus["end"] == 0 and minus["dead_zone"] and result["low_end"] == 0
    assert result["ok"] and result["reason"] == f"at count {target}" and plus["outcome"] == "to count"
    assert target <= result["final_count"] <= target + 20


@pytest.mark.parametrize("sign", [-1, 1])
def test_an_open_wiper_mid_stroke_still_ends_pot_reads_0(tmp_path, sign):
    """A drop to 0 from high is an open wiper, not the dead zone, on either leg (answer 20). On
    the + leg the routine sees it within a reading, long before the board's 1 s POT_STUCK."""
    joint, _type, params, span, vref = PATHS["pot"]
    with hal(tmp_path, x=0.9 if sign < 0 else 0.0) as b:
        model = b.rig.boards.joint(1, joint - 1)

        def wiper_off() -> None:
            wait_for(lambda: b.routine() is not None and model.duty * sign > 0 and 200 < model.pot < 400, 10.0, 0.002)
            b.rig.boards.set_pot(1, joint - 1, 0)

        threading.Thread(target=wiper_off, daemon=True).start()
        assert stroke(b, joint, vref, 0.5) == 1
        end = last(b)
        b.rig.boards.set_pot(1, joint - 1, None)
        assert b.mode() == "teleop", "the routine's own end, not a latch"
    result = end["result"]
    leg = result["legs"][-1]
    assert end["planned"] and not result["ok"] and result["reason"] == f"{'-' if sign < 0 else '+'} leg: pot reads 0"
    assert leg["sign"] == sign and leg["outcome"] == "pot reads 0" and leg["end"] == 0
    assert result.get("low_end") is None and result["ends"] == 0


def test_an_open_wiper_at_rest_at_pot_0_records_no_end(tmp_path):
    """The pot reads 0 from the start (an open wiper with the rod mid-stroke): the stroke can't
    tell that from the dead zone. The - leg drives on, blind, to its 1 s dwell and a provisional
    end; the + leg drives with the pot at 0 and ends at its own 1 s dwell ("did not move") or at
    the board's POT_STUCK latch (1 s of + drive at pot 0), whichever comes first. Nick, 12-18: no
    earlier cut-off until the bench SLA08's pot is understood. Either way no end is recorded."""
    joint, _type, params, span, vref = PATHS["pot"]
    with hal(tmp_path) as b:
        b.rig.boards.set_pot(1, joint - 1, 0)
        stroke(b, joint, vref, 0.5)
        end = last(b)
        b.rig.boards.set_pot(1, joint - 1, None)
    result = end["result"]
    minus = result["legs"][0]
    assert minus["outcome"] == "end" and minus["at_start"] and minus["end_class"] == "mechanical"
    assert minus["stalled_s"] == pytest.approx(1.0, abs=0.05), "driven blind to the 1 s dwell"
    assert not result["ok"] and result.get("low_end") is None and not result.get("ends")
    if end["planned"]:
        assert result["reason"] == "did not move: neither leg left its start"
        assert result["legs"][1]["outcome"] == "did not move"
    else:
        assert "pot_stuck" in end["reason"], end["reason"]


# --- to a count, and to the - end -------------------------------------------------------------


def test_to_count(tmp_path):
    joint, _type, params, span, vref = PATHS["hall"]
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, 0.5) == 0
        low = last(b)["result"]["low_end"]
        target = low + span // 2
        assert stroke(b, joint, vref, 0.5, to_count=target) == 0
        result = last(b)["result"]
    assert result["reason"] == f"at count {target}"
    assert result["legs"][1]["outcome"] == "to count"
    assert target <= result["final_count"] <= target + 80, "stopped there, give or take a TELEMETRY period's coast"


def test_minus_only_stops_at_the_minus_end(tmp_path):
    joint, _type, params, span, vref = PATHS["pot"]
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, 0.5, minus_only=True) == 0
        result = last(b)["result"]
        x = b.rig.boards.joint(1, joint - 1).x
    assert result["reason"] == "at the - end" and len(result["legs"]) == 1
    assert x == 0.0 and result["low_class"] == "switch"


# --- STOP mid-stroke: Nick's first M2 stroke at P1's dose -------------------------------------


def test_stop_from_the_tool_mid_stroke_at_p1s_dose(tmp_path, capsys):
    joint = 2
    slow = replace(YH8, vmax_stroke_s=0.5)
    with hal(tmp_path, models={joint: slow}) as b:
        def stop_mid_stroke() -> None:
            wait_for(lambda: b.routine() is not None and abs(b.rig.boards.joint(1, joint - 1).duty) > 0, 5.0)
            time.sleep(0.3)
            ack = with_tool(b, lambda link: link.request("stop"))
            assert ack and ack["ok"]

        stopper = threading.Thread(target=stop_mid_stroke, daemon=True)
        stopper.start()
        assert stroke(b, joint, 1000, 0.3) == 1
        stopper.join(5.0)
        end = last(b)
        out = capsys.readouterr().out
        assert b.mode() == "stopped"
        moving = b.rig.boards.joint(1, joint - 1).duty
    assert end["latched"] and end["reason"] == "STOP"
    assert end["args"]["vref_mv"] == 1000 and end["args"]["duty"] == 0.3
    assert "confirmed off: confirmed" in out
    assert moving == 0.0


# --- the seek search -------------------------------------------------------------------------


def test_seek_on_a_yh8(tmp_path, capsys):
    joint, _type, params, span, vref = PATHS["hall"]
    with hal(tmp_path) as b:
        code_before = dac(b, joint)  # before any stroke: right after one, STATUS may still show its VREF
        assert stroke(b, joint, vref, 0.5) == 0
        ref_run = last(b)["run"]
        assert seek(b, joint, ref_run) == 0
        end = last(b)
        out = capsys.readouterr().out
        wait_for(lambda: dac(b, joint) == code_before, 1.0)
    result = end["result"]
    assert end["planned"] and result["seek_vref_mv"] == 400, "200 and 300 both clean (a YH8 moves on 300 mA)"
    assert [s["vref_mv"] for s in result["steps"]] == [200, 300], "it stops at the first clean pair"
    assert all(s["clean"] for s in result["steps"])
    assert result["put_back"] == "OK"
    assert "proposed seek pair: 400 mV at duty 0.5" in out


@pytest.mark.timeout(120)  # about 40 s: SLA08 strokes at its measured speed
def test_seek_scores_a_step_that_does_not_move_not_clean(tmp_path, capsys):
    joint, _type, params, span, vref = PATHS["pot"]
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, 0.5) == 0
        ref_run = last(b)["run"]
        assert seek(b, joint, ref_run) == 0
        result = last(b)["result"]
    steps = {s["vref_mv"]: s for s in result["steps"]}
    # An SLA08 needs 1.8 A (545 mV): 200 to 500 mV don't move it.
    for vref_mv in (200, 300, 400, 500):
        assert not steps[vref_mv]["clean"] and steps[vref_mv]["why_not"] == "- leg: did not move"
    assert steps[600]["clean"] and steps[700]["clean"]
    assert all(steps[v]["legs"][0]["end"] == 0 and steps[v]["legs"][0]["dead_zone"] for v in (600, 700)), "through the dead zone"
    assert result["seek_vref_mv"] == 800


@pytest.mark.timeout(120)  # about 30 s: SLA08 strokes at its measured speed
def test_a_seek_drives_no_further_once_its_pot_reads_0(tmp_path):
    """A drop to 0 in the seek's first moving step (600 mV) scores it not clean, and each later
    leg ends at its first reading, pot 0 still a drop: nothing drives with the wiper open."""
    joint, _type, params, span, vref = PATHS["pot"]
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, 0.5) == 0
        ref_run = last(b)["run"]
        model = b.rig.boards.joint(1, joint - 1)
        dropped: dict[str, float] = {}

        def wiper_off() -> None:
            wait_for(lambda: b.routine() is not None and model.duty < 0 and 200 < model.pot < 400, 60.0, 0.002)
            b.rig.boards.set_pot(1, joint - 1, 0)
            dropped["x"] = model.x

        threading.Thread(target=wiper_off, daemon=True).start()
        assert seek(b, joint, ref_run) == 1
        end = last(b)
        x = model.x
        b.rig.boards.set_pot(1, joint - 1, None)
        assert b.mode() == "teleop", "the routine's own end, not a POT_STUCK latch"
    result = end["result"]
    steps = {s["vref_mv"]: s for s in result["steps"]}
    assert steps[600]["why_not"] == "- leg: pot reads 0"
    later = [leg for v in steps if v > 600 for leg in steps[v]["legs"]]
    assert later and all(leg["outcome"] == "pot reads 0" for leg in later)
    assert x == pytest.approx(dropped["x"], abs=0.03), "no drive after the drop beyond a reading's coast"
    assert end["planned"] and result["seek_vref_mv"] is None


def test_the_seek_search_stops_and_asks_at_its_cap(tmp_path, capsys):
    joint = 2
    stiff = replace(YH8, no_load_ma=2900)  # needs 879 mV
    with hal(tmp_path, models={joint: stiff}) as b:
        assert stroke(b, joint, 1000, 0.5) == 0
        ref_run = last(b)["run"]
        assert seek(b, joint, ref_run) == 1
        end = last(b)
        out = capsys.readouterr()
    result = end["result"]
    assert end["planned"] and result["seek_vref_mv"] is None
    assert [s["vref_mv"] for s in result["steps"]] == [200, 300, 400, 500, 600, 700, 800], "no pair can come once 800 isn't clean"
    assert not any(s["clean"] for s in result["steps"])
    assert "stop and ask" in result["reason"] and "stop and ask Nick" in out.err


def test_the_seek_search_can_end_on_its_900_mv_step(tmp_path, capsys):
    """Pins what the code does where plan A8 reads two ways: a joint that first moves cleanly at
    800 mV runs the 900 mV step, and a clean pair at 800 and 900 proposes 1000 mV."""
    joint = 2
    stiff = replace(YH8, no_load_ma=2400)  # needs 727 mV
    with hal(tmp_path, models={joint: stiff}) as b:
        assert stroke(b, joint, 1000, 0.5) == 0
        ref_run = last(b)["run"]
        assert seek(b, joint, ref_run) == 0
        result = last(b)["result"]
        out = capsys.readouterr().out
    steps = {s["vref_mv"]: s["clean"] for s in result["steps"]}
    assert steps == {200: False, 300: False, 400: False, 500: False, 600: False, 700: False, 800: True, 900: True}
    assert result["seek_vref_mv"] == 1000
    assert "proposed seek pair: 1000 mV at duty 0.5" in out


def test_a_latched_seek_says_the_joint_is_masked(tmp_path, capsys):
    joint, _type, params, span, vref = PATHS["pot"]
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, 0.5) == 0
        ref_run = last(b)["run"]
        assert seek(b, joint, ref_run, limit_s=1.5) == 1  # the 200 mV step's - leg is still dwelling
        end = last(b)
        out = capsys.readouterr()
        assert b.mode() == "stopped"
        assert masked(b).get(f"1.{joint}")
    assert end["latched"] and end["reason"].startswith("time limit")
    assert "confirmed off:" in out.out and "masked to the sticks" in out.err


def test_seek_refuses_away_from_the_reference_plus_end(tmp_path):
    joint, _type, params, span, vref = PATHS["hall"]
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, 0.5) == 0
        ref_run = last(b)["run"]
        assert stroke(b, joint, vref, 0.5, minus_only=True) == 0
        assert seek(b, joint, ref_run) == 1
        result = last(b)["result"]
    assert "not at the reference stroke's + end" in result["reason"] and result["steps"] == []


# --- record ----------------------------------------------------------------------------------


def calipers(low: int, count: int, k: float, base: float = 100.0) -> float:
    return base + (count - low) / k


def record_type(b, type_name: str, **kw: Any) -> int:
    return with_tool(b, lambda link: tool.cmd_record_type(link, type_name, yes, **kw))


def scale_strokes(b, joint: int, vref: int, span: int) -> tuple[int, int, int, int]:
    """The scale stroke, then a --to-count stroke to mid-stroke: (run, mid run, low, mid count)."""
    assert stroke(b, joint, vref, 0.5) == 0
    full = last(b)
    low = full["result"]["low_end"]
    assert stroke(b, joint, vref, 0.5, to_count=low + span // 2) == 0
    mid = last(b)
    return full["run"], mid["run"], low, mid["result"]["final_count"]


def test_record_type_writes_the_scale_and_seek_pair(tmp_path, capsys):
    joint, type_name, params, span, vref = PATHS["hall"]
    k = span / 203.2
    with hal(tmp_path) as b:
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        assert stroke(b, joint, vref, 0.5) == 0  # back to the + end for the seek search
        assert seek(b, joint, run) == 0
        seek_run = last(b)["run"]
        code = record_type(
            b, type_name, run=run, mid_run=mid_run, stroke_mm=203.2, rod_minus=100.0,
            rod_plus=calipers(low, low + span, k), rod_mid=calipers(low, mid_count, k), seek_run=seek_run,
        )
        out = capsys.readouterr().out
        rec = file_doc(b)["types"][type_name]
    assert code == 0
    assert rec["counts_per_mm"] == pytest.approx(k, rel=0.005) and rec["stroke_mm"] == 203.2
    assert rec["scale"]["mid_gated"] is True and rec["scale_stroke"]["low_dead_zone"] is False, "a hall type keeps its mid gate"
    assert rec["seek_vref_mv"] == 400 and rec["seek_duty"] == 0.5
    assert rec["scale_stroke"]["low_class"] == rec["scale_stroke"]["high_class"] == "switch"
    assert rec["scale_stroke"]["run"] == run and rec["seek"]["run"] == seek_run
    assert rec["commit"] and rec["date"]
    assert "agrees" in out and "DISAGREES" not in out


def test_a_new_scale_drops_the_old_seek_pair(tmp_path, capsys):
    joint, type_name, params, span, vref = PATHS["hall"]
    k = span / 203.2
    with hal(tmp_path) as b:
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        assert stroke(b, joint, vref, 0.5) == 0
        assert seek(b, joint, run) == 0
        seek_run = last(b)["run"]
        calipers_kw = dict(stroke_mm=203.2, rod_minus=100.0, rod_plus=calipers(low, low + span, k))
        assert record_type(b, type_name, run=run, mid_run=mid_run, rod_mid=calipers(low, mid_count, k), seek_run=seek_run, **calipers_kw) == 0
        # The same scale stroke again, a caliper reading corrected: the pair stays.
        capsys.readouterr()
        assert record_type(b, type_name, run=run, mid_run=mid_run, rod_mid=calipers(low, mid_count, k) + 0.01, **calipers_kw) == 0
        assert "drops the old seek pair" not in capsys.readouterr().out
        assert file_doc(b)["types"][type_name]["seek_vref_mv"] == 400
        # A second scale stroke, recorded without a seek search: the old pair goes.
        run2, mid_run2, low2, mid_count2 = scale_strokes(b, joint, vref, span)
        capsys.readouterr()
        assert record_type(b, type_name, run=run2, mid_run=mid_run2, rod_mid=calipers(low2, mid_count2, k), **calipers_kw) == 0
        out = capsys.readouterr().out
        rec = file_doc(b)["types"][type_name]
        # The old seek search ran against the old scale stroke: refused.
        assert record_type(b, type_name, seek_run=seek_run) == 1
        err = capsys.readouterr().err
        assert "seek_vref_mv" not in file_doc(b)["types"][type_name]
    assert rec["scale_stroke"]["run"] == run2 and not {"seek_vref_mv", "seek_duty", "seek"} & set(rec)
    assert "drops the old seek pair" in out
    assert f"ran against stroke run {run}" in err and f"not the scale stroke (run {run2}" in err


def test_record_type_checks_the_mid_point(tmp_path, capsys):
    joint, type_name, params, span, vref = PATHS["hall"]
    k = span / 203.2
    with hal(tmp_path) as b:
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        calipers_kw = dict(run=run, stroke_mm=203.2, rod_minus=100.0, rod_plus=calipers(low, low + span, k))
        # The mid calipers 5% off the other two ways: stop and ask.
        rod_mid = 100.0 + (mid_count - low) / (k * 1.05)
        assert record_type(b, type_name, mid_run=mid_run, rod_mid=rod_mid, **calipers_kw) == 1
        out = capsys.readouterr()
        assert "DISAGREES" in out.out and "stop and ask Nick" in out.err
        # A --to-count stroke that reached the + end first is no mid point.
        assert stroke(b, joint, vref, 0.5, to_count=low + span + 50) == 0
        over = last(b)
        assert over["result"]["reason"].startswith("reached the + end before count")
        capsys.readouterr()
        assert record_type(b, type_name, mid_run=over["run"], rod_mid=calipers(low, mid_count, k), **calipers_kw) == 1
        out = capsys.readouterr()
        assert "isn't a planned --to-count stroke" in out.err and "DISAGREES" not in out.out, "refused as no mid point"
        assert file_doc(b)["types"] == {}


def test_a_seek_search_after_a_hal_restart_is_matched_by_its_stroke(tmp_path, capsys):
    """Run numbers restart with the HAL: a seek search against the new HAL's run 1 isn't one
    against the recorded scale stroke's run 1, which was a different stroke."""
    joint, type_name, params, span, vref = PATHS["hall"]
    k = span / 203.2
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(doc()))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with hal(tmp_path / "a", calfile.CalibrationStore(str(path))) as b:
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        assert record_type(
            b, type_name, run=run, mid_run=mid_run, stroke_mm=203.2, rod_minus=100.0,
            rod_plus=calipers(low, low + span, k), rod_mid=calipers(low, mid_count, k),
        ) == 0
    longer = replace(YH8, counts_per_stroke=HALL_SPAN + 60)
    with hal(tmp_path / "b", calfile.CalibrationStore(str(path)), models={joint: longer}) as b:
        assert stroke(b, joint, vref, 0.5) == 0
        assert last(b)["run"] == run, "the same run number, a different stroke"
        assert seek(b, joint, run) == 0
        seek_run = last(b)["run"]
        capsys.readouterr()
        assert record_type(b, type_name, seek_run=seek_run) == 1
        err = capsys.readouterr().err
        rec = file_doc(b)["types"][type_name]
    assert f"not the scale stroke (run {run}, {span} counts" in err
    assert "seek_vref_mv" not in rec


def test_record_type_stops_and_asks_when_the_two_ways_disagree(tmp_path, capsys):
    joint, type_name, params, span, vref = PATHS["hall"]
    k = span / 203.2
    with hal(tmp_path) as b:
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        code = record_type(
            b, type_name, run=run, mid_run=mid_run, stroke_mm=190.0, rod_minus=100.0,  # 6.5% under the label
            rod_plus=calipers(low, low + span, k * 1.0), rod_mid=calipers(low, mid_count, k),
        )
        out = capsys.readouterr()
        rec = file_doc(b)["types"].get(type_name)
    assert code == 1 and rec is None
    assert "DISAGREES" in out.out and "stop and ask Nick" in out.err


def test_record_type_sla08_gates_on_its_ends_only(tmp_path, capsys):
    """Answer 21: a pot type's mid point is a figure, not a gate; its ends still gate."""
    joint, type_name, params, span, vref = PATHS["pot"]
    k = span / 200.0
    with hal(tmp_path) as b:
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        assert low == 0, "the - end, in the pot's dead zone"
        rod_mid = 50.0 + (mid_count - low) / (k * 1.05)  # the mid calipers 5% off the ends'
        kw = dict(run=run, mid_run=mid_run, rod_minus=50.0, rod_plus=calipers(low, low + span, k, 50.0), rod_mid=rod_mid)
        # The ends 5% apart (calipers against a nameplate stroke 5% short): refused, as before.
        assert record_type(b, type_name, stroke_mm=190.0, **kw) == 1
        out = capsys.readouterr()
        assert "DISAGREES" in out.out and "calipers at both ends disagree" in out.err and file_doc(b)["types"] == {}
        assert record_type(b, type_name, stroke_mm=200.0, **kw) == 0
        out = capsys.readouterr().out
        rec = file_doc(b)["types"][type_name]
    assert "a figure, not a gate for a pot type" in out and "DISAGREES" not in out
    assert "in the pot's dead zone" in out
    scale = rec["scale"]
    assert scale["mid_gated"] is False and scale["mid_count"] == mid_count and scale["rod_mm"]["mid"] == rod_mid
    assert scale["mid_counts_per_mm"] == pytest.approx(k * 1.05, rel=0.01)
    assert rec["counts_per_mm"] == pytest.approx(k, rel=0.005)
    assert rec["scale_stroke"]["low_end"] == 0 and rec["scale_stroke"]["low_dead_zone"] is True


def test_record_unit_checks_each_sla08_against_the_first(tmp_path, capsys):
    joint, type_name, params, span, vref = PATHS["pot"]
    k = span / 200.0
    with hal(tmp_path) as b:
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        assert record_type(
            b, type_name, run=run, mid_run=mid_run, stroke_mm=200.0, rod_minus=50.0,
            rod_plus=calipers(low, low + span, k, 50.0), rod_mid=calipers(low, mid_count, k, 50.0),
        ) == 0
        # The first SLA08 passes against itself, and is recorded under its label.
        assert with_tool(b, lambda link: tool.cmd_record_unit(link, "H1", run, 50.0, 250.0, yes)) == 0
        # A second unit: its pot spans 5% less, so it fails and is held off the robot.
        b.rig.boards.set_joint(1, joint - 1, replace(SLA08, pot_span=int(POT_SPAN * 0.95)), x=0.5)
        assert stroke(b, joint, vref, 0.5) == 0
        out = capsys.readouterr().out
        assert "sitting 2's unit check" in out and "unit: FAIL" in out
        h2 = last(b)["run"]
        assert with_tool(b, lambda link: tool.cmd_record_unit(link, "H2", h2, 50.0, 250.0, yes)) == 1
        out = capsys.readouterr()
        units = file_doc(b)["units"]
    assert set(units) == {"H1"}
    h1 = units["H1"]
    assert (h1["pot_low"], h1["pot_high"]) == (low, low + h1["travel"]) and h1["rod_mm"] == {"minus": 50.0, "plus": 250.0}
    assert h1["low_class"] == h1["high_class"] == "switch" and h1["check"] == "pass"
    assert h1["pot_low"] == 0 and h1["low_dead_zone"] is True
    assert "end to end" in out.out and "FAIL" in out.out and "hold it off the robot" in out.err


@pytest.mark.timeout(120)  # about 40 s: SLA08 strokes at its measured speed
def test_a_stroke_from_the_minus_end_is_no_speed_reference(tmp_path, capsys):
    joint, type_name, params, span, vref = PATHS["pot"]
    k = span / 200.0
    with hal(tmp_path) as b:
        assert stroke(b, joint, vref, 0.5, minus_only=True) == 0
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)  # its - leg never moves
        calipers_kw = dict(stroke_mm=200.0, rod_minus=50.0, rod_plus=calipers(low, low + span, k, 50.0))
        assert record_type(b, type_name, run=run, mid_run=mid_run, rod_mid=calipers(low, mid_count, k, 50.0), **calipers_kw) == 1
        assert "minus leg has no speed" in capsys.readouterr().err and file_doc(b)["types"] == {}
        # From mid-stroke it is.
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        assert record_type(b, type_name, run=run, mid_run=mid_run, rod_mid=calipers(low, mid_count, k, 50.0), **calipers_kw) == 0
        assert all(file_doc(b)["types"][type_name]["scale_stroke"]["speed_cps"].values())
        # A unit stroked from its - end: not comparable, and not recorded.
        assert stroke(b, joint, vref, 0.5, minus_only=True) == 0
        capsys.readouterr()
        assert stroke(b, joint, vref, 0.5) == 0
        out = capsys.readouterr().out
        assert "unit: not comparable" in out and "unit: FAIL" not in out
        unit_run = last(b)["run"]
        assert with_tool(b, lambda link: tool.cmd_record_unit(link, "H1", unit_run, 50.0, 250.0, yes)) == 1
        assert "no speed" in capsys.readouterr().err and file_doc(b)["units"] == {}


@pytest.mark.parametrize("rule, unit, duty, failing", [
    ("speed", replace(SLA08, vmax_stroke_s=SLA08.vmax_stroke_s * 1.3), 0.5, ["speed -", "speed +"]),
    ("end class", replace(SLA08, high_end="mechanical"), 0.5, ["end classes"]),
    ("dose", SLA08, 0.6, ["speed: not comparable"]),
])
def test_the_unit_check_rules(tmp_path, capsys, rule, unit, duty, failing):
    joint, type_name, params, span, vref = PATHS["pot"]
    k = span / 200.0
    with hal(tmp_path) as b:
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        assert record_type(
            b, type_name, run=run, mid_run=mid_run, stroke_mm=200.0, rod_minus=50.0,
            rod_plus=calipers(low, low + span, k, 50.0), rod_mid=calipers(low, mid_count, k, 50.0),
        ) == 0
        b.rig.boards.set_joint(1, joint - 1, unit, x=0.5)
        capsys.readouterr()
        stroke(b, joint, vref, duty)
        out = capsys.readouterr().out
    check = out[out.index("sitting 2's unit check"):].splitlines()[1:]
    fails = [line.strip() for line in check if line.endswith("FAIL")]
    assert len(fails) == len(failing) and all(f.startswith(w) for f, w in zip(fails, failing)), (rule, check)
    assert "unit: FAIL" in out


def test_record_writes_nothing_without_a_yes(tmp_path):
    joint, type_name, params, span, vref = PATHS["hall"]
    k = span / 203.2
    with hal(tmp_path) as b:
        run, mid_run, low, mid_count = scale_strokes(b, joint, vref, span)
        writes = []
        code = with_tool(b, lambda link: tool.cmd_record_type(
            link, type_name, lambda p: writes.append(p) or "n", run=run, mid_run=mid_run, stroke_mm=203.2,
            rod_minus=100.0, rod_plus=calipers(low, low + span, k), rod_mid=calipers(low, mid_count, k),
        ))
        assert code == 1 and writes and file_doc(b)["types"] == {}


# --- the rehearsal: sitting 1's tool commands, end to end --------------------------------------


@pytest.mark.timeout(240)  # about a minute: two commissions, two scales, two seek searches
def test_rehearsal_on_the_rig(tmp_path, capsys):
    """Commission both joints from the tool, scale both types two ways, seek both, record, and
    commission the YH8 again: its save now boots at the recorded seek VREF (PR 2's decision 2)."""
    from tests.unit.firmware.stm.test_commission_rig import Eye

    with hal(tmp_path, doc(commissioned=False)) as b:
        b.eye = Eye(b)
        try:
            for joint, type_name, vref in ((1, "sla08", 600), (2, "yh8", 500)):
                b.eye.since = time.monotonic()
                assert with_tool(b, lambda link: tool.cmd_commission(link, 1, joint, type_name, vref, b.eye.ask)) == 0
            for path, stroke_mm in (("pot", 200.0), ("hall", 203.2)):
                joint, type_name, params, span, vref = PATHS[path]
                k = span / stroke_mm
                run, mid_run, low, mid_count = scale_strokes(b, joint, 1000, span)
                assert stroke(b, joint, 1000, 0.5) == 0
                assert seek(b, joint, run) == 0
                seek_run = last(b)["run"]
                assert record_type(
                    b, type_name, run=run, mid_run=mid_run, stroke_mm=stroke_mm, rod_minus=100.0,
                    rod_plus=calipers(low, low + span, k), rod_mid=calipers(low, mid_count, k), seek_run=seek_run,
                ) == 0
            types = file_doc(b)["types"]
            assert types["sla08"]["seek_vref_mv"] == 800 and types["yh8"]["seek_vref_mv"] == 400
            # Commissioning pulses from mid-stroke: the seek search left the joint at its + end.
            yh8_low = types["yh8"]["scale_stroke"]["low_end"]
            assert stroke(b, 2, 500, 0.5, to_count=yh8_low + HALL_SPAN // 2) == 0
            assert with_tool(b, lambda link: tool.cmd_cal_void(link, 1, 2, b.eye.ask)) == 0
            b.eye.since = time.monotonic()
            assert with_tool(b, lambda link: tool.cmd_commission(link, 1, 2, "yh8", 500, b.eye.ask)) == 0
            rec = file_doc(b)["joints"]["1.2"]
        finally:
            b.eye.close()
    assert rec["saved_vref_mv"] == 400 and rec["commissioning_vref_mv"] == 500


def test_the_two_commands_are_checked():
    from firmware.stm import control_msgs as msgs

    good = msgs.cmd("calibration_record", "c1", 1.0, section="types", key="yh8", record={"counts_per_mm": 5.33})
    assert msgs.check_cmd(good) is None
    for bad in ({"section": "joints"}, {"key": ""}, {"record": [1]}):
        assert "malformed" in msgs.check_cmd({**good, **bad})
    runs = msgs.cmd("routine_results", "c2", 1.0, runs=[1, 2])
    assert msgs.check_cmd(runs) is None
    for bad in ([], [1, 2, 3, 4, 5], [True], ["1"], None):
        assert "malformed" in msgs.check_cmd({**runs, "runs": bad})
