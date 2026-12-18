"""P3a A6 on the in-process desk rig: the tool's ``commission``, ``cal show`` and ``cal void``,
through the HAL's control socket, commanders and bus owner, to the boards' own firmware core and
the rig's joint model (A9). Each case runs on the pot path (an SLA08 on M1) and the hall path (a
YH8 on M2), as the plan's PR 2 asks.

The operator (``Eye``) answers the tool's questions as Nick would at the bench: from what the
rig's joints did, never from the board's sensors (only an eye catches a motor and sensor both
reversed). The bench harness is ``test_bus_owner_rig``'s; its calibration file starts with no
joint commissioned unless a test says otherwise.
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
from typing import Any, Iterator

import pytest

from firmware.sim.desk_rig import PRESETS, JointModelParams
from firmware.stm import calibration_file as calfile
from firmware.stm import control_tool as tool
from firmware.stm import ids
from firmware.stm.bus_owner import VREF_FIELD
from firmware.stm.control_link import Commanders
from firmware.stm.control_socket import ControlSocket
from firmware.stm.robot_state import robot_state
from firmware.stm.mcu_can import ConfigReply
from firmware.stm.routines import COMMISSION_FIELDS, ZERO_GRID, Commission, Routine

from tests.unit.firmware.stm.run_log_helpers import wait_for
from tests.unit.firmware.stm.test_bus_owner_rig import bench, grid, log_events

STAMP = {"date": "2026-12-17T00:00:00Z", "commit": "rig", "run_log": None}
# (joint, type, the rig's model, the commissioning VREF that moves it)
PATHS = {
    "pot": (1, "sla08", PRESETS["sla08"], 600),  # an SLA08 needs 1.8 A: 500 mV is too little
    "hall": (2, "yh8", PRESETS["yh8"], 500),
}
FIELD = {name: ids.config_field_index(1, name) for name in COMMISSION_FIELDS}


def empty_doc(**joints: Any) -> dict[str, Any]:
    return {"schema": calfile.SCHEMA, "joints": dict(joints), "types": {}, "units": {}}


class Eye:
    """What the operator sees: every rig joint's position, sampled every 2 ms, and the duty the
    HAL commanded (the SET_DUTY capture), so "+ extended" is judged on the commanded sign."""

    def __init__(self, b) -> None:
        self.b = b
        self.samples: list[tuple[float, dict[tuple[int, int], float]]] = []
        self.prompts: list[str] = []
        self.since = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        nodes = self.b.rig.boards.layout.nodes
        while not self._stop.is_set():
            xs = {(n, j): self.b.rig.boards.joint(n, j - 1).x for n in nodes for j in ids.JOINT_IDS}
            self.samples.append((time.monotonic(), xs))
            time.sleep(0.002)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(1.0)

    def _x(self, key: tuple[int, int], t: float) -> float:
        before = [xs[key] for when, xs in self.samples if when <= t]
        return before[-1] if before else self.samples[0][1][key]

    def moved(self) -> list[str]:
        out = []
        for key in self.samples[-1][1]:
            seen = [xs[key] for when, xs in self.samples if when >= self.since]
            if seen and max(seen) - min(seen) > 0.002:
                out.append(calfile.joint_key(*key))
        return out

    def plus_extended(self, leg: int, joint: int) -> bool:
        rows = [r for r in self.b.duty_rows() if r.mono >= self.since and grid(r)[leg - 1][joint - 1] > 0]
        assert rows, "no + duty commanded to that joint"
        return self._x((leg, joint), rows[-1].mono + 0.03) > self._x((leg, joint), rows[0].mono)

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if prompt.startswith("Which joint moved"):
            moved = self.moved()
            return moved[0] if len(moved) == 1 else "none"
        if prompt.startswith("Did + extend"):
            key = self.moved()[0]
            leg, joint = (int(v) for v in key.split("."))
            answer = "y" if self.plus_extended(leg, joint) else "n"
            self.since = time.monotonic()  # the next pulse is judged on its own
            return answer
        if prompt.startswith(("Save joint", "Void joint")):
            return "y"
        raise AssertionError(f"unexpected question {prompt!r}")


@contextlib.contextmanager
def hal(tmp_path: Path, calibration: Any = None, **kw: Any) -> Iterator[Any]:
    """The bench (rig, SDK, run log, bus owner) behind the HAL's commanders and control socket,
    released to teleop; ``b.path`` is the socket, ``b.eye`` the operator.

    A full garbage collection runs first and what it leaves is frozen out of later ones. In a
    full run the test process holds some 300k objects by this file, and an automatic full
    collection during a routine stopped every thread for 65 ms on a desktop, more on CI's
    runners: long enough for the owner to find the rig's board silent past its 150 ms stale
    window and end the routine (``board 1 stale``). The HAL's own process holds far fewer."""
    doc = empty_doc() if calibration is None else calibration
    gc.collect()
    gc.freeze()
    try:
        with _hal(tmp_path, doc, **kw) as b:
            yield b
    finally:
        gc.unfreeze()


@contextlib.contextmanager
def _hal(tmp_path: Path, doc: Any, **kw: Any) -> Iterator[Any]:
    with bench(tmp_path, "one", allowed=("commission", "zero_hold", "set_m3"), calibration=doc, **kw) as b:
        commanders = Commanders(b.owner, robot_state=lambda: robot_state(b.sdk), run_log=b.log).start()
        folder = tempfile.mkdtemp(prefix="krc-")  # a socket path must be short
        server = ControlSocket(os.path.join(folder, "c.sock"), commanders).start()
        b.path = server.path
        for joint in (1, 2):
            b.rig.boards.set_joint(1, joint - 1, PATHS["pot" if joint == 1 else "hall"][2], x=0.5)
        b.release_and_override()
        b.eye = Eye(b)
        try:
            yield b
        finally:
            b.eye.close()
            server.close()
            commanders.close()
            shutil.rmtree(folder, ignore_errors=True)


def with_tool(b, fn) -> int:
    link = tool.Link.open_socket(b.path)
    try:
        return fn(link)
    finally:
        link.close()


def commission(b, joint: int, type_name: str, vref: int) -> int:
    b.eye.since = time.monotonic()
    return with_tool(b, lambda link: tool.cmd_commission(link, 1, joint, type_name, vref, b.eye.ask))


def record(b, key: str) -> dict[str, Any] | None:
    return b.owner.calibration.current.calibration.doc["joints"].get(key)


def masked(b) -> dict[str, str]:
    return b.owner.status()["calibration"]["masked"]


def saved_field(b, joint: int, name: str) -> int:
    return b.rig.boards.saved_config(1)[joint][FIELD[name]]


def ok_record_fields(type_name: str, reversed_: int, vref: int) -> dict[str, int]:
    return {
        "feedback_source": 0 if type_name == "sla08" else 1,
        "output_reversed": reversed_,
        "travel_limits_enabled": 0,
        "current_vref_mv": vref,
    }


# --- commissioning, end to end ----------------------------------------------------------------


@pytest.mark.parametrize("path", ["pot", "hall"])
def test_commission_end_to_end(tmp_path, capsys, path):
    joint, type_name, _, vref = PATHS[path]
    key = f"1.{joint}"
    with hal(tmp_path) as b:
        assert key in masked(b) and masked(b)[key] == "not commissioned"
        writes = b.rig.boards.config_writes(1)
        assert commission(b, joint, type_name, vref) == 0
        out = capsys.readouterr().out
        rec = record(b, key)
        wait_for(lambda: key not in masked(b), 1.0)
        assert b.rig.boards.config_writes(1) == writes + 1, "one SAVE"
        saved = {name: saved_field(b, joint, name) for name in COMMISSION_FIELDS}
        dac = robot_state(b.sdk)["boards"][0]["joints"][joint - 1]["dac_code"]
        assert b.mode() == "teleop"
        log_dir = b.log.dir
    want = ok_record_fields(type_name, 0, vref)
    assert rec["fields"] == want and saved == want
    assert rec["saved_vref_mv"] == rec["commissioning_vref_mv"] == vref
    assert rec["type"] == type_name and rec["feedback"] == path
    assert rec["operator"] == {"moved": key, "plus_extends": True}
    assert [p["sign"] for p in rec["pulses"]] == [1, -1]
    assert rec["pulses"][0]["delta"][path] > 0 > rec["pulses"][1]["delta"][path]
    assert rec["commit"] == "unknown" and rec["date"]  # stamped by the store's writer
    assert dac == calfile.vref_dac_code(vref), "the board boots at the VREF the record says"
    assert "+0.3 pulse" in out and "-0.3 pulse" in out and "read back" in out and "saved and recorded" in out
    ends = log_events(log_dir, "routine_end")
    assert [(e["name"], e["latched"], e["result"]["phase"], e["result"]["ok"]) for e in ends] == [
        ("commission", False, "pulse", True),
        ("commission", False, "save", True),
    ]
    assert [e["what"] for e in log_events(log_dir, "calibration_write")] == ["confirmed"]


def test_the_pulse_reports_pot_hall_and_current_through_each_pulse(tmp_path, capsys):
    with hal(tmp_path) as b:
        b.eye.since = time.monotonic()
        code = with_tool(
            b,
            lambda link: tool.run_commission_phase(
                link, {"phase": "pulse", "leg": 1, "joint": 2, "type": "yh8", "vref_mv": 500, "reversed": 0}, 15.0
            ),
        )
    assert code[0] is None
    result = code[1]["result"]
    assert result["ok"] and result["put_back"] == "OK"
    plus, minus = result["pulses"]
    for pulse in (plus, minus):
        assert pulse["moved"] and pulse["peak_ma"] > 0
        columns = result["trace_columns"]
        assert columns == ["t_s", "pot", "hall", "current_ma", "duty"]
        assert all(len(row) == 5 for row in pulse["trace"])
        assert pulse["trace"][-1][0] >= 0.7 - 0.03  # 0.4 s driven, 0.3 s at zero
    assert plus["delta"]["hall"] > 1 and minus["delta"]["hall"] < -1
    lines = tool.pulse_lines(result)
    assert any("STILL" not in line and "+0.3 pulse" in line for line in lines)


# --- the operator's answers -------------------------------------------------------------------


@pytest.mark.parametrize("path", ["pot", "hall"])
def test_plus_retracting_sets_reversal_and_pulses_again(tmp_path, capsys, path):
    joint, type_name, params, vref = PATHS[path]
    key = f"1.{joint}"
    with hal(tmp_path) as b:
        b.rig.boards.set_joint(1, joint - 1, replace(params, drive_sign=-1))
        assert commission(b, joint, type_name, vref) == 0
        out = capsys.readouterr().out
        rec = record(b, key)
        reversed_saved = saved_field(b, joint, "output_reversed")
        prompts = list(b.eye.prompts)
    assert "+ retracted: setting reversal 1 and pulsing again" in out
    assert [p.split("?")[0] for p in prompts[:4]] == ["Which joint moved", "Did + extend it"] * 2
    assert len(prompts) == 5 and f"Save joint {key}: {type_name}, feedback {path}, reversal 1," in prompts[4]
    assert rec["fields"]["output_reversed"] == 1 and reversed_saved == 1


@pytest.mark.parametrize("path", ["pot", "hall"])
def test_plus_extending_while_the_feedback_falls_stops_and_asks(tmp_path, capsys, path):
    joint, type_name, params, vref = PATHS[path]
    with hal(tmp_path) as b:
        b.rig.boards.set_joint(1, joint - 1, replace(params, **{f"{path}_sign": -1}))
        before = b.rig.boards.saved_config(1)
        writes = b.rig.boards.config_writes(1)
        assert commission(b, joint, type_name, vref) == 1
        err = capsys.readouterr().err
        assert record(b, f"1.{joint}") is None
        assert b.rig.boards.config_writes(1) == writes, "no SAVE"
        assert b.rig.boards.saved_config(1) == before
        prompts = list(b.eye.prompts)
    assert f"+ extends but the {path} count falls on +" in err and "ask Nick" in err
    assert "swapping the encoder's A and B leads" in err
    assert len(prompts) == 2, "it asked which joint and whether + extended, then stopped"


@pytest.mark.parametrize("path", ["pot", "hall"])
def test_a_pulse_that_leaves_the_count_still_refuses_to_ask(tmp_path, capsys, path):
    joint, type_name, params, _ = PATHS[path]
    with hal(tmp_path) as b:
        # pot: an SLA08 at 500 mV (1650 mA, under its 1.8 A); hall: a YH8 at 50 mV (165 mA).
        vref = 500 if path == "pot" else 50
        assert commission(b, joint, type_name, vref) == 1
        err = capsys.readouterr().err
        assert record(b, f"1.{joint}") is None
        assert b.eye.prompts == [], "nothing asked"
        assert b.mode() == "teleop"
    assert f"left the {path} count still, so there is nothing to ask" in err
    assert "re-run with a higher --vref, up to 1000" in err


def test_a_different_joint_moving_stops_without_saving(tmp_path, capsys):
    with hal(tmp_path) as b:
        writes = b.rig.boards.config_writes(1)
        b.eye.since = time.monotonic()
        answers = iter(["1.2"])
        code = with_tool(b, lambda link: tool.cmd_commission(link, 1, 1, "sla08", 600, lambda prompt: next(answers)))
        err = capsys.readouterr().err
        assert code == 1 and record(b, "1.1") is None and b.rig.boards.config_writes(1) == writes
    assert "you saw 1.2 move, not 1.1" in err


# --- the save's checks ------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["pot", "hall"])
def test_a_read_back_mismatch_writes_no_record(tmp_path, capsys, path):
    joint, type_name, _, vref = PATHS[path]
    with hal(tmp_path) as b:
        b.rig.boards.alter_next_save(1, joint, FIELD["current_vref_mv"], 777)
        assert commission(b, joint, type_name, vref) == 1
        err = capsys.readouterr().err
        assert record(b, f"1.{joint}") is None
        wait_for(lambda: masked(b).get(f"1.{joint}") == "not commissioned", 1.0)
        log_dir = b.log.dir
    assert "read-back after the SAVE: current_vref_mv reads 777 (OK), set " + str(vref) in err
    assert "(no record written)" in err
    assert log_events(log_dir, "calibration_write") == []


def test_the_save_refuses_when_another_joint_differs_from_its_record(tmp_path, capsys):
    doc = empty_doc(**{"1.3": {**STAMP, "saved_vref_mv": 777, "fields": {"current_vref_mv": 777}}})
    with hal(tmp_path, calibration=doc) as b:
        writes = b.rig.boards.config_writes(1)
        assert commission(b, 1, "sla08", 600) == 1
        err = capsys.readouterr().err
        assert b.rig.boards.config_writes(1) == writes, "no SAVE"
        assert record(b, "1.1") is None
    assert "joint 1.3's current_vref_mv is 100 on the board but 777 in its record" in err
    assert "cal void 1 3" in err


class SetM3(Routine):
    """Test-only: SETs joint 3's VREF to 900 in RAM (no SAVE) and ends."""

    name = "set_m3"
    max_limit_s = 10.0

    def tick(self, now, elapsed, state):
        if not hasattr(self, "h"):
            self.h = self.ctx.config(1, ids.CONFIG_OP_SET, 3, VREF_FIELD, 900)
        reply = self.ctx.reply(self.h)
        if reply is None:
            return ZERO_GRID
        assert reply.ok
        return None


def test_an_uncommissioned_joints_unsaved_change_is_not_saved(tmp_path, capsys):
    with hal(tmp_path, registry={"set_m3": SetM3}) as b:
        ack, _ = b.start("set_m3", {}, limit_s=5.0)
        assert ack.ok, ack
        wait_for(lambda: b.mode() == "teleop" and b.owner.status()["routine"] is None, 2.0)
        wait_for(lambda: robot_state(b.sdk)["boards"][0]["joints"][2]["dac_code"] == calfile.vref_dac_code(900), 1.0)
        b.owner.teleop_override(False)
        assert commission(b, 1, "sla08", 600) == 0
        m3_saved = saved_field(b, 3, "current_vref_mv")
        wait_for(lambda: robot_state(b.sdk)["boards"][0]["joints"][2]["dac_code"] == calfile.vref_dac_code(100), 1.0)
    assert m3_saved == 100, "joint 3's flash value, not its unsaved 900"


def test_a_board_showing_no_config_is_commissioned_from_its_defaults(tmp_path, capsys):
    with hal(tmp_path) as b:
        b.rig.boards.erase_config(1)
        wait_for(lambda: robot_state(b.sdk)["boards"][0]["node_flags"]["NO_CONFIG"] is True, 2.0)
        assert commission(b, 2, "yh8", 500) == 0
        wait_for(lambda: robot_state(b.sdk)["boards"][0]["node_flags"]["NO_CONFIG"] is False, 1.0)
        saved = b.rig.boards.saved_config(1)
        rec = record(b, "1.2")
    assert rec["fields"] == ok_record_fields("yh8", 0, 500)
    assert saved[1][FIELD["current_vref_mv"]] == saved[3][FIELD["current_vref_mv"]] == 100, "the others: defaults"


def test_the_saved_boot_vref_is_the_types_seek_vref_when_recorded(tmp_path, capsys):
    doc = empty_doc()
    doc["types"]["yh8"] = {**STAMP, "seek_vref_mv": 700}
    with hal(tmp_path, calibration=doc) as b:
        assert commission(b, 2, "yh8", 500) == 0
        rec = record(b, "1.2")
        prompts = list(b.eye.prompts)
        wait_for(lambda: "1.2" not in masked(b), 1.0)
    assert rec["saved_vref_mv"] == 700 and rec["commissioning_vref_mv"] == 500
    assert rec["fields"]["current_vref_mv"] == 700
    assert "boot VREF 700 mV (the yh8 seek VREF)" in prompts[-1]


@pytest.mark.parametrize(
    "before",
    ["none", "zero_hold", "other_joint", "other_owner"],
)
def test_a_save_runs_only_after_its_own_clean_pulse(tmp_path, before):
    save = {"phase": "save", "leg": 1, "joint": 2, "type": "yh8", "vref_mv": 500, "reversed": 0, "moved": "1.2", "plus_extends": True, "boot_vref_mv": 500}
    with hal(tmp_path) as b:
        if before == "zero_hold":
            ack, _ = b.start("zero_hold", {"hold_s": 0.1})
            assert ack.ok
            wait_for(lambda: b.owner.status()["last_routine"] is not None, 2.0)
        elif before in ("other_joint", "other_owner"):
            joint = 1 if before == "other_joint" else 2
            pulse = {"phase": "pulse", "leg": 1, "joint": joint, "type": "sla08" if joint == 1 else "yh8",
                     "vref_mv": 600 if joint == 1 else 500, "reversed": 0}
            ack, _ = b.start("commission", pulse, owner="tool-1")
            assert ack.ok, ack
            wait_for(lambda: (b.owner.status()["last_routine"] or {}).get("planned"), 5.0)
        if before != "none":
            b.owner.teleop_override(False)
        ack, _ = b.start("commission", save, owner="tool-2" if before == "other_owner" else "tool-1")
        assert ack.ok, ack
        wait_for(lambda: (b.owner.status()["last_routine"] or {}).get("args", {}).get("phase") == "save", 3.0)
        last = b.owner.status()["last_routine"]
        writes = b.rig.boards.config_writes(1)
    assert last["planned"] and last["result"]["ok"] is False
    why = last["result"]["reason"]
    assert {
        "none": "no commissioning pulse came before this save",
        "zero_hold": "wasn't its pulse",
        "other_joint": "wasn't its pulse",
        "other_owner": "its pulse was tool-1's, not tool-2's",
    }[before] in why
    assert writes == 1, "only the bench's own SAVE before the owner started"


def test_bad_commission_arguments_refuse_the_start(tmp_path):
    with hal(tmp_path) as b:
        for args, why in [
            ({"phase": "pulse", "leg": 1, "joint": 1, "type": "sla08", "vref_mv": 1001}, "vref_mv must be an integer 1..1000"),
            ({"phase": "pulse", "leg": 1, "joint": 1, "type": "z5d"}, "type"),
            ({"phase": "pulse", "leg": 1, "joint": True, "type": "sla08"}, "joint"),
            ({"phase": "save", "leg": 1, "joint": 1, "type": "sla08", "moved": "1.2", "plus_extends": True}, "saw move"),
            ({"phase": "save", "leg": 1, "joint": 1, "type": "sla08", "moved": "1.1"}, "plus_extends"),
            ({"phase": "save", "leg": 1, "joint": 1, "type": "sla08", "moved": "1.1", "plus_extends": True}, "boot_vref_mv"),
            ({"phase": "pulse", "leg": 1, "joint": 1, "type": "sla08", "boot_vref_mv": 500}, "belong to the save phase"),
            ({"phase": "pulse", "leg": 2, "joint": 1, "type": "sla08"}, "board 2 isn't present"),
        ]:
            ack, _ = b.start("commission", args)
            assert not ack.ok and why in ack.reason, (args, ack)
            assert len(ack.reason) < 300, "a short reason, not every allowed value"
        assert b.mode() == "teleop" and not b.fatal


# --- cal show, cal void, and a swap -----------------------------------------------------------


@pytest.mark.parametrize("path", ["pot", "hall"])
def test_void_then_swap(tmp_path, capsys, path):
    """Sitting 2's order: commission a unit, void it before the swap (its joint then gets zero
    from the sticks), swap in a unit wired the other way, commission that one."""
    joint, type_name, params, vref = PATHS[path]
    key = f"1.{joint}"
    with hal(tmp_path) as b:
        assert commission(b, joint, type_name, vref) == 0
        assert record(b, key)["fields"]["output_reversed"] == 0
        wait_for(lambda: key not in masked(b), 1.0)
        capsys.readouterr()
        assert with_tool(b, tool.cmd_cal_show) == 0
        shown = capsys.readouterr().out
        assert with_tool(b, lambda link: tool.cmd_cal_void(link, 1, joint, b.eye.ask)) == 0
        out = capsys.readouterr().out
        assert record(b, key) is None
        wait_for(lambda: masked(b).get(key) == "not commissioned", 1.0)
        # The sticks now send the joint zero.
        b.owner.teleop_override(False)
        cmd = [0.0] * 18
        cmd[joint - 1] = 0.2
        b.teleop["cmd"] = tuple(cmd)
        since = time.monotonic()
        time.sleep(0.3)
        b.teleop["cmd"] = None
        rows = [r for r in b.duty_rows() if r.mono > since]
        assert rows and all(grid(r)[0][joint - 1] == 0 for r in rows)
        # The swap: a unit wired so + retracts, part-way along its stroke.
        b.rig.boards.set_joint(1, joint - 1, replace(params, drive_sign=-1), x=0.4)
        time.sleep(0.3)  # the idle zero
        assert commission(b, joint, type_name, vref) == 0
        rec = record(b, key)
        backups = sorted(Path(b.owner.calibration.path).parent.glob("calibration.json.*.bak"))
    assert f'"{key}"' in shown and f"commissioned: {key}" in shown
    assert f"cal void {key}: ok" in out and "previous file kept as" in out
    assert rec["fields"]["output_reversed"] == 1
    assert len(backups) == 3, "a backup before each of the three writes"


def test_cal_void_of_a_joint_with_no_record_is_refused(tmp_path, capsys):
    with hal(tmp_path) as b:
        assert with_tool(b, lambda link: tool.cmd_cal_void(link, 1, 3, b.eye.ask)) == 1
        assert "joint 1.3 has no record" in capsys.readouterr().err
        ack = with_tool(b, lambda link: link.request("calibration_void", leg=1, joint=3))
        assert not ack["ok"] and "joint 1.3 has no record" in ack["reason"]
        ack = with_tool(b, lambda link: link.request("calibration_void", leg=7, joint=1))
        assert not ack["ok"] and "malformed" in ack["reason"]
        assert b.eye.prompts == []


def test_cal_show_says_when_the_file_is_unset(tmp_path, capsys):
    with hal(tmp_path, calibration=None) as b:
        b.owner.calibration = calfile.CalibrationStore(None)
        assert with_tool(b, tool.cmd_cal_show) == 0
    out = capsys.readouterr().out
    assert "calibration file: unset (KRABBY_CALIBRATION_FILE unset)" in out


def test_commission_command_line():
    with pytest.raises(SystemExit):
        tool.parse_args(["--host", "bench-orin", "commission", "1", "1", "--type", "sla08", "--vref", "1001"])
    with pytest.raises(SystemExit):
        tool.parse_args(["commission", "1", "1", "--type", "sla08"])  # neither --host nor --local
    with pytest.raises(SystemExit):
        tool.parse_args(["--host", "bench-orin", "commission", "1", "4", "--type", "sla08"])
    args = tool.parse_args(["--host", "bench-orin", "commission", "1", "2", "--type", "yh8"])
    assert (args.leg, args.joint, args.actuator, args.vref) == (1, 2, "yh8", 500)
    args = tool.parse_args(["cal", "void", "1", "1", "--host", "bench-orin"])
    assert (args.cal_command, args.leg, args.joint, args.host) == ("void", 1, 1, "bench-orin")
    assert tool.parse_args(["cal", "show"]).cal_command == "show"


# --- a joint with a record, and the file's state (review round 1) ------------------------------


@pytest.mark.parametrize("path", ["pot", "hall"])
def test_a_joint_with_a_record_must_be_voided_before_it_is_commissioned_again(tmp_path, capsys, path):
    """A joint being commissioned is always uncommissioned, so the sticks never drive it with a
    half-set or stopped config: commissioning a joint that has a record refuses before any
    config request."""
    joint, type_name, _, vref = PATHS[path]
    key = f"1.{joint}"
    with hal(tmp_path) as b:
        assert commission(b, joint, type_name, vref) == 0
        rec = record(b, key)
        writes = b.rig.boards.config_writes(1)
        configs = len(b.config_rows())
        b.eye.prompts.clear()
        capsys.readouterr()
        assert commission(b, joint, type_name, vref) == 1
        err = capsys.readouterr().err
        assert len(b.config_rows()) == configs, "no config request"
        assert b.rig.boards.config_writes(1) == writes and record(b, key) == rec
        assert b.eye.prompts == []
    assert f"joint {key} has a record: void it first (cal void 1 {joint})" in err


def test_a_stopped_pulse_leaves_the_joint_masked(tmp_path, capsys):
    """A STOP mid-pulse skips the pulse's put-back LOAD; the joint has no record (it was voided
    first), so the sticks still send it zero."""
    with hal(tmp_path) as b:
        assert commission(b, 2, "yh8", 500) == 0
        assert with_tool(b, lambda link: tool.cmd_cal_void(link, 1, 2, b.eye.ask)) == 0
        b.owner.teleop_override(False)
        pulse = {"phase": "pulse", "leg": 1, "joint": 2, "type": "yh8", "vref_mv": 500, "reversed": 1}
        ack, started = b.start("commission", pulse)
        assert ack.ok, ack
        # Mid-pulse: its SETs are done (reversal 1 in RAM) and + duty is going out.
        wait_for(lambda: any(grid(r)[0][1] > 0 for r in b.duty_rows() if r.mono > started), 3.0)
        b.stop()
        wait_for(lambda: b.mode() == "stopped", 1.0)
        wait_for(lambda: b.confirmed() == "confirmed", 2.0)
        b.release_and_override()
        wait_for(lambda: masked(b).get("1.2") == "not commissioned", 1.0)
        cmd = [0.0] * 18
        cmd[1] = 0.2
        b.teleop["cmd"] = tuple(cmd)
        since = time.monotonic()
        time.sleep(0.3)
        b.teleop["cmd"] = None
        rows = [r for r in b.duty_rows() if r.mono > since]
        last = b.owner.status()["last_routine"]
    assert last["latched"] and last["result"]["ok"] is False
    assert rows and all(grid(r)[0][1] == 0 for r in rows)


@pytest.mark.parametrize("state", ["unset", "bad"])
def test_commissioning_refuses_a_file_it_could_not_write(tmp_path, capsys, state):
    with hal(tmp_path) as b:
        if state == "unset":
            b.owner.calibration = calfile.CalibrationStore(None)
        else:
            path = Path(b.owner.calibration.path)
            path.write_text("{broken")
            b.owner.calibration = calfile.CalibrationStore(path)
        writes = b.rig.boards.config_writes(1)
        configs = len(b.config_rows())
        assert commission(b, 2, "yh8", 500) == 1
        err = capsys.readouterr().err
        assert len(b.config_rows()) == configs and b.rig.boards.config_writes(1) == writes
    assert f"the calibration file is {state}, so no record could be written" in err


# --- the routine alone, on a scripted context ------------------------------------------------


class FakeCtx:
    """A ``RoutineContext`` whose config replies, VREF readiness, previous routine and file the
    test sets; it records every config request."""

    def __init__(self, *, previous=None, doc=None, state="ok", set_fails=None, vref_ready=True) -> None:
        self.boards = {1: object()}
        self.owner = "tool-1"
        self.previous = previous
        doc = empty_doc() if doc is None else doc
        self.calibration = calfile.check(doc)
        self.calibration_state = state
        self.requests: list[tuple[int, int, int, int]] = []
        self._replies: dict[int, ConfigReply] = {}
        self.set_fails = set_fails
        self.ready = vref_ready
        self.writes: list[Any] = []

    def config(self, leg_id, op, page=0, field=0, value=0):
        self.requests.append((op, page, field, value))
        result = ids.CONFIG_RESULT_OK
        if op == ids.CONFIG_OP_SET and field == self.set_fails:
            result = next(c for c in ids.CONFIG_RESULT_NAMES if c != ids.CONFIG_RESULT_OK)
        self._replies[len(self.requests)] = ConfigReply(0, op, page, field, result, value)
        return len(self.requests)

    def reply(self, handle):
        return self._replies[handle]

    def vref_ready(self, leg_id, joint_id):
        return self.ready

    def write_calibration(self, changes, what):
        self.writes.append(changes)
        raise AssertionError("no record write expected")


def run_routine(routine: Commission, ctx: FakeCtx, seconds: float = 3.0) -> dict[str, Any]:
    routine.bind(ctx)
    now, state = 0.0, {"boards": [{"leg_id": 1, "reboots": 0, "joints": [{}, {}, {}]}]}
    while now < seconds:
        if routine.tick(now, now, state) is None:
            return routine.result()
        now += 0.02
    raise AssertionError("the routine didn't end")


PULSE = {"phase": "pulse", "leg": 1, "joint": 2, "type": "yh8", "vref_mv": 500, "reversed": 0}
SAVE = {**PULSE, "phase": "save", "moved": "1.2", "plus_extends": True, "boot_vref_mv": 500}


def clean_pulse(**changes: Any) -> dict[str, Any]:
    prev = {
        "name": "commission", "run": 1, "owner": "tool-1", "planned": True, "reason": "planned end",
        "ended_age_s": 5.0, "args": dict(PULSE),
        "result": {"ok": True, "reason": "pulsed", "still": [], "plus_feedback": "rises",
                   "minus_feedback": "falls", "reboots": 0, "pulses": []},
    }
    for key, value in changes.items():
        if key in prev["result"] and key not in ("ok", "reason"):
            prev["result"][key] = value
        else:
            prev[key] = value
    return prev


@pytest.mark.parametrize(
    "previous,why",
    [
        (clean_pulse(planned=False, reason="STOP"), "its pulse didn't end cleanly"),
        (clean_pulse(result={**clean_pulse()["result"], "ok": False, "reason": "LOAD"}), "its pulse didn't end cleanly"),
        (clean_pulse(still=[1]), "its pulse left the count still"),
        (clean_pulse(plus_feedback="falls"), "didn't rise on + and fall on -"),
        (clean_pulse(minus_feedback="rises"), "didn't rise on + and fall on -"),
        (clean_pulse(ended_age_s=601.0), "ended more than 600 s ago"),
        (clean_pulse(reboots=1), "board 1 rebooted since its pulse"),
        (clean_pulse(args={**PULSE, "vref_mv": 600}), "wasn't its pulse"),
        (clean_pulse(args={**PULSE, "reversed": 1}), "wasn't its pulse"),
        (clean_pulse(args={**PULSE, "type": "sla08"}), "wasn't its pulse"),
        (clean_pulse(owner="tool-2"), "its pulse was tool-2's, not tool-1's"),
        (clean_pulse(name="zero_hold"), "wasn't its pulse"),
        (None, "no commissioning pulse came before this save"),
    ],
)
def test_each_save_interlock_rule_refuses_before_any_config(previous, why):
    ctx = FakeCtx(previous=previous)
    result = run_routine(Commission(SAVE), ctx)
    assert result["ok"] is False and why in result["reason"], result["reason"]
    assert ctx.requests == [] and ctx.writes == []


def test_the_save_refuses_a_boot_vref_other_than_the_one_confirmed():
    doc = empty_doc()
    doc["types"]["yh8"] = {**STAMP, "seek_vref_mv": 700}
    ctx = FakeCtx(previous=clean_pulse(), doc=doc)
    result = run_routine(Commission(SAVE), ctx)
    assert result["ok"] is False and "now 700 mV, not the 500 mV you confirmed" in result["reason"]
    assert ctx.requests == []


def test_a_pulse_refused_after_its_first_set_loads_the_config_back():
    ctx = FakeCtx(set_fails=FIELD["travel_limits_enabled"])
    result = run_routine(Commission(PULSE), ctx)
    assert result["ok"] is False and "SET travel_limits_enabled" in result["reason"]
    assert ctx.requests[-1][0] == ids.CONFIG_OP_LOAD and result["put_back"] == "OK"
    ctx = FakeCtx(vref_ready=False)
    result = run_routine(Commission(PULSE), ctx)
    assert result["ok"] is False and "didn't show the DAC code" in result["reason"]
    assert [r[0] for r in ctx.requests] == [ids.CONFIG_OP_SET] * 4 + [ids.CONFIG_OP_LOAD]


def test_a_save_refused_at_its_set_loads_the_config_back():
    ctx = FakeCtx(previous=clean_pulse(), set_fails=FIELD["output_reversed"])
    result = run_routine(Commission(SAVE), ctx)
    assert result["ok"] is False and "SET output_reversed" in result["reason"]
    assert ids.CONFIG_OP_SAVE not in [r[0] for r in ctx.requests]
    assert ctx.requests[-1][0] == ids.CONFIG_OP_LOAD and result["put_back"] == "OK"
