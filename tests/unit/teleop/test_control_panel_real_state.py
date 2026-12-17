"""P2 B6: the local page's panel renders REAL ``state`` messages.

``test_control_panel_page.py`` feeds the panel a hand-written state, so a field renamed in the
HAL would stay green. Here the state comes from the HAL's own code: B2's in-process desk rig (six
boards, the boards' real firmware core), a real ``BusOwner`` and ``Commanders.state`` (the
``state`` message the page's data channel carries), serialized with ``control_msgs.dumps``. The
panel runs under node on each (``control_panel_real_state.js``) and what it rendered is checked.

Desk only: virtual CAN buses inside the process, no interface, no hardware.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from firmware.stm import control_msgs, ids
from firmware.stm.control_link import Commanders
from firmware.stm.robot_state import robot_state
from tests.unit.firmware.stm.run_log_helpers import wait_for
from tests.unit.firmware.stm.test_bus_owner_rig import bench

ROOT = Path(__file__).resolve().parents[3]
STATIC = ROOT / "teleop" / "portal" / "static"
VIEWER = STATIC / "portal_viewer.html"
PANEL = STATIC / "control_panel.js"
SCRIPT = Path(__file__).with_name("control_panel_real_state.js")

node = shutil.which("node")
pytestmark = [
    pytest.mark.skipif(node is None, reason="node is not installed"),
    pytest.mark.timeout(40),
]

STATE_KEYS = {"type", "v", "you", "core", "robot", "log", "owners", "freshness_dropped"}


def real_state(b, commanders: Commanders, owner: str) -> str:
    """The state message for *owner*, as the HAL puts it on the wire."""
    msg = commanders.state(owner, 0)
    assert set(msg) == STATE_KEYS and msg["type"] == "state" and msg["v"] == control_msgs.VERSION
    assert msg["you"] == owner and msg["core"] is not None and msg["robot"] is not None
    return control_msgs.dumps(msg)


def render(tmp_path: Path, wire: str) -> dict:
    """Run the panel on one serialized state message; what it showed."""
    path = tmp_path / "state.json"
    path.write_text(wire)
    proc = subprocess.run(
        [node, str(SCRIPT), str(VIEWER), str(PANEL), str(path)], capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    shown = json.loads(proc.stdout)
    for field, value in shown["all"].items():  # nothing the panel shows may be a missing value
        assert "undefined" not in value and "NaN" not in value, (field, value)
    return shown


def commanders_for(b) -> tuple[Commanders, str]:
    commanders = Commanders(b.owner, robot_state=lambda: robot_state(b.sdk), run_log=b.log)
    owner = commanders.open("page")  # not started: no liveness watchdog, the routine is B4a's alone
    assert owner == "page:1"
    return commanders, owner


def start_zero_hold(b, owner: str) -> None:
    b.release_and_override()
    ack, _ = b.start("zero_hold", {"hold_s": 30.0}, limit_s=60.0, owner=owner)
    assert ack.ok, ack
    wait_for(lambda: b.mode() == "routine", 1.0)


def test_a_zero_hold_owned_by_this_page(tmp_path: Path) -> None:
    with bench(tmp_path / "log", "six") as b:
        commanders, owner = commanders_for(b)
        start_zero_hold(b, owner)
        time.sleep(0.3)
        wire = real_state(b, commanders, owner)
    shown = render(tmp_path, wire)
    assert "page:1" in shown["ctlYou"] and "OWNS" in shown["ctlYou"]
    assert "Mode: routine" in shown["ctlMode"]
    assert "page:1 (this page)" in shown["ctlOwner"]
    assert "zero_hold" in shown["ctlRoutine"] and re.search(r"\d+\.\d s left of \d+\.\d s", shown["ctlRoutine"])
    assert "not latched" in shown["ctlLatch"]
    assert shown["applyDisabled"] is True
    assert "NOT CONFIRMED" not in shown["ctlOff"] and "NOT CONFIRMED" not in shown["ctlCutPower"]
    assert shown["ctlCutPowerHidden"] is True
    assert shown["ctlWarnings"] == ""
    assert "Boards seen: 6 of 6" in shown["ctlGridNote"]
    assert [g["head"].split(" · ")[0] for g in shown["grid"]] == [f"Board {n}" for n in range(1, 7)]
    for g in shown["grid"]:
        assert "present on" in g["head"] and "NOT PRESENT" not in g["head"] and "STALE" not in g["head"], g["head"]
        assert g["stale"] == "0"
        assert len(g["joints"]) == 3 and all(len(row) == 9 for row in g["joints"])
        assert [row[0] for row in g["joints"]] == list(ids.JOINT_LETTERS), g["joints"]
        assert all(row[2] != "—" and row[3] != "—" and row[4] != "—" for row in g["joints"]), g["joints"]  # hall, duty, mA


def test_b_after_a_stop_confirmed_off(tmp_path: Path) -> None:
    with bench(tmp_path / "log", "six") as b:
        commanders, owner = commanders_for(b)
        start_zero_hold(b, owner)
        time.sleep(0.3)
        assert b.owner.stop(owner, reason="STOP", arrival=time.monotonic()).result(timeout=1.0).ok
        wait_for(lambda: b.confirmed() == "confirmed", 3.0)
        wire = real_state(b, commanders, owner)
    shown = render(tmp_path, wire)
    assert "Mode: stopped" in shown["ctlMode"]
    assert "STOPPED" in shown["ctlLatch"] and "STOP" in shown["ctlLatch"].split("STOPPED")[1]
    assert "CONFIRMED OFF" in shown["ctlOff"] and "NOT" not in shown["ctlOff"]
    assert shown["ctlCutPowerHidden"] is True
    assert shown["applyDisabled"] is False
    assert "OWNS" not in shown["ctlYou"]
    assert "Routine: none" in shown["ctlRoutine"]


def test_c_a_board_frozen_under_a_routine_is_not_confirmed_off(tmp_path: Path) -> None:
    with bench(tmp_path / "log", "six") as b:
        commanders, owner = commanders_for(b)
        start_zero_hold(b, owner)
        time.sleep(0.3)
        b.rig.boards.freeze(3)
        wait_for(lambda: b.mode() == "stopped", 1.0)
        wait_for(lambda: b.confirmed() == "not_confirmed", 3.0)
        wait_for(lambda: robot_state(b.sdk)["boards"][2]["stale"], 1.0)
        wire = real_state(b, commanders, owner)
    shown = render(tmp_path, wire)
    assert "Mode: stopped" in shown["ctlMode"]
    assert "NOT CONFIRMED OFF" in shown["ctlOff"]
    assert shown["ctlCutPowerHidden"] is False
    assert "CUT MAIN POWER" in shown["ctlCutPower"] and "leg 3:" in shown["ctlCutPower"]
    assert "leg 1:" not in shown["ctlCutPower"] and "leg 6:" not in shown["ctlCutPower"]
    stale = [g for g in shown["grid"] if g["stale"] == "1"]
    assert [g["head"].split(" · ")[0] for g in stale] == ["Board 3"]
    assert "STALE" in stale[0]["head"]
    assert all("STALE" not in g["head"] for g in shown["grid"] if g["stale"] == "0")
    assert shown["applyDisabled"] is False
