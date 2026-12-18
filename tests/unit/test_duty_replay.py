# SPDX-License-Identifier: BSD-3-Clause
"""The duty replay harness (P6a2 PR B, ``crab_hex_omni_task/experiments/tools/duty_replay.py``).

Known answer: a run log written by the duty law itself at its prior centre (``--make-synthetic --board law``) replays
to the logged counts and current readings at the band's centre, through the run-log path and the ``candump -L`` path.
CPU only; no CAN interface is opened (the harness reads files); matplotlib is optional (no PNG without it).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cantools")

REPO = Path(__file__).resolve().parents[2]
TOOL = (REPO / "parkour" / "parkour_tasks" / "parkour_tasks" / "crab_hex_omni_task" / "experiments" / "tools"
        / "duty_replay.py")


def _tool():
    name = "duty_replay__test"
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, TOOL)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ pure helpers
def test_pulses_split_on_zero_change_and_gap():
    dr = _tool()
    duty = [(0.00, 0.0), (0.02, 0.3), (0.04, 0.3), (0.06, 0.3), (0.08, 0.0), (0.10, -0.2), (0.12, -0.2),
            (0.14, 0.5), (0.16, 0.5), (0.60, 0.5)]
    assert dr.pulses(duty) == [(0.02, 0.06, 0.3), (0.10, 0.12, -0.2), (0.14, 0.16, 0.5), (0.60, 0.60, 0.5)]


def test_where_it_sits():
    dr = _tool()
    assert dr.where_it_sits(1, 2, 5, 9) == "1: below the slow corner (2)"
    assert dr.where_it_sits(3, 2, 5, 9) == "3: between the slow corner (2) and the centre (5)"
    assert dr.where_it_sits(6, 2, 5, 9) == "6: between the centre (5) and the fast corner (9)"
    assert dr.where_it_sits(10, 2, 5, 9) == "10: above the fast corner (9)"
    # review round 1, D8: a centre that predicts no motion says so (the 12-17 yaw log at 100 mV)
    assert dr.where_it_sits(8, 0, 0, 60.41) == \
        "8: between the centre (0, predicts no motion) and the fast corner (60.41)"


def test_portable_paths():
    dr = _tool()
    assert dr.portable(dr.REPO / "firmware" / "x.log") == "firmware/x.log"
    assert dr.portable("/somewhere/else/capture.candump") == "capture.candump"


def test_observed_sign_follows_the_count_against_the_duty():
    dr = _tool()
    duty = [(0.0, 0.0), (1.0, 0.2), (2.0, 0.0), (3.0, -0.2), (4.0, 0.0)]
    # each count change is put on the duty in force at its start
    up = {"duty": duty, "count": [(1.0, 0), (1.5, 2), (2.0, 5), (3.0, 5), (3.5, 3), (4.0, 1)]}
    down = {"duty": duty, "count": [(t, -c) for t, c in up["count"]]}
    still = {"duty": duty, "count": [(0.5, 3), (1.5, 3), (4.5, 3)]}
    assert dr.observed_sign(up) == 1 and dr.observed_sign(down) == -1 and dr.observed_sign(still) == 0


def test_corner_params_move_only_the_speed_parameters():
    dr = _tool()
    da = dr._load("duty_actuator__replay", dr.DUTY_PY)
    pri = da.motor_priors("yh8", "knee")
    centre, slow, fast = (dr.corner_params(da, pri, c) for c in ("centre", "slow", "fast"))
    assert slow["v_max"] == pri["v_max"][1] and fast["v_max"] == pri["v_max"][2]
    assert slow["t_brk"] == pri["t_brk"][2] and fast["t_brk"] == pri["t_brk"][1]
    assert slow["tau_coast"] == pri["tau_coast"][1] and fast["tau_coast"] == pri["tau_coast"][2]
    for name in ("f_stall", "k_f", "f_hold", "creep", "read_scale"):
        assert slow[name] == centre[name] == fast[name] == pri[name][0]


def test_the_harness_opens_no_bus():
    src = TOOL.read_text()
    for needle in ("import can", "from can", "can.Bus", "can.interface", "socket", "serial"):
        assert needle not in src, needle


# ------------------------------------------------------------------------------------------------ known answer
@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("duty_replay")
    log = root / "law_log"
    manifest = _tool().make_synthetic(str(log), board="law")
    return root, log, manifest


def _replay(root, name, *args):
    dr = _tool()
    out = root / "out"
    assert dr.main([*args, "--name", name, "--out", str(out)]) == 0
    return json.loads((out / f"{name}.json").read_text())


def _check_known_answer(summary, n_pulses):
    assert summary["sign"]["observed"] == 1 and summary["sign"]["used"] == 1
    assert all(p["sign_agrees"] is True for p in summary["pulses"])
    assert all(run["moves"] and run["note"] is None for run in summary["runs"].values())
    assert summary["board"]["vref_mv"] == pytest.approx(3000.0, abs=1.0)
    assert summary["board"]["vref_source"].startswith("STATUS")
    assert len(summary["pulses"]) == n_pulses
    for p in summary["pulses"]:
        assert p["logged_counts"] != 0
        # the logged counts are rounded to whole counts each 1 ms; the model's are not
        assert p["model_counts_centre"] == pytest.approx(p["logged_counts"], abs=1.0), p
        assert abs(p["model_counts_slow"]) < abs(p["model_counts_centre"]) < abs(p["model_counts_fast"]), p
        assert p["model_mean_reading_ma_centre"] == pytest.approx(p["logged_mean_reading_ma"], abs=2.0), p
        assert p["model_mean_reading_ma_read_lo"] < p["model_mean_reading_ma_centre"] < \
            p["model_mean_reading_ma_read_hi"], p


def test_the_law_board_log_replays_to_itself_on_the_pot_from_a_run_log(synthetic):
    root, log, _ = synthetic
    s = _replay(root, "hip", "--run-log", str(log), "--joint", "1.2", "--role", "hip", "--motor", "sla08",
                "--feedback", "pot", "--calibration", str(log / "calibration.json"), "--cal-type", "sla08")
    _check_known_answer(s, 2)
    assert s["input"]["kind"] == "run log" and s["input"]["run_log_kind"].startswith("synthetic")
    assert s["input"]["counts_per_unit"] == pytest.approx(16500.0)
    assert [p["duty"] for p in s["pulses"]] == [0.5, -0.8]
    assert s["command"].startswith("python parkour/") and "--run-log" in s["command"]
    # no machine's absolute path in the result (review round 1, D8): files outside the repo by name
    text = (root / "out" / "hip.json").read_text()
    assert str(root) not in text and s["input"]["path"] == "law_log"
    assert s["input"]["count_scale"].startswith("calibration.json types.sla08.counts_per_mm")


def test_the_law_board_log_replays_to_itself_on_the_hall_from_a_candump(synthetic):
    root, log, _ = synthetic
    # a candump -L capture is the run log's rows without the direction column
    rows = [line.rsplit(" ", 1)[0] for line in (log / "frames.log").read_text().splitlines() if line.strip()]
    capture = root / "capture.candump"
    capture.write_text("\n".join(rows) + "\n")
    s = _replay(root, "knee", "--candump", str(capture), "--joint", "1.3", "--role", "knee", "--motor", "yh8",
                "--feedback", "hall", "--counts-per-mm", "5.33")
    _check_known_answer(s, 2)
    assert s["input"]["kind"] == "candump -L"
    assert [p["duty"] for p in s["pulses"]] == [-0.6, 0.3]
    assert s["input"]["count_scale"].endswith("unverified (no calibration file)")


def test_a_reversed_count_is_seen_and_drawn_in_the_log_convention(synthetic):
    root, log, _ = synthetic
    s = _replay(root, "hip_flip", "--run-log", str(log), "--joint", "1.2", "--role", "hip", "--motor", "sla08",
                "--feedback", "pot", "--counts-per-mm", "16.5", "--count-sign", "-1", "--until", "1002.5")
    (p,) = s["pulses"]
    assert s["sign"]["observed"] == 1 and s["sign"]["used"] == -1
    assert p["logged_counts"] > 0 and p["model_counts_centre"] == pytest.approx(-p["logged_counts"], abs=1.0)
    assert p["sign_agrees"] is False and "AGAINST the model's sign" in p["counts_sits"]


def test_the_sign_is_never_taken_from_the_log(synthetic, monkeypatch):
    """Review round 1, D8: the model's counts were drawn in the log's observed convention, so a log running against
    the duty agreed in sign by construction. A count that runs against the duty now shows as a disagreement."""
    root, log, _ = synthetic
    dr = _tool()
    series = dr.joint_series

    def reversed_counts(*a, **kw):
        out = series(*a, **kw)
        out["count"] = [(t, -c) for t, c in out["count"]]
        return out

    monkeypatch.setattr(dr, "joint_series", reversed_counts)
    s = _replay(root, "hip_reversed", "--run-log", str(log), "--joint", "1.2", "--role", "hip", "--motor", "sla08",
                "--feedback", "pot", "--counts-per-mm", "16.5")
    assert s["sign"]["observed"] == -1 and s["sign"]["used"] == 1
    for p in s["pulses"]:
        assert p["sign_agrees"] is False and "AGAINST the model's sign" in p["counts_sits"]
        assert p["model_counts_centre"] == pytest.approx(-p["logged_counts"], abs=1.0)
