"""The duty actuator (P6a2 PR B, 2026-12-18), on CPU: ``crab_hex_forward_task/mdp/duty_actuator.py``, its guarded hooks
in ``parkour_actions.py``, and the action-mode knob (``crab_hex_omni_task/config/crab_hex/action_mode_knobs.py``).

Pinned:

* the module is pure (torch / math / hashlib) and its priors are the documented ones (datasheet ratios, the VREF limit
  from the VREF of record, the dead band from the motor's own constants, every centre inside its band, every entry
  sourced);
* the law's limits and edge cases: the dead band, no-load speed linear in duty above it, speed falling linearly with
  opposing load on the motor's line and stalling at the current limit's force (a rated point under the cap stays on
  the line), no speed-up from an assisting load, the hold and the creep (or none; a driven motor adds only its push),
  breakaway (wake + start delay + ramp; keyed to the drive, not the duty's sign), the same-direction restart, the
  reversal, the coast, the watchdog, the travel-limit refusal, the duty's wire steps;
* the current (idle part + load part, capped) and the board's reading (scale, 12-bit ADC, the firmware's integer IIR
  re-implemented here from ``board_pins_stm32.c``, STATUS mA);
* the rod-force twin equals ``sh_kin.rod_forces`` on both leg geometries (child processes: the plant variables never
  touch this one);
* the long arc: its half width, the hip gain's sign on either side, the long-arc twin;
* the action term's duty object: the command delay (rounded to the substep), the caps, the channel map (no knee sign
  on duty), the window clamp and limits, the loads from the applied torques, the load fed back through a joint PD
  settling (no substep flip, the creep law at duty 0), the off-arc latch and the reset onto the arc; the private RNG;
* the build refusals; the hot-path hooks are guards / guarded blocks only, and unarmed is bitwise today's path;
* the knob: parser, default off (writes nothing), duty arms the attribute and the termination; the omni_knobs wiring
  and the driver whitelist.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "tests" / "unit"
TASKS = REPO / "parkour" / "parkour_tasks" / "parkour_tasks"
FWD_MDP = TASKS / "crab_hex_forward_task" / "mdp"
OMNI = TASKS / "crab_hex_omni_task"
DUTY_PY = FWD_MDP / "duty_actuator.py"
ACTIONS_PY = FWD_MDP / "parkour_actions.py"
DIMS_PY = FWD_MDP / "crab_hex_dimensions.py"
KNOBS_PY = OMNI / "config" / "crab_hex" / "action_mode_knobs.py"
OMNI_KNOBS_PY = OMNI / "config" / "crab_hex" / "omni_knobs.py"
SH_KIN = OMNI / "experiments" / "2026-10-13_stand_height" / "scripts" / "sh_kin.py"
RUN_CANDIDATES_PY = OMNI / "experiments" / "tools" / "run_candidates.py"


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


da = _load(DUTY_PY, "duty_actuator__duty_test")
amk = _load(KNOBS_PY, "action_mode_knobs__duty_test")
mkt = _load(TESTS / "test_crab_hex_omni_motion_knobs.py", "test_crab_hex_omni_motion_knobs__duty_test")
dsk = _load(TESTS / "test_dr_stress_knobs.py", "test_dr_stress_knobs__duty_test")
linkage = mkt.linkage
dims = linkage.dims
DT = 0.001


# =============================================================================== A. pure module, priors
def test_the_module_imports_only_torch_math_hashlib():
    tops = set()
    for node in ast.parse(DUTY_PY.read_text()).body:
        if isinstance(node, ast.Import):
            tops |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            tops.add(node.module.split(".")[0])
    assert tops == {"__future__", "hashlib", "math", "torch"}
    assert da.DUTY_ACTUATOR_ATTR == amk.DUTY_ACTUATOR_ATTR == "duty_actuator"


def test_firmware_constants():
    assert da.WAKE_S == 0.004 and da.WATCHDOG_S == 0.25 and da.DUTY_LSB == 0.001 and da.IPROPI_SHIFT == 3
    assert da.MA_NUM * 4095 // da.MA_DEN == 10885                                   # full scale, as the C comment says
    assert round(da.vref_mv_from_dac(125)) == 100                                   # the yaw capture's DAC code
    cal = _load(REPO / "firmware" / "stm" / "calibration_file.py", "calibration_file__duty_test")
    for mv in (100, 500, 1500, 3000):
        assert abs(da.vref_mv_from_dac(cal.vref_dac_code(mv)) - mv) < 1.0


def test_motor_priors_follow_the_labels():
    p = da.motor_priors("sla08", "hip")
    # SLA08-24-100-200-450: 200 N at 100 mm/s, 10 A max; no-load speed and stall force unknown above them, drawn wide
    assert p["v_max"][1] == pytest.approx(0.100) and p["v_max"][2] >= 0.2
    # the robot rose from its belly on these hips: the stall force sits above the six-foot stance rod force;
    # provisional (a measurement is pending), one named entry to recentre
    assert p["f_stall"][1] >= 425.0 and p["f_stall"][0] > 460.0 and p["f_stall"][2] >= 3000.0
    assert p["f_stall"][:3] == da.STALL_FORCE["sla08"][:3] and "measurement pending (Denny" in p["f_stall"][3]
    for motor in ("sla08", "yh8", "z5d120"):
        assert da.motor_priors(motor, "hip")["f_stall"][:3] == da.STALL_FORCE[motor][:3]
    v_max, fs = p["v_max"][0], p["f_stall"][0]
    assert v_max * (1.0 - 200.0 / fs) == pytest.approx(0.100)                     # the centre line: the label's point
    assert p["i_lim"][0] == 10.0
    assert p["k_f"][0] * (p["i_lim"][0] - p["i_idle"][0]) == pytest.approx(fs)    # 10 A taken as the stall current
    # holding at duty 0: centred above the six-foot static stance load (425-460 N), a tail to 0 (it may creep)
    assert p["f_hold"][0] > 460.0 and p["f_hold"][1] == 0.0 and p["creep"][2] > 0.0 and p["creep_p"][0] > 0.0
    # the old 2000 N variant's figures are gone
    assert p["i_idle"][0] != 1.8 and p["v_max"][0] != pytest.approx(0.035)
    k_f, i0 = p["k_f"][0], p["i_idle"][0]
    assert p["dead_band"][0] == pytest.approx(k_f * i0 / (fs + k_f * i0))
    # v0.3 has no PWM ramp: the hip's breakaway centres on the knees' figure, the old fw3 boards' 0.23 s its top
    assert p["t_brk"][:3] == (0.04, 0.0, 0.23)
    # YH8-523D: 40 mm/s at 500 N on the line; the current limit from the VREF of record (1000-3000 mV), not the
    # label's 80 W / 24 V, which put the rated point at stall (review round 1, D3)
    y = da.motor_priors("yh8", "knee")
    assert y["v_max"][1] == pytest.approx(0.040) and y["v_max"][0] == pytest.approx(0.040 * 38.0 / 33.0)
    assert y["i_lim"][:3] == pytest.approx((6.6, 3.3, 9.9))
    assert y["k_f"][0] * (y["i_lim"][0] - y["i_idle"][0]) > 2.0 * 500.0               # the rated load under the cap
    assert y["k_f"][0] * (80.0 / 24.0 - y["i_idle"][0]) == pytest.approx(500.0)       # k_f: the label's 80 W point
    assert y["v_max"][0] * (1.0 - 500.0 / y["f_stall"][0]) == pytest.approx(0.040)
    assert y["f_hold"][0] == 4500.0 and y["t_brk"][0] == 0.04
    # Z5D120: 7.0 A continuous; 30 rpm and 20 N.m at the cam
    z = da.motor_priors("z5d120", "yaw")
    assert z["f_hold"][0] == da.NO_CREEP_HOLD and z["creep"][:3] == (0.0, 0.0, 0.0) and z["creep_p"][0] == 0.0
    assert z["i_lim"][0] == 7.0 and z["v_max"][0] == pytest.approx(1.2 * math.pi)
    assert z["k_f"][0] * (z["i_lim"][0] - z["i_idle"][0]) == pytest.approx(20.0)
    for pri in (p, y, z):
        assert set(pri) == set(da.LAW_PARAMS) | {"creep_p"}
        for name, (centre, lo, hi, src) in pri.items():
            assert isinstance(src, str) and src, name
            if name != "creep_p":
                assert lo <= centre <= hi, name
        assert 0.0 <= pri["creep_p"][0] <= 1.0
    assert p["dead_band"][2] >= 0.12                                                 # the yaw test's ~0.12 is inside
    for name, (centre, lo, hi, src) in da.ENV_PRIORS.items():
        assert lo <= centre <= hi and src, name
    assert da.ENV_PRIORS["delay_s"][2] < 0.02                                       # under one policy step


def test_the_yaw_label_and_the_repo_cam_figure_agree():
    dims = _load(DIMS_PY, "crab_hex_dimensions__duty_test")
    assert dims.YAW_MOTOR["speed_rpm"] == da.YAW_CAM_RATED["speed_rpm"]
    assert dims.YAW_MOTOR["torque_nm"] == da.YAW_CAM_RATED["torque_nm"]
    # 120 W at 3000 rpm through the 30S head's 100:1 is 38 N.m before its losses: 20 N.m is under it
    assert da.YAW_CAM_RATED["torque_nm"] < 120.0 / (3000.0 * 2.0 * math.pi / 60.0) * 100.0


@pytest.mark.parametrize("name, motor", [("sla08", "sla08"), ("sla08_on_hw", "sla08"), ("yh8_500", "yh8")])
def test_law_priors_pick_the_hip_motor_and_ignore_the_legacy_constants(name, motor):
    fake = SimpleNamespace(HIP_ACTUATOR_NAME=name, HIP_ACTUATOR={"force_n": 2000.0, "speed_loaded_m_s": 0.028},
                           KNEE_ACTUATOR={"force_n": 1.0, "speed_loaded_m_s": 1.0},
                           YAW_MOTOR={"speed_rpm": 1.0, "torque_nm": 1.0})
    pri = da.law_priors(fake)
    assert pri["hip"]["v_max"] == da.MOTOR_PRIORS[motor]["v_max"]
    assert pri["hip"]["f_hold"] == da.MOTOR_PRIORS[motor]["f_hold"]
    assert pri["hip"]["t_brk"] == da.ROLE_PRIORS["hip"]["t_brk"]
    assert pri["knee"]["v_max"] == da.MOTOR_PRIORS["yh8"]["v_max"]
    assert pri["yaw"]["v_max"][0] == pytest.approx(1.2 * math.pi)                   # the label's, not the fake dims'


def test_triangular_bounds_and_mode():
    u = torch.linspace(0, 1, 10001)
    x = da.triangular(u, 1.0, 1.5, 4.0)
    assert float(x.min()) == pytest.approx(1.0) and float(x.max()) == pytest.approx(4.0)
    assert bool((x[1:] >= x[:-1]).all())
    assert float(da.triangular(torch.tensor([1.0 / 6.0]), 1.0, 1.5, 4.0)) == pytest.approx(1.5, abs=1e-6)
    assert bool((da.triangular(u, 2.0, 2.0, 2.0) == 2.0).all())
    assert float(da.triangular(torch.tensor([0.999]), 0.7, 1.0, 1.0)) <= 1.0


# =============================================================================== B. the law
BASE = {"v_max": 0.04, "dead_band": 0.1, "f_stall": 4000.0, "k_f": 100.0, "i_idle": 0.5, "i_lim": 10.5,
        "f_hold": 3000.0, "creep": 1e-6, "t_brk": 0.0, "t_ramp": 0.0, "tau_coast": 0.02, "read_scale": 1.0}


def _law(n=1, j=1, travel_limits=True, **kw):
    params = {k: torch.full((n, j), float(kw.get(k, v))) for k, v in BASE.items()}
    return da.DutyLaw(params, travel_limits=travel_limits)


def _run(law, duty, t, force=None, **kw):
    """Command ``duty`` once and step ``t`` seconds at 1 ms; returns (x, speeds)."""
    if duty is not None:
        law.command(torch.as_tensor(duty, dtype=torch.float32).reshape(law.shape))
    x, speeds = 0.0, []
    for _ in range(int(round(t / DT))):
        x += float(law.step(DT, force=force, **kw).sum())
        speeds.append(float(law.speed.sum()))
    return x, speeds


def _settled_speed(law, duty, force=None):
    _, s = _run(law, duty, 0.05, force=force)
    return s[-1]


def test_inside_the_dead_band_nothing_moves_and_the_current_rises_to_idle():
    law = _law()
    x, _ = _run(law, 0.1, 0.1)
    assert x == 0.0 and float(law.v) == 0.0
    assert float(law.current) == pytest.approx(0.5, rel=1e-5)                       # |d| = d0: I_idle
    law2 = _law()
    _run(law2, 0.05, 0.05)
    assert float(law2.current) == pytest.approx(0.25, rel=1e-5)                     # half the dead band: half idle


@pytest.mark.parametrize("duty", [0.2, 0.4, 0.55, 0.8, 1.0, -0.3, -1.0])
def test_no_load_speed_is_linear_in_duty_above_the_dead_band(duty):
    want = math.copysign((abs(duty) - 0.1) / 0.9 * 0.04, duty)
    assert _settled_speed(_law(), duty) == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("frac", [0.0, 0.25, 0.5, 0.9, 0.999, 1.0, 1.5])
def test_speed_falls_on_the_line_and_stalls_at_the_current_limit(frac):
    duty = 0.55                                                                     # share 0.5: the line ends at 2000 N
    f_s, f_lim = 0.5 * 4000.0, 100.0 * (10.5 - 0.5)
    assert f_lim == 1000.0                                                          # the current limit binds first
    f = frac * f_lim
    want = 0.5 * 0.04 * (1.0 - f / f_s) if f < f_lim else 0.0                      # on the line, then stalled
    v = _settled_speed(_law(), duty, force=torch.tensor([[f]]))
    assert v == pytest.approx(want, rel=1e-5, abs=1e-9)
    v_neg = _settled_speed(_law(), -duty, force=torch.tensor([[-f]]))              # retracting against a pull
    assert v_neg == pytest.approx(-want, rel=1e-5, abs=1e-9)


@pytest.mark.parametrize("motor, load, want", [("yh8", 500.0, 0.040), ("yh8", 250.0, None), ("sla08", 200.0, 0.100),
                                               ("sla08", 731.0, None)])
def test_a_rated_point_under_the_current_limit_lies_on_the_line(motor, load, want):
    """Review round 1, D3: the YH8's label point (40 mm/s at 500 N) at the centre, full duty; the old cap at the
    label's 80 W / 24 V put it at stall (0 mm/s), and tilted the line below it (23 mm/s at 250 N)."""
    pri = da.motor_priors(motor, "hip")
    law = da.DutyLaw(da.centre_params(pri, (1, 1)))
    v = _run(law, 1.0, 0.2, force=torch.tensor([[load]]))[1][-1]                   # past the breakaway and ramp
    line = pri["v_max"][0] * (1.0 - load / pri["f_stall"][0])
    assert v == pytest.approx(line, rel=1e-4)
    if want is not None:
        assert v == pytest.approx(want, rel=1e-4)


def test_the_stall_force_is_the_smaller_of_the_duty_share_and_the_current_limit():
    # small duty: the share binds (share 0.1 -> 400 N < 1000 N)
    duty = 0.1 + 0.9 * 0.1
    assert _settled_speed(_law(), duty, force=torch.tensor([[399.0]])) > 0
    assert _settled_speed(_law(), duty, force=torch.tensor([[401.0]])) == 0.0
    # a lower current limit binds below the share: k_f (I_lim - I_idle) = 100 * 2 = 200 N
    assert _settled_speed(_law(i_lim=2.5), 1.0, force=torch.tensor([[199.0]])) > 0
    assert _settled_speed(_law(i_lim=2.5), 1.0, force=torch.tensor([[201.0]])) == 0.0
    # a limit below the idle current: nothing moves, the current sits at the limit
    law = _law(i_lim=0.4)
    assert _settled_speed(law, 1.0) == 0.0 and float(law.current) == pytest.approx(0.4)


def test_an_assisting_load_does_not_speed_it_up():
    free = _settled_speed(_law(), 0.55)
    assert _settled_speed(_law(), 0.55, force=torch.tensor([[-5000.0]])) == pytest.approx(free)
    assert _settled_speed(_law(), -0.55, force=torch.tensor([[5000.0]])) == pytest.approx(-free)


@pytest.mark.parametrize("f", [2999.0, -2999.0, 3000.0])
def test_at_duty_zero_the_screw_holds_up_to_the_hold_force(f):
    law = _law()
    x, _ = _run(law, 0.0, 0.2, force=torch.tensor([[f]]))
    assert x == 0.0


@pytest.mark.parametrize("f", [3500.0, -4000.0])
def test_past_the_hold_the_rod_creeps_back_or_never_does(f):
    law = _law()
    x, s = _run(law, 0.0, 0.1, force=torch.tensor([[f]]))
    want = -math.copysign(1e-6 * (abs(f) - 3000.0), f)
    assert s[-1] == pytest.approx(want, rel=1e-5) and x == pytest.approx(want * 0.1, rel=1e-4)
    never = _law(creep=0.0)
    assert _run(never, 0.0, 0.1, force=torch.tensor([[f]]))[0] == 0.0
    # a driven, stalled motor adds its push to the hold (share 1/9 of 4000 N here), no more
    driven = _law()
    _, sd = _run(driven, math.copysign(0.2, f), 0.1, force=torch.tensor([[f]]))
    assert sd[-1] == pytest.approx(-math.copysign(1e-6 * (abs(f) - 3000.0 - 4000.0 / 9.0), f), rel=1e-4)
    assert _run(_law(), math.copysign(0.4, f), 0.1, force=torch.tensor([[f]]))[0] == 0.0   # push 1333 N: holds


@pytest.mark.parametrize("duty", [0.001, 0.05, 0.1, -0.05])
def test_a_duty_inside_the_dead_band_holds_what_duty_0_does(duty):
    """Review round 1, D4: the old law held any load at any nonzero duty (a driven motor never crept)."""
    for f in (3500.0, -4000.0):
        x0, s0 = _run(_law(), 0.0, 0.1, force=torch.tensor([[f]]))
        x, s = _run(_law(), duty, 0.1, force=torch.tensor([[f]]))
        assert s0[-1] != 0.0 and s[-1] == pytest.approx(s0[-1], rel=1e-6) and x == pytest.approx(x0, rel=1e-4)


def test_breakaway_wake_then_start_delay_then_a_linear_ramp():
    law = _law(t_brk=0.03, t_ramp=0.02)
    _, s = _run(law, 1.0, 0.1)
    t_still = da.WAKE_S + 0.03
    n_still = int(round(t_still / DT))
    assert all(v == 0.0 for v in s[:n_still])
    ramp = s[n_still:n_still + 20]                                                  # each step's mean speed
    assert ramp[0] == pytest.approx(0.04 * 0.5 / 20, rel=1e-4) and ramp[9] == pytest.approx(0.04 * 9.5 / 20, rel=1e-4)
    assert s[-1] == pytest.approx(0.04, rel=1e-5)
    # the current through the breakaway is the stall current, 0 while the driver wakes
    law2 = _law(t_brk=0.03, t_ramp=0.02)
    _run(law2, 1.0, 0.002)
    assert float(law2.current) == 0.0
    _run(law2, None, 0.01)
    assert float(law2.current) == pytest.approx(10.5)                                # min(I_lim, 0.5 + 4000/100)


def test_a_same_direction_restart_while_coasting_has_no_wake_and_no_breakaway():
    law = _law(t_brk=0.03, t_ramp=0.02)
    _run(law, 1.0, 0.1)
    _run(law, 0.0, 0.002)                                                           # coasting, still moving
    assert float(law.v) > 0
    _, s = _run(law, 1.0, 0.001)
    assert s[0] == pytest.approx(0.04)
    # from rest in the same direction: no wake (the driver stays awake in brake), but the breakaway
    law2 = _law(t_brk=0.03, t_ramp=0.0)
    _run(law2, 1.0, 0.1)
    _run(law2, 0.0, 1.0)
    assert float(law2.v) == 0.0
    _, s2 = _run(law2, 1.0, 0.04)
    first = next(i for i, v in enumerate(s2) if v > 0)
    assert first == int(round(0.03 / DT))


def test_a_reversal_stops_the_rod_then_wakes_and_breaks_away():
    law = _law(t_brk=0.01, t_ramp=0.0)
    _run(law, 1.0, 0.1)
    _, s = _run(law, -1.0, 0.05)
    n = int(round((da.WAKE_S + 0.01) / DT))
    assert all(v == 0.0 for v in s[:n]) and s[n] == pytest.approx(-0.04)


def test_breakaway_and_reversal_follow_the_drive_not_the_duty_sign():
    """Review round 1, D5: the old law keyed the start, the reversal stop and the breakaway to the duty's sign, so a
    duty inside the dead band could skip a breakaway or stop a moving rod."""
    # a duty inside the dead band before a drive does not skip the drive's breakaway
    # (the dead-band duty woke the driver in that direction, so only the wake is skipped)
    plain, primed = _law(t_brk=0.05), _law(t_brk=0.05)
    _, s_plain = _run(plain, 0.5, 0.3)
    _run(primed, 0.001, 0.02)
    _, s_primed = _run(primed, 0.5, 0.3)
    first = [next(i for i, v in enumerate(s) if v > 0) for s in (s_plain, s_primed)]
    assert first == [int(round((da.WAKE_S + 0.05) / DT)), int(round(0.05 / DT))]
    # a reverse duty inside the dead band coasts the rod (as duty 0), it does not stop it
    law, ref = _law(), _law()
    _run(law, 1.0, 0.1)
    _run(ref, 1.0, 0.1)
    x_rev, _ = _run(law, -0.05, 0.01)
    x_off, _ = _run(ref, 0.0, 0.01)
    assert x_rev == pytest.approx(x_off, rel=1e-6) and x_rev > 0.0 and float(law.v) == pytest.approx(float(ref.v))
    # +0.5 with a one-step -0.05 every 160 ms (20 ms policy steps), breakaway 0.1 s: once moving, the rod keeps going
    # (the old law stopped it at each -0.05 and waited out a new breakaway: under a quarter of the travel)
    def pattern(step):
        return -0.05 if step % 8 == 7 else 0.5
    law = _law(t_brk=0.1)
    x = 0.0
    for step in range(100):                                                         # 2 s
        x += _run(law, pattern(step), 0.02)[0]
    steady = (0.5 - 0.1) / 0.9 * 0.04 * 2.0
    assert x > 0.75 * steady


def test_the_coast_decays_exponentially():
    law = _law(tau_coast=0.02)
    _run(law, 1.0, 0.1)
    x, s = _run(law, 0.0, 0.03)
    assert x == pytest.approx(0.04 * 0.02 * (1 - math.exp(-0.03 / 0.02)), rel=1e-4)
    assert float(law.v) == pytest.approx(0.04 * math.exp(-0.03 / 0.02), rel=1e-4)
    _run(law, None, 0.5)
    assert float(law.v) == 0.0                                                     # stops below 1e-3 of v_max


def test_the_watchdog_zeroes_the_duty_after_250_ms_until_the_next_set_duty():
    law = _law(tau_coast=0.001)
    law.command(torch.tensor([[1.0]]))
    for i in range(300):
        law.step(DT)
        if i == 248:
            assert float(law.cmd) == 1.0 and not bool(law.timed_out)
    assert float(law.cmd) == 0.0 and bool(law.timed_out) and float(law.v) == 0.0
    law.command(torch.tensor([[0.5]]))
    assert not bool(law.timed_out)
    law.step(DT)
    assert float(law.cmd) == 0.5


def test_duty_into_a_travel_limit_is_refused_and_out_of_it_is_not():
    up = torch.tensor([[True]])
    assert _settled_speed(_law(), 0.0) == 0.0
    law = _law()
    _run(law, 1.0, 0.05, at_upper=up)
    assert float(law.v) == 0.0 and float(law.applied) == 0.0 and float(law.current) == 0.0
    law = _law()
    _, s = _run(law, -1.0, 0.05, at_upper=up)
    assert s[-1] == pytest.approx(-0.04)
    law = _law()
    _, s = _run(law, -1.0, 0.05, at_lower=up)
    assert s[-1] == 0.0
    free = _law(travel_limits=False)                                                # the yaw: no limits
    _, s = _run(free, 1.0, 0.05, at_upper=up)
    assert s[-1] == pytest.approx(0.04)


def test_the_duty_goes_on_the_wire_in_0_001_steps_clamped_to_one():
    law = _law(n=1, j=4)
    law.command(torch.tensor([[1.7, -3.0, 0.12345, -0.0004]]))
    assert law.cmd.reshape(-1).tolist() == pytest.approx([1.0, -1.0, 0.123, 0.0], abs=1e-7)


def test_the_current_is_idle_plus_load_capped_at_the_limit():
    law = _law()
    _run(law, 1.0, 0.05, force=torch.tensor([[300.0]]))
    assert float(law.current) == pytest.approx(0.5 + 300.0 / 100.0)
    law = _law(i_lim=2.0)
    _run(law, 1.0, 0.05, force=torch.tensor([[300.0]]))
    assert float(law.current) == pytest.approx(2.0)
    law = _law()
    _run(law, 0.0, 0.05, force=torch.tensor([[300.0]]))
    assert float(law.current) == 0.0


def _fw_reading(currents_a, scale, shift=3):
    """``board_pins_stm32.c`` in plain ints: ADC = round(mA / 2.658..), acc seeded by the first sample, then
    ``acc += (x*256 - acc) / 2^shift`` (C truncation), ``filtered = (acc + 128) / 256``, mA by the integer formula."""
    acc, out = None, []
    for i in currents_a:
        adc = min(4095, max(0, round(i * 1000.0 * scale / da.MA_PER_ADC)))
        target = adc * 256
        if acc is None:
            acc = target
        else:
            diff = target - acc
            acc += int(diff / (1 << shift))
        filtered = (acc + 128) // 256
        out.append(filtered * 3300 * 1000000 // (4095 * 1430 * 212))
    return out


@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_the_board_reading_is_the_firmware_filter_on_the_scaled_current(scale):
    law = _law(read_scale=scale, t_brk=0.0)
    seq, readings, currents = [1.0] * 40 + [0.0] * 30, [], []
    for d in seq:
        law.command(torch.tensor([[d]]))
        law.step(DT, force=torch.tensor([[150.0]]))
        currents.append(float(law.current))
        readings.append(int(law.reading_ma))
    assert readings == _fw_reading(currents, scale)
    assert max(readings) == pytest.approx(scale * 2000.0, rel=0.01)               # (0.5 + 150/100) A x scale
    sat = _law(read_scale=3.0)
    _run(sat, 1.0, 0.1, force=torch.tensor([[900.0]]))
    assert int(sat.reading_ma) == 10885                                            # the 12-bit ADC's full scale


def test_one_5_ms_step_moves_as_five_1_ms_steps_at_steady_speed():
    a, b = _law(), _law()
    _run(a, 0.7, 0.1)
    _run(b, 0.7, 0.1)
    xa = sum(float(a.step(0.001)) for _ in range(5))
    xb = float(b.step(0.005))
    assert xa == pytest.approx(xb, rel=1e-5)


def test_reset_clears_only_the_masked_joints():
    law = _law(n=2, j=2)
    _run(law, torch.ones(2, 2), 0.1)
    law.reset(torch.tensor([[True], [False]]))
    assert law.v[0].abs().sum() == 0 and law.cmd[0].abs().sum() == 0
    assert bool((law.v[1] > 0).all()) and bool((law.cmd[1] == 1).all())


# =============================================================================== C. the rod-force twin
_TWIN_PROBE = r'''
import importlib.util, json, math, sys
fwd, sh_kin_path, duty_path = sys.argv[1:4]
sys.path.insert(0, fwd)
import numpy as np
import torch
import crab_hex_linkage as lk


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


K = load("_probe_sh_kin", sh_kin_path)
da = load("_probe_duty", duty_path)
gen = np.random.default_rng(7)
rows = []
for h in np.linspace(0.6, 1.1, 11):
    th, tk, ok = K.stance_angles(float(h))
    if not ok:
        continue
    for _ in range(8):
        a = float(th) + gen.uniform(-0.1, 0.1)
        b = float(tk) + gen.uniform(-0.1, 0.1)
        rows.append((a, b, gen.uniform(-400, 400), gen.uniform(-300, 300)))
th, tk, tau_h, tau_k = (np.array(c) for c in zip(*rows))
fh_ref, fk_ref = K.rod_forces(th, tk, tau_h, tau_k)
fh, fk = da.rod_forces(lk, *(torch.tensor(c, dtype=torch.float64) for c in (th, tk, tau_h, tau_k)))
rel = lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(1.0, np.abs(np.asarray(b)))))
print(json.dumps({"geom": lk.LEG_GEOMETRY, "mount": lk.DEFAULT_KNEE_MOUNT, "n": len(rows),
                  "err_h": rel(fh.numpy(), fh_ref), "err_k": rel(fk.numpy(), fk_ref),
                  "coupling_max": float(np.max(np.abs(lk.knee_hip_coupling(torch.tensor(th), torch.tensor(tk)).numpy()))),
                  "fh_span": [float(np.min(fh_ref)), float(np.max(fh_ref))]}))
'''

PLANTS = {
    "legacy": {},
    "hw_2026_11_24": {"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24",
                      "KRABBY_HIP_ACTUATOR": "yh8_500"},
}


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_the_rod_force_twin_equals_sh_kin(plant):
    env = {"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "", **PLANTS[plant]}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", _TWIN_PROBE, str(FWD_MDP), str(SH_KIN), str(DUTY_PY)],
                       capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    if plant != "legacy":
        assert out["geom"] == plant and out["mount"] == "femur" and out["coupling_max"] == 0.0
    else:
        assert out["coupling_max"] > 0.01                                            # the coupled hip-plate knee
    assert out["n"] >= 40
    assert out["err_h"] < 1e-6 and out["err_k"] < 1e-6, out


# =============================================================================== D. the long arc
K_YAW = float(dims.YAW_K)


def _hip(theta):
    return torch.atan2(K_YAW * torch.sin(theta), 1.0 + K_YAW * torch.cos(theta))


def test_the_long_arc_is_where_the_hip_gain_is_positive():
    half = da.arc_half_width(K_YAW)
    assert math.degrees(half) == pytest.approx(90.0 + dims.YAW_THROW_DEG)
    th = torch.linspace(-math.pi + 1e-3, math.pi - 1e-3, 20001, dtype=torch.float64)
    gain = (_hip(th + 1e-6) - _hip(th - 1e-6)) / 2e-6
    inside = th.abs() < half - 1e-3
    outside = th.abs() > half + 1e-3
    assert bool((gain[inside] > 0).all()) and bool((gain[outside] < 0).all())


def test_the_long_arc_twin_keeps_the_hip_angle_and_lies_on_the_arc():
    th = torch.linspace(-math.pi, math.pi, 721, dtype=torch.float64)
    twin = da.long_arc_twin(th, K_YAW)
    assert torch.allclose(_hip(twin), _hip(th), atol=1e-9)
    assert bool((twin.abs() <= da.arc_half_width(K_YAW) + 1e-9).all())
    on = th.abs() < da.arc_half_width(K_YAW) - 1e-6
    assert torch.allclose(twin[on], th[on], atol=1e-9)
    assert torch.allclose(da.wrap_pi(torch.tensor([3 * math.pi + 0.1, -0.2 - 4 * math.pi])),
                          torch.tensor([-math.pi + 0.1, -0.2]), atol=1e-5)


# =============================================================================== E. the action term's duty object
N, LEGS = 4, 6
CAM_JOINTS, HIP_JOINTS, KNEE_JOINTS = list(range(0, 6)), list(range(6, 12)), list(range(12, 18))


class _FakeAsset:
    def __init__(self, n=N):
        self.data = SimpleNamespace(joint_pos=torch.zeros(n, 18), joint_vel=torch.zeros(n, 18),
                                    applied_torque=torch.zeros(n, 18), default_joint_pos=torch.zeros(n, 18),
                                    joint_stiffness=torch.zeros(n, 18), joint_damping=torch.zeros(n, 18))
        self.writes = []

    def write_joint_state_to_sim(self, pos, vel, joint_ids=None, env_ids=None):
        self.writes.append((pos.clone(), vel.clone(), list(joint_ids), env_ids.clone()))
        self.data.joint_pos[env_ids[:, None], torch.tensor(joint_ids)[None, :]] = pos
        self.data.joint_vel[env_ids[:, None], torch.tensor(joint_ids)[None, :]] = vel


def _term(n=N):
    t = SimpleNamespace()
    t.num_envs, t.device = n, "cpu"
    t._asset = _FakeAsset(n)
    t._cam_shaft_joint_ids, t._pitch_joint_ids, t._knee_joint_ids = CAM_JOINTS, HIP_JOINTS, KNEE_JOINTS
    # action columns in an order unlike the joint ids, so a by-index slip shows
    t._cam_action_cols, t._pitch_action_cols, t._knee_action_cols = list(range(12, 18)), list(range(6)), list(range(6, 12))
    t._knee_sign = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]])
    t._action_history_buf = torch.zeros(n, 8, 18)
    mid_h = (linkage.HIP_LEN_MIN_M + linkage.HIP_LEN_MAX_M) / 2
    mid_k = (linkage.KNEE_LEN_MIN_M + linkage.KNEE_LEN_MAX_M) / 2
    t._hip_rod_len = torch.full((n, LEGS), mid_h)
    t._knee_rod_len = torch.full((n, LEGS), mid_k)
    return t


def _duty(n=N, seed=5, dt=0.005, **kw):
    return da.DutyActuator(n, "cpu", seed, linkage, dt, **kw)


def _centred(duty):
    """Every draw at its prior centre (for exact-answer tests)."""
    for typ in da.TYPES:
        for name in da.LAW_PARAMS:
            duty.laws[typ].p[name][:] = float(duty.priors[typ][name][0])
    duty.duty_cap[:] = 1.0
    duty.delay_s[:] = 0.0
    return duty


def test_the_command_lands_after_each_envs_delay_and_is_capped():
    t, d = _term(), _duty()
    d.reset(t, torch.arange(N))
    d.delay_s[:] = torch.tensor([0.0, 0.004, 0.005, 0.015])
    d.duty_cap[:] = torch.tensor([[1.0, 0.5, 0.8]]).expand(N, 3)
    act = torch.zeros(N, 18)
    act[:, 0:6] = 0.9                                                               # hips (cols 0-5)
    act[:, 6:12] = -0.9                                                             # knees
    act[:, 12:18] = 0.6                                                             # cams
    t._action_history_buf[:, -1] = act
    t._action_history_buf[:, -2] = 0.3                                              # the history delay is not read
    d.on_actions(t)
    landed = []
    for k in range(4):
        d.begin_substep(t)
        landed.append(d.laws["hip"].cmd[:, 0].tolist())
    assert landed[0] == pytest.approx([0.9, 0.0, 0.0, 0.0])
    assert landed[1] == pytest.approx([0.9, 0.9, 0.9, 0.0])
    assert landed[3] == pytest.approx([0.9, 0.9, 0.9, 0.9])
    assert d.laws["knee"].cmd[0].tolist() == pytest.approx([-0.5] * 6)              # capped, and no knee sign on duty
    assert d.laws["yaw"].cmd[0].tolist() == pytest.approx([0.6] * 6)
    assert bool(d.delivered.all())


def test_the_realized_delay_is_the_draw_rounded_to_the_substep():
    """Review round 1, D9: rounding the draw up to the substep gave 5, 10 or 15 ms (mean 9.2 ms), never 0."""
    t, d = _term(), _duty()
    d.reset(t, torch.arange(N))
    d.delay_s[:] = torch.tensor([0.002, 0.0026, 0.007, 0.012])
    t._action_history_buf[:, -1, 0:6] = 0.9
    d.on_actions(t)
    first = [None] * N
    for k in range(4):
        d.begin_substep(t)
        for e in range(N):
            if first[e] is None and float(d.laws["hip"].cmd[e, 0]) != 0.0:
                first[e] = k
    assert first == [0, 1, 1, 2]
    n = 20000
    big = _duty(n=n, seed=9)
    big.reset(_term(n), torch.arange(n))
    realized = torch.round(big.delay_s / 0.005).clamp(0, 3) * 0.005               # what the substeps deliver
    tb = _term(n)
    tb._action_history_buf[:, -1, 0:6] = 0.9
    big.on_actions(tb)
    land = torch.full((n,), -1.0)
    for k in range(4):
        big.begin_substep(tb)
        land = torch.where((land < 0) & (big.laws["hip"].cmd[:, 0] != 0), torch.full_like(land, k * 0.005), land)
    assert torch.equal(land, realized.float())
    assert float(land.mean()) == pytest.approx(float(big.delay_s.mean()), abs=2e-4)
    assert 0.05 < float((land == 0).float().mean()) < 0.15


def _pd_plant(duty_value, load_n, steps=300, hip_params=None, damping=600.0, stiffness=16000.0, inertia=5.0):
    """The duty actuator in a toy of Isaac's loop, every env's hips at ``duty_value`` (knees at 0): each substep
    the law reads the previous substep's applied torque (the explicit PD estimate ``k (theta_tgt - theta) + D
    (omega_tgt - omega)`` clipped at 1000 N.m, written before the physics step), the term sets the targets from the
    rod (``omega_tgt = speed / arm``, as ``_apply_pitch_linkage``), and the joint steps with PhysX's implicit drive
    against a constant rod load ``load_n`` (+ = the rod pushes; a hip in stance). Returns per-substep (the hip
    law's load input, its speed, the rod)."""
    t, d = _term(), _centred(_duty())
    d.reset(t, torch.arange(N))
    _centred(d)
    if hip_params:
        for k, v in hip_params.items():
            d.laws["hip"].p[k][:] = float(v)
    t._asset.data.joint_damping[:, HIP_JOINTS] = damping
    t._asset.data.joint_stiffness[:, HIP_JOINTS] = stiffness
    mount = linkage.DEFAULT_KNEE_MOUNT
    th = linkage.hip_angle_from_length(t._hip_rod_len).double()
    tk = linkage.knee_angle_from_length(t._knee_rod_len, th.float(), mount=mount)
    w = torch.zeros_like(th)
    t._action_history_buf[:, -1, 0:6] = duty_value
    t._action_history_buf[:, -1, 6:12] = 0.0
    arm0 = linkage.hip_moment_arm(th.float()).double()
    th = th - load_n * arm0 / stiffness                                             # settled: the PD holds the load
    t._asset.data.applied_torque[:, HIP_JOINTS] = (load_n * arm0).float()
    law, seen = d.laws["hip"], []
    step = law.step

    def spy(dt, force=None, **kw):
        seen.append(force.clone())
        return step(dt, force=force, **kw)

    law.step = spy
    out = []
    for i in range(steps):
        if i % 4 == 0:
            d.on_actions(t)
        d.begin_substep(t)
        dl = d.rod_dlam(t, "hip", th.float(), tk, mount, 0.005)
        d.rod_dlam(t, "knee", th.float(), tk, mount, 0.005)
        t._hip_rod_len += dl
        th_tgt = linkage.hip_angle_from_length(t._hip_rod_len).double()
        w_tgt = (dl.double() / 0.005) / linkage.hip_moment_arm(th_tgt.float()).double().clamp_min(1e-4)
        est = (stiffness * (th_tgt - th) + damping * (w_tgt - w)).clamp(-1000.0, 1000.0)
        t._asset.data.applied_torque[:, HIP_JOINTS] = est.float()
        tau_load = -load_n * linkage.hip_moment_arm(th.float()).double()
        w = (inertia * w + 0.005 * (stiffness * (th_tgt - th) + damping * w_tgt + tau_load)) \
            / (inertia + 0.005 * damping + 0.005 ** 2 * stiffness)
        th = th + 0.005 * w
        t._asset.data.joint_vel[:, HIP_JOINTS] = w.float()
        out.append((seen[-1], law.speed.clone(), t._hip_rod_len.clone()))
    return [torch.stack(c) for c in zip(*out)], d


SLA08_CENTRE = {k: v[0] for k, v in da.motor_priors("sla08", "hip").items() if k in da.LAW_PARAMS}


def test_the_load_fed_back_through_the_joint_pd_settles_on_the_line():
    """Review round 1, D1: the speed reaches the PD as its velocity target, so the next read load carries D / arm^2
    times it; read explicitly the SLA08's speed flipped between 0 and full every substep (6.3 kN / -1.1 kN reads)."""
    load = 610.0
    (f, v, rod), d = _pd_plant(1.0, load, hip_params={**SLA08_CENTRE, "t_brk": 0.0})
    f, v = f[-100:], v[-100:]
    assert bool((f > 0).all())                                                       # never flips to assisting
    assert float((f[1:] - f[:-1]).abs().max()) < 0.01 * load                        # no substep chatter
    assert float((f - load).abs().max()) < 0.05 * load      # the load (+ the joint's inertia as the arm shortens)
    p = d.laws["hip"].p
    line = p["v_max"] * (1.0 - f / p["f_stall"])
    assert float((v - line).abs().max()) < 0.01 * float(p["v_max"].max())         # the speed is the line's
    assert float(v.min()) > 0.9 * float(line.min())
    # where the line says stall (a 0.4 duty's share of 1000 N is under the load) nothing moves
    (f2, v2, rod2), _ = _pd_plant(0.4, load, hip_params={**SLA08_CENTRE, "t_brk": 0.0})
    assert float(v2.abs().max()) == 0.0 and float((rod2[-1] - rod2[0]).abs().max()) == 0.0
    assert float((f2[-100:] - load).abs().max()) < 0.02 * load


@pytest.mark.parametrize("creep", [2e-5, 5e-5])
def test_at_duty_0_the_load_through_the_joint_pd_creeps_by_the_creep_law(creep):
    """Review round 1, D2: read explicitly, a creep of 2e-5 m/s/N or more (loop gain D / arm^2 x creep over 1)
    chattered and pegged the read load at the PD's effort limit."""
    load, hold = 610.0, 300.0
    (f, v, rod), _ = _pd_plant(0.0, load, steps=400,
                               hip_params={**SLA08_CENTRE, "creep": creep, "f_hold": hold})
    f, v = f[-100:], v[-100:]
    assert float((f - load).abs().max()) < 0.03 * load                              # no limit cycle
    assert float((v + creep * (load - hold)).abs().max()) < 0.03 * creep * (load - hold)


def test_the_rod_step_is_the_laws_clamped_to_the_window_with_the_limits():
    t, d = _term(), _centred(_duty())
    d.reset(t, torch.arange(N))
    _centred(d)
    t._hip_rod_len[:, 0] = linkage.HIP_LEN_MAX_M                                    # leg 0's hip at its upper end
    t._action_history_buf[:, -1, 0:12] = 1.0
    d.on_actions(t)
    th = linkage.hip_angle_from_length(t._hip_rod_len)
    tk = linkage.knee_angle_from_length(t._knee_rod_len, th)
    moved = torch.zeros(N, LEGS)
    for i in range(100):                                                            # 0.5 s, a new duty every 4 substeps
        if i % 4 == 0:
            d.on_actions(t)
        d.begin_substep(t)
        dl_h = d.rod_dlam(t, "hip", th, tk, linkage.DEFAULT_KNEE_MOUNT, 0.005)
        dl_k = d.rod_dlam(t, "knee", th, tk, linkage.DEFAULT_KNEE_MOUNT, 0.005)
        t._hip_rod_len += dl_h
        t._knee_rod_len += dl_k
        moved += dl_h
    assert float(moved[:, 0].abs().max()) == 0.0                                    # refused into the limit
    assert float(d.laws["hip"].applied[0, 0]) == 0.0
    v_hip = d.priors["hip"]["v_max"][0]
    t_still = da.WAKE_S + d.priors["hip"]["t_brk"][0] + d.priors["hip"]["t_ramp"][0] / 2
    assert float(moved[0, 1]) == pytest.approx(v_hip * (0.5 - t_still), rel=0.02)  # no load: full no-load speed
    assert bool((t._hip_rod_len <= linkage.HIP_LEN_MAX_M + 1e-7).all())
    assert d._knee_dlam is None


def test_the_rod_loads_come_from_the_applied_torques_through_the_twin():
    t, d = _term(), _centred(_duty())
    d.reset(t, torch.arange(N))
    _centred(d)
    th = linkage.hip_angle_from_length(t._hip_rod_len)
    tk = linkage.knee_angle_from_length(t._knee_rod_len, th)
    # a hip torque whose rod force is twice the hip's current-limit force: the hip stalls extending (and creeps back by
    # what its push leaves over the hold), runs retracting
    f_lim = float(d.priors["hip"]["k_f"][0] * (d.priors["hip"]["i_lim"][0] - d.priors["hip"]["i_idle"][0]))
    f_h, _ = da.rod_forces(linkage, th, tk, torch.ones_like(th), torch.zeros_like(th))
    t._asset.data.applied_torque[:, HIP_JOINTS] = 2.0 * f_lim / f_h
    t._action_history_buf[:, -1, 0:3] = 1.0
    t._action_history_buf[:, -1, 3:6] = -1.0
    d.on_actions(t)
    total = torch.zeros(N, LEGS)
    for i in range(100):
        if i % 4 == 0:
            d.on_actions(t)
        d.begin_substep(t)
        total += d.rod_dlam(t, "hip", th, tk, linkage.DEFAULT_KNEE_MOUNT, 0.005)
        d.rod_dlam(t, "knee", th, tk, linkage.DEFAULT_KNEE_MOUNT, 0.005)
    # stalled at the limit's force, the push adds to the hold: 2 F_lim - F_hold - F_lim left over, crept back
    hold, creep = float(d.priors["hip"]["f_hold"][0]), float(d.priors["hip"]["creep"][0])
    assert torch.allclose(total[:, 0:3], torch.full_like(total[:, 0:3], -creep * (f_lim - hold) * 0.5), rtol=5e-3)
    assert bool((total[:, 3:6] < -0.005).all())
    assert float(d.laws["hip"].current[0, 0]) == pytest.approx(float(d.priors["hip"]["i_lim"][0]), rel=1e-5)


def test_the_cam_velocity_is_the_yaw_law_at_no_load_and_the_arc_is_latched():
    t, d = _term(), _centred(_duty())
    d.reset(t, torch.arange(N))
    _centred(d)
    d.laws["yaw"].p["t_brk"][:] = 0.0
    d.laws["yaw"].p["t_ramp"][:] = 0.0
    t._action_history_buf[:, -1, 12:18] = 0.5
    d.on_actions(t)
    for _ in range(4):
        d.begin_substep(t)
        v = d.cam_velocity(t, 0.005)
    d0, vmax = d.priors["yaw"]["dead_band"][0], d.priors["yaw"]["v_max"][0]
    assert v[0, 0] == pytest.approx((0.5 - d0) / (1 - d0) * vmax, rel=1e-5)
    assert not bool(d.off_arc.any())
    t._asset.data.joint_pos[2, CAM_JOINTS[4]] = da.arc_half_width(K_YAW) - 0.5 * float(d.arc_margin[2, 4])
    d.cam_velocity(t, 0.005)
    assert d.off_arc.tolist() == [False, False, True, False]
    t._asset.data.joint_pos[2, CAM_JOINTS[4]] = 0.0                                 # back on: the latch holds the step
    assert d.off_arc_now(t).tolist() == [False, False, True, False]
    t._asset.data.joint_pos[1, CAM_JOINTS[0]] = -3.0                                # off now, not latched yet
    assert d.off_arc_now(t).tolist() == [False, True, True, False]
    d.on_actions(t)
    assert not bool(d.off_arc.any())


def test_reset_puts_off_arc_cams_on_the_long_arc_with_the_same_hip_angle():
    t, d = _term(), _duty()
    t._asset.data.joint_pos[:, CAM_JOINTS] = 0.3
    t._asset.data.joint_pos[1, CAM_JOINTS[2]] = 2.6                                 # short arc
    t._asset.data.joint_pos[3, CAM_JOINTS[5]] = -2.9 + 4 * math.pi                  # short arc, wound twice
    t._asset.data.joint_vel[:, CAM_JOINTS] = 1.0
    d.reset(t, torch.tensor([1, 3]))
    assert len(t._asset.writes) == 1
    pos = t._asset.data.joint_pos[:, CAM_JOINTS]
    assert pos[1, 2] == pytest.approx(float(_hip(torch.tensor(2.6))) + math.asin(math.sin(float(_hip(torch.tensor(2.6)))) / K_YAW), abs=1e-5) \
        or abs(float(pos[1, 2])) == pytest.approx(float(d.arc_limit[1, 2]), abs=1e-6)
    assert float(_hip(pos[1, 2:3])) == pytest.approx(float(_hip(torch.tensor([2.6]))), abs=1e-5) \
        or abs(float(pos[1, 2])) == pytest.approx(float(d.arc_limit[1, 2]), abs=1e-6)
    assert bool((da.wrap_pi(pos[[1, 3]]).abs() <= d.arc_limit[[1, 3]] + 1e-6).all())
    assert t._asset.data.joint_vel[1, CAM_JOINTS[2]] == 0.0 and t._asset.data.joint_vel[1, CAM_JOINTS[0]] == 1.0
    assert pos[0, 0] == pytest.approx(0.3) and pos[1, 0] == pytest.approx(0.3)     # on-arc cams untouched
    d.reset(t, torch.tensor([0, 2]))                                                # all on the arc: no write
    assert len(t._asset.writes) == 1


def test_draws_are_private_seeded_bounded_and_only_for_the_reset_envs():
    t = _term()
    torch.manual_seed(123)
    before = torch.get_rng_state()
    a, b = _duty(seed=3), _duty(seed=3)
    a.reset(t, torch.arange(N))
    b.reset(t, torch.arange(N))
    assert torch.equal(torch.get_rng_state(), before)                               # the global stream untouched
    for typ in da.TYPES:
        for name in da.LAW_PARAMS:
            assert torch.equal(a.laws[typ].p[name], b.laws[typ].p[name])
            _, lo, hi, _ = a.priors[typ][name]
            vals = a.laws[typ].p[name]
            assert float(vals.min()) >= lo - 1e-6 * max(1.0, abs(lo)) and float(vals.max()) <= hi + 1e-6 * max(1.0, abs(hi))
    assert not torch.equal(a.laws["hip"].p["v_max"][0], a.laws["hip"].p["v_max"][1])
    c = _duty(seed=4)
    c.reset(t, torch.arange(N))
    assert not torch.equal(a.laws["hip"].p["v_max"], c.laws["hip"].p["v_max"])
    keep = a.laws["knee"].p["t_brk"].clone()
    a.reset(t, torch.tensor([2]))
    assert torch.equal(a.laws["knee"].p["t_brk"][[0, 1, 3]], keep[[0, 1, 3]])
    assert not torch.equal(a.laws["knee"].p["t_brk"][2], keep[2])
    # a private generator replayed in env-id order gives the same uniforms
    g = torch.Generator().manual_seed(da.duty_seed(3))
    u = torch.rand((N, len(a.columns)), generator=g)
    col = a.columns.index(("hip", "v_max", 0))
    centre, lo, hi, _ = a.priors["hip"]["v_max"]
    assert float(b.laws["hip"].p["v_max"][1, 0]) == pytest.approx(float(da.triangular(u[1, col:col + 1], lo, centre, hi)))
    creeping = (a.laws["hip"].p["creep"] > 0).float().mean()
    assert 0.0 <= float(creeping) <= 1.0


# =============================================================================== F. build
def _cfg(**kw):
    return SimpleNamespace(duty_actuator={"mode": "duty"}, **kw)


def _env(**kw):
    return SimpleNamespace(cfg=SimpleNamespace(seed=11, **kw), physics_dt=0.005)


def test_unarmed_builds_nothing():
    assert da.build_duty_actuator(SimpleNamespace(), _term(), _env(), linkage) is None
    assert da.build_duty_actuator(SimpleNamespace(duty_actuator=None), _term(), _env(), linkage) is None


def test_armed_builds_with_the_env_seed_and_physics_dt():
    d = da.build_duty_actuator(_cfg(), _term(), _env(), linkage)
    assert isinstance(d, da.DutyActuator) and d.seed == da.duty_seed(11) and d.dt == 0.005 and d.num_envs == N


@pytest.mark.parametrize("cfg_kw, env_kw, match", [
    ({"rod_speed_dr": {"lo": 0.6, "hi": 1.3, "ramp_steps": 0}}, {}, "rod_speed_dr"),
    ({"stress_rod_speed_scale": 0.7}, {}, "stress_rod_speed_scale"),
    ({"stress_cam_scale": 0.7}, {}, "stress_cam_scale"),
    ({"lpf_hz": 4.0}, {}, "lpf_hz"),
    ({"slop_dr": {"deadzone_counts": [5, 10], "breakaway_s": None}}, {}, "slop_dr"),
    ({}, {"fault_inject": {"knob": "B1:5"}}, "fault_inject"),
    ({"hip_pin_dr": {"u_in": 1.0, "d_in": 1.5, "r_in": 0.5, "phase_deg": 5.0}}, {}, "hip_pin_dr"),
])
def test_build_refuses_the_position_slew_knobs(cfg_kw, env_kw, match):
    with pytest.raises(ValueError, match=match):
        da.build_duty_actuator(_cfg(**cfg_kw), _term(), _env(**env_kw), linkage)


def test_build_accepts_slop_without_its_gate_and_refuses_a_bad_spec():
    assert da.build_duty_actuator(_cfg(slop_dr={"kv": [1, 2], "deadzone_counts": None}), _term(), _env(), linkage)
    with pytest.raises(ValueError, match="mode"):
        da.build_duty_actuator(SimpleNamespace(duty_actuator={"mode": "pwm"}), _term(), _env(), linkage)


def test_the_termination_reads_the_term():
    t = _term()
    env = SimpleNamespace(num_envs=N, device="cpu", action_manager=SimpleNamespace(get_term=lambda name: t))
    t._duty = None
    assert da.cam_off_arc(env).tolist() == [False] * N
    t._duty = _duty()
    t._duty.reset(t, torch.arange(N))
    t._asset.data.joint_pos[3, CAM_JOINTS[1]] = 2.5
    assert da.cam_off_arc(env).tolist() == [False, False, False, True]


# =============================================================================== G. the action term's hooks
def _hot_methods():
    return dsk._action_term_methods()


def _duty_statements(node):
    out = []
    for field_name in ("body", "orelse"):
        for s in getattr(node, field_name, []) or []:
            if "duty" in ast.unparse(s).replace("_duty", "duty"):
                if isinstance(s, ast.Assign) or (isinstance(s, ast.If) and "duty" in ast.unparse(s.test)):
                    out.append(s)
                else:
                    out.extend(_duty_statements(s))
    return out


@pytest.mark.parametrize("name, n_ifs", [("_apply_pitch_linkage", 2), ("apply_actions", 2), ("process_actions", 1),
                                         ("reset", 1)])
def test_every_hot_path_duty_statement_is_a_guard_or_a_guarded_block(name, n_ifs):
    _, methods = _hot_methods()
    stmts = _duty_statements(methods[name])
    guard = ast.unparse(ast.parse('duty = getattr(self, "_duty", None)'))
    assigns = [s for s in stmts if isinstance(s, ast.Assign)]
    ifs = [s for s in stmts if isinstance(s, ast.If)]
    assert [ast.unparse(a) for a in assigns] == [guard]
    assert len(ifs) == n_ifs and all(ast.unparse(i.test) == "duty is not None" and not i.orelse for i in ifs)
    for i in ifs:
        assert "torch.rand" not in ast.unparse(i)


def test_the_term_builds_it_before_the_fault_injector_and_the_hooks_sit_where_they_replace_the_slew():
    src, methods = _hot_methods()
    init = [ast.unparse(s) for s in methods["__init__"].body]
    i_build = init.index("self._duty = build_duty_actuator(cfg, self, env, linkage)")
    assert "get_injector(env)" in init[i_build + 1]
    body = ast.unparse(methods["_apply_pitch_linkage"])
    assert body.index("dlam_h = (lam_h_cmd - self._hip_rod_len)") < body.index("duty.rod_dlam(self, 'hip'") \
        < body.index("slop.rod_gate('hip'")
    assert body.index("dlam_k = (lam_k_cmd - self._knee_rod_len)") < body.index("duty.rod_dlam(self, 'knee'") \
        < body.index("slop.rod_gate('knee'")
    aa = ast.unparse(methods["apply_actions"])
    assert aa.index("duty.begin_substep(self)") < aa.index("self._apply_pitch_linkage()")
    assert aa.index("self._cam_vel_applied += ") < aa.index("duty.cam_velocity(") < aa.index("fault.cam_applied(self)")
    pa = ast.unparse(methods["process_actions"])
    assert pa.index("self._action_history_buf = torch.cat(") < pa.index("duty.on_actions(self)")
    assert "from parkour_tasks.crab_hex_forward_task.mdp.duty_actuator import build_duty_actuator" in ACTIONS_PY.read_text()


def _lifted(n=4, duty=...):
    t, _ = mkt._action_term(n)
    t._asset.data.applied_torque = torch.zeros(n, 12)
    t._asset.data.joint_vel = torch.zeros(n, 12)
    t._asset.data.joint_stiffness = torch.zeros(n, 12)
    t._asset.data.joint_damping = torch.zeros(n, 12)
    t._asset.data.joint_pos = (torch.rand(n, 12, generator=torch.Generator().manual_seed(3)) - 0.5) * 0.3
    if duty is not ...:
        t._duty = duty
    return t


def _trace(t, steps=20):
    gen = torch.Generator().manual_seed(2)
    out = []
    for _ in range(steps):
        t._processed_actions = torch.randn(t._hip_rod_len.shape[0], 18, generator=gen) * 0.6
        t._apply_pitch_linkage()
        out.append((t._hip_rod_len.clone(), t._knee_rod_len.clone(),
                    {k: v.clone() for k, v in t._asset.pos_targets.items()}))
    return out


def test_unarmed_absent_and_none_are_bitwise_the_same_path():
    a, b = _trace(_lifted()), _trace(_lifted(duty=None))
    for (ha, ka, pa), (hb, kb, pb) in zip(a, b):
        assert torch.equal(ha, hb) and torch.equal(ka, kb)
        assert pa.keys() == pb.keys() and all(torch.equal(pa[k], pb[k]) for k in pa)


def test_armed_the_lifted_linkage_moves_the_rods_by_the_law():
    n = 4
    t = _lifted(n)
    # the lifted term's joints: hips 0-5, knees 6-12 of a 12-joint asset; action cols 6-11 / 12-17
    t._cam_shaft_joint_ids = []
    t._cam_action_cols = []
    t._action_history_buf = torch.zeros(n, 8, 18)
    t._processed_actions = torch.zeros(n, 18)
    d = _centred(da.DutyActuator(n, "cpu", 1, linkage, 0.005))
    for law in d.laws.values():
        law.reset()
    t._duty = d
    t._apply_pitch_linkage()                                                        # the post-reset rod sync
    h0, k0 = t._hip_rod_len.clone(), t._knee_rod_len.clone()
    t._action_history_buf[:, -1, 6:12] = 0.0                                        # hips: duty 0, no load: hold
    t._action_history_buf[:, -1, 12:18] = -1.0                                      # knees: full retract
    d.on_actions(t)
    for _ in range(40):                                                             # 0.2 s
        d.begin_substep(t)
        t._apply_pitch_linkage()
    assert torch.equal(t._hip_rod_len, h0)
    pk = d.priors["knee"]
    t_still = da.WAKE_S + pk["t_brk"][0] + pk["t_ramp"][0] / 2
    want = (k0 - pk["v_max"][0] * (0.2 - t_still)).clamp_min(linkage.KNEE_LEN_MIN_M)
    assert torch.allclose(t._knee_rod_len, want, atol=2e-6)
    assert torch.allclose(t.knee_rod_speed, torch.full_like(t.knee_rod_speed, -pk["v_max"][0]), rtol=1e-3) \
        or bool((t._knee_rod_len <= linkage.KNEE_LEN_MIN_M + 1e-7).any())


# =============================================================================== H. the knob
def test_the_parser():
    assert amk.parse_action_mode(None) is None and amk.parse_action_mode("  ") is None
    assert amk.parse_action_mode(" Duty ") == "duty" and amk.parse_action_mode("position") == "position"
    with pytest.raises(ValueError, match="KRABBY_ACTION_MODE"):
        amk.parse_action_mode("pwm")
    assert amk.ACTION_MODE_KNOB_PARSERS == {"KRABBY_ACTION_MODE": amk.parse_action_mode}


@pytest.mark.parametrize("environ", [{}, {"KRABBY_ACTION_MODE": ""}, {"KRABBY_ACTION_MODE": "position"}])
def test_off_writes_nothing_and_prints_nothing(environ, capsys):
    cfg = SimpleNamespace(actions=SimpleNamespace(joint_pos=SimpleNamespace()), terminations=SimpleNamespace())
    amk.apply_action_mode_knobs(cfg, environ)
    assert vars(cfg.actions.joint_pos) == {} and vars(cfg.terminations) == {}
    assert capsys.readouterr().out == ""
    bare = SimpleNamespace()
    amk.apply_action_mode_knobs(bare, environ)
    assert vars(bare) == {}


def _stub_isaac(monkeypatch):
    class TerminationTermCfg(SimpleNamespace):
        pass
    monkeypatch.setitem(sys.modules, "isaaclab.managers", SimpleNamespace(TerminationTermCfg=TerminationTermCfg))
    monkeypatch.setitem(sys.modules, "parkour_tasks.crab_hex_forward_task.mdp.duty_actuator", da)
    return TerminationTermCfg


def test_duty_arms_the_action_and_the_termination(monkeypatch, capsys):
    cls = _stub_isaac(monkeypatch)
    cfg = SimpleNamespace(actions=SimpleNamespace(joint_pos=SimpleNamespace()), terminations=SimpleNamespace())
    assert amk.apply_action_mode_knobs(cfg, {"KRABBY_ACTION_MODE": "duty"}) == "duty"
    assert cfg.actions.joint_pos.duty_actuator == {"mode": "duty"}
    term = cfg.terminations.cam_off_arc
    assert isinstance(term, cls) and term.func is da.cam_off_arc and term.time_out is False
    assert term.params == {"action_name": "joint_pos"}
    assert "[KNOB] KRABBY_ACTION_MODE=duty" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="actions.joint_pos"):
        amk.apply_action_mode_knobs(SimpleNamespace(actions=SimpleNamespace()), {"KRABBY_ACTION_MODE": "duty"})


def test_omni_knobs_applies_it_before_the_slop_knobs_and_reexports_the_variable():
    fn = next(n for n in ast.parse(OMNI_KNOBS_PY.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "apply_omni_knobs")
    calls = [ast.unparse(s) for s in fn.body if isinstance(s, ast.Expr)]
    i_mode = calls.index("_amk.apply_action_mode_knobs(cfg, env)")
    i_slop = calls.index("slop_knobs.apply_slop_knobs(cfg, env, exclusive_with=(_srk.KPKD_VAR,))")
    assert calls.index("_tk.apply_rt_friction_knobs(cfg, env, exclusive_with=(_srk.MU_VAR,))") < i_mode < i_slop
    assert "".join(calls).count("apply_action_mode_knobs") == 1
    src = OMNI_KNOBS_PY.read_text()
    assert "ACTION_MODE_VAR = _amk.ACTION_MODE_VAR" in src and '"action_mode_knobs.py"' in src


def test_the_ladder_whitelist_knows_the_knob():
    rc = _load(RUN_CANDIDATES_PY, "run_candidates__duty_test")
    assert "KRABBY_ACTION_MODE" in rc.knob_whitelist()
    assert "KRABBY_ACTION_MODES" not in rc.knob_whitelist()
