"""Leg slop (leg-slop campaign, DESIGN §1-§3 / §5, 2026-11-30), on CPU: ``crab_hex_forward_task/mdp/slop_dr.py`` and its
guarded hooks in ``parkour_actions.py`` / ``observations.py``.

Pinned (each is a silent failure in a Kit run):

* the module is pure (torch / math / hashlib) and its hw1124 constants are step 1's (re-read from
  ``slop_params_v0.json``; J^-1, the neutral pose, the toe levers and the hanging torques recomputed from ``sh_kin`` in
  a child process on the measured-leg plant; counts per mm from ``crab_hex_dimensions``);
* the spring numbers (§2): step 1's centre joint stiffness per leg and its joint-stiffness span over the (kv, ratio)
  box; damping from zeta at the stance-heave omega;
* the toe drop (§3.3) is J^-1 (0, -dz); the dead band (§3.4 / §3.5) is continuous and passive inside; the half widths;
* the dead zone / breakaway state machine (§3.6) on a 1-D fake: no motion inside the band, the delay, the ramp, the
  stop band, the reversal stop; off = the very ``dlam`` handed in;
* the re-sync inverse (§3.7) round-trips through the forward map on both knee mounts;
* the private RNG: the global streams untouched, draws replicate a private generator in env-id order, the column
  layout does not depend on which other knobs are armed, reset envs only;
* gains (§2) written to the reset envs' implicit drives and the owning actuators' tensors; the log keys;
* the action term, lifted from ``parkour_actions.py``: every slop statement in the hot path is a ``getattr`` guard or an
  ``if slop is not None`` block; unarmed (absent / None) and armed-with-every-effect-neutral are bitwise today's;
  armed, the physical target and the pin-play band land on the joint targets and the encoder angles are exposed;
* the observation hook: rod-side hip / knee columns, live while a re-sync is pending, before the stress / fault hooks.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "tests" / "unit"
TASKS = REPO / "parkour" / "parkour_tasks" / "parkour_tasks"
OMNI = TASKS / "crab_hex_omni_task"
FWD_MDP = TASKS / "crab_hex_forward_task" / "mdp"
SLOP_PY = FWD_MDP / "slop_dr.py"
ACTIONS_PY = FWD_MDP / "parkour_actions.py"
OBSERVATIONS_PY = FWD_MDP / "observations.py"
PARAMS_JSON = OMNI / "experiments" / "2026-11-30_leg_slop" / "results" / "slop_params_v0.json"
SH_KIN = OMNI / "experiments" / "2026-10-13_stand_height" / "scripts" / "sh_kin.py"
OMNI_EVENTS_PY = OMNI / "mdp" / "omni_events.py"


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


sd = _load(SLOP_PY, "slop_dr__slop_dr_test")
dsk = _load(TESTS / "test_dr_stress_knobs.py", "test_dr_stress_knobs__slop_dr")
mkt = _load(TESTS / "test_crab_hex_omni_motion_knobs.py", "test_crab_hex_omni_motion_knobs__slop_dr")
rsd = _load(FWD_MDP / "rod_speed_dr.py", "rod_speed_dr__slop_dr_test")
linkage = mkt.linkage
PARAMS = json.loads(PARAMS_JSON.read_text())

FULL = {"kv": [2500.0, 10000.0], "ratio": [1 / 3, 3.0], "zeta": [0.1, 1.0], "play_mm": [0.0, 7.0],
        "yaw_counts": [15.0, 40.0], "home_hip_counts": [0.0, 15.0], "home_knee_counts": [0.0, 20.0],
        "toe_in": [0.0, 5.5], "deadzone_counts": [5.0, 20.0], "breakaway_s": [0.0, 0.8], "ramp_s": [0.2, 1.0],
        "rod_obs": True}
OFF = {k: None for k in sd.RANGE_KEYS} | {"rod_obs": False}
#: a leg order unlike LEGS, so a by-index slip shows
TERM_LEGS = ("FL", "ML", "RL", "FR", "MR", "RR")
DT = 0.005
#: a linkage stand-in that names the measured leg, for ``build_slop_dr`` (fix round m1); construction never calls it
HW_LINKAGE_STANDIN = SimpleNamespace(LEG_GEOMETRY="hw_2026_11_24")


def _spec(**kw):
    return OFF | kw


def _slop(spec=None, n=4, seed=19, legs=TERM_LEGS, yaw_legs=TERM_LEGS):
    return sd.SlopDR(FULL if spec is None else spec, n, "cpu", seed, legs=legs, yaw_legs=yaw_legs, linkage=linkage)


# =============================================================================== A. the module and its constants
def test_the_module_imports_without_isaac():
    assert dsk._top_level_imports(SLOP_PY) <= {"__future__", "hashlib", "math", "torch"}


def test_constants_are_step_1s():
    st = PARAMS["stiffness"]
    for leg in sd.LEGS:
        assert sd.RUN8_JZ[leg] == tuple(st["run8_jz_m_per_rad"][leg])
        assert sd.RUN8_ROD_ARM[leg] == tuple(st["run8_rod_arm_m_per_rad"][leg])
    assert sd.NEUTRAL_POSE_DEG == tuple(st["neutral_pose_deg"])
    assert sd.NEUTRAL_JZ == tuple(st["neutral_jz_m_per_rad"])
    assert sd.HANG_TAU_NM == (PARAMS["hanging"]["tau_hip_nm"], PARAMS["hanging"]["tau_knee_nm"])
    assert sd.HEAVE_MASS_KG == PARAMS["inputs"]["mass_range_kg"][1] == 159.3
    assert sd.YAW_DEG_PER_COUNT == pytest.approx(PARAMS["draws"]["yaw_backlash_counts_full_width"]["deg_per_count"])
    dims = linkage.dims
    assert sd.HIP_COUNTS_PER_MM == dims.HW_FIT_2026_11_24["hip_cpm"]
    assert sd.KNEE_COUNTS_PER_MM == dims.HALL_COUNTS_PER_MM
    assert sd.SPEC_KEYS == sd.RANGE_KEYS + ("rod_obs",) and len(set(sd.SPEC_KEYS)) == 12


_KIN_PROBE = r'''
import importlib.util, json, math, sys
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("_slop_probe_sh_kin", sys.argv[1])
K = importlib.util.module_from_spec(spec); sys.modules[spec.name] = K; spec.loader.exec_module(K)
th, tk, ok = K.stance_angles(0.9134)
th, tk = float(th), float(tk)
e = 1e-7
def uz(a, b):
    u, z = K.toe_uz(a, b); return float(u), float(z)
J = [[(uz(th + e, tk)[i] - uz(th - e, tk)[i]) / (2 * e), (uz(th, tk + e)[i] - uz(th, tk - e)[i]) / (2 * e)] for i in (0, 1)]
det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
Jinv = [[J[1][1] / det, -J[0][1] / det], [-J[1][0] / det, J[0][0] / det]]
tau = [float(x) for x in K.stance_joint_torques(th, tk, 0.0, leg_weight=True)]
print(json.dumps({"geom": K.dims.LEG_GEOMETRY_NAME, "pose_deg": [math.degrees(th), math.degrees(tk)], "J": J,
                  "Jinv": Jinv, "tau": tau}))
'''


@pytest.fixture(scope="module")
def hw_kin():
    """sh_kin on the measured-leg plant, in a CHILD process (the plant variables never touch this one)."""
    env = {"PATH": "/usr/bin:/bin", "KRABBY_PLANT": "A15+B_hw1124", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24",
           "KRABBY_HIP_ACTUATOR": "yh8_500", "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", _KIN_PROBE, str(SH_KIN)], capture_output=True, text=True,
                       timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["geom"] == "hw_2026_11_24"
    return out


def test_toe_jacobian_inverse_neutral_and_hanging_torque_recomputed_from_sh_kin(hw_kin):
    assert hw_kin["pose_deg"] == pytest.approx(list(sd.NEUTRAL_POSE_DEG), abs=1e-9)
    for i in (0, 1):
        for j in (0, 1):
            assert sd.TOE_JINV[i][j] == pytest.approx(hw_kin["Jinv"][i][j], rel=1e-5, abs=1e-7), (i, j)
    assert list(sd.NEUTRAL_JZ) == pytest.approx(hw_kin["J"][1], rel=1e-5)          # the z row of the same Jacobian
    assert list(sd.HANG_TAU_NM) == pytest.approx(hw_kin["tau"], rel=1e-12)


# =============================================================================== B. the physics helpers
def test_spring_numbers_reproduce_step_1():
    st = PARAMS["stiffness"]
    for leg in sd.LEGS:
        k_h, k_k, d_h, d_k = sd.joint_gains(5000.0, 1.0, 0.5, 0.5, sd.RUN8_JZ[leg], sd.RUN8_ROD_ARM[leg])
        assert k_h == pytest.approx(st["centre_joint_k"][leg]["kh"], rel=1e-12)
        assert k_k == pytest.approx(st["centre_joint_k"][leg]["kk"], rel=1e-12)
        omega = math.sqrt(5000.0 / (159.3 / 6))
        assert d_h == pytest.approx(k_h * 2 * 0.5 / omega) and d_k == pytest.approx(k_k * 2 * 0.5 / omega)
        jh, jk = sd.RUN8_JZ[leg]
        assert 1.0 / (jh * jh / k_h + jk * jk / k_k) == pytest.approx(5000.0, rel=1e-12)   # it IS kv at run 8's pose
    ks = [sd.joint_gains(kv, r, 0.5, 0.5, sd.RUN8_JZ[leg], sd.RUN8_ROD_ARM[leg])
          for kv in st["kv_range_n_per_m"] for r in st["rod_ratio"] for leg in sd.LEGS]
    assert min(k[0] for k in ks) == pytest.approx(st["joint_k_span"]["kh"][0], rel=1e-9)
    assert max(k[0] for k in ks) == pytest.approx(st["joint_k_span"]["kh"][1], rel=1e-9)
    assert min(k[1] for k in ks) == pytest.approx(st["joint_k_span"]["kk"][0], rel=1e-9)
    assert max(k[1] for k in ks) == pytest.approx(st["joint_k_span"]["kk"][1], rel=1e-9)
    # DESIGN §2: centre hip ~1160-1440, knee ~385-530
    centre = [sd.joint_gains(5000.0, 1.0, 0.5, 0.5, sd.RUN8_JZ[g], sd.RUN8_ROD_ARM[g]) for g in sd.LEGS]
    assert 1160 < min(c[0] for c in centre) and max(c[0] for c in centre) < 1441
    assert 385 < min(c[1] for c in centre) and max(c[1] for c in centre) < 533


def test_rest_angle_is_the_hanging_sag_with_the_opposite_sign():
    sag = PARAMS["hanging"]["sag_deg_at_centre"]
    s = _slop(_spec(kv=[5000.0, 5000.0], ratio=[1.0, 1.0], zeta=[0.5, 0.5]), n=2, legs=sd.LEGS)
    s.reset(None, None)
    for i, leg in enumerate(sd.LEGS):
        # the spring's target is offset by tau_act / k: hip up (negative), knee down, by exactly step 1's sag
        assert math.degrees(-float(s.off[0][0, i])) == pytest.approx(sag[leg][0], rel=1e-5)
        assert math.degrees(float(s.off[1][0, i])) == pytest.approx(sag[leg][1], rel=1e-5)


def test_toe_drop_is_j_inverse_of_a_pure_drop():
    jinv = torch.tensor(sd.TOE_JINV, dtype=torch.float64)
    jac = torch.linalg.inv(jinv)
    for dz in (0.0, 0.01, 2.95 * 0.0254, 5.5 * 0.0254):
        dth = torch.tensor(sd.toe_drop_angles(dz), dtype=torch.float64)
        du, dzz = (jac @ dth).tolist()
        assert du == pytest.approx(0.0, abs=1e-12) and dzz == pytest.approx(-dz, abs=1e-12)
    th, tk = sd.toe_drop_angles(0.075)
    assert th > 0 and tk < 0                                                        # femur down, knee opens


def test_half_widths():
    """PLAY is rod-pin lash in mm (fix round M2): half width = 0.5 * lash / rod arm, the run-8 arm per leg."""
    arm_h, arm_k = sd.RUN8_ROD_ARM["FL"]
    assert sd.play_half_width(7.0, arm_h) == pytest.approx(0.5 * 0.007 / arm_h)
    assert sd.play_half_width(7.0, arm_k) == pytest.approx(0.5 * 0.007 / arm_k)
    assert sd.play_half_width(0.0, arm_h) == 0.0
    # 7 mm is about the hip's old 1-in-toe band; the knee is no longer the near-vertical-tibia blow-up (10.6 deg)
    old_hip = 0.5 * 0.0254 / abs(sd.NEUTRAL_JZ[0])
    for leg in sd.LEGS:
        h, k = (sd.play_half_width(7.0, a) for a in sd.RUN8_ROD_ARM[leg])
        assert 0.8 * old_hip < h < 1.1 * old_hip and math.degrees(2 * k) < 6.0
    s = _slop(_spec(play_mm=[7.0, 7.0]), n=2, legs=TERM_LEGS)
    s.reset(None, None)
    for i, leg in enumerate(TERM_LEGS):
        assert float(s.band[0][1, i]) == pytest.approx(0.5 * 0.007 / sd.RUN8_ROD_ARM[leg][0], rel=1e-6)
        assert float(s.band[1][0, i]) == pytest.approx(0.5 * 0.007 / sd.RUN8_ROD_ARM[leg][1], rel=1e-6)
    assert math.degrees(sd.yaw_half_width(26.5)) == pytest.approx(1.5)            # 26.5 counts full width = 3 deg
    assert math.degrees(sd.yaw_half_width(40.0)) == pytest.approx(0.5 * 40 * 3.0 / 26.5)


def test_dead_band_is_continuous_and_passive_inside():
    live = torch.zeros(1001, dtype=torch.float64)
    w_live = torch.full_like(live, 0.3)
    b = torch.full_like(live, 0.05)
    target = torch.linspace(-0.2, 0.2, 1001, dtype=torch.float64)
    w_tgt = torch.full_like(live, -1.0)
    pos, vel = sd.dead_band(target, w_tgt, live, w_live, b)
    inside = target.abs() <= 0.05
    assert torch.equal(pos[inside], live[inside]) and torch.equal(vel[inside], w_live[inside])   # zero spring torque
    assert torch.allclose(pos[~inside], target[~inside] - 0.05 * torch.sign(target[~inside]))
    assert torch.equal(vel[~inside], w_tgt[~inside])
    assert float((pos[1:] - pos[:-1]).abs().max()) <= float((target[1] - target[0])) + 1e-12   # continuous at |e| = b
    edge = torch.tensor([0.05, -0.05, 0.0500001], dtype=torch.float64)
    p, _ = sd.dead_band(edge, torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64),
                        torch.zeros(3, dtype=torch.float64), torch.full((3,), 0.05, dtype=torch.float64))
    assert p.tolist() == pytest.approx([0.0, 0.0, 0.0], abs=2e-7)
    zero_b = sd.dead_band(target, w_tgt, live, w_live, torch.zeros_like(b))          # b = 0: today's targets
    assert torch.equal(zero_b[0][target != 0], target[target != 0])


# =============================================================================== C. the dead zone / breakaway gate
def _gate(dz_counts=0.0, delay=0.0, ramp=0.5, stop_frac=0.5, n=1):
    spec = _spec(deadzone_counts=[dz_counts, dz_counts], breakaway_s=[delay, delay], ramp_s=[ramp, ramp])
    s = _slop(spec, n=n)
    s.reset(None, None)
    for j in (0, 1):
        s.stop_frac[j].fill_(stop_frac)
    return s


def test_gate_off_returns_the_very_dlam():
    s = _slop(_spec(play_mm=[0.5, 0.5]))
    dlam = torch.randn(4, 6)
    assert s.rod_gate("hip", torch.zeros(4, 6), torch.zeros(4, 6), dlam, 1e-3, DT) is dlam
    assert not s.gate_on and s.moving[0] is None


def _drive(s, cmd, rod, steps, max_step=1e-4, joint="hip"):
    out = []
    for _ in range(steps):
        step = s.rod_gate(joint, cmd, rod, torch.zeros_like(rod), max_step, DT)
        rod = rod + step
        out.append(float(step[0, 0]))
    return rod, out


def test_no_motion_inside_the_dead_zone():
    s = _gate(dz_counts=10.0)
    dz_m = 10.0 / sd.HIP_COUNTS_PER_MM / 1000.0
    rod = torch.zeros(1, 6)
    cmd = torch.full((1, 6), 0.9 * dz_m)
    rod2, steps = _drive(s, cmd, rod, 200)
    assert steps == [0.0] * 200 and torch.equal(rod2, rod)
    assert float(s.t_wait[0].max()) == 0.0 and not bool(s.moving[0].any())


def test_breakaway_delay_then_a_ramp_to_rated_speed_then_stop_in_the_band():
    delay, ramp, max_step = 0.3, 0.5, 1e-4
    s = _gate(dz_counts=10.0, delay=delay, ramp=ramp, stop_frac=0.5)
    dz_m = 10.0 / sd.HIP_COUNTS_PER_MM / 1000.0
    rod = torch.zeros(1, 6)
    cmd = torch.full((1, 6), 0.05)                                                  # far outside the band
    rod, steps = _drive(s, cmd, rod, 400, max_step)
    first = next(i for i, v in enumerate(steps) if v != 0.0)
    assert abs(first - (round(delay / DT) - 1)) <= 1                                # t_wait reaches 0.3 s (float32 sum)
    assert all(v == 0.0 for v in steps[:first])
    assert steps[first] == pytest.approx(max_step * DT / ramp, rel=1e-4)            # ramp from 0
    full = first + round(ramp / DT) - 1
    assert steps[full - 5] < max_step and steps[first + 10] > steps[first]
    assert all(v == pytest.approx(max_step, rel=1e-4) for v in steps[full + 2:])    # rated speed after the ramp
    # a near target: it stops inside stop_frac * dz of the command and stays (the command is inside the dead zone)
    s2 = _gate(dz_counts=10.0, delay=0.0, ramp=0.05, stop_frac=0.5)
    cmd2 = torch.full((1, 6), 3 * dz_m)
    rod2, steps2 = _drive(s2, cmd2, torch.zeros(1, 6), 3000, 1e-4)
    err = float((cmd2 - rod2)[0, 0])
    assert 0.0 <= err <= 0.5 * dz_m + 1e-9 and not bool(s2.moving[0].any())
    assert steps2[-100:] == [0.0] * 100


def test_a_reversed_command_stops_the_rod_first():
    s = _gate(dz_counts=0.0, delay=0.1, ramp=0.05)
    rod = torch.zeros(1, 6)
    rod, _ = _drive(s, torch.full((1, 6), 0.05), rod, 60)                           # moving +
    assert bool(s.moving[0].all())
    step = s.rod_gate("hip", torch.full((1, 6), -0.05), rod, torch.zeros(1, 6), 1e-4, DT)
    assert torch.equal(step, torch.zeros(1, 6)) and not bool(s.moving[0].any())     # stops, no instant reversal
    rod, steps = _drive(s, torch.full((1, 6), -0.05), rod, 40)
    first = next(i for i, v in enumerate(steps) if v != 0.0)
    assert abs(first - (round(0.1 / DT) - 2)) <= 1 and steps[first] < 0             # a fresh breakaway (t_wait counted 1)


def test_hip_and_knee_states_are_separate_and_reset_clears_them():
    s = _gate(dz_counts=0.0, delay=0.0, ramp=0.1, n=3)
    _drive(s, torch.full((3, 6), 0.05), torch.zeros(3, 6), 10, joint="hip")
    assert bool(s.moving[0].all()) and not bool(s.moving[1].any())
    s.reset(None, torch.tensor([1]))
    assert bool(s.moving[0][[0, 2]].all()) and not bool(s.moving[0][1].any())
    assert float(s.v_frac[0][1].abs().max()) == 0.0 and float(s.t_wait[0][1].abs().max()) == 0.0


def test_the_gate_takes_a_per_env_max_step():
    s = _gate(dz_counts=0.0, delay=0.0, ramp=1e-6, n=2)
    max_step = torch.tensor([[1e-4], [5e-5]])
    step = s.rod_gate("knee", torch.full((2, 6), 0.05), torch.zeros(2, 6), torch.zeros(2, 6), max_step, DT)
    assert torch.allclose(step[:, 0], torch.tensor([1e-4, 5e-5]))


# =============================================================================== D. spec, RNG, draws, reset
@pytest.mark.parametrize("bad", [
    {"kv": [5000.0, 5000.0]},                                                      # kv without ratio / zeta
    {"ratio": [1.0, 1.0]},
    {"ramp_s": [0.5, 0.5]},
    {"deadzone_counts": [5.0, 20.0]},                                              # without ramp
    {"kv": [0.0, 10.0], "ratio": [1.0, 1.0], "zeta": [0.5, 0.5]},
    {"play_mm": [-0.1, 1.0]},
    {"play_mm": [1.0, 0.5]},
    {"zeta": [0.0, 1.0], "kv": [1.0, 2.0], "ratio": [1.0, 1.0]},
    {"zeta": [0.5, 2.5], "kv": [1.0, 2.0], "ratio": [1.0, 1.0]},
    {"toe_in": [float("nan"), 1.0]},
    {"toe_in": [0.0]},
    {"rod_obs": 1},
    {},                                                                            # arms nothing
])
def test_spec_refusals(bad):
    with pytest.raises(ValueError):
        sd.check_spec(OFF | bad)


def test_spec_key_refusals_and_normal_form():
    with pytest.raises(ValueError):
        sd.check_spec(OFF | {"bogus": 1, "rod_obs": True})
    spec = dict(OFF)
    del spec["toe_in"]
    with pytest.raises(ValueError):
        sd.check_spec(spec | {"rod_obs": True})
    out = sd.check_spec(FULL)
    assert out["kv"] == (2500.0, 10000.0) and out["rod_obs"] is True and set(out) == set(sd.SPEC_KEYS)


def test_build_needs_the_six_legs():
    with pytest.raises(ValueError):
        sd.SlopDR(FULL, 2, "cpu", 0, legs=("FL", "FR", "ML", "MR", "RL"), yaw_legs=sd.LEGS, linkage=linkage)
    with pytest.raises(ValueError):
        sd.SlopDR(FULL, 2, "cpu", 0, legs=sd.LEGS, yaw_legs=(), linkage=linkage)    # yaw armed, no Body_Hip joints
    sd.SlopDR(_spec(rod_obs=True), 2, "cpu", 0, legs=sd.LEGS, yaw_legs=(), linkage=linkage)


def test_the_seed_is_salted_and_distinct_from_the_other_private_streams():
    assert sd.SLOP_DR_SEED_SALT == int.from_bytes(b"legslop", "big")
    assert sd.slop_dr_seed(None) == sd.slop_dr_seed(0) == sd.SLOP_DR_SEED_SALT
    payload_salt = int(re.search(r"^PAYLOAD_SEED_SALT = (0x[0-9A-Fa-f]+)", OMNI_EVENTS_PY.read_text(), re.M).group(1), 16)
    salts = {sd.SLOP_DR_SEED_SALT, rsd.ROD_SPEED_DR_SEED_SALT, dsk.sp.STRESS_PUSH_SEED_SALT,
             dsk.so.STRESS_OBS_SEED_SALT, payload_salt}
    assert len(salts) == 5
    for env_seed in (None, 0, 1, 3, 17, 18, 19, 1000):
        base = 0 if env_seed is None else env_seed
        seeds = {sd.slop_dr_seed(env_seed), rsd.rod_speed_dr_seed(env_seed), dsk.sp.stress_push_seed(env_seed),
                 dsk.so.stress_obs_seed(env_seed), base + payload_salt}
        assert len(seeds) == 5, env_seed


def test_unarmed_builds_nothing_and_leaves_the_global_rng_alone(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a torch.Generator was built for an unarmed cfg")
    monkeypatch.setattr(torch, "Generator", boom)
    torch.manual_seed(5)
    state = torch.get_rng_state().clone()
    term = SimpleNamespace()
    for cfg in (SimpleNamespace(), SimpleNamespace(slop_dr=None), SimpleNamespace(slop_dr={})):
        assert sd.build_slop_dr(cfg, term, SimpleNamespace(), linkage) is None
    assert torch.equal(torch.get_rng_state(), state) and vars(term) == {}


def test_draws_replicate_a_private_generator_in_env_id_order_and_the_global_rng_is_untouched():
    n, seed = 6, 19
    torch.manual_seed(1)
    state = torch.get_rng_state().clone()
    s = _slop(n=n, seed=seed)
    g = torch.Generator().manual_seed(sd.slop_dr_seed(seed))
    for ids in ([4, 0, 2], None, [5]):
        rows = list(range(n)) if ids is None else ids
        u = torch.rand((len(rows), sd.N_DRAW_COLS), generator=g, dtype=torch.float64)
        s.reset(None, None if ids is None else torch.tensor(ids))
        a, b = sd.DRAW_COLS["toe_in"]
        assert torch.allclose(s.toe_in[rows].double(), 5.5 * u[:, a:b], atol=1e-6)
        a, b = sd.DRAW_COLS["kv"]
        lo, hi = math.log(2500.0), math.log(10000.0)
        assert torch.allclose(s.kv[rows].double(), torch.exp(lo + (hi - lo) * u[:, a:b]), rtol=1e-6)
        a, b = sd.DRAW_COLS["home_knee_mag"]
        c, d = sd.DRAW_COLS["home_knee_sign"]
        want = torch.where(u[:, c:d] < 0.5, 1.0, -1.0).double() * 20.0 * u[:, a:b]
        assert torch.allclose(s.home_counts[1][rows].double(), want, atol=1e-5)
    assert torch.equal(torch.get_rng_state(), state)


def test_one_knobs_draws_do_not_depend_on_the_other_knobs():
    alone = _slop(_spec(toe_in=[0.0, 5.5]), n=8)
    every = _slop(n=8)
    for s in (alone, every):
        s.reset(None, None)
        s.reset(None, torch.tensor([3, 1]))
    assert torch.equal(alone.toe_in, every.toe_in)


def test_reset_redraws_only_the_reset_envs():
    s = _slop(n=8)
    s.reset(None, None)
    before = {k: v.clone() for k, v in (("kv", s.kv), ("toe", s.toe_in), ("dz", s.dz[1]), ("band", s.band[0]))}
    s.reset(None, torch.tensor([2, 5]))
    keep = [0, 1, 3, 4, 6, 7]
    for key, t in (("kv", s.kv), ("toe", s.toe_in), ("dz", s.dz[1]), ("band", s.band[0])):
        assert torch.equal(t[keep], before[key][keep]), key
        assert not torch.equal(t[[2, 5]], before[key][[2, 5]]), key


def test_ranges_are_honoured():
    s = _slop(n=4096, seed=3)
    s.reset(None, None)
    assert 2500 - 1e-3 <= float(s.kv.min()) and float(s.kv.max()) <= 10000 + 1e-3
    assert float(s.ratio.min()) >= 1 / 3 - 1e-6 and float(s.ratio.max()) <= 3 + 1e-6
    logk = torch.log(s.kv.double())
    assert float(logk.mean()) == pytest.approx((math.log(2500) + math.log(10000)) / 2, abs=0.02)   # log-uniform
    assert float(s.home_counts[0].abs().max()) <= 15 + 1e-4 and float(s.home_counts[1].abs().max()) <= 20 + 1e-4
    frac_neg = float((s.home_counts[0] < 0).double().mean())
    assert 0.45 < frac_neg < 0.55                                                   # random sign
    assert float(s.toe_in.min()) >= 0 and float(s.toe_in.max()) <= 5.5
    for j in (0, 1):
        assert float(s.dz_counts[j].min()) >= 5 - 1e-5 and float(s.dz_counts[j].max()) <= 20 + 1e-5
        assert float(s.delay[j].max()) <= 0.8 + 1e-6 and float(s.ramp[j].min()) >= 0.2 - 1e-6
        assert 0.0 <= float(s.stop_frac[j].min()) and float(s.stop_frac[j].max()) <= 1.0
    assert torch.allclose(s.dL[0], s.home_counts[0] / sd.HIP_COUNTS_PER_MM / 1000.0)
    assert torch.allclose(s.dL[1], s.home_counts[1] / sd.KNEE_COUNTS_PER_MM / 1000.0)
    one = _slop(_spec(deadzone_counts=[12.0, 12.0], ramp_s=[0.5, 0.5]), n=3)
    one.reset(None, None)
    assert float(one.delay[0].abs().max()) == 0.0 and torch.all(one.dz_counts[1] == 12.0)


def test_gains_are_per_leg_by_name():
    s = _slop(_spec(kv=[5000.0, 5000.0], ratio=[1.0, 1.0], zeta=[0.5, 0.5]), n=2, legs=TERM_LEGS)
    s.reset(None, None)
    for i, leg in enumerate(TERM_LEGS):
        k_h, k_k, d_h, d_k = sd.joint_gains(5000.0, 1.0, 0.5, 0.5, sd.RUN8_JZ[leg], sd.RUN8_ROD_ARM[leg])
        assert float(s.k[0][1, i]) == pytest.approx(k_h, rel=1e-6) and float(s.k[1][1, i]) == pytest.approx(k_k, rel=1e-6)
        assert float(s.d[0][1, i]) == pytest.approx(d_h, rel=1e-6) and float(s.d[1][1, i]) == pytest.approx(d_k, rel=1e-6)


class _Act:
    def __init__(self, n, joint_indices, k0, d0):
        self.joint_indices = torch.tensor(joint_indices)
        self.stiffness = torch.full((n, len(joint_indices)), k0)
        self.damping = torch.full((n, len(joint_indices)), d0)


class _GainAsset:
    def __init__(self, n, pitch, knee):
        self.num_joints = 30
        self.writes = []
        self.actuators = {"hip_femur": _Act(n, pitch, 16000.0, 600.0), "femur_tibia": _Act(n, knee, 6000.0, 200.0),
                          "other": _Act(n, [0, 1], 2000.0, 40.0)}

    def write_joint_stiffness_to_sim(self, value, joint_ids=None, env_ids=None):
        self.writes.append(("k", value.clone(), list(joint_ids), env_ids.clone()))

    def write_joint_damping_to_sim(self, value, joint_ids=None, env_ids=None):
        self.writes.append(("d", value.clone(), list(joint_ids), env_ids.clone()))


def test_reset_writes_the_reset_envs_gains_to_physx_and_the_actuators_and_logs(capsys):
    n = 5
    pitch, knee = [12, 7, 9, 13, 8, 10], [20, 15, 17, 21, 16, 18]                   # leg order = TERM_LEGS
    asset = _GainAsset(n, pitch=[7, 8, 9, 10, 12, 13], knee=[15, 16, 17, 18, 20, 21])
    log_dict = {"keep": 1.0}
    term = SimpleNamespace(_asset=asset, _pitch_joint_ids=pitch, _knee_joint_ids=knee,
                           _env=SimpleNamespace(extras={"log": log_dict}))
    s = _slop(n=n)
    s.reset(term, torch.tensor([3, 1]))
    out = capsys.readouterr().out
    assert out.count("[SLOP]") == 1 and f"seed={sd.slop_dr_seed(19)}" in out
    kinds = [(w[0], w[2]) for w in asset.writes]
    assert kinds == [("k", pitch), ("d", pitch), ("k", knee), ("d", knee)]
    for kind, value, jids, env_ids in asset.writes:
        assert env_ids.tolist() == [3, 1]
        j = 0 if jids == pitch else 1
        src = s.k[j] if kind == "k" else s.d[j]
        assert torch.equal(value, src[[3, 1]])
    hip_act = asset.actuators["hip_femur"]
    for c, jid in enumerate(pitch):
        local = [7, 8, 9, 10, 12, 13].index(jid)
        assert float(hip_act.stiffness[3, local]) == float(s.k[0][3, c])
        assert float(hip_act.damping[1, local]) == float(s.d[0][1, c])
    assert torch.all(hip_act.stiffness[[0, 2, 4]] == 16000.0)                       # other envs untouched
    assert torch.all(asset.actuators["other"].stiffness == 2000.0)
    assert log_dict["keep"] == 1.0
    for key in ("SLOP/kv_lo", "SLOP/kv_hi", "SLOP/kv_mean", "SLOP/k_hip_min", "SLOP/k_knee_max", "SLOP/d_hip_mean",
                "SLOP/toe_in_mean", "SLOP/home_hip_counts_min", "SLOP/home_knee_abs_counts_max",
                "SLOP/play_mm_max", "SLOP/band_hip_rad_mean", "SLOP/yaw_counts_mean", "SLOP/deadzone_counts_mean",
                "SLOP/breakaway_s_max", "SLOP/ramp_s_min", "SLOP/off_hip_rad_mean", "SLOP/rod_obs"):
        assert key in log_dict and log_dict[key].ndim == 0, key
    assert float(log_dict["SLOP/kv_lo"]) == 2500.0 and float(log_dict["SLOP/rod_obs"]) == 1.0
    s.reset(term, torch.tensor([0]))
    assert capsys.readouterr().out == ""                                            # one line per instance
    only = _slop(_spec(toe_in=[1.0, 2.0]), n=n)
    only_log = only.reset(None, None)
    assert set(only_log) == {"SLOP/toe_in_lo", "SLOP/toe_in_hi", "SLOP/toe_in_mean", "SLOP/toe_in_min",
                             "SLOP/toe_in_max", "SLOP/off_hip_rad_mean", "SLOP/off_hip_rad_min", "SLOP/off_hip_rad_max",
                             "SLOP/off_knee_rad_mean", "SLOP/off_knee_rad_min", "SLOP/off_knee_rad_max", "SLOP/rod_obs",
                             "SLOP/resync_out_of_domain"}


def test_no_gain_writes_without_kv():
    asset = _GainAsset(3, pitch=list(range(6)), knee=list(range(6, 12)))
    term = SimpleNamespace(_asset=asset, _pitch_joint_ids=list(range(6)), _knee_joint_ids=list(range(6, 12)))
    s = _slop({**FULL, "kv": None, "ratio": None, "zeta": None}, n=3)
    s.reset(term, None)
    assert asset.writes == []


# =============================================================================== E. frames: physical target, re-sync
def _frame_term(n, mount, gen):
    th = (torch.rand(n, 6, generator=gen) - 0.5) * 0.5
    tk = (torch.rand(n, 6, generator=gen) - 0.5) * 0.5 + 0.2
    return th, tk


@pytest.mark.parametrize("mount", ["hip_plate", "femur"])
def test_resync_inverse_round_trips_through_the_forward_map(mount):
    n = 16
    gen = torch.Generator().manual_seed(4)
    s = _slop(_spec(kv=[2500.0, 10000.0], ratio=[1 / 3, 3.0], zeta=[0.5, 0.5], toe_in=[0.0, 2.0],
                    home_hip_counts=[0.0, 15.0], home_knee_counts=[0.0, 20.0]), n=n)
    s.reset(None, None)
    th_live, tk_live = _frame_term(n, mount, gen)
    term = SimpleNamespace(_hip_rod_len=torch.zeros(n, 6), _knee_rod_len=torch.zeros(n, 6))
    sync = torch.ones(n, dtype=torch.bool)
    sync[3] = False
    s.resync(term, sync, th_live.double(), tk_live.double(), mount)
    assert torch.equal(term._hip_rod_len[3], torch.zeros(6))                         # only the synced envs
    term._hip_rod_len[3] = linkage.hip_actuator_length(th_live[3])
    term._knee_rod_len[3] = linkage.knee_actuator_length(th_live[3], tk_live[3], mount=mount)
    rows = sync.nonzero().flatten()
    enc_h = linkage.hip_angle_from_length(term._hip_rod_len.double())
    enc_k = linkage.knee_angle_from_length(term._knee_rod_len.double(), enc_h, mount=mount)
    ph, pk = s.physical_targets(term, enc_h, enc_k, mount)
    assert torch.allclose(ph[rows].double(), th_live[rows].double(), atol=2e-5)
    assert torch.allclose(pk[rows].double(), tk_live[rows].double(), atol=2e-5)
    # the encoder reads the physical pose minus the offsets: it differs from the live pose by about the offsets
    assert float((enc_h[rows] - th_live[rows]).abs().max()) > 1e-3


def test_physical_targets_are_the_encoder_ones_when_nothing_hidden_is_armed():
    n = 3
    s = _slop(_spec(play_mm=[0.5, 1.0], rod_obs=True), n=n)
    s.reset(None, None)
    term = SimpleNamespace(_hip_rod_len=torch.full((n, 6), 0.55), _knee_rod_len=torch.full((n, 6), 0.55))
    th, tk = torch.randn(n, 6), torch.randn(n, 6)
    ph, pk = s.physical_targets(term, th, tk, "hip_plate")
    assert ph is th and pk is tk
    s.resync(term, torch.ones(n, dtype=torch.bool), th, tk, "hip_plate")            # nothing hidden: today's sync stands
    assert torch.equal(term._hip_rod_len, torch.full((n, 6), 0.55))


def test_the_physical_rod_is_clamped_to_the_geometric_domain_not_the_window():
    """Fix round M1: ``rod + dL`` past the stroke window still maps to its own angle (no window clamp); only a rod
    outside the linkage's geometric domain saturates there."""
    n = 2
    s = _slop(_spec(home_hip_counts=[200.0, 200.0]), n=n)
    s.reset(None, None)
    term = SimpleNamespace(_hip_rod_len=torch.full((n, 6), linkage.HIP_LEN_MAX_M),
                           _knee_rod_len=torch.full((n, 6), (linkage.KNEE_LEN_MIN_M + linkage.KNEE_LEN_MAX_M) / 2))
    enc = linkage.hip_angle_from_length(term._hip_rod_len)
    ph, _ = s.physical_targets(term, enc, torch.zeros(n, 6), "hip_plate")
    assert torch.allclose(ph, linkage.hip_angle_from_length(term._hip_rod_len + s.dL[0]), atol=1e-6)
    assert bool((term._hip_rod_len + s.dL[0] > linkage.HIP_LEN_MAX_M).any())         # some legs really are past it
    lo, hi = sd.hip_geo_bounds(linkage)
    s.dL[0].fill_(10.0)
    ph_far, _ = s.physical_targets(term, enc, torch.zeros(n, 6), "hip_plate")
    assert torch.allclose(ph_far, linkage.hip_angle_from_length(torch.full((n, 6), hi)), atol=1e-6)


@pytest.mark.parametrize("mount", ["hip_plate", "femur"])
def test_the_geometric_bounds_are_where_the_angle_maps_invert(mount):
    lo, hi = sd.hip_geo_bounds(linkage)
    th = torch.linspace(-3.0, 3.0, 20001, dtype=torch.float64)
    lengths = linkage.hip_actuator_length(th)
    assert float(lengths.min()) == pytest.approx(lo, abs=1e-6) and float(lengths.max()) == pytest.approx(hi, abs=1e-6)
    inside = torch.linspace(lo + 1e-6, hi - 1e-6, 101, dtype=torch.float64)
    assert torch.allclose(linkage.hip_actuator_length(linkage.hip_angle_from_length(inside)), inside, atol=1e-9)
    h = torch.full((101,), 0.2, dtype=torch.float64)
    klo, khi = sd.knee_geo_bounds(linkage, h, mount)
    kin = torch.linspace(0.0, 1.0, 101, dtype=torch.float64) * (torch.as_tensor(khi) - klo - 2e-6) + klo + 1e-6
    back = linkage.knee_actuator_length(h, linkage.knee_angle_from_length(kin, h, mount=mount), mount=mount)
    assert torch.allclose(back, kin, atol=1e-9)
    tk = torch.linspace(-3.0, 3.0, 20001, dtype=torch.float64)
    kl = linkage.knee_actuator_length(torch.full_like(tk, 0.2), tk, mount=mount)
    assert float(kl.min()) == pytest.approx(float(torch.as_tensor(klo).reshape(-1)[0]), abs=1e-6)
    assert float(kl.max()) == pytest.approx(float(torch.as_tensor(khi).reshape(-1)[0]), abs=1e-6)


_RETRACTED_PROBE = r'''
import importlib.util, json, math, sys
from types import SimpleNamespace
sys.dont_write_bytecode = True
fwd, snt_path, slop_path = sys.argv[1:4]
sys.path.insert(0, fwd)
import torch
import crab_hex_linkage as lk


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sd = load("_probe_slop_dr", slop_path)
snt = load("_probe_sn_table_core", snt_path)
mount = lk.DEFAULT_KNEE_MOUNT
out = {"geom": lk.LEG_GEOMETRY, "mount": mount}
n, dt = 64, 0.005
spec = {k: None for k in sd.RANGE_KEYS}
spec.update(toe_in=[0.0, 5.5], home_hip_counts=[15.0, 15.0], home_knee_counts=[20.0, 20.0], rod_obs=False)
for pose, dtype in (("rod_min", torch.float64), ("knee_folded", torch.float64), ("rod_min", torch.float32),
                    ("knee_folded", torch.float32)):
    r = snt.retracted_pose(pose)
    th0, tk0 = float(r["hip_rad"]), float(r["knee_left_rad"])
    s = sd.SlopDR(spec, n, "cpu", 3, legs=sd.LEGS, yaw_legs=sd.LEGS, linkage=lk)
    s.reset(None, None)
    th = torch.full((n, 6), th0, dtype=dtype)
    tk = torch.full((n, 6), tk0, dtype=dtype)
    term = SimpleNamespace(_hip_rod_len=torch.zeros(n, 6, dtype=dtype), _knee_rod_len=torch.zeros(n, 6, dtype=dtype))
    s.resync(term, torch.ones(n, dtype=torch.bool), th, tk, mount)
    enc_h = lk.hip_angle_from_length(term._hip_rod_len)
    enc_k = lk.knee_angle_from_length(term._knee_rod_len, enc_h, mount=mount)
    ph, pk = s.physical_targets(term, enc_h, enc_k, mount)
    hip_out = (term._hip_rod_len < lk.HIP_LEN_MIN_M) | (term._hip_rod_len > lk.HIP_LEN_MAX_M)
    knee_out = (term._knee_rod_len < lk.KNEE_LEN_MIN_M) | (term._knee_rod_len > lk.KNEE_LEN_MAX_M)
    # the old window clamp, for contrast: how far its targets would have jumped
    old = SimpleNamespace(_hip_rod_len=term._hip_rod_len.clamp(lk.HIP_LEN_MIN_M, lk.HIP_LEN_MAX_M),
                          _knee_rod_len=term._knee_rod_len.clamp(lk.KNEE_LEN_MIN_M, lk.KNEE_LEN_MAX_M))
    oh = lk.hip_angle_from_length(old._hip_rod_len)
    oph, opk = s.physical_targets(old, oh, lk.knee_angle_from_length(old._knee_rod_len, oh, mount=mount), mount)
    # the policy holds the pose: the window-clamped command at the rod; today's slew brings the rod in at rod speed
    speeds, steps = [], 0
    for _ in range(4000):
        if not bool(((term._hip_rod_len < lk.HIP_LEN_MIN_M) | (term._hip_rod_len > lk.HIP_LEN_MAX_M)
                     | (term._knee_rod_len < lk.KNEE_LEN_MIN_M) | (term._knee_rod_len > lk.KNEE_LEN_MAX_M)).any()):
            break
        for rod, lo, hi, v in ((term._hip_rod_len, lk.HIP_LEN_MIN_M, lk.HIP_LEN_MAX_M, lk.HIP_SPEED_M_S),
                               (term._knee_rod_len, lk.KNEE_LEN_MIN_M, lk.KNEE_LEN_MAX_M, lk.KNEE_SPEED_M_S)):
            dl = (rod.clamp(lo, hi) - rod).clamp(-v * dt, v * dt)
            rod += dl
            speeds.append(float(dl.abs().max()) / dt / v)
        steps += 1
    out[f"{pose}/{str(dtype).split('.')[-1]}"] = {"th_deg": math.degrees(th0), "tk_deg": math.degrees(tk0),
                 "err_h": float((ph - th).abs().max()), "err_k": float((pk - tk).abs().max()),
                 "frac_out": float((hip_out | knee_out).double().mean()),
                 "old_jump_deg": math.degrees(max(float((oph - th).abs().max()), float((opk - tk).abs().max()))),
                 "out_of_domain": int(s.resync_out_of_domain), "slew_steps": steps,
                 "max_speed_frac": max(speeds) if speeds else 0.0}
print(json.dumps(out))
'''


@pytest.fixture(scope="module")
def retracted_round_trip():
    """The table test's retracted starts (sn_table_core.retracted_pose) on the measured leg, in a CHILD process."""
    snt = OMNI / "experiments" / "2026-10-11_stand_network" / "scripts" / "sn_table_core.py"
    env = {"PATH": "/usr/bin:/bin", "KRABBY_PLANT": "A15+B_hw1124", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24",
           "KRABBY_HIP_ACTUATOR": "yh8_500", "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", _RETRACTED_PROBE, str(FWD_MDP), str(snt), str(SLOP_PY)],
                       capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["geom"] == "hw_2026_11_24" and out["mount"] == "femur"
    return out


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("pose", ["rod_min", "knee_folded"])
def test_retracted_starts_round_trip_with_toe_and_home_at_their_max(retracted_round_trip, pose, dtype):
    """Fix round M1: TOE 0:5.5 + HOME at their max (15 / 20 counts) at the table test's retracted starts (0.5 deg inside
    the rod-window ends): the physical target IS the live pose (no jump), the encoder rods really leave the window, and
    the ordinary slew brings them back at no more than the rated rod speed. The arithmetic round-trips to 1e-6 rad in
    float64; with the action term's float32 rod state the residual is float32 rod quantization (< 1e-5 rad)."""
    r = retracted_round_trip[f"{pose}/{dtype}"]
    tol = 1e-6 if dtype == "float64" else 1e-5
    assert r["err_h"] < tol and r["err_k"] < tol, r
    assert r["frac_out"] > 0.2, r                       # the case the window clamp broke
    assert r["old_jump_deg"] > 1.0, r                   # ... and it did jump
    assert r["out_of_domain"] == 0, r
    assert 0 < r["slew_steps"] < 4000 and r["max_speed_frac"] <= 1.0 + 1e-6, r


def test_resync_is_unclamped_like_todays_rigid_sync():
    """An encoder rod just outside the window (inside the geometry) is kept as is: no clamp, nothing counted."""
    n = 2
    s = _slop(_spec(home_hip_counts=[15.0, 15.0]), n=n)
    s.reset(None, None)
    s.dL[0].fill_(-0.004)                                                # rod = len + 4 mm
    th = torch.full((n, 6), float(linkage.hip_angle_from_length(torch.tensor(linkage.HIP_LEN_MAX_M - 0.001))))
    tk = torch.full((n, 6), 0.2)
    term = SimpleNamespace(_hip_rod_len=torch.zeros(n, 6), _knee_rod_len=torch.zeros(n, 6))
    s.resync(term, torch.ones(n, dtype=torch.bool), th, tk, "hip_plate")
    assert torch.allclose(term._hip_rod_len, torch.full((n, 6), linkage.HIP_LEN_MAX_M + 0.003), atol=1e-6)
    assert int(s.resync_out_of_domain) == 0


def test_build_refuses_any_leg_geometry_but_the_measured_legs():
    """Fix round m1: every embedded constant is hw1124's."""
    names = [f"{leg}_Hip_Femur_RevoluteJoint" for leg in sd.LEGS]
    term = SimpleNamespace(_asset=SimpleNamespace(joint_names=names), _pitch_joint_ids=list(range(6)),
                           num_envs=2, device="cpu")
    cfg = SimpleNamespace(slop_dr=dict(FULL | {"yaw_counts": None}))
    assert linkage.LEG_GEOMETRY != "hw_2026_11_24"                        # this process runs the legacy leg
    with pytest.raises(ValueError, match="hw_2026_11_24"):
        sd.build_slop_dr(cfg, term, SimpleNamespace(), linkage)
    with pytest.raises(ValueError, match="hw_2026_11_24"):
        sd.build_slop_dr(cfg, term, SimpleNamespace(), SimpleNamespace())
    assert sd.build_slop_dr(SimpleNamespace(), term, SimpleNamespace(), linkage) is None    # unarmed: no check at all
    s = sd.build_slop_dr(cfg, term, SimpleNamespace(), HW_LINKAGE_STANDIN)
    assert isinstance(s, sd.SlopDR) and sd.HW_LEG_GEOMETRY == "hw_2026_11_24"


# =============================================================================== F. the action term, lifted
def _u(code: str) -> str:
    """``code`` in ``ast.unparse``'s normal form (single quotes)."""
    return ast.unparse(ast.parse(code))


def _hot_methods():
    src, methods = dsk._action_term_methods()
    return src, methods


def _slop_statements(node):
    out = []
    for field_name in ("body", "orelse"):
        for s in getattr(node, field_name, []) or []:
            if "slop" in ast.unparse(s).replace("_slop", "slop"):
                if isinstance(s, ast.Assign) or (isinstance(s, ast.If) and "slop" in ast.unparse(s.test)):
                    out.append(s)
                else:
                    out.extend(_slop_statements(s))
    return out


@pytest.mark.parametrize("name, n_ifs", [("_apply_pitch_linkage", 4), ("apply_actions", 1), ("reset", 1)])
def test_every_hot_path_slop_statement_is_a_guard_or_a_guarded_block(name, n_ifs):
    src, methods = _hot_methods()
    stmts = _slop_statements(methods[name])
    guard = ast.unparse(ast.parse('slop = getattr(self, "_slop", None)'))
    assigns = [s for s in stmts if isinstance(s, ast.Assign)]
    ifs = [s for s in stmts if isinstance(s, ast.If)]
    assert [ast.unparse(a) for a in assigns] == [guard]
    assert len(ifs) == n_ifs and all(ast.unparse(i.test) == "slop is not None" and not i.orelse for i in ifs)
    for i in ifs:
        assert "torch.rand" not in ast.unparse(i)


def test_process_actions_does_not_know_slop_and_init_builds_it_last():
    src, methods = _hot_methods()
    assert "slop" not in ast.unparse(methods["process_actions"])
    init = methods["__init__"].body
    assert ast.unparse(init[-1]) == "self._slop = build_slop_dr(cfg, self, env, linkage)"
    assert "get_injector(env)" in ast.unparse(init[-3])                             # after the fault injector
    reset = [ast.unparse(s) for s in methods["reset"].body]
    i_fault = next(i for i, s in enumerate(reset) if s.startswith("if fault is not None"))
    assert reset[i_fault + 1] == _u('slop = getattr(self, "_slop", None)')          # after the A2 gain restore
    text = ACTIONS_PY.read_text()
    assert "from parkour_tasks.crab_hex_forward_task.mdp.slop_dr import build_slop_dr" in text


def test_the_slew_hooks_sit_before_the_fault_hooks_and_the_target_hook_before_after_linkage():
    _, methods = _hot_methods()
    body = ast.unparse(methods["_apply_pitch_linkage"])
    assert body.index("slop.rod_gate('hip'") < body.index("fault.rod_dlam(self, 'hip'")
    assert body.index("slop.rod_gate('knee'") < body.index("fault.rod_dlam(self, 'knee'")
    assert body.index("slop.resync(") < body.index("if self._lpf_alpha is not None:\n            self._hip_rod_cmd_lpf[sync]")
    assert body.index("slop.after_linkage(") < body.index("fault.after_linkage(self)")
    aa = ast.unparse(methods["apply_actions"])
    assert aa.index("cam_shaft_to_hip(") < aa.index("slop.yaw_targets(") < aa.index(
        "self._asset.set_joint_position_target(theta_hip")


class _Asset(mkt._Asset):
    def __init__(self, n, gen=None):
        super().__init__(n)
        gen = gen or torch.Generator().manual_seed(8)
        self.data.joint_pos = (torch.rand(n, 12, generator=gen) - 0.5) * 0.4
        self.data.joint_vel = torch.randn(n, 12, generator=gen) * 0.1
        self.vel_targets = {}

    def set_joint_velocity_target(self, t, joint_ids):
        self.vel_targets[tuple(joint_ids)] = t.clone()


def _term(n=4, slop=..., knee_sign=None, gen_seed=8):
    t, _ = mkt._action_term(n)
    t._asset = _Asset(n, torch.Generator().manual_seed(gen_seed))
    if knee_sign is not None:
        t._knee_sign = knee_sign
    if slop is not ...:
        t._slop = slop
    return t


def _run(t, steps=30, seed=2):
    gen = torch.Generator().manual_seed(seed)
    trace = []
    for _ in range(steps):
        t._processed_actions = torch.randn(t._hip_rod_len.shape[0], 18, generator=gen) * 0.6
        t._apply_pitch_linkage()
        trace.append({**{f"p{k}": v.clone() for k, v in t._asset.pos_targets.items()},
                      **{f"v{k}": v.clone() for k, v in t._asset.vel_targets.items()},
                      "hip": t._hip_rod_len.clone(), "knee": t._knee_rod_len.clone(),
                      "hs": t.hip_rod_speed.clone(), "ks": t.knee_rod_speed.clone()})
    return trace


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        for k in x:
            assert torch.equal(x[k], y[k]), k


def test_unarmed_absent_and_none_are_bitwise_the_same_path():
    sign = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]])
    _same(_run(_term(slop=..., knee_sign=sign)), _run(_term(slop=None, knee_sign=sign)))


def test_armed_with_every_effect_neutral_is_bitwise_todays_targets():
    """ROD_OBS alone arms the object (its hooks run every substep) but changes no physics: the same rods, rod speeds
    and joint targets as the unarmed path, bit for bit; the encoder angles are exposed."""
    n = 4
    sign = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]])
    plain = _term(n, slop=None, knee_sign=sign)
    s = sd.SlopDR(_spec(rod_obs=True), n, "cpu", 0, legs=sd.LEGS, yaw_legs=sd.LEGS, linkage=linkage)
    armed = _term(n, slop=s, knee_sign=sign)
    s.reset(armed, None)
    _same(_run(plain), _run(armed))
    hip_ids, knee_ids = tuple(armed._pitch_joint_ids), tuple(armed._knee_joint_ids)
    assert torch.equal(armed.hip_rod_angle, armed._asset.pos_targets[hip_ids])
    assert torch.equal(armed.knee_rod_angle, armed._asset.pos_targets[knee_ids])
    # a zero-width gate and zero offsets are not "off" (the gate ramps), so neutrality is only claimed for ROD_OBS


def test_armed_targets_are_physical_and_the_band_is_applied():
    n = 4
    sign = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]])
    spec = _spec(toe_in=[2.0, 5.0], home_hip_counts=[5.0, 15.0], home_knee_counts=[5.0, 20.0], play_mm=[0.5, 1.0])
    s = sd.SlopDR(spec, n, "cpu", 3, legs=sd.LEGS, yaw_legs=sd.LEGS, linkage=linkage)
    t = _term(n, slop=s, knee_sign=sign)
    s.reset(t, None)
    for _ in range(3):
        t._processed_actions = torch.randn(n, 18, generator=torch.Generator().manual_seed(1)) * 0.3
        t._apply_pitch_linkage()
    km = linkage.DEFAULT_KNEE_MOUNT
    enc_h = linkage.hip_angle_from_length(t._hip_rod_len)
    enc_k = linkage.knee_angle_from_length(t._knee_rod_len, enc_h, mount=km)
    assert torch.equal(t.hip_rod_angle, enc_h) and torch.allclose(t.knee_rod_angle, enc_k * sign)
    ph, pk = s.physical_targets(t, enc_h, enc_k, km)
    live_h = t._asset.data.joint_pos[:, t._pitch_joint_ids]
    live_k = t._asset.data.joint_pos[:, t._knee_joint_ids] * sign
    want_h, _ = sd.dead_band(ph, torch.zeros_like(ph), live_h, torch.zeros_like(ph), s.band[0])
    want_k, _ = sd.dead_band(pk, torch.zeros_like(pk), live_k, torch.zeros_like(pk), s.band[1])
    got_h = t._asset.pos_targets[tuple(t._pitch_joint_ids)]
    got_k = t._asset.pos_targets[tuple(t._knee_joint_ids)]
    assert torch.allclose(got_h, want_h, atol=1e-6) and torch.allclose(got_k, want_k * sign, atol=1e-6)
    assert float((got_h - enc_h).abs().max()) > 1e-3                               # the hidden offsets moved the target
    inside = (ph - live_h).abs() <= s.band[0]
    vel_h = t._asset.vel_targets[tuple(t._pitch_joint_ids)]
    w_live = t._asset.data.joint_vel[:, t._pitch_joint_ids]
    assert torch.equal(vel_h[inside], w_live[inside])                               # passive inside the band


def test_the_rod_gate_runs_inside_the_lifted_slew():
    n = 2
    s = sd.SlopDR(_spec(breakaway_s=[0.1, 0.1], ramp_s=[0.2, 0.2]), n, "cpu", 0, legs=sd.LEGS, yaw_legs=sd.LEGS,
                  linkage=linkage)
    t = _term(n, slop=s)
    s.reset(t, None)
    t._processed_actions = mkt.torch.zeros(n, 18)
    t._processed_actions[:, 6:18] = 0.5
    speeds = []
    for _ in range(40):
        t._apply_pitch_linkage()
        speeds.append(float(t.hip_rod_speed.abs().max()))
    first = next(i for i, v in enumerate(speeds) if v > 0)
    assert abs(first - (round(0.1 / DT) - 1)) <= 1                                   # the breakaway delay, then motion
    assert speeds[first] < 0.1 * linkage.HIP_SPEED_M_S and max(speeds) <= linkage.HIP_SPEED_M_S * (1 + 1e-5)


def test_yaw_band_uses_the_cam_leg_order():
    n = 3
    cam_legs = ("RR", "FL", "MR", "ML", "FR", "RL")
    s = sd.SlopDR(_spec(yaw_counts=[20.0, 40.0]), n, "cpu", 5, legs=sd.LEGS, yaw_legs=cam_legs, linkage=linkage)
    s.reset(None, None)
    ids = [30, 31, 32, 33, 34, 35]
    jp = torch.zeros(n, 40)
    jv = torch.zeros(n, 40)
    jv[:, ids] = 0.7
    term = SimpleNamespace(_cam_hip_joint_ids=ids, _asset=SimpleNamespace(data=SimpleNamespace(joint_pos=jp, joint_vel=jv)))
    tgt = torch.full((n, 6), 0.2)
    pos, vel = s.yaw_targets(term, tgt, torch.full((n, 6), -1.0))
    for c, leg in enumerate(cam_legs):
        b = s.band_yaw[:, sd.LEGS.index(leg)]
        assert torch.allclose(pos[:, c], torch.where(0.2 <= b, torch.zeros(n), 0.2 - b))
    s2 = sd.SlopDR(_spec(yaw_counts=[200.0, 200.0]), n, "cpu", 5, legs=sd.LEGS, yaw_legs=cam_legs,
                   linkage=linkage)
    s2.reset(None, None)
    pos2, vel2 = s2.yaw_targets(term, torch.full((n, 6), 0.05), torch.full((n, 6), -1.0))
    assert torch.equal(pos2, torch.zeros(n, 6)) and torch.equal(vel2, torch.full((n, 6), 0.7))   # inside: free
    off = sd.SlopDR(_spec(play_mm=[1.0, 1.0]), n, "cpu", 5, legs=sd.LEGS, yaw_legs=(), linkage=linkage)
    a, b = torch.randn(n, 6), torch.randn(n, 6)
    assert off.yaw_targets(term, a, b) == (a, b)


# =============================================================================== G. the observation hook
def _obs_term(n, slop_spec, pending, gen_seed=4):
    s = sd.SlopDR(slop_spec, n, "cpu", 0, legs=sd.LEGS, yaw_legs=sd.LEGS, linkage=linkage)
    s.reset(None, None)
    gen = torch.Generator().manual_seed(gen_seed)
    pids, kids = [6, 7, 8, 9, 10, 11], [12, 13, 14, 15, 16, 17]
    jp = torch.zeros(n, 24)
    jp[:, pids] = (torch.rand(n, 6, generator=gen) - 0.5) * 0.4
    jp[:, kids] = ((torch.rand(n, 6, generator=gen) - 0.5) * 0.4 + 0.2) * SIGN6
    default = torch.randn(n, 24, generator=gen)
    term = SimpleNamespace(_pitch_joint_ids=pids, _knee_joint_ids=kids, _knee_sign=SIGN6,
                           hip_rod_angle=torch.randn(n, 6, generator=gen), knee_rod_angle=torch.randn(n, 6, generator=gen),
                           _rod_sync_needed=torch.tensor(pending))
    asset = SimpleNamespace(data=SimpleNamespace(default_joint_pos=default, joint_pos=jp))
    return s, term, asset, pids, kids


SIGN6 = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]])


def test_rod_obs_replaces_only_the_hip_and_knee_columns():
    n = 3
    s, term, asset, pids, kids = _obs_term(n, _spec(rod_obs=True), [False, True, False])
    default = asset.data.default_joint_pos
    jpd = torch.randn(n, 24)
    before = jpd.clone()
    out = s.rod_obs_delta(term, asset, jpd)
    others = [c for c in range(24) if c not in pids + kids]
    assert torch.equal(out[:, others], before[:, others])
    assert torch.equal(out[[0, 2]][:, pids], (term.hip_rod_angle - default[:, pids])[[0, 2]])
    assert torch.equal(out[[0, 2]][:, kids], (term.knee_rod_angle - default[:, kids])[[0, 2]])
    plain = sd.SlopDR(_spec(play_mm=[1.0, 1.0]), n, "cpu", 0, legs=sd.LEGS, yaw_legs=(), linkage=linkage)
    x = torch.randn(n, 24)
    assert plain.rod_obs_delta(term, asset, x) is x                                 # ROD_OBS off: untouched


@pytest.mark.parametrize("hidden", [False, True])
def test_a_pending_resync_reads_the_encoder_angles_the_resync_will_produce(hidden):
    """Fix round m2: the first observation after a reset is already in the encoder frame -- the angle maps of the
    rods :meth:`resync` is about to write from the live pose (with no hidden offset: the live pose itself)."""
    n = 4
    spec = _spec(rod_obs=True, toe_in=[1.0, 5.5], home_hip_counts=[5.0, 15.0], home_knee_counts=[5.0, 20.0]) \
        if hidden else _spec(rod_obs=True)
    s, term, asset, pids, kids = _obs_term(n, spec, [True, False, True, True])
    out = s.rod_obs_delta(term, asset, torch.zeros(n, 24))
    default = asset.data.default_joint_pos
    live_h = asset.data.joint_pos[:, pids]
    live_k = asset.data.joint_pos[:, kids] * SIGN6
    rods = SimpleNamespace(_hip_rod_len=torch.zeros(n, 6), _knee_rod_len=torch.zeros(n, 6))
    s.resync(rods, torch.ones(n, dtype=torch.bool), live_h, live_k, linkage.DEFAULT_KNEE_MOUNT)
    enc_h = linkage.hip_angle_from_length(rods._hip_rod_len)
    enc_k = linkage.knee_angle_from_length(rods._knee_rod_len, enc_h, mount=linkage.DEFAULT_KNEE_MOUNT)
    if not hidden:                                                       # nothing hidden: today's sync, the live pose
        enc_h = linkage.hip_angle_from_length(linkage.hip_actuator_length(live_h))
        enc_k = linkage.knee_angle_from_length(linkage.knee_actuator_length(live_h, live_k), enc_h)
    rows = [0, 2, 3]
    assert torch.allclose(out[rows][:, pids], (enc_h - default[:, pids])[rows], atol=1e-6)
    assert torch.allclose(out[rows][:, kids], (enc_k * SIGN6 - default[:, kids])[rows], atol=1e-6)
    assert torch.equal(out[1, pids], term.hip_rod_angle[1] - default[1, pids])      # not pending: the term's angles
    gap = float((out[rows][:, pids] - (live_h - default[:, pids])[rows]).abs().max())
    assert (gap > 1e-3) if hidden else (gap < 1e-5)
    never = SimpleNamespace(**{**vars(term), "hip_rod_angle": None, "_rod_sync_needed": torch.zeros(n, dtype=torch.bool)})
    first = s.rod_obs_delta(never, asset, torch.zeros(n, 24))                       # before the first substep
    assert torch.allclose(first[:, pids], enc_h - default[:, pids], atol=1e-6)


def test_the_observation_hook_is_guarded_and_before_the_stress_and_fault_hooks():
    tree = ast.parse(OBSERVATIONS_PY.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CrabHexParkourObservations")
    call = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    body = [ast.unparse(s) for s in call.body]
    i_guard = body.index(_u('slop = getattr(action_term, "_slop", None)'))
    hook = body[i_guard + 1]
    assert hook.startswith("if slop is not None:") and "slop.rod_obs_delta(action_term, self.asset, joint_pos_delta)" in hook
    i_stress = next(i for i, s in enumerate(body) if s.startswith("stress_obs = getattr"))
    i_contact = next(i for i, s in enumerate(body) if s.startswith("contact_fill = self._get_contact_fill()"))
    i_action = next(i for i, s in enumerate(body) if s.startswith("action_term = env.action_manager.get_term"))
    assert i_action < i_contact < i_guard < i_stress
    assert sum("slop" in s for s in body) == 2


def test_the_obs_hook_runs_the_real_slop_on_a_lifted_block():
    """The two hook statements of ``__call__``, exec'd: no ``_slop`` on the action term leaves the very tensor;
    an armed ROD_OBS slop rewrites the hip / knee columns."""
    src = OBSERVATIONS_PY.read_text()
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CrabHexParkourObservations")
    call = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    stmts = [s for s in call.body if "slop" in ast.unparse(s)]
    code = "def run(self, action_term, joint_pos_delta):\n"
    code += "".join("    " + ln + "\n" for ln in "\n".join(dsk._segment(src, s) for s in stmts).splitlines())
    code += "    return joint_pos_delta\n"
    ns = {}
    exec(compile(code, str(OBSERVATIONS_PY), "exec"), ns)
    run = ns["run"]
    n = 2
    s, term, asset, pids, kids = _obs_term(n, _spec(rod_obs=True), [False, False])
    obs_term = SimpleNamespace(asset=asset)
    x = torch.randn(n, 24)
    assert run(obs_term, SimpleNamespace(), x) is x
    assert run(obs_term, SimpleNamespace(_slop=None), x) is x
    term._slop = s
    y = run(obs_term, term, torch.zeros(n, 24))
    default = asset.data.default_joint_pos
    assert torch.equal(y[:, pids], term.hip_rod_angle - default[:, pids])
    assert torch.equal(y[:, kids], term.knee_rod_angle - default[:, kids])
    others = [c for c in range(24) if c not in pids + kids]
    assert torch.equal(y[:, others], torch.zeros(n, len(others)))


# =============================================================================== H. knob off vs the bake commit
#: DESIGN §0: knobs unset, everything is bit-identical to the H19 bake (0809db28).
BAKE_COMMIT = "0809db28"


def _bake_method(name: str) -> str:
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{BAKE_COMMIT}:{ACTIONS_PY.relative_to(REPO).as_posix()}"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"bake commit {BAKE_COMMIT} not readable here")
    assert "slop" not in src, "the reference must predate the slop hooks"
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "CrabHexDelayedJointPositionAction")
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return textwrap.dedent(" " * node.col_offset + ast.get_source_segment(src, node))


@pytest.mark.parametrize("lpf", [None, 0.1])
@pytest.mark.parametrize("unarmed", ["absent", "none"])
def test_knob_off_pitch_linkage_is_bitwise_the_bake_commits(lpf, unarmed):
    ns = {"torch": torch, "math": math, "linkage": linkage}
    exec(compile("from __future__ import annotations\n" + _bake_method("_apply_pitch_linkage"), "bake", "exec"), ns)
    n = 5
    sign = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]])
    new = _term(n, slop=... if unarmed == "absent" else None, knee_sign=sign, gen_seed=3)
    old = _term(n, slop=..., knee_sign=sign, gen_seed=3)
    old._apply_pitch_linkage = types.MethodType(ns["_apply_pitch_linkage"], old)
    for t in (new, old):
        t._lpf_alpha = lpf
        if lpf is not None:
            t._hip_rod_cmd_lpf = t._hip_rod_len.clone()
            t._knee_rod_cmd_lpf = t._knee_rod_len.clone()
        t._rod_speed_scale = torch.tensor([[0.6], [0.8], [1.0], [1.2], [1.35]])
    _same(_run(new, steps=60, seed=9), _run(old, steps=60, seed=9))
    assert not hasattr(new, "hip_rod_angle")                                         # nothing exposed while off


def test_every_draw_is_a_flat_tensor_in_vars_and_the_aliases_stay_live():
    """The step-3 Kit check (``slop_kit_check.slop_draws``) reads ``vars(term._slop)`` tensors only."""
    s = _slop(n=3)
    s.reset(None, None)
    tensors = {k for k, v in vars(s).items() if isinstance(v, torch.Tensor) and v.ndim >= 1}
    for name in ("zeta", "k", "d", "home_counts", "dL", "off", "play_mm", "band", "dz_counts", "dz", "delay", "ramp",
                 "stop_frac"):
        for j, side in enumerate(("hip", "knee")):
            alias = getattr(s, f"{name}_{side}")
            assert alias is getattr(s, name)[j] and f"{name}_{side}" in tensors, (name, side)
    assert {"kv", "ratio", "toe_in", "yaw_counts", "band_yaw"} <= tensors
    k_hip = s.k_hip.clone()
    s.reset(None, torch.tensor([1]))
    assert s.k_hip is s.k[0] and not torch.equal(s.k_hip[1], k_hip[1]) and torch.equal(s.k_hip[0], k_hip[0])
