"""P6a2 PR D (2026-12-18), on CPU: duty mode with the hip pin draws, the drawn pins in the contract's calibration view,
the pin band over the measured mount, and the servos (``crab_hex_forward_task/mdp/duty_servo.py``).

Pinned:

* duty mode builds with ``hip_pin_dr`` (PR B refused it); with the draws armed the law reads the hip's load and its
  damping term through the drawn lever and stops at the drawn rod window; at nominal pins the drawn-pin path equals
  the unpinned one, and with drawn pins the hip force holds the torque through PR A's pinned linkage (child process on
  the SLA08 geometry);
* the contract's hip pin slots hold the draw's offsets in board order (0 with the draws off), and its reset reads the
  reset pose's rods through the drawn pins;
* the default u half-width covers the measured mount; ``set_offsets`` puts a robot exactly on it (window included),
  refuses a dead-centre mount, and the next reset draws again;
* the servos: the law inverted (``duty_for_speed``) moves a rod at the asked speed on the law; q(h) from PR A's table;
  sn3's teacher rule (touchdown ramp, tilt integral sign and clamp, goal ticks); the posture servo's dead band and cap.
"""

from __future__ import annotations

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
MDP = TASKS / "crab_hex_forward_task" / "mdp"
PIN_KNOBS = TASKS / "crab_hex_omni_task" / "config" / "crab_hex" / "pin_knobs.py"
Q_JSON = TASKS / "crab_hex_omni_task/experiments/2026-12-18_p6a2_duty_plant/results/q_sla08_nominal.json"
GEOM = "hw_2026_11_24_sla08"


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


da = _load(MDP / "duty_actuator.py", "duty_actuator__servos_test")
ds = _load(MDP / "duty_servo.py", "duty_servo__servos_test")
hp = _load(MDP / "hip_pin_dr.py", "hip_pin_dr__servos_test")
pk = _load(PIN_KNOBS, "pin_knobs__servos_test")


def _child(code: str) -> dict:
    env = {"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "", "KRABBY_LEG_GEOMETRY": GEOM}
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(MDP)], capture_output=True, text=True, timeout=300,
                       env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


# =============================================================================== A. duty mode with the pin draws
def test_duty_mode_builds_with_the_pin_draws():
    tst = _load(TESTS / "test_duty_actuator.py", "test_duty_actuator__servos_test")
    cfg = SimpleNamespace(duty_actuator={"mode": "duty"}, hip_pin_dr=dict(pk.DEFAULT_HALF_WIDTHS))
    assert isinstance(da.build_duty_actuator(cfg, tst._term(), tst._env(), tst.linkage), da.DutyActuator)


_PIN_PROBE = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from types import SimpleNamespace as NS
import torch
import crab_hex_linkage as L
import duty_actuator as da
import hip_pin_dr as H
res = {}
n = 8
nominal = L.nominal_hip_pins()
gen = torch.Generator().manual_seed(3)
th = (torch.rand(n, 6, generator=gen, dtype=torch.float64) - 0.5) * 1.2
tk = (torch.rand(n, 6, generator=gen, dtype=torch.float64) - 0.5) * 0.8 + 0.6
tau_h = (torch.rand(n, 6, generator=gen, dtype=torch.float64) - 0.5) * 400
tau_k = (torch.rand(n, 6, generator=gen, dtype=torch.float64) - 0.5) * 300
P0 = L.HipPins(*(torch.full_like(th, x) for x in nominal))
f0 = da.rod_forces(L, th, tk, tau_h, tau_k)
f1 = da.rod_forces(L, th, tk, tau_h, tau_k, hip_pins=P0)
res["nominal_pins_equal"] = max(float((a - b).abs().max()) for a, b in zip(f0, f1))
dr = H.HipPinDR({"u_in": 1.25, "d_in": 1.5, "r_in": 0.5, "phase_deg": 5.0}, n, "cpu", 11, linkage=L)
dr.reset()
P = L.HipPins(*(t.double() for t in dr.pins))
fh, fk = da.rod_forces(L, th, tk, tau_h, tau_k, hip_pins=P)
eps = 1e-6
dl = (L.hip_actuator_length(th + eps, P) - L.hip_actuator_length(th - eps, P)) / (2 * eps)
res["mount"] = L.DEFAULT_KNEE_MOUNT
res["drawn_torque_balance"] = float(((fh * dl - tau_h).abs() / tau_h.abs().clamp_min(1.0)).max())
res["drawn_differs"] = float((fh - f0[0]).abs().max())
res["knee_unchanged"] = float((fk - f0[1]).abs().max())

# rod_dlam on a fake term with the draws armed: spy the laws' inputs
def term(pin_dr):
    data = NS(applied_torque=torch.zeros(n, 18), joint_stiffness=torch.zeros(n, 18), joint_vel=torch.zeros(n, 18),
              joint_damping=torch.full((n, 18), 600.0))
    data.applied_torque[:, 6:12] = tau_h.float()
    t = NS(_asset=NS(data=data), _pitch_joint_ids=list(range(6, 12)), _knee_joint_ids=list(range(12, 18)),
           _knee_sign=torch.ones(1, 6), _hip_rod_len=torch.full((n, 6), 0.55),
           _knee_rod_len=torch.full((n, 6), (L.KNEE_LEN_MIN_M + L.KNEE_LEN_MAX_M) / 2))
    if pin_dr is not None:
        t._hip_pin_dr = pin_dr
    return t

seen = {}
def spy(typ):
    def step(dt, force=None, at_lower=None, at_upper=None, force_per_speed=None):
        seen[typ] = (force.clone(), at_lower.clone(), at_upper.clone(), force_per_speed.clone())
        return torch.full((n, 6), 0.2)                                           # a big step: the window clamp shows
    return step

d = da.DutyActuator(n, "cpu", 5, L, 0.005)
for typ in ("hip", "knee"):
    d.laws[typ].step = spy(typ)
thf, tkf = th.float(), tk.float()
t_on = term(dr)
lo, hi = dr.window
t_on._hip_rod_len[:, 0] = hi[:, 0]                                              # leg 0 at its drawn upper end
t_on._hip_rod_len[:, 1] = lo[:, 1]                                              # leg 1 at its drawn lower end
step_on = d.rod_dlam(t_on, "hip", thf, tkf, L.DEFAULT_KNEE_MOUNT, 0.005)
f_on, lo_on, hi_on, c_on = seen["hip"]
want_f = da.rod_forces(L, thf, tkf, tau_h.float(), torch.zeros_like(thf), L.DEFAULT_KNEE_MOUNT, hip_pins=dr.pins)[0]
res["on_force"] = float((f_on - want_f).abs().max())
res["on_damping"] = float((c_on - 600.0 / L.hip_moment_arm(thf, pins=dr.pins).clamp_min(1e-4) ** 2).abs().max()
                          / c_on.abs().max())
res["on_flags"] = [bool(hi_on[:, 0].all()), bool(lo_on[:, 1].all()), bool(hi_on[:, 2:].any() or lo_on[:, 2:].any())]
res["on_window"] = float(((t_on._hip_rod_len + step_on) - hi).abs().max())     # clamped at the DRAWN upper end
res["windows_differ"] = float((hi - L.HIP_LEN_MAX_M).abs().max())
t_off = term(None)
step_off = d.rod_dlam(t_off, "hip", thf, tkf, L.DEFAULT_KNEE_MOUNT, 0.005)
f_off, _, _, c_off = seen["hip"]
want_off = da.rod_forces(L, thf, tkf, tau_h.float(), torch.zeros_like(thf), L.DEFAULT_KNEE_MOUNT)[0]
res["off_force"] = float((f_off - want_off).abs().max())
res["off_damping"] = float((c_off - 600.0 / L.hip_moment_arm(thf).clamp_min(1e-4) ** 2).abs().max() / c_off.abs().max())
res["off_window"] = float(((t_off._hip_rod_len + step_off) - L.HIP_LEN_MAX_M).abs().max())
print(json.dumps(res))
'''


def test_duty_mode_reads_the_drawn_lever_and_window_and_nominal_pins_change_nothing():
    out = _child(_PIN_PROBE)
    assert out["mount"] == "femur"
    assert out["nominal_pins_equal"] < 1e-9
    assert out["drawn_torque_balance"] < 1e-5 and out["drawn_differs"] > 1.0     # PR A's pinned lever, not nominal's
    assert out["knee_unchanged"] == 0.0
    assert out["on_force"] < 1e-3 and out["on_damping"] < 1e-6
    assert out["on_flags"] == [True, True, False]
    assert out["on_window"] < 1e-6 and out["windows_differ"] > 1e-3
    assert out["off_force"] == 0.0 and out["off_damping"] < 1e-6 and out["off_window"] < 1e-6


# =============================================================================== B. the contract's pin slots
co = _load(MDP / "contract_obs.py", "contract_obs__servos_test")
tobs = _load(TESTS / "test_obs_contract.py", "test_obs_contract__servos_test")


class _PinLinkage(tobs._Linkage):
    @staticmethod
    def hip_actuator_length(th, pins=None):
        return 0.55 + 0.1 * th + (0.0 if pins is None else pins.anchor_u)


def test_the_contract_carries_the_drawn_pins_in_board_order_and_reads_the_reset_rods_through_them():
    n = 3
    term = tobs._term(n)
    off = torch.arange(n * 24, dtype=torch.float32).reshape(n, 24) / 100.0
    pins = SimpleNamespace(anchor_u=torch.full((n, 6), 0.01))
    term._hip_pin_dr = SimpleNamespace(offsets=off, rows=lambda ids: SimpleNamespace(anchor_u=pins.anchor_u[ids]))
    s = co.ContractSampler(tobs.C, n, "cpu", 7, _PinLinkage, tobs.DT, tobs.STEP,
                           {"hip": tobs.SIM_ORDER, "knee": tobs.SIM_ORDER, "yaw": tobs.SIM_ORDER})
    s.reset(term, torch.arange(n))
    for slot, (a, b) in zip(co.PIN_SLOTS, co.PIN_DRAW_COLS):
        want = off[:, a:b][:, s.perm["hip"]].double()                            # term order -> board order
        assert torch.equal(s.cal[("hip", slot)], want), slot
    cal = s.calibration(2)
    leg = tobs.LEGS[0]
    assert cal["joints"][str(tobs.C["leg_ids"][0])]["H"]["pin_d_in"] == pytest.approx(
        float(off[2, 6 + tobs.SIM_ORDER.index(leg)]))
    # the reset rods through the drawn pins: the same seed's pot followers sit 10 mm (anchor_u) further out
    s0, _ = tobs._sampler(n)
    assert torch.allclose(s.follower - s0.follower, torch.full((n, 6), 10.0, dtype=torch.float64), atol=1e-4)
    for slot in co.PIN_SLOTS:                                                    # draws off: the geometry's pins
        assert bool((s0.cal[("hip", slot)] == 0.0).all())


# =============================================================================== C. the band and the measured mount
def test_the_default_widths_cover_the_measured_mount():
    m = hp.MEASURED_MOUNT_2026_12_18
    assert pk.DEFAULT_HALF_WIDTHS["u_in"] >= 1.25 > abs(m["du"])
    assert pk.DEFAULT_HALF_WIDTHS["d_in"] >= abs(m["dd"])
    assert m == {"du": -1.06, "dd": 0.38, "dr": 0.0, "dphase": 0.0}            # inboard (-u) and lower (+d)


_MOUNT_PROBE = r'''
import json, math, sys
sys.path.insert(0, sys.argv[1])
import torch
import crab_hex_linkage as L
import hip_pin_dr as H
res = {}
d = H.HipPinDR({"u_in": 1.25, "d_in": 1.5, "r_in": 0.5, "phase_deg": 5.0}, 4, "cpu", 3, linkage=L)
res["corner_ok"] = d.corner_margin_deg
d.reset()
before = [t.clone() for t in d.pins]
m = H.MEASURED_MOUNT_2026_12_18
d.set_offsets([1, 3], m["du"], m["dd"], m["dr"], m["dphase"])
u0, d0, r0, p0 = L.nominal_hip_pins()
res["u"] = d.pins.anchor_u[[1, 3]].unique().tolist()
res["d"] = d.pins.anchor_d[[1, 3]].unique().tolist()
res["r"] = d.pins.radius[[1, 3]].unique().tolist()
res["want"] = [u0 - 1.06 * 0.0254, d0 + 0.38 * 0.0254, r0]
res["others_kept"] = all(torch.equal(t[[0, 2]], b[[0, 2]]) for t, b in zip(d.pins, before))
res["offsets"] = d.offsets[1].tolist()
lo, hi = d.window
stops = [math.radians(x) for x in L.dims.HIP_SIM_LIMITS_DEG]
res["hi"] = float(hi[1, 0]); res["lo"] = float(lo[1, 0])
res["hi_want"] = min(L.HIP_LEN_MAX_M, float(L.hip_actuator_length(torch.tensor(stops[1]), d.rows(1))[0]))
# the hip at the measured rod (512 mm) on the measured mount vs the map (step 5a: 15.6 vs 16.7 deg up)
res["at_512"] = [math.degrees(float(L.hip_angle_from_length(torch.tensor(0.512), d.rows(1))[0])),
                 math.degrees(float(L.hip_angle_from_length(torch.tensor(0.512))))]
try:
    d.set_offsets([0], 0.0, 18.0, 0.0, 0.0); res["dead_centre"] = "accepted"
except ValueError as e:
    res["dead_centre"] = str(e)
d.reset([1])
res["redrawn"] = float(d.pins.anchor_u[1].sub(u0 - 1.06 * 0.0254).abs().max()) > 1e-4
print(json.dumps(res))
'''


def test_set_offsets_puts_a_robot_on_the_measured_mount_until_its_next_reset():
    out = _child(_MOUNT_PROBE)
    assert out["corner_ok"] > 3.0
    assert out["u"] == pytest.approx([out["want"][0]], abs=1e-7)
    assert out["d"] == pytest.approx([out["want"][1]], abs=1e-7)
    assert out["r"] == pytest.approx([out["want"][2]], abs=1e-7)
    assert out["others_kept"]
    assert out["offsets"][:6] == pytest.approx([-1.06] * 6) and out["offsets"][6:12] == pytest.approx([0.38] * 6)
    assert out["hi"] == pytest.approx(out["hi_want"], abs=1e-6) and out["hi"] < 0.645
    assert out["at_512"][0] == pytest.approx(-15.5, abs=0.3) and out["at_512"][1] == pytest.approx(-16.7, abs=0.1)
    assert "dead centre" in out["dead_centre"]
    assert out["redrawn"]


# =============================================================================== D. the servos
def _priors(motor, role):
    return da.motor_priors(motor, role)


@pytest.mark.parametrize("motor, role", [("sla08", "hip"), ("yh8", "knee")])
@pytest.mark.parametrize("v_frac, f_frac", [(0.05, 0.0), (0.05, 0.6), (-0.1, 0.4), (0.3, -0.5), (-0.02, -0.3)])
def test_the_inverted_law_moves_the_rod_at_the_asked_speed(motor, role, v_frac, f_frac):
    pri = _priors(motor, role)
    p = da.centre_params(pri, (1, 1), dtype=torch.float64)
    p["t_brk"][:] = 0.0
    p["t_ramp"][:] = 0.0
    v_des = torch.tensor([[v_frac * float(p["v_max"])]], dtype=torch.float64)
    f_lim = float(p["k_f"] * (p["i_lim"] - p["i_idle"]))
    force = torch.tensor([[f_frac * min(f_lim, float(p["f_stall"]))]], dtype=torch.float64) * math.copysign(1, v_frac)
    out = ds.duty_for_speed(p, v_des, force, 1.0)
    assert not bool(out["saturated"]) and not bool(out["current_limited"])
    law = da.DutyLaw(p, travel_limits=False)
    law.command(out["duty"])
    for _ in range(200):
        dx = law.step(0.001, force=force)
    # the wire's 0.001 duty step is the only error: v_max (1 - d0)^-1 x 0.0005 at most
    tol = float(p["v_max"]) * 0.0005 / (1 - float(p["dead_band"])) + 1e-9
    assert float(dx / 0.001) == pytest.approx(float(v_des), abs=tol)


def test_the_inverted_law_flags_the_cap_and_the_current_limit():
    p = da.centre_params(_priors("sla08", "hip"), (1, 3), dtype=torch.float64)
    f_lim = float(p["k_f"][0, 0] * (p["i_lim"][0, 0] - p["i_idle"][0, 0]))
    v = torch.tensor([[0.01, 0.01, 0.0]], dtype=torch.float64)
    f = torch.tensor([[0.0, f_lim * 1.01, 500.0]], dtype=torch.float64)
    out = ds.duty_for_speed(p, v, f, torch.tensor([[0.05, 1.0, 1.0]], dtype=torch.float64))
    assert out["saturated"].tolist() == [[True, True, False]]
    assert out["current_limited"].tolist() == [[False, True, False]]
    assert out["duty"].tolist()[0][0] == pytest.approx(0.05) and out["duty"].tolist()[0][2] == 0.0


def test_the_privileged_servo_has_no_force_feed_forward_by_default(monkeypatch):
    """The default asks only for the speed: the rods' loads do not enter the duty (the first pilot's "measured"
    feed-forward drove hips and knees against each other through the closed chain to their limits)."""
    assert ds.PRIV_FORCE_FF == "none" and ds.PRIV_KP_PER_S == 35.0
    p_h = da.centre_params(_priors("sla08", "hip"), (1, 6), dtype=torch.float64)
    p_k = da.centre_params(_priors("yh8", "knee"), (1, 6), dtype=torch.float64)
    rod = torch.full((1, 6), 0.5, dtype=torch.float64)
    tgt = {0.80: rod + 0.0002, 0.81: rod + 0.0003}           # h -> rods: 0.2 mm behind, moving at 5 mm/s
    monkeypatch.setattr(ds, "target_rods", lambda lk, qm, h, pins=None, mount=None: (tgt[round(float(h[0, 0]), 2)],) * 2)
    h0, h1 = torch.full((1, 6), 0.80), torch.full((1, 6), 0.81)
    f = torch.full((1, 6), 900.0, dtype=torch.float64)
    servo = ds.PrivilegedServo(None, None)
    assert servo.force_ff == "none"
    out = servo.duty(h0, h1, rod, rod, f, -f, p_h, p_k, 1.0, 1.0)
    v = 0.0001 / 0.02 + ds.PRIV_KP_PER_S * 0.0002
    for name, p in (("hip", p_h), ("knee", p_k)):
        want = ds.duty_for_speed(p, torch.full((1, 6), v, dtype=torch.float64), torch.zeros_like(f), 1.0)["duty"]
        assert torch.allclose(out[name]["duty"], want)
    meas = ds.PrivilegedServo(None, None, force_ff="measured").duty(h0, h1, rod, rod, f, -f, p_h, p_k, 1.0, 1.0)
    assert bool((meas["hip"]["duty"] > out["hip"]["duty"] + 0.1).all())
    with pytest.raises(ValueError, match="force_ff"):
        ds.PrivilegedServo(None, None, force_ff="weight")


def test_the_qmap_is_pr_as_table_between_its_feasible_rows():
    q = ds.QMap.from_json(Q_JSON)
    rows = [r for r in json.loads(Q_JSON.read_text())["rows"] if r["feasible"]]
    h = torch.tensor([r["h_m"] for r in rows], dtype=torch.float64)
    hip, knee = q(h)
    assert torch.allclose(hip, torch.tensor([r["hip_rad"] for r in rows], dtype=torch.float64))
    assert torch.allclose(knee, torch.tensor([r["knee_left_rad"] for r in rows], dtype=torch.float64))
    mid = 0.5 * (h[3] + h[4])
    assert float(q(mid[None])[0]) == pytest.approx(0.5 * (rows[3]["hip_rad"] + rows[4]["hip_rad"]))
    lo, hi = q.h_range
    assert (lo, hi) == pytest.approx((0.5, 1.345)) and float(q(torch.tensor([9.0]))[0]) == pytest.approx(rows[-1]["hip_rad"])
    assert 0.73 > lo and 0.87 < hi                                               # the table rise's heights


def test_the_teacher_ramps_its_floor_offsets_from_touchdown_and_integrates_the_tilt():
    tr = ds.TeacherRule(2, "cpu")
    f_leg = torch.tensor([[0.01, -0.01, 0.0, 0.0, 0.02, -0.02]] * 2)
    tr.reset(slice(None), f_leg)
    lf = torch.zeros(2, 6)
    lf[0] = 0.5                                                                  # env 0 touched down at t = 0
    dz = torch.tensor([[0.01, 0.01, 0.0, 0.0, -0.01, -0.01]] * 2)
    tr.step(0.0, lf, torch.tensor([True, False]), dz)
    h = tr.heights(torch.tensor([0.8, 0.8]), 0.5)
    assert torch.allclose(h[0], 0.8 + 0.5 * f_leg[0] - 0.3 * (dz[0] - dz[0].mean()))
    assert torch.allclose(h[1], torch.full((6,), 0.8))                           # no touchdown, not lifted: nothing
    for i in range(1, 40):                                                       # every 0.109 s goal tick
        tr.step(0.109 * i, lf, torch.tensor([True, False]), dz)
    assert float(tr.i_cl[0].abs().max()) == pytest.approx(0.04)                  # clamped at 40 mm
    assert float(tr.i_cl[0, 0]) < 0 < float(tr.i_cl[0, 4])                       # a high pivot's leg shortens
    assert torch.allclose(tr.weight(5.0)[0], torch.ones(6))


def test_the_posture_servo_has_a_dead_band_and_the_cap():
    class _Lk:
        DEFAULT_KNEE_MOUNT = "femur"

        @staticmethod
        def hip_actuator_length(th, pins=None):
            return 0.55 + 0.0 * th

        @staticmethod
        def knee_actuator_length(th, tk, mount=None):
            return 0.43 + 0.0 * tk

    q = ds.QMap([0.5, 1.0], [0.0, 0.0], [0.0, 0.0])
    sv = ds.PostureServo(_Lk, q, gain_per_m=100.0, dead_band_m=0.001)
    rod_h = torch.tensor([[0.5495, 0.545, 0.50, 0.56, 0.5505, 0.55]])
    out = sv.duty(torch.tensor([0.8]), rod_h, torch.full((1, 6), 0.43), 0.7, 1.0)
    assert out["hip"]["duty"].tolist()[0] == pytest.approx([0.0, 0.5, 0.7, -0.7, 0.0, 0.0])
    assert out["hip"]["saturated"].tolist()[0] == [False, False, True, True, False, False]


def test_the_posture_servo_defaults_are_the_sweeps_pick():
    """P6a2 PR D's sweep at the centre draw on sn3's floors: 200 /m with a 3 mm dead band passed three of the four
    table and rise corners (none passed all four)."""
    assert ds.POSTURE_GAIN_PER_M == 200.0 and ds.POSTURE_DEAD_BAND_M == 0.003
    sv = ds.PostureServo(None, None)
    assert (sv.gain, sv.band) == (200.0, 0.003)


def test_the_sla08_stall_band_starts_at_700_n():
    """Nick 12-18: the low end went from 450 to 700 N after a 450 N hip never left the table in PR D's pilot."""
    centre, lo, hi = da.STALL_FORCE["sla08"][:3]
    assert (centre, lo, hi) == (1000.0, 700.0, 3000.0)
