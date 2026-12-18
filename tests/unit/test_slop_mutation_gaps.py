"""Mutation-testing gaps in the leg-slop unit tests (2026-11-30), on CPU.

Each test here kills one or more single-line mutants of ``crab_hex_forward_task/mdp/slop_dr.py`` /
``slop_knobs.py`` that ``test_slop_dr.py`` / ``test_slop_knobs.py`` let SURVIVE (the mutant id is named in each test's
docstring).  Every test passes on the unmutated code.  Helpers are reused from ``test_slop_dr.py``.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "tests" / "unit"
SH_SCRIPTS = (REPO / "parkour" / "parkour_tasks" / "parkour_tasks" / "crab_hex_omni_task" / "experiments"
              / "2026-10-13_stand_height" / "scripts")
SLOP_KNOBS_PY = REPO / "parkour" / "parkour_tasks" / "parkour_tasks" / "crab_hex_omni_task" / "config" / "crab_hex" / "slop_knobs.py"


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


tsd = _load(TESTS / "test_slop_dr.py", "test_slop_dr__mutation_gaps")
sk = _load(SLOP_KNOBS_PY, "slop_knobs__mutation_gaps")
ro = _load(SH_SCRIPTS / "sh_runner_obs.py", "sh_runner_obs__mutation_gaps")
sd = tsd.sd
linkage = tsd.linkage
DT = tsd.DT
SIGN = torch.tensor([[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]])      # right legs flip the knee


def _replicate_u(n, seed=19):
    """The first ``(n, N_DRAW_COLS)`` uniforms of the private generator, rebuilt independently of ``SlopDR``."""
    g = torch.Generator().manual_seed(sd.slop_dr_seed(seed))
    return torch.rand((n, sd.N_DRAW_COLS), generator=g, dtype=torch.float64)


def _cols(u, name):
    a, b = sd.DRAW_COLS[name]
    return u[:, a:b]


# =============================================================================== draw layout and seed
def test_draw_column_layout_is_frozen():
    """M110: the column order and widths are the reproducibility contract (a reorder silently reshuffles every draw)."""
    widths = [("kv", 6), ("ratio", 6), ("zeta", 12), ("play_mm", 12), ("yaw_counts", 6), ("home_hip_mag", 6),
              ("home_hip_sign", 6), ("home_knee_mag", 6), ("home_knee_sign", 6), ("toe_in", 6),
              ("deadzone_counts", 12), ("breakaway_s", 12), ("ramp_s", 12), ("stop_frac", 12)]
    want, c = {}, 0
    for name, w in widths:
        want[name] = (c, c + w)
        c += w
    assert sd.DRAW_COLS == want and sd.N_DRAW_COLS == c == 120
    assert list(sd.DRAW_COLS) == [n for n, _ in widths]


def test_the_seed_follows_the_env_seed():
    """M115: ``slop_dr_seed(env_seed)`` is ``env_seed + salt`` (not a constant), so two env seeds draw differently."""
    for s in (0, 1, 3, 19, 1000):
        assert sd.slop_dr_seed(s) == s + sd.SLOP_DR_SEED_SALT
    a = tsd._slop(tsd._spec(toe_in=[0.0, 5.0]), n=4, seed=1)
    b = tsd._slop(tsd._spec(toe_in=[0.0, 5.0]), n=4, seed=2)
    a2 = tsd._slop(tsd._spec(toe_in=[0.0, 5.0]), n=4, seed=1)
    for s in (a, b, a2):
        s.reset(None, None)
    assert not torch.equal(a.toe_in, b.toe_in) and torch.equal(a.toe_in, a2.toe_in)


# =============================================================================== per-joint slices of the draws
def test_zeta_and_damping_follow_the_drawn_zeta_per_joint():
    """M31 (damping zeta_h/zeta_k swapped), M32 (knee gains from the hip zeta slice), M63 (knee zeta stored from the hip
    slice): hip damping uses the hip zeta, knee damping the knee zeta, and both are the drawn columns."""
    k_h, k_k, d_h, d_k = sd.joint_gains(5000.0, 1.0, 0.2, 0.8, sd.RUN8_JZ["FL"], sd.RUN8_ROD_ARM["FL"])
    omega_n = math.sqrt(5000.0 / (159.3 / 6))
    assert d_h == pytest.approx(k_h * 2 * 0.2 / omega_n, rel=1e-12)
    assert d_k == pytest.approx(k_k * 2 * 0.8 / omega_n, rel=1e-12)
    n = 4
    s = tsd._slop(n=n, seed=19)
    s.reset(None, None)
    u = _replicate_u(n)
    lo, hi = tsd.FULL["zeta"]
    zeta = lo + (hi - lo) * _cols(u, "zeta")
    assert torch.allclose(s.zeta[0].double(), zeta[:, :6], atol=1e-6)
    assert torch.allclose(s.zeta[1].double(), zeta[:, 6:], atol=1e-6)
    omega = (s.kv.double() / (159.3 / 6)) ** 0.5
    assert torch.allclose(s.d[0].double(), s.k[0].double() * 2 * zeta[:, :6] / omega, rtol=1e-4)
    assert torch.allclose(s.d[1].double(), s.k[1].double() * 2 * zeta[:, 6:] / omega, rtol=1e-4)


def test_play_gate_columns_reach_the_right_joint_from_the_right_draw_column():
    """M84 (stop_frac taken from the ramp column), M86 (knee play band from the hip slice), M87 (knee dead zone from the
    hip slice), M07 (dead-zone half widths use the hip / knee counts-per-mm the wrong way round)."""
    n = 5
    s = tsd._slop(n=n, seed=19)
    s.reset(None, None)
    u = _replicate_u(n)
    F = tsd.FULL
    for j, sl in enumerate((slice(0, 6), slice(6, 12))):
        cpm = (sd.HIP_COUNTS_PER_MM, sd.KNEE_COUNTS_PER_MM)[j]
        play = F["play_mm"][0] + (F["play_mm"][1] - F["play_mm"][0]) * _cols(u, "play_mm")[:, sl]
        assert torch.allclose(s.play_mm[j].double(), play, atol=1e-6)
        arm = torch.tensor([sd.RUN8_ROD_ARM[leg][j] for leg in s.legs], dtype=torch.float64)
        assert torch.allclose(s.band[j].double(), 0.5 * play / 1000.0 / arm, rtol=1e-4, atol=1e-7)
        dzc = F["deadzone_counts"][0] + (F["deadzone_counts"][1] - F["deadzone_counts"][0]) * _cols(u, "deadzone_counts")[:, sl]
        assert torch.allclose(s.dz_counts[j].double(), dzc, atol=1e-5)
        assert torch.allclose(s.dz[j].double(), dzc / cpm / 1000.0, rtol=1e-4, atol=1e-9)
        assert torch.allclose(s.delay[j].double(), F["breakaway_s"][1] * _cols(u, "breakaway_s")[:, sl], atol=1e-6)
        ramp = F["ramp_s"][0] + (F["ramp_s"][1] - F["ramp_s"][0]) * _cols(u, "ramp_s")[:, sl]
        assert torch.allclose(s.ramp[j].double(), ramp, atol=1e-6)
        assert torch.allclose(s.stop_frac[j].double(), _cols(u, "stop_frac")[:, sl], atol=1e-6)


def test_the_gate_dead_zone_uses_each_joints_counts_per_mm():
    """M07 in isolation: a fixed 10-count half width is 10 / cpm mm of rod, hip and knee differently."""
    s = tsd._gate(dz_counts=10.0)
    assert float(s.dz[0][0, 0]) == pytest.approx(10.0 / sd.HIP_COUNTS_PER_MM / 1000.0, rel=1e-6)
    assert float(s.dz[1][0, 0]) == pytest.approx(10.0 / sd.KNEE_COUNTS_PER_MM / 1000.0, rel=1e-6)
    assert float(s.dz[0][0, 0]) != pytest.approx(float(s.dz[1][0, 0]), rel=1e-3)


def test_logged_stats_pair_each_name_with_its_own_joint():
    """M107: ``SLOP/k_hip_*`` is the hip stiffness (not the knee's); same for the damping, bands and offsets."""
    s = tsd._slop(tsd._spec(kv=[2500.0, 10000.0], ratio=[0.2, 5.0], zeta=[0.1, 1.0], play_mm=[0.0, 1.0],
                            toe_in=[1.0, 5.0]), n=6)
    log = s.reset(None, None)
    pairs = {"k_hip": s.k[0], "k_knee": s.k[1], "d_hip": s.d[0], "d_knee": s.d[1], "band_hip_rad": s.band[0],
             "band_knee_rad": s.band[1], "off_hip_rad": s.off[0], "off_knee_rad": s.off[1]}
    for name, t in pairs.items():
        assert float(log[f"SLOP/{name}_mean"]) == pytest.approx(float(t.mean()), rel=1e-6, abs=1e-12), name
        assert float(log[f"SLOP/{name}_max"]) == float(t.max()), name
    assert float(log["SLOP/k_hip_mean"]) != pytest.approx(float(log["SLOP/k_knee_mean"]), rel=1e-3)


# =============================================================================== the re-sync window
def test_resync_clamps_both_rods_into_their_windows():
    """M13 (hip) and M13b (knee), after fix round M1: an offset that pushes the encoder rod outside even the linkage's
    GEOMETRIC domain (here +-1 m) falls back to the window clamp, and is counted."""
    n = 2
    s = tsd._slop(tsd._spec(home_hip_counts=[0.0, 0.0], home_knee_counts=[0.0, 0.0]), n=n)
    s.reset(None, None)
    s.dL[0][0], s.dL[0][1] = 1.0, -1.0               # rod = len - dL: far below the window / far above it
    s.dL[1][0], s.dL[1][1] = 1.0, -1.0
    th = torch.full((n, 6), 0.1, dtype=torch.float64)
    tk = torch.full((n, 6), 0.2, dtype=torch.float64)
    term = SimpleNamespace(_hip_rod_len=torch.zeros(n, 6), _knee_rod_len=torch.zeros(n, 6))
    s.resync(term, torch.ones(n, dtype=torch.bool), th, tk, "hip_plate")
    assert torch.allclose(term._hip_rod_len[0], torch.full((6,), linkage.HIP_LEN_MIN_M))
    assert torch.allclose(term._hip_rod_len[1], torch.full((6,), linkage.HIP_LEN_MAX_M))
    assert torch.allclose(term._knee_rod_len[0], torch.full((6,), linkage.KNEE_LEN_MIN_M))
    assert torch.allclose(term._knee_rod_len[1], torch.full((6,), linkage.KNEE_LEN_MAX_M))
    assert int(s.resync_out_of_domain) == 2 * n * 6
    assert int(s.log()["SLOP/resync_out_of_domain"]) == 2 * n * 6


def test_the_physical_knee_rod_is_clamped_to_the_geometric_domain_not_the_window():
    """M112, after fix round M1: the knee's physical rod (encoder + hidden offset) may leave the STROKE (a re-synced
    start just inside a window end must round-trip), but not the linkage's geometric domain. On the hip-plate mount the
    hip angle is picked where a 5 mm overshoot past the window shows in the angle."""
    n = 1
    s = tsd._slop(tsd._spec(home_knee_counts=[0.0, 0.0]), n=n)
    s.reset(None, None)
    scan = torch.linspace(-0.8, 0.8, 161).reshape(1, -1)
    for edge, dl in ((linkage.KNEE_LEN_MAX_M, 0.005), (linkage.KNEE_LEN_MIN_M, -0.005)):
        at_edge = linkage.knee_angle_from_length(torch.full_like(scan, edge), scan, mount="hip_plate")
        over = linkage.knee_angle_from_length(torch.full_like(scan, edge + dl), scan, mount="hip_plate")
        gap = (at_edge - over).abs()
        i = int(gap.argmax())
        assert float(gap[0, i]) > 1e-2                      # precondition: the overshoot is visible at this hip angle
        h = scan[0, i].expand(n, 6).contiguous()
        s.dL[1].fill_(dl)
        term = SimpleNamespace(_hip_rod_len=torch.zeros(n, 6), _knee_rod_len=torch.full((n, 6), edge))
        _, pk = s.physical_targets(term, h, torch.zeros(n, 6), "hip_plate")
        assert torch.allclose(pk, over[0, i].expand(n, 6), atol=1e-6)          # past the window: not clamped there
        lo, hi = sd.knee_geo_bounds(linkage, h, "hip_plate")
        s.dL[1].fill_(10.0 * dl / abs(dl))                                    # +-10 m: far outside the geometry
        _, pk_far = s.physical_targets(term, h, torch.zeros(n, 6), "hip_plate")
        bound = hi if dl > 0 else lo
        assert torch.allclose(pk_far, linkage.knee_angle_from_length(bound, h, mount="hip_plate"), atol=1e-6)


# =============================================================================== the dead band as wired in after_linkage
def _after(term, slop, live_h, live_k, enc_off):
    th_enc, tk_enc = live_h + enc_off, live_k + enc_off
    om_h, om_k = torch.full_like(th_enc, 7.0), torch.full_like(tk_enc, 7.0)
    slop.after_linkage(term, th_enc, tk_enc, om_h, om_k, live_h, live_k, linkage.DEFAULT_KNEE_MOUNT)
    h, k = tuple(term._pitch_joint_ids), tuple(term._knee_joint_ids)
    return (term._asset.pos_targets[h], term._asset.vel_targets[h], term._asset.pos_targets[k],
            term._asset.vel_targets[k], th_enc, tk_enc)


@pytest.mark.parametrize("band_h, band_k", [(0.1, 0.02), (0.02, 0.1)])
def test_after_linkage_band_widths_live_anchor_and_knee_sign_per_joint(band_h, band_k):
    """M95 (hip band uses the knee width), M14 (knee sign missing on the live knee velocity inside the band): with a
    0.05 rad error one joint is inside its band (target re-anchored on the live state, velocity = the live joint's)
    and the other outside (target pulled back by its own band, velocity kept) -- on legs of both knee signs."""
    n = 3
    s = sd.SlopDR(tsd._spec(play_mm=[1.0, 1.0]), n, "cpu", 0, legs=sd.LEGS, yaw_legs=sd.LEGS, linkage=linkage)
    s.reset(None, None)
    s.band[0].fill_(band_h)
    s.band[1].fill_(band_k)
    t = tsd._term(n, slop=s, knee_sign=SIGN)
    jp, jv = t._asset.data.joint_pos, t._asset.data.joint_vel
    live_h, live_k = jp[:, :6], jp[:, 6:12] * SIGN
    pos_h, vel_h, pos_k, vel_k, th_enc, tk_enc = _after(t, s, live_h, live_k, 0.05)
    if band_h > 0.05:                                       # hip inside: anchored on the live joint
        assert torch.allclose(pos_h, live_h, atol=1e-6) and torch.equal(vel_h, jv[:, :6])
    else:                                                   # hip outside: pulled back by ITS band
        assert torch.allclose(pos_h, th_enc - band_h, atol=1e-6) and torch.equal(vel_h, torch.full((n, 6), 7.0))
    if band_k > 0.05:                                       # knee inside: the raw joint position / velocity again
        assert torch.allclose(pos_k, jp[:, 6:12], atol=1e-6) and torch.allclose(vel_k, jv[:, 6:12], atol=1e-7)
    else:
        assert torch.allclose(pos_k, (tk_enc - band_k) * SIGN, atol=1e-6)
        assert torch.allclose(vel_k, 7.0 * SIGN.expand(n, 6), atol=1e-7)


def test_non_finite_live_state_is_read_as_zero_by_the_dead_bands():
    """M109 / M109b / M109c: a NaN live joint position or velocity is read as 0 (a NaN target would corrupt the PD every
    later step, as the action term's own NaN guards note). Checked against the band applied to a zero live state, with one
    target outside the band (pulled back) and one inside (passive: velocity = the sanitized 0)."""
    n = 2
    s = sd.SlopDR(tsd._spec(play_mm=[1.0, 1.0], yaw_counts=[20.0, 40.0]), n, "cpu", 0, legs=sd.LEGS,
                  yaw_legs=sd.LEGS, linkage=linkage)
    s.reset(None, None)
    t = tsd._term(n, slop=s, knee_sign=SIGN)
    t._asset.data.joint_vel[:, :12] = float("nan")
    for off in (0.0, 0.2):                                  # encoder angle 0 (inside any band) and 0.2 (outside)
        zero = torch.zeros(n, 6)
        pos_h, vel_h, pos_k, vel_k, th_enc, _ = _after(t, s, zero, zero, off)
        want_p, want_v = sd.dead_band(th_enc, torch.full((n, 6), 7.0), zero, zero, s.band[0])
        assert torch.allclose(pos_h, want_p, atol=1e-6) and torch.allclose(vel_h, want_v)
        assert bool(torch.isfinite(vel_k).all()) and bool(torch.isfinite(pos_k).all())
    ids = list(range(12, 18))
    data = SimpleNamespace(joint_pos=torch.full((n, 20), float("nan")), joint_vel=torch.full((n, 20), float("nan")))
    term = SimpleNamespace(_cam_hip_joint_ids=ids, _asset=SimpleNamespace(data=data))
    for tgt in (0.0, 0.2):
        pos, vel = s.yaw_targets(term, torch.full((n, 6), tgt), torch.full((n, 6), -1.0))
        want_p, want_v = sd.dead_band(torch.full((n, 6), tgt), torch.full((n, 6), -1.0), torch.zeros(n, 6),
                                      torch.zeros(n, 6), s.band_yaw[:, s.yaw_perm])
        assert torch.allclose(pos, want_p, atol=1e-7) and torch.allclose(vel, want_v)


# =============================================================================== the dead-zone / breakaway state machine
def test_breakaway_wait_restarts_after_the_command_falls_back_inside_the_dead_zone():
    """M35: the wait is CONSECUTIVE time outside the dead zone; an excursion back inside resets it."""
    s = tsd._gate(dz_counts=10.0, delay=0.3, ramp=0.05)
    rod = torch.zeros(1, 6)
    far, inside = torch.full((1, 6), 0.05), torch.zeros(1, 6)
    steps = []
    for cmd, k in ((far, 40), (inside, 1), (far, 40)):     # 0.2 s + a glitch + 0.2 s: never 0.3 s in a row
        rod, st = tsd._drive(s, cmd, rod, k)
        steps += st
    assert steps == [0.0] * 81 and not bool(s.moving[0].any())
    rod, st = tsd._drive(s, far, rod, 40)                  # held long enough now: it breaks away
    assert any(v != 0.0 for v in st)


def test_the_breakaway_delay_is_served_again_after_every_stop():
    """M127: a stop clears the wait, so the next command from rest pays a fresh breakaway delay."""
    s = tsd._gate(dz_counts=10.0, delay=0.3, ramp=0.05, stop_frac=0.5)
    dz_m = 10.0 / sd.HIP_COUNTS_PER_MM / 1000.0
    rod = torch.zeros(1, 6)
    near = torch.full((1, 6), 3 * dz_m)
    for _ in range(600):
        rod, _ = tsd._drive(s, near, rod, 1)
        if not bool(s.moving[0].any()) and float(rod[0, 0]) > 0:
            break
    assert not bool(s.moving[0].any()) and float(rod[0, 0]) > 0                      # it moved, then stopped
    far = rod + 0.05
    _, steps = tsd._drive(s, far, rod, round(0.3 / DT) - 3)
    assert steps == [0.0] * (round(0.3 / DT) - 3)


def _exact_gate(dz=0.25, delay=0.0, ramp=1e-6, stop_frac=0.5):
    s = tsd._gate(dz_counts=10.0, delay=0.0, ramp=ramp)
    s.dz[0].fill_(dz)
    s.delay[0].fill_(delay)
    s.stop_frac[0].fill_(stop_frac)
    return s


def test_gate_boundaries_are_exactly_the_documented_comparisons():
    """M33 (``|err| > dz`` start), M34 (``t_wait >= delay``), M36 (stop at ``|err - step| <= stop_frac * dz``): all in
    exactly representable numbers, so the equality case is hit."""
    zeros = torch.zeros(1, 6)
    s = _exact_gate(dz=0.25)                                       # err == dz: still inside the dead zone
    step = s.rod_gate("hip", torch.full((1, 6), 0.25), zeros, zeros, 0.1, DT)
    assert torch.equal(step, zeros) and not bool(s.moving[0].any())
    step = s.rod_gate("hip", torch.full((1, 6), 0.265625), zeros, zeros, 0.1, DT)    # a hair outside: starts
    assert bool(s.moving[0].all()) and float(step[0, 0]) > 0.0
    s = _exact_gate(dz=0.0, delay=0.5, ramp=1.0)                   # t_wait reaches delay exactly on the first call
    step = s.rod_gate("hip", torch.full((1, 6), 1.0), zeros, zeros, 0.25, 0.5)
    assert bool(s.moving[0].all()) and float(step[0, 0]) == 0.125
    s = _exact_gate(dz=0.25, stop_frac=1.0)                        # err - step == stop_frac * dz: stops
    step = s.rod_gate("hip", torch.full((1, 6), 0.5), zeros, zeros, 0.25, DT)
    assert float(step[0, 0]) == 0.25 and not bool(s.moving[0].any())


# =============================================================================== the observation / action-term hooks
def test_rod_obs_off_leaves_the_values_of_the_very_tensor_untouched():
    """M53: with ROD_OBS unset the hook must not write (the existing test only checks identity, and the write is in place)."""
    n = 3
    s = sd.SlopDR(tsd._spec(play_mm=[1.0, 1.0]), n, "cpu", 0, legs=sd.LEGS, yaw_legs=(), linkage=linkage)
    pids, kids = [6, 7, 8, 9, 10, 11], [12, 13, 14, 15, 16, 17]
    term = SimpleNamespace(_pitch_joint_ids=pids, _knee_joint_ids=kids, hip_rod_angle=torch.randn(n, 6),
                           knee_rod_angle=torch.randn(n, 6), _rod_sync_needed=torch.zeros(n, dtype=torch.bool))
    asset = SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.randn(n, 24)))
    x = torch.randn(n, 24)
    before = x.clone()
    out = s.rod_obs_delta(term, asset, x)
    assert torch.equal(out, before) and torch.equal(x, before)


def test_the_action_term_reset_hook_calls_slop_reset_under_the_guard():
    """M72: the reset hook's guarded block is exactly ``slop.reset(self, env_ids)`` (the order test only checks the guard)."""
    _, methods = tsd._hot_methods()
    import ast
    ifs = [s for s in methods["reset"].body if isinstance(s, ast.If) and ast.unparse(s.test) == "slop is not None"]
    assert len(ifs) == 1 and [ast.unparse(x) for x in ifs[0].body] == ["slop.reset(self, env_ids)"]


def test_the_slew_hooks_hand_the_gate_its_own_rod_dt_and_speed():
    """M97 (gate gets the wrong dt), M98 (hip gate gets the knee's rod state): wiring of ``slop.rod_gate`` in the lifted
    ``_apply_pitch_linkage``."""
    n = 2
    s = sd.SlopDR(tsd._spec(breakaway_s=[0.1, 0.1], ramp_s=[0.2, 0.2]), n, "cpu", 0, legs=sd.LEGS, yaw_legs=sd.LEGS,
                  linkage=linkage)
    t = tsd._term(n, slop=s)
    s.reset(t, None)
    t._rod_sync_needed[:] = False
    t._hip_rod_len += 0.01                                  # distinct rod states: a hip / knee mix-up shows
    t._processed_actions = torch.zeros(n, 18)
    t._processed_actions[:, 6:18] = 0.3
    calls, orig = [], s.rod_gate

    def rec(joint, lam_cmd, rod, dlam, max_step, dt):
        calls.append((joint, rod is (t._hip_rod_len if joint == "hip" else t._knee_rod_len), dt, max_step, lam_cmd.shape))
        return orig(joint, lam_cmd, rod, dlam, max_step, dt)

    s.rod_gate = rec
    t._apply_pitch_linkage()
    assert [c[0] for c in calls] == ["hip", "knee"]
    for joint, is_own, dt, max_step, shape in calls:
        assert is_own and dt == t._env.physics_dt and shape == (n, 6)
        speed = linkage.HIP_SPEED_M_S if joint == "hip" else linkage.KNEE_SPEED_M_S
        assert float(torch.as_tensor(max_step).max()) == pytest.approx(speed * dt, rel=1e-6)


def test_build_slop_dr_names_the_legs_from_the_joint_names_in_each_order():
    """M101: ``legs`` follow the pitch joints, ``yaw_legs`` follow the Body_Hip (cam) joints, the seed is the env's."""
    pitch_legs = ["FL", "ML", "RL", "FR", "MR", "RR"]
    cam_legs = ["RR", "FL", "MR", "ML", "FR", "RL"]
    names = [f"{leg}_pitch" for leg in pitch_legs] + [f"{leg}_knee" for leg in pitch_legs] + \
            [f"{leg}_Body_Hip" for leg in cam_legs]
    term = SimpleNamespace(_asset=SimpleNamespace(joint_names=names), _pitch_joint_ids=list(range(6)),
                           _knee_joint_ids=list(range(6, 12)), _cam_hip_joint_ids=list(range(12, 18)),
                           num_envs=3, device="cpu")
    env = SimpleNamespace(cfg=SimpleNamespace(seed=7))
    s = sd.build_slop_dr(SimpleNamespace(slop_dr=dict(tsd.FULL)), term, env, tsd.HW_LINKAGE_STANDIN)
    assert s.legs == tuple(pitch_legs) and s.yaw_legs == tuple(cam_legs)
    assert s.yaw_perm == [pitch_legs.index(x) for x in cam_legs]
    assert s.seed == sd.slop_dr_seed(7) and s.num_envs == 3
    assert term.hip_rod_angle is None and term.knee_rod_angle is None


# =============================================================================== range domains (both parsers)
@pytest.mark.parametrize("var", sk.SLOP_VARS[:-1])
def test_a_range_may_touch_its_ceiling_but_not_exceed_it(var):
    """K07 (``slop_knobs``: ``hi >= ceiling`` refused) and the same bound in ``slop_dr.check_range``."""
    lo_min, lo_open, hi_max = sk.DOMAINS[var]
    lo = hi_max / 2 if lo_open else lo_min
    assert sk.parse_range(var, f"{lo!r}:{hi_max!r}") == (lo, hi_max)
    with pytest.raises(ValueError, match=var):
        sk.parse_range(var, f"{lo!r}:{hi_max * 1.001!r}")
    key = sk.SPEC_KEY[var]
    assert sd.check_range(key, [lo, hi_max]) == (lo, hi_max)
    with pytest.raises(ValueError):
        sd.check_range(key, [lo, hi_max * 1.001])


@pytest.mark.parametrize("bad", ["0", "2", "true", "yes", "on", "1.0", "-1", "11"])
def test_rod_obs_is_only_ever_one(bad):
    """K14: ``KRABBY_DR_SLOP_ROD_OBS`` is ``1`` or unset; anything else is refused naming the variable."""
    with pytest.raises(ValueError, match="ROD_OBS"):
        sk.parse_rod_obs(bad)
    with pytest.raises(ValueError, match="ROD_OBS"):
        sk.parse_slop_knobs({sk.ROD_OBS_VAR: bad})
    assert sk.parse_slop_knobs({sk.ROD_OBS_VAR: " 1 "}) == {sk.ROD_OBS_VAR: True}


# =============================================================================== sh_runner_obs (D4)
def test_runner_height_is_clipped_on_both_sides():
    """RX1: ``clip(h - 0.3, -1, 1)`` clips the LOW side too (the parity fixture never leaves (-1, 1) from below)."""
    r = ro.RunnerObs("zeros")
    r.advance(0, torch.ones(3, dtype=torch.bool), torch.tensor([-5.0, 0.5, 5.0], dtype=torch.float64))
    assert r.h_hold.tolist() == pytest.approx([-1.0, 0.2, 1.0])
    out = r.apply(torch.zeros(3, ro.NUM_OBS))
    assert out[:, ro.HEIGHTS0:ro.HEIGHTS0 + ro.N_HEIGHTS].min(dim=1).values.tolist() == pytest.approx([-1.0, 0.2, 1.0])


def test_armed_input_expands_a_scalar_height_over_the_envs():
    """RX9: with no limiter note this step, a scalar ``h_cmd_limited`` is the height of every env (counted as a fallback)."""
    env = SimpleNamespace(common_step_counter=3, episode_length_buf=torch.zeros(4, dtype=torch.long))
    a = ro.ArmedRunnerObs(env, "zeros")
    out = a.input(torch.zeros(4, ro.NUM_OBS), torch.tensor(1.0, dtype=torch.float64))
    assert torch.allclose(out[:, ro.HEIGHTS0], torch.full((4,), 0.7)) and a.fallbacks == 1


def test_runner_obs_refuses_a_misshapen_obs_or_a_changed_env_count():
    """RX12: the row width, the row count against the held state, and the episode-start length are checked."""
    r = ro.RunnerObs("zeros")
    with pytest.raises(RuntimeError):
        r.apply(torch.zeros(2, ro.NUM_OBS))                              # before advance()
    r.advance(0, torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.float64))
    with pytest.raises(ValueError):
        r.apply(torch.zeros(2, ro.NUM_OBS - 1))
    with pytest.raises(ValueError):
        r.apply(torch.zeros(3, ro.NUM_OBS))
    with pytest.raises(ValueError):
        r.advance(1, torch.ones(3, dtype=torch.bool), torch.zeros(2, dtype=torch.float64))
