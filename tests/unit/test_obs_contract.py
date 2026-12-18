"""The observation contract (P6a2 PR C, 2026-12-18), on CPU: ``firmware/stm/obs_contract.json``, the sim's sampler and
torch builder (``crab_hex_forward_task/mdp/contract_obs.py``), its guarded hooks in ``parkour_actions.py`` and in the
duty actuator, and the knob (``crab_hex_omni_task/config/crab_hex/contract_knobs.py``). The Orin's numpy builder has
its own tests (``tests/unit/firmware/stm/test_obs_contract_builder.py``); the golden test here holds the two equal.

Pinned, each able to fail:

* the contract file: its version is the knob's, its layout's widths, every band ordered and sourced, its maps the SLA08
  plant's linkage (a child process with the plant variables), the board's current scale the duty actuator's;
* the boards: one frame every 50 ms at each board's own drawn phase, unsynchronised; the receive delay and jitter; the
  bus owner sees a frame only once it arrived; drops; the stale stop exactly when the newest frame passes 150 ms;
* the hip pot: integer counts, the play's direction (going up reads low, going down exact), the drift gone at the ends,
  the dead zone reading 0 and stopping, the board's flags on its own counts and the motor law's copy of them in the
  term's leg order; the knee and yaw halls: integer counts at the drawn scale;
* the IMUs: their own rates and ages, the stale and invalid stops, the body frame (the sim root turned 180 deg about
  z), the complementary filter's sway under body acceleration;
* the bus owner's missed ticks (runs of 1..7, SET_DUTY skipped); the history; the private generators;
* the golden test: the torch builder and the numpy builder on the same frames, equal to 1e-6 with their stops;
* the duty actuator's new hooks (limit flags OR'ed in, skip) and that unset they change nothing;
* the hot-path hooks are guards / guarded blocks only; the knob (default off writes nothing; needs the duty mode).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "tests" / "unit"
TASKS = REPO / "parkour" / "parkour_tasks" / "parkour_tasks"
FWD_MDP = TASKS / "crab_hex_forward_task" / "mdp"
OMNI = TASKS / "crab_hex_omni_task"
CONTRACT_PY = FWD_MDP / "contract_obs.py"
DUTY_PY = FWD_MDP / "duty_actuator.py"
ACTIONS_PY = FWD_MDP / "parkour_actions.py"
KNOBS_PY = OMNI / "config" / "crab_hex" / "contract_knobs.py"
OMNI_KNOBS_PY = OMNI / "config" / "crab_hex" / "omni_knobs.py"
RUN_CANDIDATES_PY = OMNI / "experiments" / "tools" / "run_candidates.py"
JSON_PATH = REPO / "firmware" / "stm" / "obs_contract.json"
BOARD_PINS_C = REPO / "firmware" / "stm" / "board" / "board_pins_stm32.c"
SLA08_USD = REPO / "assets" / "variants" / "crab_simple__splay15_axis2p5in_body194lb_hw1124sla08.usda"


def _load(path: Path, name: str):
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


co = _load(CONTRACT_PY, "contract_obs__contract_test")
da = _load(DUTY_PY, "duty_actuator__contract_test")
ck = _load(KNOBS_PY, "contract_knobs__contract_test")
dsk = _load(TESTS / "test_dr_stress_knobs.py", "test_dr_stress_knobs__contract_test")
sys.path.insert(0, str(REPO))
from firmware.stm import obs_contract as oc  # noqa: E402

C = co.load_contract()
LEGS = C["legs"]
#: The term's leg order, unlike the board order on purpose (a by-index slip shows).
SIM_ORDER = ["FR", "FL", "MR", "ML", "RR", "RL"]
DT, STEP = 0.005, 0.02


class _Linkage:
    """Linear stand-ins for the two reset-time maps the sampler uses (the plant's maps are tested in a child)."""

    KNEE_MOUNT_FEMUR = "femur"

    @staticmethod
    def hip_actuator_length(th):
        return 0.55 + 0.1 * th

    @staticmethod
    def knee_actuator_length(th, tk, mount=None):
        return 0.4353 + 0.06 * tk


def _term(n=4):
    names = []
    for leg in SIM_ORDER:
        names += [f"{leg}_Body_CamShaft_RevoluteJoint", f"{leg}_Hip_Femur_RevoluteJoint",
                  f"{leg}_Femur_Tibia_RevoluteJoint"]
    cam, hip, knee = [3 * i for i in range(6)], [3 * i + 1 for i in range(6)], [3 * i + 2 for i in range(6)]
    data = SimpleNamespace(joint_pos=torch.zeros(n, 18), joint_vel=torch.zeros(n, 18),
                           root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1),
                           root_lin_vel_w=torch.zeros(n, 3), root_ang_vel_b=torch.zeros(n, 3))
    p = {"i_lim": torch.full((n, 6), 10.0), "i_idle": torch.full((n, 6), 0.8), "f_stall": torch.full((n, 6), 1000.0),
         "k_f": torch.full((n, 6), 1000.0 / 9.2), "read_scale": torch.full((n, 6), 1.0)}
    laws = {t: SimpleNamespace(applied=torch.zeros(n, 6), reading_ma=torch.zeros(n, 6), p=p) for t in co.TYPES}
    skipped = []
    duty = SimpleNamespace(laws=laws, duty_cap=torch.ones(n, 3), arc_limit=torch.full((n, 6), 1.8), limit_flags=None,
                           skip=lambda m: skipped.append(m.clone()))
    return SimpleNamespace(num_envs=n, device="cpu", _joint_names=names, _pitch_action_cols=hip,
                           _knee_action_cols=knee, _cam_action_cols=cam, _pitch_joint_ids=hip, _knee_joint_ids=knee,
                           _cam_shaft_joint_ids=cam, _knee_sign=torch.ones(1, 6), _asset=SimpleNamespace(data=data),
                           _duty=duty, _hip_rod_len=torch.full((n, 6), 0.55), _knee_rod_len=torch.full((n, 6), 0.4353),
                           skipped=skipped)


def _sampler(n=4, seed=7, contract=None):
    term = _term(n)
    s = co.ContractSampler(contract or C, n, "cpu", seed, _Linkage, DT, STEP,
                           {"hip": SIM_ORDER, "knee": SIM_ORDER, "yaw": SIM_ORDER})
    s.reset(term, torch.arange(n))
    return s, term


def _col(leg):
    """The term's column of a board-order leg."""
    return SIM_ORDER.index(leg)


def _run(s, term, ticks, drive=None, observe=True, cmd=None):
    """``ticks`` env steps; ``drive(t)`` sets the term's state at each substep end time ``t`` (the sampler's own
    clock); returns the per-tick ``latest()`` dicts."""
    out = []
    cmd = torch.zeros(term.num_envs, 3) if cmd is None else cmd
    for _ in range(ticks):
        s.on_tick(term)
        for _ in range(4):
            if drive is not None:
                drive(float(s.t[0]) + DT)
            s.on_substep(term)
        if observe:
            s.observe(cmd, dtype=torch.float64)
        out.append(s.latest())
    return out


def _contract(**points):
    """A copy of the contract with the named ``sim`` bands (``"imu.gyro_noise"``, ...) collapsed to one value."""
    out = json.loads(json.dumps(C))
    for path, value in points.items():
        node = out["sim"]
        for key in path.split("."):
            node = node[key]
        node["lo"] = node["centre"] = node["hi"] = float(value)
    return out


#: The IMUs without errors: no noise, bias or mount error (the frame and filter tests).
QUIET_IMU = {"imu.gyro_noise": 0.0, "imu.accel_noise": 0.0, "imu.gyro_bias": 0.0, "imu.accel_bias": 0.0,
             "imu.mount_rp_error_rad": 0.0, "imu.mount_yaw_error_rad": 0.0}


def _quiet(s):
    """No drops, no missed ticks, no pot noise, no drift (exact-answer tests)."""
    s.drop_p[:] = 0.0
    s.miss_p[:] = 0.0
    s.truth["noise"][:] = 0.0
    s.truth["drift"][:] = 0.0


# =============================================================================== A. the contract file
def test_the_file_is_the_knobs_version_and_its_widths_add_up():
    assert C["contract"] == "krabby-obs-contract" and C["version"] == ck.CONTRACT_VERSION == 1
    assert json.loads(JSON_PATH.read_text()) == C
    assert oc.frame_dim(C) == co.frame_dim(C) == 100
    assert oc.obs_dim(C) == co.obs_dim(C) == 100 * 11 + 72 + 3 == 1175
    assert oc.obs_dim(C, "stand") == 100 * 11 + 72 + 13
    names = [f["name"] for f in C["layout"]["frame"] + C["layout"]["limits"]]
    assert len(names) == len(set(names))
    for f in C["layout"]["frame"] + C["layout"]["limits"] + C["layout"]["command"]["walker"] + \
            C["layout"]["command"]["stand"]:
        assert f["scale"] != 0 and f["unit"] and f["note"], f
    assert C["stale_s"]["board"] == 0.15 and C["history_ticks"] == 10
    assert C["leg_ids"] == [1, 2, 3, 4, 5, 6] and C["legs"] == ["FL", "FR", "ML", "MR", "RL", "RR"]


def test_the_board_stale_bound_is_the_robot_states():
    from firmware.stm import robot_state
    assert C["stale_s"]["board"] == robot_state.STALE_AFTER_S


def _bands(node, path=""):
    if isinstance(node, dict) and {"lo", "centre", "hi", "source"} <= set(node):
        yield path, node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _bands(v, f"{path}.{k}")


def test_every_band_is_ordered_and_sourced():
    bands = list(_bands(C["sim"]))
    assert len(bands) >= 30
    for path, b in bands:
        assert b["lo"] <= b["centre"] <= b["hi"], path
        assert len(b["source"]) > 10, path


def test_every_trained_range_slot_is_empty_until_p6e_and_named_for_a_calibration_field():
    slots = {k: v for k, v in C["trained_ranges"].items() if isinstance(v, dict)}
    origins = {k for k, v in slots.items() if v.get("origin")}
    assert origins == {"knee.home_count", "yaw.centre"}                  # a count frame's origin, never range-checked
    assert all(slots[k]["lo"] is None and slots[k]["hi"] is None for k in slots.keys() - origins)
    fields = C["calibration_fields"]
    for name in slots:
        typ, key = name.split(".", 1)
        if typ == "imu":
            assert key.split(".")[0] in co.IMU_SLOTS
        else:
            assert key in fields[typ], name
    for typ in co.TYPES:
        for key in fields[typ]:
            assert f"{typ}.{key}" in slots, (typ, key)                   # every per-robot constant has a slot


def test_the_current_scale_is_the_duty_actuators():
    assert (co.MA_NUM, co.MA_DEN, co.ADC_MAX, co.VREF_MA_PER_MV) == (da.MA_NUM, da.MA_DEN, da.ADC_MAX,
                                                                      da.VREF_MA_PER_MV)
    p = {"i_lim": torch.tensor([3.3, 10.0]), "i_idle": torch.tensor([0.3, 0.8]), "f_stall": torch.tensor([3800.0, 1000.0]),
         "k_f": torch.tensor([166.7, 108.7]), "read_scale": torch.tensor([1.0, 2.0])}
    got = co.stall_reading_ma(p)
    assert got[0] == math.floor(round(3300.0 / da.MA_PER_ADC) * da.MA_PER_ADC)      # capped at I_lim, quantized
    assert got[1] == math.floor(4095 * da.MA_PER_ADC)                                # 20 A read: the ADC's full scale


MAP_PROBE = r'''
import json, sys, importlib.util
import torch
mdp, path, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, mdp)
import crab_hex_linkage as lk
spec = importlib.util.spec_from_file_location("co", path)
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
maps = co.contract_maps(lk)
fine = {}
for typ in ("hip", "knee"):
    t = maps[typ]
    xs = torch.linspace(t["x0"], t["x1"], 20001, dtype=torch.float64)
    exact = lk.hip_angle_from_length(xs) if typ == "hip" else lk.knee_angle_from_length(xs, torch.zeros_like(xs), mount="femur")
    fine[typ] = {"x": xs.tolist(), "exact": exact.tolist()}
json.dump({"maps": maps, "fine": fine, "geometry": lk.LEG_GEOMETRY, "mount": lk.DEFAULT_KNEE_MOUNT, "k": lk.dims.YAW_K,
           "windows": [lk.HIP_LEN_MIN_M, lk.HIP_LEN_MAX_M, lk.KNEE_LEN_MIN_M, lk.KNEE_LEN_MAX_M]}, open(out, "w"))
'''


def _assert_close(a, b, path="maps"):
    # last-digit float differences between CPUs (numpy with and without AVX-512) are not a change in the contract;
    # keys, lengths and non-floats stay exact (test_p6a2_sla08_hip.py's q table does the same)
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), path
        for k in a:
            _assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), path
    else:
        assert a == b, path


def test_the_maps_are_the_sla08_plants_linkage(tmp_path):
    out = tmp_path / "maps.json"
    env = {"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "", "KRABBY_PLANT": "A15+B_hw1124_sla08",
           "KRABBY_LEG_GEOMETRY": "hw_2026_11_24_sla08"}
    subprocess.run([sys.executable, "-I", "-B", "-c", MAP_PROBE, str(FWD_MDP), str(CONTRACT_PY), str(out)], env=env,
                   check=True, timeout=120)
    got = json.loads(out.read_text())
    assert got["geometry"] == C["leg_geometry"] == "hw_2026_11_24_sla08" and got["mount"] == "femur"
    _assert_close(got["k"], C["sensors"]["yaw"]["crank_k"], "crank_k")
    h_lo, h_hi, k_lo, k_hi = got["windows"]
    _assert_close([h_lo, h_hi - h_lo], [C["sensors"]["hip"]["rod_at_lower_switch_m"], C["sensors"]["hip"]["stroke_m"]])
    _assert_close([k_lo, k_hi, k_lo], C["sensors"]["knee"]["window_m"] + [C["sensors"]["knee"]["rod_at_home_m"]])
    for typ in ("hip", "knee"):
        _assert_close(got["maps"][typ], C["maps"][typ], typ)
        approx = oc.interp_map(np.array(got["fine"][typ]["x"]), C["maps"][typ])
        assert float(np.abs(approx - np.array(got["fine"][typ]["exact"])).max()) < 5e-5, typ       # 0.003 deg
        assert bool(np.all(np.diff(C["maps"][typ]["y"]) > 0)), typ                                # + rod = + angle


# =============================================================================== B. the boards
def test_each_board_sends_every_50_ms_at_its_own_phase_and_arrives_after_its_delay():
    s, term = _sampler(n=3)
    _quiet(s)
    emits, arrivals = [], []
    for lt in _run(s, term, 60):
        emits.append(lt["board_emit"].clone())
        arrivals.append(lt["board_arrive"].clone())
    e, a = torch.stack(emits), torch.stack(arrivals)                     # (ticks, N, 6)
    phase = s.truth["phase"]
    n_frames = (e - phase) / 0.05
    assert torch.allclose(n_frames, torch.round(n_frames), atol=1e-9)    # phase + 50 ms x n, exactly
    for env in range(3):
        for b in range(6):
            distinct = torch.unique(e[:, env, b])
            assert torch.allclose(torch.diff(distinct), torch.full_like(torch.diff(distinct), 0.05), atol=1e-9)
    assert len(torch.unique(torch.round(phase * 1e6))) == 18             # unsynchronised: 18 distinct phases
    assert bool((phase >= 0).all()) and bool((phase < 0.05).all())
    lag = a - e
    lo = s.truth["rx_delay"][None]
    assert bool((lag >= lo - 1e-12).all()) and bool((lag <= lo + s.jitter[None, :, None] + 1e-12).all())


def test_the_bus_owner_sees_a_frame_only_once_it_arrived_and_always_the_newest():
    s, term = _sampler(n=2)
    _quiet(s)
    s.jitter[:] = 0.0
    s.truth["rx_delay"][:] = 0.004
    for _ in range(40):
        lt = _run(s, term, 1)[0]
        now = lt["now"][:, None]
        assert bool((lt["board_arrive"] <= now + 1e-12).all())
        arrived = s.board_arrive <= now[..., None] + 1e-12
        newest = torch.where(arrived, s.board_arrive, torch.full_like(s.board_arrive, -math.inf)).amax(-1)
        assert torch.equal(newest, lt["board_arrive"])
        # a frame sent in the last 4 ms is still on its way
        assert bool((now - lt["board_emit"] >= 0.004 - 1e-12).all())
        assert bool((now - lt["board_emit"] < 0.054 + 1e-9).all())


def test_frames_drop_at_the_drawn_rate():
    s, term = _sampler(n=64, seed=3)
    s.miss_p[:] = 0.0
    s.drop_p[:] = 0.05
    _run(s, term, 250, observe=False)
    rate = s.dropped / s.frames
    assert 0.04 < rate < 0.06, rate
    s2, t2 = _sampler(n=8, seed=3)
    s2.drop_p[:] = 0.0
    _run(s2, t2, 50, observe=False)
    assert s2.dropped == 0


@pytest.mark.parametrize("leg", ["FL", "RR"])
def test_a_starved_board_stops_the_episode_exactly_when_its_newest_frame_passes_150_ms(leg):
    s, term = _sampler(n=2)
    _quiet(s)
    _run(s, term, 10)
    s.starve_board([0], [leg])
    b = LEGS.index(leg)
    last = float(s.board_arrive[0, b].max())                        # a frame already on the wire still lands
    fired = None
    for k in range(30):
        _run(s, term, 1)
        stop = bool(s.stops()[0])
        now = float(s.t[0])
        assert not bool(s.stops()[1])
        if now - last > 0.15 + 1e-9:
            assert stop and int(s.stop_bits[0]) == co.STOP_BITS["board_stale"]
            fired = fired or now
        else:
            assert not stop, (now, last)
    assert fired is not None and fired - last <= 0.15 + 0.02 + 1e-9
    # a reset clears the starve and primes the bus
    s.reset(term, torch.tensor([0]))
    assert not bool(s.stops()[0])


def test_before_the_first_reset_the_term_is_finite():
    """The observation manager calls the term once while it builds, before any reset (Isaac's first smoke: an all-zero
    calibration divided by zero, and the NaN became an out-of-range index on the GPU)."""
    s = co.ContractSampler(C, 3, "cpu", 1, _Linkage, DT, STEP, {"hip": SIM_ORDER, "knee": SIM_ORDER, "yaw": SIM_ORDER})
    obs = s.observe(torch.zeros(3, 3))
    assert obs.shape == (3, co.obs_dim(C)) and bool(torch.isfinite(obs).all())
    table = C["maps"]["hip"]
    y = torch.tensor(table["y"], dtype=torch.float64)
    got = co.interp_map(torch.tensor([float("nan"), 0.30, 0.70]), table, y)
    assert got.tolist() == pytest.approx([table["y"][0], table["y"][0], table["y"][-1]])
    assert oc.interp_map(np.array([np.nan]), table).tolist() == pytest.approx([table["y"][0]])


def test_the_reset_primes_a_running_bus():
    s, term = _sampler(n=5)
    lt = s.latest()
    assert bool(lt["has_board"].all()) and float(lt["board_age"].max()) <= 0.1 + 1e-9
    assert not bool(s.stops().any())
    assert torch.equal(s.t, torch.zeros(5, dtype=torch.float64))


# =============================================================================== C. the hip pot, the halls, the flags
def _hip_drive(term, leg, rod_fn, knee_fn=None):
    c = _col(leg)

    def drive(t):
        term._hip_rod_len[:, c] = rod_fn(t)
        if knee_fn is not None:
            term._knee_rod_len[:, c] = knee_fn(t)
    return drive


def _frames(s, term, ticks, drive, leg, field):
    """Every distinct frame of ``leg``'s board (env 0): (emit time, field value)."""
    b = LEGS.index(leg)
    seen = {}
    for lt in _run(s, term, ticks, drive=drive):
        seen[float(lt["board_emit"][0, b])] = float(lt["board"][0, b, co.BF[field]])
    return sorted(seen.items())


def test_the_pot_reads_integer_counts_low_going_up_and_exact_going_down():
    s, term = _sampler(n=1, seed=11)
    _quiet(s)
    play = float(s.truth["play"][0, 0])
    lo_t, hi_t = float(s.truth["pot_lo"][0, 0]), float(s.truth["pot_hi"][0, 0])
    gain = (hi_t - lo_t) / (200.0 - 2 * play)

    def rod(t):                                                          # 0.47 m -> 0.63 -> 0.47, 20 mm/s
        x = 0.02 * t
        return 0.47 + (x if x < 0.16 else 0.32 - x)

    frames = _frames(s, term, 16 * 50 // 1 // 1, _hip_drive(term, "FL", rod), "FL", "pot")
    up = [(t, v) for t, v in frames if 1.0 < t < 7.0]
    down = [(t, v) for t, v in frames if 9.0 < t < 15.0]
    assert up and down
    for t, v in up + down:
        assert v == round(v)
    lag = 0.007                                                          # the board's filter at a steady speed
    for t, v in up:
        x = (rod(t - lag) - 0.45) * 1000.0
        assert abs(v - (lo_t + gain * (x - 2 * play))) <= 0.5 + 1e-6, (t, v)        # 2 x play low going up
    for t, v in down:
        x = (rod(t - lag) - 0.45) * 1000.0
        assert abs(v - (lo_t + gain * x)) <= 0.5 + 1e-6, (t, v)                     # exact going down
    # the spread at one rod length is the play's, about 2 x play x gain counts
    assert 2 * play * gain > 5


@pytest.mark.parametrize("shift, lag_ms", [(3, 7.0), (0, 0.0), (5, 31.0)])
def test_the_pot_reads_through_the_boards_filter(shift, lag_ms):
    """The board's 1 ms IIR, ``acc += (raw - acc) / 2^shift`` (shift 3 by default): at a steady speed the reading is
    (2^shift - 1) ms behind the rod; a hold settles to the rod's count; the board's LOWER flag reads the filtered pot."""
    contract = json.loads(json.dumps(C))
    contract["sensors"]["hip"]["adc_filter"]["shift"] = shift
    s, term = _sampler(n=1, seed=11, contract=contract)
    _quiet(s)
    s.truth["play"][:] = 0.0
    lo_t, hi_t = float(s.truth["pot_lo"][0, 0]), float(s.truth["pot_hi"][0, 0])
    gain = (hi_t - lo_t) / 200.0
    v = 0.1                                                              # m/s, the SLA08's top speed

    def rod(t):                                                          # 0.48 m, then 100 mm/s up for 1 s, hold
        return 0.48 + v * min(max(t - 0.2, 0.0), 1.0)

    frames = _frames(s, term, 100, _hip_drive(term, "FL", rod), "FL", "pot")
    moving = [(t, c - (lo_t + gain * (rod(t) - 0.45) * 1000.0)) for t, c in frames if 0.4 < t < 1.15]
    holding = [(t, c - (lo_t + gain * (rod(t) - 0.45) * 1000.0)) for t, c in frames if t > 1.6]
    assert len(moving) > 10 and holding
    lag_counts = gain * v * lag_ms                                       # counts per ms at 100 mm/s x the lag
    assert abs(float(np.mean([e for _, e in moving])) + lag_counts) < 0.3, (shift, moving[:3])
    assert all(abs(e) <= 0.5 + 1e-6 for _, e in holding)
    if shift == 3:                                                       # the LOWER flag waits for the filter too
        b = LEGS.index("FL")
        limit = float(s.cal[("hip", "limit_lo")][0, b])
        above = 0.45 + ((limit + 100 - lo_t) / gain) / 1000.0
        below = 0.45 + ((limit - 100 - lo_t) / gain) / 1000.0
        term._hip_rod_len[:, _col("FL")] = above
        for _ in range(20):
            s.on_substep(term)
        assert not bool(s.law_flags[0, 0, b])
        term._hip_rod_len[:, _col("FL")] = below
        s.on_substep(term)
        assert float(s.prev_analog[0, 0, b]) < limit and not bool(s.law_flags[0, 0, b])
        for _ in range(10):
            s.on_substep(term)
        assert bool(s.law_flags[0, 0, b])


#: P3a sitting 1 (plans/orin-stand-net/P3-calibration/P3a-RESULTS.md): the bench SLA08 reads 2 at its - switch and 594
#: at its +; calipers read 36.8 mm fully in and 234 mm at the + switch (a 197.2 mm stroke); three mid points
#: (direction, caliper mm, count): runs 1 and 2 coming up from the - switch, the + side check coming down.
P3A_CALIPER_IN_MM, P3A_STROKE_MM = 36.8, 197.2
P3A_MID_POINTS = [("up", 132.4, 304), ("up", 135.7, 301), ("down", 128.0, 309)]


def test_the_pot_band_holds_the_bench_units_mid_points():
    # review round 1: the model centres its loop on the line through the ends, and the bench unit's three mid points
    # all sit above it, outside a +-4 mm drift. The band must hold a robot like it: some play in the band and the
    # drift each point then needs, inside the band, on its calipered stroke and on the nominal 200 mm
    hip, hp = C["sensors"]["hip"], C["sim"]["hip_pot"]
    assert hp["pot_lo"]["lo"] <= 2.0 <= hp["pot_lo"]["hi"] and hp["pot_hi"]["lo"] <= 594.0 <= hp["pot_hi"]["hi"]
    plays = torch.arange(hp["play_mm"]["lo"], hp["play_mm"]["hi"] + 1e-9, 0.25, dtype=torch.float64)

    def count(x_mm, d, drift):
        x = torch.full_like(plays, x_mm)
        tr = {"pot_lo": 2.0, "pot_hi": 594.0, "play": plays, "drift": torch.full_like(plays, drift), "dz": 2.5}
        follower = x - plays if d == "up" else x + plays                   # dragged from below, or from above
        return co.pot_analog(hip["rod_at_lower_switch_m"] + x / 1000.0, follower, tr, hip)[0]

    for scale in (1.0, hip["stroke_m"] * 1000.0 / P3A_STROKE_MM):
        fits = torch.ones_like(plays, dtype=torch.bool)
        for d, caliper, cnt in P3A_MID_POINTS:
            x = (caliper - P3A_CALIPER_IN_MM) * scale
            c0, c1 = count(x, d, 0.0), count(x, d, 1.0)                     # the count is linear in the drift
            need = (cnt - c0) / (c1 - c0)
            fits &= (need >= hp["drift_mm"]["lo"]) & (need <= hp["drift_mm"]["hi"])
        assert bool(fits.any()), scale


def test_the_drift_is_gone_at_the_ends_and_the_plus_switch_reads_pot_hi():
    for drift in (-4.0, 4.0):
        s, term = _sampler(n=1, seed=5)
        _quiet(s)
        s.truth["drift"][:] = drift
        frames = _frames(s, term, 40, _hip_drive(term, "MR", lambda t: min(0.60 + 0.1 * t, 0.65)), "MR", "pot")
        assert frames[-1][1] == round(float(s.truth["pot_hi"][0, 3])), drift
    s, term = _sampler(n=1, seed=5)
    _quiet(s)
    s.truth["drift"][:] = 4.0
    mid = _frames(s, term, 20, _hip_drive(term, "MR", lambda t: 0.55 - 0.001 * t), "MR", "pot")[-1][1]
    s.truth["drift"][:] = 0.0
    flat = _frames(s, term, 20, _hip_drive(term, "MR", lambda t: 0.55 - 0.001 * (t - 0.4)), "MR", "pot")[-1][1]
    assert mid - flat > 8                                                # 4 mm at mid-stroke, about 12 counts


def test_the_dead_zone_reads_zero_and_is_a_stop_the_lower_limit_is_not():
    s, term = _sampler(n=1, seed=2)
    _quiet(s)
    dz = float(s.truth["dz"][0, 1])
    lim = float(s.cal[("hip", "limit_lo")][0, 1])
    assert lim > C["sensors"]["hip"]["dead_zone_counts"]                 # the inset clears the dead-zone bound
    # down to the lower limit's rod: a flag, no stop
    lo_t, play = float(s.truth["pot_lo"][0, 1]), float(s.truth["play"][0, 1])
    gain = (float(s.truth["pot_hi"][0, 1]) - lo_t) / (200.0 - 2 * play)
    x_lim = (lim - lo_t) / gain
    _run(s, term, 30, drive=_hip_drive(term, "FR", lambda t: 0.45 + (x_lim - 0.5) / 1000.0))
    lt = s.latest()
    assert lt["board"][0, 1, co.BF["lo_h"]] == 1.0 and not bool(s.stops()[0])
    assert term._duty.limit_flags["hip"][0][0, _col("FR")] and not term._duty.limit_flags["hip"][0][0, _col("FL")]
    # into the dead zone: 0 counts, the lower flag (the pot-0 rule) and a stop
    _run(s, term, 10, drive=_hip_drive(term, "FR", lambda t: 0.45 + 0.5 * dz / 1000.0))
    lt = s.latest()
    assert lt["board"][0, 1, co.BF["pot"]] == 0.0 and lt["board"][0, 1, co.BF["lo_h"]] == 1.0
    assert bool(s.stops()[0]) and int(s.stop_bits[0]) == co.STOP_BITS["hip_pot_dead_zone"]


def test_the_upper_flag_and_the_law_flags_follow_the_boards_counts_in_the_terms_leg_order():
    s, term = _sampler(n=2, seed=4)
    _quiet(s)
    _run(s, term, 10, drive=_hip_drive(term, "RL", lambda t: 0.649, lambda t: 0.508))
    lt = s.latest()
    b = LEGS.index("RL")
    assert lt["board"][0, b, co.BF["hi_h"]] == 1.0 and lt["board"][0, b, co.BF["hi_k"]] == 1.0
    flags = term._duty.limit_flags
    up_h, up_k = flags["hip"][1], flags["knee"][1]
    assert up_h[:, _col("RL")].all() and up_k[:, _col("RL")].all()
    others = [i for i in range(6) if i != _col("RL")]
    assert not up_h[:, others].any() and not up_k[:, others].any()
    assert not flags["hip"][0].any() and not flags["knee"][0].any()


def test_the_yaw_crank_is_counter_clockwise_from_above_on_every_leg():
    # review round 1: the contract gave no physical sign for yaw_crank. The sim's cam joints turn about their frame's
    # Z, a frame turned about the chassis body's z only (the body unturned), so + is right-hand about the body's +Z
    # (the contract's body frame keeps +Z): counter-clockwise from above; a + period reads it as a rising count
    usd = SLA08_USD.read_text()
    chassis = usd.split('def Xform "chassis"')[1].split("def ")[0]
    assert "quatd xformOp:orient = (1, 0, 0, 0)" in chassis
    for leg in LEGS:
        block = usd.split(f'def PhysicsRevoluteJoint "{leg}_Body_CamShaft_RevoluteJoint"')[1].split("\n        }")[0]
        assert 'uniform token physics:axis = "Z"' in block and "rel physics:body0 = </krabby/chassis/body>" in block
        w, x, y, z = (float(v) for v in re.search(r"quatf physics:localRot0 = \(([^)]*)\)", block).group(1).split(","))
        assert x == 0.0 and y == 0.0 and w > 0.9, leg                     # turned about z only, under 30 deg
    tr = {"period": torch.tensor(981.0), "centre_err": torch.tensor(0.0)}
    assert float(co.yaw_analog(torch.tensor(0.1), torch.tensor(0.0), tr)) > 0.0
    note = next(f["note"] for f in C["layout"]["frame"] if f["name"] == "yaw_crank")
    assert "counter-clockwise seen from above" in note and "sign of yaw.period" in note


def test_the_knee_and_yaw_halls_are_integer_counts_at_the_drawn_scale():
    s, term = _sampler(n=1, seed=9)
    _quiet(s)
    c = _col("ML")

    def drive(t):
        term._knee_rod_len[:, c] = 0.40 + 0.01 * t
        term._asset.data.joint_pos[:, 3 * c] = 0.5 * (t - DT)          # joint data are the substep's start
        term._asset.data.joint_vel[:, 3 * c] = 0.5

    b = LEGS.index("ML")
    checked = 0
    for lt in _run(s, term, 50, drive=drive):
        t = float(lt["board_emit"][0, b])
        if t < 2 * DT:                                                  # primed at reset, or straddling the start
            continue
        checked += 1
        hall_k, hall_y = float(lt["board"][0, b, co.BF["hall_k"]]), float(lt["board"][0, b, co.BF["hall_y"]])
        assert hall_k == round(hall_k) and hall_y == round(hall_y)
        x = (0.40 + 0.01 * t - C["sensors"]["knee"]["rod_at_home_m"]) * 1000.0
        want_k = float(s.truth["cpm"][0, b]) * (x - float(s.truth["home_err"][0, b]))
        assert abs(hall_k - want_k) <= 0.5 + 1e-6
        want_y = float(s.truth["period"][0, b]) * (0.5 * t - float(s.truth["centre_err"][0, b])) / (2 * math.pi)
        assert abs(hall_y - want_y) <= 0.5 + 1e-6
    assert checked > 40
    raw, _, _ = s.evaluate()
    # turned back with the nominal calibration: off by the drawn scale and home errors, never more
    t = float(s.latest()["board_emit"][0, b])
    x_mm = (0.40 + 0.01 * t - C["sensors"]["knee"]["rod_at_home_m"]) * 1000.0
    cpm_err = abs(float(s.truth["cpm"][0, b]) / C["nominal_calibration"]["knee"]["counts_per_mm"] - 1.0)
    bound_k = (x_mm * cpm_err + abs(float(s.truth["home_err"][0, b])) * (1 + cpm_err) + 0.06) / 1000.0
    assert abs(float(raw["knee_rod"][0, b]) - (0.40 + 0.01 * t)) <= bound_k
    per_err = abs(float(s.truth["period"][0, b]) / C["nominal_calibration"]["yaw"]["period"] - 1.0)
    bound_y = 0.5 * t * per_err + abs(float(s.truth["centre_err"][0, b])) * (1 + per_err) + 2 * math.pi * 0.6 / 961
    assert abs(float(raw["yaw_crank"][0, b]) - 0.5 * t) <= bound_y
    assert bound_k < 0.8e-3 and bound_y < 0.1


# =============================================================================== D. the IMUs
def test_each_imu_samples_at_its_own_rate_and_arrives_after_its_age():
    s, term = _sampler(n=2, seed=6)
    _quiet(s)
    seen = {(e, i): {} for e in range(2) for i in range(2)}
    for lt in _run(s, term, 100):
        for e in range(2):
            for i in range(2):
                seen[(e, i)][float(lt["imu_sample"][e, i])] = float(lt["imu_receive"][e, i])
                assert float(lt["now"][e]) >= float(lt["imu_receive"][e, i]) - 1e-12
    for (e, i), d in seen.items():
        times = sorted(d)
        period = float(s.imu_truth["period"][e, i])
        gaps = np.diff(times)
        assert np.allclose(gaps / period, np.round(gaps / period), atol=1e-6)    # only whole periods apart
        assert abs(min(gaps) - period) < 1e-6
        ages = [d[t] - t for t in times[-5:]]
        assert np.allclose(ages, float(s.imu_truth["age"][e, i]), atol=1e-9)
    lo = 1.0 / np.array([C["sim"]["imu"][slot]["rate_hz"]["hi"] for slot in co.IMU_SLOTS])
    hi = 1.0 / np.array([C["sim"]["imu"][slot]["rate_hz"]["lo"] for slot in co.IMU_SLOTS])
    per = s.imu_truth["period"].numpy()
    assert bool(((per >= lo - 1e-12) & (per <= hi + 1e-12)).all())


def test_a_starved_imu_stops_once_its_sample_passes_the_bound_and_an_invalid_one_at_once():
    s, term = _sampler(n=3, seed=8)
    _quiet(s)
    _run(s, term, 5)
    s.starve_imu([0], "zed")
    s.invalidate_imu([1], "separate")
    last = float(s.imu_sample[0, 0].max())                          # samples already taken still arrive
    assert int(s.evaluate()[1][1]) == co.STOP_BITS["imu_invalid"]
    for _ in range(20):
        _run(s, term, 1)
        now = float(s.t[0])
        assert bool(s.stops()[0]) == (now - last > C["stale_s"]["imu"] + 1e-9)
    assert int(s.stop_bits[0]) == co.STOP_BITS["imu_stale"] and not bool(s.stops()[2])


def test_an_imu_sample_stamped_after_now_is_a_stop_in_the_sim_builder_too():
    # review round 1: the sim never stamps a sample ahead (its IMUs sample in sim time), but its rule is the Orin's
    s, term = _sampler(n=2, seed=8)
    _quiet(s)
    _run(s, term, 5)
    latest = s.latest

    def ahead(dt):
        def shifted():
            lt = latest()
            lt["imu_sample"] = lt["imu_sample"].clone()
            lt["imu_sample"][0, 1] = s.t[0] + dt
            return lt
        return shifted

    s.latest = ahead(C["stale_s"]["imu_ahead"] - 0.001)
    assert not bool(s.stops().any())
    s.latest = ahead(C["stale_s"]["imu_ahead"] + 0.001)
    stops = s.stops()
    assert bool(stops[0]) and not bool(stops[1]) and int(s.stop_bits[0]) == co.STOP_BITS["imu_stale"]


@pytest.mark.parametrize("axis, sign_roll, sign_pitch", [(0, -1.0, 0.0), (1, 0.0, -1.0)])
def test_the_imus_read_the_robot_body_frame_the_sim_root_turned_about_z(axis, sign_roll, sign_pitch):
    s, term = _sampler(n=1, seed=1, contract=_contract(**QUIET_IMU, **{"imu.filter_tau_s": 0.0}))
    a = 0.2
    q = torch.zeros(1, 4)
    q[0, 0], q[0, 1 + axis] = math.cos(a / 2), math.sin(a / 2)       # the sim root tilted about its x (or y)
    term._asset.data.root_quat_w[:] = q
    s.reset(term, torch.tensor([0]))
    _run(s, term, 50)
    raw, _, _ = s.evaluate()
    for slot in co.IMU_SLOTS:
        r, p = raw[f"imu_{slot}_rp"][0].tolist()
        assert r == pytest.approx(sign_roll * a, abs=1e-6) and p == pytest.approx(sign_pitch * a, abs=1e-6)
    # the gyro too: a sim yaw rate stays, a sim roll rate flips
    term._asset.data.root_ang_vel_b[:] = torch.tensor([[0.3, 0.0, 0.5]])
    _run(s, term, 10)
    raw, _, _ = s.evaluate()
    g = raw["imu_zed_gyro"][0].tolist()
    assert g[0] == pytest.approx(-0.3, abs=1e-7) and g[2] == pytest.approx(0.5, abs=1e-7)   # float32 sim data


def test_body_acceleration_shows_as_sway_through_the_complementary_filter():
    s, term = _sampler(n=1, seed=3, contract=_contract(**QUIET_IMU, **{"imu.filter_tau_s": 0.5}))
    acc = 2.0                                                        # m/s^2 along the sim's +y, level
    term._asset.data.root_lin_vel_w[:] = 0.0
    rolls = [float(s.latest()["imu"][0, 1, 0])]                      # before the first tick: level, settled

    def drive(t):
        term._asset.data.root_lin_vel_w[:, 1] = acc * t

    for lt in _run(s, term, 150, drive=drive):
        rolls.append(float(lt["imu"][0, 1, 0]))                      # the LSM6DSO's own roll
    # specific force (0, a, g) in the sim body is (0, -a, g) in the robot body: roll toward -atan(a / g)
    target = math.atan2(-acc, co.GRAVITY)
    assert rolls[0] == pytest.approx(0.0, abs=1e-9)
    assert rolls[-1] == pytest.approx(target, rel=0.02)
    assert abs(rolls[12]) < abs(rolls[60]) < abs(rolls[-1]) + 1e-9   # first-order approach, time constant 0.5 s
    assert 0.25 < rolls[25] / target < 0.75                          # about 1 - exp(-0.5 / 0.5) at 0.5 s


# =============================================================================== E. the bus owner's ticks, history, draws
def test_missed_ticks_come_in_runs_of_one_to_seven_and_skip_the_set_duty():
    s, term = _sampler(n=200, seed=12)
    s.miss_p[:] = 0.02
    runs, cur = [], torch.zeros(200, dtype=torch.long)
    for _ in range(600):
        s.on_tick(term)
        m = s.last_missed
        ended = (~m) & (cur > 0)
        runs += cur[ended].tolist()
        cur = torch.where(m, cur + 1, torch.zeros_like(cur))
    assert runs and max(runs) <= 7 and min(runs) >= 1 and set(range(1, 8)) <= set(runs)
    assert term.skipped and all(bool(x.any()) for x in term.skipped)
    frac = s.missed / s.ticks
    expect = 0.02 * 4.0 / (1 + 0.02 * 4.0)                              # mean run 4; a sent tick after each run
    assert abs(frac - expect) < 0.02, (frac, expect)
    s2, t2 = _sampler(n=50, seed=12)
    s2.miss_p[:] = 0.0
    for _ in range(100):
        s2.on_tick(t2)
    assert s2.missed == 0 and not t2.skipped


def test_the_history_pushes_once_per_tick_oldest_first_and_starts_full():
    s, term = _sampler(n=1, seed=1)
    _quiet(s)
    fd = co.frame_dim(C)
    cmd = torch.zeros(1, 3)
    first = s.observe(cmd, dtype=torch.float64)[0]
    h0 = first[-10 * fd:].reshape(10, fd)
    assert torch.equal(h0, first[:fd].expand(10, fd))
    frames = [first[:fd].clone()]
    for k in range(12):
        _run(s, term, 1, drive=_hip_drive(term, "FL", lambda t: 0.5 + 0.05 * t), observe=False)
        o = s.observe(cmd, dtype=torch.float64)[0]
        again = s.observe(cmd, dtype=torch.float64)[0]                   # a second read in the same tick: no push
        assert torch.equal(o, again)
        hist = o[-10 * fd:].reshape(10, fd)
        want = (frames[-10:] if len(frames) >= 10 else [frames[0]] * (10 - len(frames)) + frames)
        assert torch.equal(hist, torch.stack(want)), k
        frames.append(o[:fd].clone())


def test_a_missed_ticks_frame_stays_out_of_the_history():
    # review round 1: the robot builds no frame for a tick its bus owner missed (a late tick resyncs, bus_owner._run),
    # so the frame the sim built for it is not pushed: the history has the robot's gap. A fill whose tick is missed
    # fills again at the next
    s, term = _sampler(n=1, seed=1)
    _quiet(s)
    fd = co.frame_dim(C)
    cmd = torch.zeros(1, 3)
    drive = _hip_drive(term, "FL", lambda t: 0.5 + 0.05 * t)
    frames = [s.observe(cmd, dtype=torch.float64)[0][:fd].clone()]       # F0, the fill

    def tick(missed):
        s.miss_p[:] = 0.0
        s.miss_left[:] = int(missed)                                      # a run of exactly one missed tick
        _run(s, term, 1, drive=drive, observe=False)
        assert bool(s.last_missed[0]) == missed
        o = s.observe(cmd, dtype=torch.float64)[0]
        frames.append(o[:fd].clone())
        return o[-10 * fd:].reshape(10, fd)

    for _ in range(3):
        tick(False)                                                       # F1..F3, each pushing the one before
    tick(True)                                                            # F4: tick 4 never sent, so F3 never existed
    hist = tick(False)                                                    # F5
    assert torch.equal(hist[-3:], torch.stack([frames[1], frames[2], frames[4]]))
    assert not any(torch.equal(h, frames[3]) for h in hist)
    s.reset(term, torch.tensor([0]))
    f0 = s.observe(cmd, dtype=torch.float64)[0][:fd].clone()             # the fill after a reset ...
    hist = tick(True)                                                     # ... whose tick is missed: fill again
    assert torch.equal(hist, frames[-1].expand(10, fd)) and not torch.equal(frames[-1], f0)


def test_the_draws_are_private_seeded_and_only_for_the_reset_envs():
    state = torch.get_rng_state()
    a, ta = _sampler(n=6, seed=21)
    b, tb = _sampler(n=6, seed=21)
    c, tc = _sampler(n=6, seed=22)
    assert torch.equal(torch.get_rng_state(), state)
    for key in a.truth:
        assert torch.equal(a.truth[key], b.truth[key]), key
    assert not torch.equal(a.truth["play"], c.truth["play"])
    before = {k: v.clone() for k, v in a.truth.items()}
    a.reset(ta, torch.tensor([2, 4]))
    for key, v in a.truth.items():
        keep = [0, 1, 3, 5]
        assert torch.equal(v[keep], before[key][keep]), key
    assert not torch.equal(a.truth["play"][[2, 4]], before["play"][[2, 4]])
    _run(a, ta, 20)
    assert torch.equal(torch.get_rng_state(), state)


def test_the_calibration_takes_nominal_scales_and_the_drawn_robots_limits():
    s, term = _sampler(n=50, seed=4)
    nom = C["nominal_calibration"]
    assert bool((s.cal[("hip", "pot_lo")] == nom["hip"]["pot_lo"]).all())
    assert bool((s.cal[("knee", "counts_per_mm")] == nom["knee"]["counts_per_mm"]).all())
    assert bool((s.cal[("yaw", "period")] == nom["yaw"]["period"]).all())
    assert s.truth["pot_lo"].std() > 0 and s.truth["period"].std() > 0         # the truth is drawn around them
    lim_lo, lim_hi = s.cal[("hip", "limit_lo")], s.cal[("hip", "limit_hi")]
    assert bool((lim_lo > C["sensors"]["hip"]["dead_zone_counts"]).all())
    assert bool((lim_hi < s.truth["pot_hi"]).all()) and bool((lim_lo > s.truth["pot_lo"]).all())
    assert bool((s.cal[("knee", "limit_lo")] > 0).all())
    arc = s.cal[("yaw", "arc_hi")] / nom["yaw"]["period"] * 2 * math.pi
    assert float(arc.mean()) == pytest.approx(1.8, abs=0.1)                     # PR B's arc limit, in counts
    assert bool((s.cal[("hip", "stall_ma")] > 0).all())


def test_the_calibration_carries_the_maps_own_pins_and_crank_and_every_motors_vref():
    # review round 1: decision 3's slots missed per-robot constants the runtime reads (the yaw's VREF, the hip pins,
    # the crank K); the sim's are the maps' own (PR B refuses pin draws in duty mode)
    s, _ = _sampler(n=3, seed=4)
    for key in ("pin_u_in", "pin_d_in", "pin_r_in", "pin_phase_deg"):
        assert bool((s.cal[("hip", key)] == 0.0).all()), key
    assert bool((s.cal[("yaw", "crank_k")] == C["sensors"]["yaw"]["crank_k"]).all())
    cal = s.calibration(1)
    for typ, letter in (("hip", "H"), ("knee", "K"), ("yaw", "Y")):
        assert set(cal["joints"]["4"][letter]) == set(C["calibration_fields"][typ]), typ


def test_the_calibrations_vref_is_one_the_board_can_set():
    # review round 1: the calibration's VREF was i_lim / 3.3 mA per mV, above what the board sets for 15% of PR B's hip
    # draws (i_lim to 12 A). The board takes code = (mV * 4096 * 101 + 165000) / 330000 up to 4095: 3266 mV
    src = BOARD_PINS_C.read_text()
    assert "((uint32_t)vref_mv * 4096U * 101U + 165000U) / (3300U * 100U)" in src and "if (code > 4095U)" in src
    code = lambda mv: (int(mv) * 4096 * 101 + 165000) // (3300 * 100)  # noqa: E731
    assert code(co.VREF_MAX_MV) <= 4095 < code(co.VREF_MAX_MV + 1)
    s, term = _sampler(n=4, seed=4)
    i_lim = torch.linspace(8.0, 12.0, 24).reshape(4, 6)                   # PR B's hip i_lim band, 10 A +- 20%
    term._duty.laws["hip"].p["i_lim"] = i_lim                             # the stand-in's laws share one dict
    s.reset(term, torch.arange(4))
    want = (i_lim.double() * 1000.0 / co.VREF_MA_PER_MV).clamp(max=co.VREF_MAX_MV).sort(-1).values
    for typ in co.TYPES:
        got = s.cal[(typ, "vref_mv")]
        assert float(got.max()) == co.VREF_MAX_MV, typ                    # the draws over the ceiling sit at it
        assert torch.allclose(got.sort(-1).values, want), typ


# =============================================================================== F. the golden test
def _kinds(reasons):
    return {r.split(":")[0] for r in reasons}


def _bit_kinds(bits):
    return {name for name, bit in co.STOP_BITS.items() if bits & bit}


def test_the_torch_and_numpy_builders_agree_to_1e_6_with_their_stops():
    n = 6
    s, term = _sampler(n=n, seed=31)
    s.drop_p[:] = 0.03
    s.miss_p[:] = 0.02
    builders = [oc.ContractBuilder(C, s.calibration(e), check_ranges=False) for e in range(n)]
    gen = torch.Generator().manual_seed(4)
    phases = torch.rand(n, 18, generator=gen) * 6.28

    def drive(t):
        w = torch.sin(phases + 3.0 * t)
        term._hip_rod_len[:] = 0.55 + 0.09 * w[:, :6]
        term._knee_rod_len[:] = 0.4353 + 0.06 * w[:, 6:12]
        term._asset.data.joint_pos[:, 0::3] = 1.5 * w[:, 12:18]
        term._asset.data.joint_vel[:, 0::3] = 4.5 * torch.cos(phases[:, 12:18] + 3.0 * t)
        term._asset.data.root_ang_vel_b[:] = 0.3 * w[:, :3]
        term._asset.data.root_lin_vel_w[:] = 0.5 * w[:, 3:6]
        ang = 0.1 * w[:, 6]
        term._asset.data.root_quat_w[:] = torch.stack([torch.cos(ang / 2), torch.sin(ang / 2), 0 * ang, 0 * ang], -1)
        for law, key in ((term._duty.laws["hip"], 0), (term._duty.laws["knee"], 6), (term._duty.laws["yaw"], 12)):
            law.applied = torch.round(w[:, key:key + 6] * 1000) / 1000
            law.reading_ma = torch.floor(5000 * w[:, key:key + 6].abs())

    cmd = torch.rand(n, 3, generator=gen) - 0.5
    worst, stops, skipped = 0.0, 0, 0
    pending = None                                                       # the frame built for the next tick
    for k in range(150):
        if k == 40:
            s.starve_board([1], ["ML"])
        if k == 60:
            s.starve_imu([2], "separate")
        if k == 70:
            s.invalidate_imu([3], "zed")
        if k == 80:
            s.unhome([4], "RR", "K")
        _run(s, term, 1, drive=drive, observe=False)                     # its on_tick: was that tick sent?
        if pending is not None:
            states, obs_t, bits = pending
            for e in range(n):
                if bool(s.last_missed[e]):                               # a late tick: the Orin builds nothing
                    skipped += 1
                    continue
                res = builders[e].build(states[e], cmd[e].tolist())
                worst = max(worst, float(np.abs(res.raw["_obs"] - obs_t[e].numpy()).max()))
                assert res.stop == bool(bits[e]), (k, e, res.reasons, int(bits[e]))
                assert _kinds(res.reasons) == _bit_kinds(int(bits[e])), (k, e)
                stops += res.stop
                if res.stop:
                    s.need_fill[e] = True                                # the env's reset after a stop refills
        obs_t = s.observe(cmd, dtype=torch.float64)
        pending = ([s.robot_state(e) for e in range(n)], obs_t, s.stop_bits.clone())
    assert worst <= 1e-6, worst
    assert stops > 100                                                   # the injections did stop
    assert skipped > 5                                                   # and missed ticks were in it


def test_the_numpy_builder_refuses_the_sims_calibration_outside_a_filled_range():
    s, _ = _sampler(n=1, seed=2)
    cal = s.calibration(0)
    filled = json.loads(json.dumps(C))
    values = oc.calibration_values(cal)
    for name, slot in filled["trained_ranges"].items():
        if isinstance(slot, dict):
            slot["lo"], slot["hi"] = min(values[name]) - 1.0, max(values[name]) + 1.0
    oc.ContractBuilder(filled, cal)                                      # inside: starts
    with pytest.raises(oc.ContractRefused, match="trained range not recorded"):
        oc.ContractBuilder(C, cal)                                       # P6e has not filled the file
    filled["trained_ranges"]["hip.limit_lo"]["hi"] = min(values["hip.limit_lo"]) - 0.5
    with pytest.raises(oc.ContractRefused, match="hip.limit_lo"):
        oc.ContractBuilder(filled, cal)


# =============================================================================== G. the duty actuator's new hooks
def _real_duty(n=2):
    mkt = _load(TESTS / "test_crab_hex_omni_motion_knobs.py", "test_crab_hex_omni_motion_knobs__contract_test")
    return da.DutyActuator(n, "cpu", 5, mkt.linkage, 0.005), mkt.linkage


def test_skip_keeps_the_boards_last_command_and_lets_the_watchdog_count():
    d, _ = _real_duty()
    t = SimpleNamespace(_action_history_buf=torch.zeros(2, 3, 18), _pitch_action_cols=list(range(6)),
                        _knee_action_cols=list(range(6, 12)), _cam_action_cols=list(range(12, 18)))
    d.delay_s[:] = 0.0
    t._action_history_buf[:, -1, :6] = 0.4
    d.on_actions(t)
    d.begin_substep(t)
    assert d.laws["hip"].cmd[:, 0].tolist() == pytest.approx([0.4, 0.4])
    t._action_history_buf[:, -1, :6] = -0.7
    d.on_actions(t)
    d.skip(torch.tensor([True, False]))
    d.begin_substep(t)
    assert d.laws["hip"].cmd[:, 0].tolist() == pytest.approx([0.4, -0.7])
    d.laws["hip"].t_cmd[:] = 0.1
    d.on_actions(t)
    d.skip(torch.tensor([True, False]))
    d.begin_substep(t)
    assert d.laws["hip"].t_cmd[:, 0].tolist() == pytest.approx([0.1, 0.0])    # env 0 got no SET_DUTY


def test_the_limit_flags_join_the_window_ends_and_unset_change_nothing(monkeypatch):
    d, lk = _real_duty()
    n = 2
    data = SimpleNamespace(applied_torque=torch.zeros(n, 18), joint_stiffness=torch.zeros(n, 18),
                           joint_vel=torch.zeros(n, 18), joint_damping=torch.zeros(n, 18))
    term = SimpleNamespace(_asset=SimpleNamespace(data=data), _pitch_joint_ids=list(range(6)),
                           _knee_joint_ids=list(range(6, 12)), _knee_sign=torch.ones(1, 6),
                           _hip_rod_len=torch.full((n, 6), lk.HIP_LEN_MIN_M),
                           _knee_rod_len=torch.full((n, 6), (lk.KNEE_LEN_MIN_M + lk.KNEE_LEN_MAX_M) / 2))
    seen = {}

    def spy(typ):
        def step(dt, force=None, at_lower=None, at_upper=None, force_per_speed=None):
            seen[typ] = (at_lower.clone(), at_upper.clone())
            return torch.zeros(n, 6)
        return step

    for typ in ("hip", "knee"):
        monkeypatch.setattr(d.laws[typ], "step", spy(typ))
    th = torch.zeros(n, 6)
    d.rod_dlam(term, "hip", th, th, lk.DEFAULT_KNEE_MOUNT, 0.005)
    assert d.limit_flags is None
    assert seen["hip"][0].all() and not seen["hip"][1].any()                   # the window's lower end only
    assert not seen["knee"][0].any() and not seen["knee"][1].any()
    flags_k = torch.zeros(n, 6, dtype=torch.bool)
    flags_k[1, 2] = True
    d.limit_flags = {"hip": (torch.zeros(n, 6, dtype=torch.bool), torch.zeros(n, 6, dtype=torch.bool)),
                     "knee": (torch.zeros(n, 6, dtype=torch.bool), flags_k)}
    d.rod_dlam(term, "hip", th, th, lk.DEFAULT_KNEE_MOUNT, 0.005)
    assert seen["hip"][0].all()                                                # still OR'ed with the window
    assert torch.equal(seen["knee"][1], flags_k) and not seen["knee"][0].any()


# =============================================================================== H. the hooks and the knob
def _contract_statements(node):
    out = []
    for field_name in ("body", "orelse"):
        for s in getattr(node, field_name, []) or []:
            if "contract" in ast.unparse(s):
                if isinstance(s, ast.Assign) or (isinstance(s, ast.If) and "contract" in ast.unparse(s.test)):
                    out.append(s)
                else:
                    out.extend(_contract_statements(s))
    return out


@pytest.mark.parametrize("name, n_ifs, call", [("apply_actions", 1, "contract.on_substep(self)"),
                                               ("process_actions", 1, "contract.on_tick(self)"),
                                               ("reset", 1, "contract.reset(self, env_ids)")])
def test_every_hot_path_contract_statement_is_a_guard_or_a_guarded_block(name, n_ifs, call):
    _, methods = dsk._action_term_methods()
    stmts = _contract_statements(methods[name])
    guard = ast.unparse(ast.parse('contract = getattr(self, "_contract", None)'))
    assigns = [s for s in stmts if isinstance(s, ast.Assign)]
    ifs = [s for s in stmts if isinstance(s, ast.If)]
    assert [ast.unparse(a) for a in assigns] == [guard]
    assert len(ifs) == n_ifs and all(ast.unparse(i.test) == "contract is not None" and not i.orelse for i in ifs)
    assert [ast.unparse(b) for b in ifs[0].body] == [call]
    assert "contract" not in ast.unparse(methods["_apply_pitch_linkage"])


def test_the_hooks_sit_after_the_duty_actuators_and_the_build_before_it():
    _, methods = dsk._action_term_methods()
    init = [ast.unparse(s) for s in methods["__init__"].body]
    i_c = init.index("self._contract = build_obs_contract(cfg, self, env, linkage)")
    assert init[i_c + 1] == "self._duty = build_duty_actuator(cfg, self, env, linkage)"
    reset = ast.unparse(methods["reset"])
    assert reset.index("duty.reset(self, env_ids)") < reset.index("contract.reset(self, env_ids)") \
        < reset.index("fault.on_reset(self, env_ids)")
    aa = methods["apply_actions"].body
    assert ast.unparse(aa[-1]).startswith("if contract is not None")            # the substep's last word
    pa = ast.unparse(methods["process_actions"])
    assert pa.index("duty.on_actions(self)") < pa.index("contract.on_tick(self)")
    assert methods["process_actions"].body[-1].test.__class__ is ast.Compare
    assert "from parkour_tasks.crab_hex_forward_task.mdp.contract_obs import build_obs_contract" in ACTIONS_PY.read_text()


def test_the_module_imports_only_torch_and_the_stdlib():
    tree = ast.parse(CONTRACT_PY.read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods == {"__future__", "hashlib", "json", "math", "pathlib", "torch"}
    assert co.CONTRACT_PATH == JSON_PATH


def _cfg(**action):
    return SimpleNamespace(actions=SimpleNamespace(joint_pos=SimpleNamespace(**action)), terminations=SimpleNamespace(),
                           observations=SimpleNamespace())


def test_the_parser():
    assert ck.parse_obs_contract(None) is None and ck.parse_obs_contract(" ") is None
    assert ck.parse_obs_contract(" 1 ") == 1
    for bad in ("2", "on", "v1"):
        with pytest.raises(ValueError, match="KRABBY_OBS_CONTRACT"):
            ck.parse_obs_contract(bad)
    assert ck.OBS_CONTRACT_KNOB_PARSERS == {"KRABBY_OBS_CONTRACT": ck.parse_obs_contract}
    assert ck.CONTRACT_ATTR == co.CONTRACT_ATTR


@pytest.mark.parametrize("environ", [{}, {"KRABBY_OBS_CONTRACT": ""}])
def test_off_writes_nothing_and_prints_nothing(environ, capsys):
    cfg = _cfg(duty_actuator={"mode": "duty"})
    assert ck.apply_obs_contract_knobs(cfg, environ) is None
    assert vars(cfg.actions.joint_pos) == {"duty_actuator": {"mode": "duty"}}
    assert vars(cfg.terminations) == {} and vars(cfg.observations) == {}
    assert capsys.readouterr().out == ""


def test_on_needs_the_duty_mode_and_arms_the_action_the_group_and_the_stop(monkeypatch, capsys):
    class ObservationGroupCfg(SimpleNamespace):
        pass

    class ObservationTermCfg(SimpleNamespace):
        pass

    class TerminationTermCfg(SimpleNamespace):
        pass

    monkeypatch.setitem(sys.modules, "isaaclab.managers", SimpleNamespace(
        ObservationGroupCfg=ObservationGroupCfg, ObservationTermCfg=ObservationTermCfg,
        TerminationTermCfg=TerminationTermCfg))
    monkeypatch.setitem(sys.modules, "parkour_tasks.crab_hex_forward_task.mdp.contract_obs", co)
    on = {"KRABBY_OBS_CONTRACT": "1", "KRABBY_OMNI_COMMAND_FRAME": "body"}
    with pytest.raises(RuntimeError, match="KRABBY_ACTION_MODE=duty"):
        ck.apply_obs_contract_knobs(_cfg(), on)
    cfg = _cfg(duty_actuator={"mode": "duty"})
    assert ck.apply_obs_contract_knobs(cfg, on) == 1
    assert cfg.actions.joint_pos.obs_contract == {"version": 1}
    group = cfg.observations.contract
    assert isinstance(group, ObservationGroupCfg) and group.concatenate_terms and not group.enable_corruption
    assert group.frame.func is co.contract_observation
    assert group.frame.params == {"action_name": "joint_pos", "command_name": "base_velocity"}
    stop = cfg.terminations.contract_stop
    assert stop.func is co.contract_stop and stop.time_out is False
    assert "[KNOB] KRABBY_OBS_CONTRACT=1" in capsys.readouterr().out


@pytest.mark.parametrize("frame", [None, "", "world", " World "])
def test_on_refuses_the_world_command_frame_the_contract_has_no_facing(frame):
    # review round 1: the contract drops facing, so under the world frame (wz a facing relay) the walker is
    # facing-blind; omni_knobs refuses the same blindness for FACING_OBS_ENCODING=none in world mode
    environ = {"KRABBY_OBS_CONTRACT": "1"} | ({} if frame is None else {"KRABBY_OMNI_COMMAND_FRAME": frame})
    cfg = _cfg(duty_actuator={"mode": "duty"})
    with pytest.raises(RuntimeError, match="KRABBY_OMNI_COMMAND_FRAME=body.*facing-blind"):
        ck.apply_obs_contract_knobs(cfg, environ)
    assert not hasattr(cfg.actions.joint_pos, "obs_contract")


def test_the_build_refuses_a_plant_or_mode_the_contract_is_not_for():
    term = _term(2)
    env = SimpleNamespace(cfg=SimpleNamespace(seed=1), physics_dt=DT, step_dt=STEP)
    assert co.build_obs_contract(SimpleNamespace(), term, env, _Linkage) is None
    lk = SimpleNamespace(LEG_GEOMETRY="hw_2026_11_24_sla08", DEFAULT_KNEE_MOUNT="femur", KNEE_MOUNT_FEMUR="femur",
                         hip_actuator_length=_Linkage.hip_actuator_length,
                         knee_actuator_length=_Linkage.knee_actuator_length)
    with pytest.raises(ValueError, match="KRABBY_ACTION_MODE=duty"):
        co.build_obs_contract(SimpleNamespace(obs_contract={"version": 1}), term, env, lk)
    with pytest.raises(ValueError, match="version"):
        co.build_obs_contract(SimpleNamespace(obs_contract={"version": 2}, duty_actuator={"mode": "duty"}), term, env,
                              lk)
    with pytest.raises(ValueError, match="hw_2026_11_24_sla08"):
        co.build_obs_contract(SimpleNamespace(obs_contract={"version": 1}, duty_actuator={"mode": "duty"}), term, env,
                              SimpleNamespace(**{**vars(lk), "LEG_GEOMETRY": "hw_2026_11_24"}))
    s = co.build_obs_contract(SimpleNamespace(obs_contract={"version": 1}, duty_actuator={"mode": "duty"}), term, env, lk)
    assert isinstance(s, co.ContractSampler)
    assert [SIM_ORDER[i] for i in s.perm["hip"].tolist()] == LEGS


def test_omni_knobs_applies_it_right_after_the_action_mode_and_reexports_the_variable():
    fn = next(n for n in ast.parse(OMNI_KNOBS_PY.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "apply_omni_knobs")
    calls = [ast.unparse(s) for s in fn.body if isinstance(s, ast.Expr)]
    i_mode = calls.index("_amk.apply_action_mode_knobs(cfg, env)")
    assert calls[i_mode + 1] == "_ock.apply_obs_contract_knobs(cfg, env)"
    src = OMNI_KNOBS_PY.read_text()
    assert "OBS_CONTRACT_VAR = _ock.OBS_CONTRACT_VAR" in src and '"contract_knobs.py"' in src


def test_the_ladder_whitelist_knows_the_knob():
    rc = _load(RUN_CANDIDATES_PY, "run_candidates__contract_test")
    assert "KRABBY_OBS_CONTRACT" in rc.knob_whitelist()
