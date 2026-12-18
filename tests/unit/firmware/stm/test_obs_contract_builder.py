"""The observation contract's Orin builder (``firmware.stm.obs_contract``, P6a2 PR C, 2026-12-18).

Its input is the real ``firmware.stm.robot_state.robot_state()``, fed by a stand-in SDK that hands it an ``RxSnapshot``
and ``ImuSlots`` built here (no SDK, no bus, not even a virtual one). The sim's torch builder is held equal to this one
by ``tests/unit/test_obs_contract.py`` (the golden test).

Pinned: numpy / json / math only, torch never imported, the JSON shipped in the package; the conversions (pot, halls,
current, flags, IMU mount) on a known snapshot; the vector's order (frame | limits | command | history, oldest first)
and the history's pushes; every stop (a board missing, stale TELEMETRY or STATUS, a knee or yaw not homed this boot --
today's robot state says ``"unknown"``, so it stops until homing is reported --, a pot invalid or in its dead zone, an
IMU invalid, in another frame or stale); decision 3's refusal (ranges not recorded, a value outside, another geometry).
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from firmware.stm import obs_contract as oc  # noqa: E402
from firmware.stm import robot_state as rs  # noqa: E402
from firmware.stm.imu_slots import ImuSlots  # noqa: E402
from firmware.stm.mcu_can import RxSnapshot, RxStamp  # noqa: E402

REPO = Path(__file__).resolve().parents[4]
C = oc.load_contract()
NOW = 100.0


def _calibration(**over):
    joints = {}
    for leg in C["leg_ids"]:
        joints[str(leg)] = {
            "H": {"pot_lo": 2.0, "pot_hi": 594.0, "limit_lo": 70.0, "limit_hi": 560.0, "stall_ma": 9000.0,
                  "vref_mv": 3030.0, "duty_cap": 1.0, "pin_u_in": 0.0, "pin_d_in": 0.0, "pin_r_in": 0.0,
                  "pin_phase_deg": 0.0},
            "K": {"counts_per_mm": 10.6, "home_count": 0.0, "limit_lo": 100.0, "limit_hi": 1400.0, "stall_ma": 6000.0,
                  "vref_mv": 3030.0, "duty_cap": 1.0},
            "Y": {"period": 981.0, "centre": 0.0, "arc_lo": -280.0, "arc_hi": 280.0, "vref_mv": 2121.0, "duty_cap": 1.0,
                  "crank_k": C["sensors"]["yaw"]["crank_k"]},
        }
    cal = {"joints": joints,
           "imu": {"zed": {"frame": "zed", "mount_rpy_rad": [0.0, 0.0, 0.0]},
                   "separate": {"frame": "lsm6dso", "mount_rpy_rad": [0.0, 0.0, 0.0]}},
           "leg_geometry": C["leg_geometry"]}
    cal.update(over)
    return cal


def _board_frames(leg, pot=298, hall_k=500, hall_y=0, duty=(0.0, 0.0, 0.0), ma=(0, 0), lower=(0, 0), upper=(0, 0)):
    """TELEMETRY and STATUS signal dicts of one board (joint 1 = Y, 2 = H, 3 = K)."""
    telemetry = {"J1_HALL": hall_y, "J2_HALL": 0, "J3_HALL": hall_k, "J1_POT": 0, "J2_POT": pot, "J3_POT": 0,
                 "J1_DUTY": duty[2], "J2_DUTY": duty[0], "J3_DUTY": duty[1]}
    status = {"J1_CURRENT_MA": 0, "J2_CURRENT_MA": ma[0], "J3_CURRENT_MA": ma[1],
              "J2_LOWER": lower[0], "J3_LOWER": lower[1], "J2_UPPER": upper[0], "J3_UPPER": upper[1],
              "J1_LOWER": 0, "J1_UPPER": 0, "READY": 1}
    return telemetry, status


class _Sdk:
    """What ``robot_state()`` reads from the SDK: ``rx_snapshot()`` and ``imu.snapshot()``."""

    def __init__(self):
        self.telemetry, self.status, self.stamps = {}, {}, {}
        self.imu = ImuSlots()

    def board(self, leg, *, age=0.01, status_age=None, **frames):
        telemetry, status = _board_frames(leg, **frames)
        self.telemetry[leg], self.status[leg] = telemetry, status
        self.stamps[(leg, "telemetry")] = RxStamp(count=10, mono=NOW - age, prev_mono=NOW - age - 0.05, kernel=None,
                                                  channel="can0")
        sa = age if status_age is None else status_age
        self.stamps[(leg, "status")] = RxStamp(count=10, mono=NOW - sa, prev_mono=NOW - sa - 0.05, kernel=None,
                                               channel="can0")

    def imu_sample(self, slot, *, roll=0.0, pitch=0.0, gyro=(0.0, 0.0, 0.0), age=0.01, valid=True, frame=None):
        frame = frame or {"zed": "zed", "separate": "lsm6dso"}[slot]
        self.imu.update(slot, valid=valid, frame=frame,
                        values={"roll_rad": roll, "pitch_rad": pitch, "gyro_rad_s": list(gyro),
                                "accel_m_s2": [0.0, 0.0, 9.81]},
                        sample_time=NOW - age, receive_time=NOW - age / 2)

    def rx_snapshot(self):
        return RxSnapshot(telemetry=self.telemetry, status=self.status, board_info={}, stamps=self.stamps,
                          uptime_resets={}, last_uptime_reset_mono={}, foreign_total=0, last_foreign=None, sent={},
                          channels=("can0",), receive_alive={"can0": True}, error_frames={}, undecodable={})


def _healthy():
    sdk = _Sdk()
    for leg in C["leg_ids"]:
        sdk.board(leg)
    sdk.imu_sample("zed")
    sdk.imu_sample("separate")
    return sdk


def _state(sdk, *, homed=True, now=NOW):
    """``robot_state()``; ``homed`` marks every knee and yaw homed this boot (a later stage's report: today's robot
    state says ``"unknown"``)."""
    state = rs.robot_state(sdk, now=now)
    if homed:
        for board in state["boards"]:
            for joint in board["joints"]:
                if joint["name"] in ("K", "Y"):
                    joint["homed_this_boot"] = True
    return state


def _builder(**kw):
    return oc.ContractBuilder(C, kw.pop("calibration", _calibration()), check_ranges=False, **kw)


def _field(obs, name, section="frame"):
    start = 0
    for f in C["layout"][section]:
        if f["name"] == name:
            return obs[start:start + int(f["n"])]
        start += int(f["n"])
    raise KeyError(name)


# =============================================================================== the module
def test_numpy_json_and_math_only_and_torch_is_never_imported():
    src = Path(oc.__file__).read_text()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods == {"__future__", "json", "math", "pathlib", "typing", "numpy"}
    probe = "import sys, firmware.stm.obs_contract as oc; oc.load_contract(); assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", probe], cwd=REPO, check=True, timeout=60)


def test_the_contract_ships_in_the_package(tmp_path):
    assert oc.CONTRACT_PATH == Path(oc.__file__).resolve().parent / "obs_contract.json"
    data = tomllib.loads((REPO / "firmware" / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    assert "obs_contract.json" in data["firmware.stm"]
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"contract": "something else"}))
    with pytest.raises(ValueError, match="not an observation contract"):
        oc.load_contract(other)


# =============================================================================== the conversions
def test_a_known_snapshot_converts_through_the_calibration():
    sdk = _healthy()
    # leg 2: the pot at mid-stroke, the knee 50 mm out, the yaw a quarter turn, driving
    sdk.board(2, pot=298, hall_k=530, hall_y=245, duty=(-0.5, 0.25, 0.1), ma=(4500, 3000), lower=(0, 1), upper=(1, 0))
    res = _builder().build(_state(sdk), [0.3, -0.1, 0.2])
    assert not res.stop, res.reasons
    raw = res.raw
    i = C["leg_ids"].index(2)
    assert raw["hip_rod"][i] == pytest.approx(0.45 + (298 - 2) * 0.2 / 592)              # 0.55 m
    assert raw["knee_rod"][i] == pytest.approx(C["sensors"]["knee"]["rod_at_home_m"] + 0.05)
    assert raw["yaw_crank"][i] == pytest.approx(2 * math.pi * 245 / 981)
    k = C["sensors"]["yaw"]["crank_k"]
    th = 2 * math.pi * 245 / 981
    assert raw["yaw_angle"][i] == pytest.approx(math.atan2(k * math.sin(th), 1 + k * math.cos(th)))
    assert raw["hip_current"][i] == pytest.approx(-0.5) and raw["knee_current"][i] == pytest.approx(0.5)  # signed
    assert (raw["hip_at_upper"][i], raw["knee_at_lower"][i], raw["hip_at_lower"][i]) == (1.0, 1.0, 0.0)
    assert raw["hip_duty"][i] == pytest.approx(-0.5) and raw["yaw_duty"][i] == pytest.approx(0.1)
    assert _field(res.obs, "hip_rod")[i] == pytest.approx(0.0)                             # offset 0.55, scale 10
    assert np.all(np.isfinite(res.obs)) and res.obs.size == oc.obs_dim(C) == 1175
    # the limits: the calibration's counts through the same maps
    assert raw["hip_limit_lo_rod"][i] == pytest.approx(0.45 + 68 * 0.2 / 592)
    assert raw["yaw_limit_hi_crank"][i] == pytest.approx(2 * math.pi * 280 / 981)


def test_the_imu_mount_turns_a_slots_reading_into_the_body_frame():
    sdk = _healthy()
    sdk.imu_sample("zed", roll=0.0, pitch=0.1, gyro=(0.2, 0.0, 0.0))
    cal = _calibration()
    cal["imu"]["zed"]["mount_rpy_rad"] = [0.0, 0.0, math.pi / 2]       # the slot's x is the body's y
    res = _builder(calibration=cal).build(_state(sdk), [0, 0, 0])
    r, p = res.raw["imu_zed_rp"]
    assert r == pytest.approx(-0.1, abs=1e-12) and p == pytest.approx(0.0, abs=1e-12)
    assert res.raw["imu_zed_gyro"] == pytest.approx([0.0, 0.2, 0.0], abs=1e-12)
    assert res.raw["imu_separate_rp"] == pytest.approx([0.0, 0.0])


def test_the_vector_is_frame_limits_command_history_and_the_history_pushes_once_per_tick():
    sdk = _healthy()
    b = _builder()
    cmd = [0.3, -0.1, 0.2]
    first = b.build(_state(sdk), cmd).obs
    fd = oc.frame_dim(C)
    n_lim = sum(int(f["n"]) for f in C["layout"]["limits"])
    frame0 = first[:fd]
    assert np.array_equal(first[fd + n_lim:fd + n_lim + 3], np.array(cmd))
    assert np.array_equal(first[-10 * fd:].reshape(10, fd), np.repeat(frame0[None], 10, 0))
    sdk.board(1, pot=400)
    again = b.build(_state(sdk), cmd).obs                                   # the same now: no push
    assert np.array_equal(again[-10 * fd:].reshape(10, fd), np.repeat(frame0[None], 10, 0))
    frame1 = again[:fd]
    assert not np.array_equal(frame0, frame1)
    third = b.build(_state(sdk, now=NOW + 0.02), cmd).obs                    # a new tick pushes the previous frame
    hist = third[-10 * fd:].reshape(10, fd)
    assert np.array_equal(hist[-1], frame1) and np.array_equal(hist[0], frame0)
    with pytest.raises(ValueError, match="command"):
        b.build(_state(sdk), [0.0, 0.0])
    assert b.build(_state(sdk), [0.9] + [0.0] * 12, kind="stand").obs.size == oc.obs_dim(C, "stand")


# =============================================================================== the stops
def _reasons(sdk, **kw):
    res = _builder().build(_state(sdk, **kw), [0, 0, 0])
    assert res.stop == bool(res.reasons) and (res.obs is None) == res.stop
    return res.reasons


def test_a_healthy_robot_does_not_stop():
    assert _reasons(_healthy()) == []


def test_todays_robot_state_stops_on_every_knee_and_yaw_until_homing_is_reported():
    reasons = _reasons(_healthy(), homed=False)
    assert sorted(reasons) == sorted(f"uncalibrated:{leg}{j}" for leg in C["leg_ids"] for j in "KY")


@pytest.mark.parametrize("case, reason", [
    (lambda s: (s.telemetry.pop(3), s.status.pop(3), s.stamps.pop((3, "telemetry")), s.stamps.pop((3, "status"))),
     "board_stale:3"),
    (lambda s: s.board(4, age=0.151), "board_stale:4"),
    (lambda s: s.board(5, age=0.01, status_age=0.2), "board_stale:5"),
    (lambda s: s.board(6, pot=4095), "pot_invalid:6"),
    (lambda s: s.board(1, pot=30), "hip_pot_dead_zone:1"),
    (lambda s: s.board(1, pot=0), "hip_pot_dead_zone:1"),
    (lambda s: s.imu_sample("zed", valid=False), "imu_invalid:zed"),
    (lambda s: s.imu_sample("separate", frame="rig_body"), "imu_invalid:separate"),
    (lambda s: s.imu_sample("zed", age=0.151), "imu_stale:zed"),
])
def test_each_stop(case, reason):
    sdk = _healthy()
    case(sdk)
    assert _reasons(sdk) == [reason]


def test_a_missing_reading_is_a_stop_not_an_exception():
    sdk = _healthy()
    del sdk.telemetry[2]["J2_POT"]                                          # the pot's signal missing: null in the state
    del sdk.telemetry[5]["J3_HALL"]
    assert _reasons(sdk) == ["pot_invalid:2", "board_stale:5"]


def test_the_edges_of_the_stops_are_inputs():
    sdk = _healthy()
    sdk.board(4, age=0.149)
    sdk.board(1, pot=31)
    sdk.board(6, pot=4094)
    sdk.imu_sample("zed", age=0.149)
    sdk.imu_sample("separate", age=-0.004)                                 # stamped 4 ms ahead: within imu_ahead
    assert _reasons(sdk) == []


@pytest.mark.parametrize("sample_time", [NOW + 0.006, NOW + 3600.0, 1.7e9])
def test_an_imu_sample_stamped_after_now_is_a_stop_not_a_fresh_sample(sample_time):
    # review round 1: now - sample_time <= stale passed any negative age (a sample on another clock: an hour ahead,
    # or epoch seconds against the host's monotonic clock)
    sdk = _healthy()
    sdk.imu_sample("zed", age=NOW - sample_time)
    assert _reasons(sdk) == ["imu_stale:zed"]


def test_a_calibration_that_divides_by_zero_is_a_stop_not_a_nan_observation():
    # review round 1: with check_ranges off, stall_ma 0 gave a NaN current (0 / 0) and stop=False
    cal = _calibration()
    cal["joints"]["3"]["H"]["stall_ma"] = 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        res = _builder(calibration=cal).build(_state(_healthy()), [0.0, 0.0, 0.0])
    assert res.stop and res.reasons == ["nonfinite"] and res.obs is None
    assert not bool(np.isfinite(res.raw["_obs"]).all())


def test_a_stop_clears_the_history_and_the_next_build_starts_afresh():
    # review round 1: the history kept frames built during a stop; the sim's episode ends at one and the next starts
    # with a fresh history, so the Orin's does too
    sdk, b, cmd = _healthy(), _builder(), [0.0, 0.0, 0.0]
    fd = oc.frame_dim(C)
    b.build(_state(sdk), cmd)
    sdk.board(1, pot=400)
    b.build(_state(sdk, now=NOW + 0.02), cmd)
    sdk.imu_sample("zed", valid=False)
    assert b.build(_state(sdk, now=NOW + 0.04), cmd).stop
    sdk.imu_sample("zed")
    sdk.board(1, pot=200)
    res = b.build(_state(sdk, now=NOW + 0.06), cmd)
    assert not res.stop
    assert np.array_equal(res.obs[-10 * fd:].reshape(10, fd), np.repeat(res.obs[:fd][None], 10, 0))


# =============================================================================== decision 3
def _moved_frames(cal, home_shift=5000.0, centre=300.0):
    """The same robot with the knees' hall zero ``home_shift`` counts away, the yaw's centre at ``centre`` and its hall
    counting the other way (period < 0): the counts it reports, and the limits P3 records, move with them."""
    out = json.loads(json.dumps(cal))
    for leg in out["joints"].values():
        k, y = leg["K"], leg["Y"]
        k["home_count"] += home_shift
        k["limit_lo"] += home_shift
        k["limit_hi"] += home_shift
        lo, hi = y["arc_lo"] - y["centre"], y["arc_hi"] - y["centre"]
        y["centre"], y["period"] = centre, -y["period"]
        y["arc_lo"], y["arc_hi"] = centre - lo, centre - hi                  # the crank's - end is now the higher count
    return out


def test_the_trained_ranges_compare_counts_from_their_frames_origin():
    # review round 1: knee limits and yaw arc ends were compared as absolute counts, so a robot whose hall zero or
    # count direction differs from the sim's was refused (or a wrong one let through) for the same physical limits
    base = _calibration()
    moved = _moved_frames(base)
    for name, values in oc.calibration_values(base).items():
        if name not in ("knee.home_count", "yaw.centre"):
            assert oc.calibration_values(moved)[name] == values, name
    filled = _filled(base)
    assert {k for k, v in filled["trained_ranges"].items() if isinstance(v, dict) and v.get("origin")} == {
        "knee.home_count", "yaw.centre"}
    oc.ContractBuilder(filled, moved)                                       # the same robot: starts
    moved["joints"]["2"]["K"]["limit_hi"] += 10.0                           # a limit that moved: refused
    with pytest.raises(oc.ContractRefused, match=r"knee.limit_hi: \[1410.0\] outside"):
        oc.ContractBuilder(filled, moved)
    sdk, sdk_moved = _healthy(), _healthy()
    for leg in C["leg_ids"]:
        sdk.board(leg, hall_k=500, hall_y=100)
        sdk_moved.board(leg, hall_k=5500, hall_y=200)                       # the same rod and crank in the moved counts
    obs = _builder().build(_state(sdk), [0, 0, 0]).obs
    obs_moved = _builder(calibration=_moved_frames(base)).build(_state(sdk_moved), [0, 0, 0]).obs
    assert np.allclose(obs, obs_moved, rtol=0, atol=1e-12)


def _filled(cal, pad=1.0):
    contract = json.loads(json.dumps(C))
    values = oc.calibration_values(cal)
    for name, slot in contract["trained_ranges"].items():
        if isinstance(slot, dict) and not slot.get("origin"):
            slot["lo"], slot["hi"] = min(values[name]) - pad, max(values[name]) + pad
    return contract


def test_the_runtime_refuses_until_p6e_records_the_ranges_and_outside_them():
    cal = _calibration()
    with pytest.raises(oc.ContractRefused, match="trained range not recorded"):
        oc.ContractBuilder(C, cal)
    filled = _filled(cal)
    oc.ContractBuilder(filled, cal)
    cal["joints"]["4"]["H"]["limit_lo"] = 75.0                              # outside [69, 71]
    with pytest.raises(oc.ContractRefused, match=r"hip.limit_lo: \[75.0\] outside"):
        oc.ContractBuilder(filled, cal)
    with pytest.raises(oc.ContractRefused, match="leg_geometry"):
        oc.ContractBuilder(_filled(_calibration()), _calibration(leg_geometry="hw_2026_11_24"))
    broken = _calibration()
    del broken["joints"]["2"]["Y"]["arc_hi"]
    with pytest.raises(oc.ContractRefused, match=r"leg 2 Y lacks \['arc_hi'\]"):
        oc.ContractBuilder(_filled(_calibration()), broken)
    with pytest.raises(oc.ContractRefused, match="arc_hi"):                 # even with the ranges unchecked
        oc.ContractBuilder(C, broken, check_ranges=False)
    broken = _calibration()
    broken["imu"]["zed"]["mount_rpy_rad"] = [0.0, 0.0]
    with pytest.raises(oc.ContractRefused, match="imu zed"):
        oc.ContractBuilder(C, broken, check_ranges=False)
