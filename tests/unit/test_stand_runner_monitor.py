"""Stand-net runner: the line parser, every abort rule of the monitor, the session's stroke rules, the settings
file and the plant-environment helper. Pure Python (no torch)."""
from __future__ import annotations

import math
import os

import pytest

from tests.unit import stand_runner_support as S  # noqa: F401  (puts the runner on sys.path)
from tests.unit.stand_runner_support import wall_clock_guard  # noqa: F401  (M4: autouse, no test can hang)

FRONT = ("FRONT; FLHY nan 19 0 0 0 0 0 -314 2;FLHL {fl} 19 {cur} {en} {en} {pl} {pr} {raw} 1;FLKL 0.500 1015 0 0 0 0 0 "
         "-400 1;FRHY nan 19 0 0 0 0 0 0 2;FRHL 0.500 19 0 0 0 0 0 -534 1;FRKL 0.500 19 0 0 0 0 0 -400 1;"
         "IMU 0.000 0.000 9.806 0.0000 0.0000 0.0000 25.0 1;BATT 26.40 1.250 33.00 100000.0 13.20 13.20 0 0")


def front(fl="0.500", cur=0, en=0, pl=0, pr=0, raw=-534):
    return FRONT.format(fl=fl, cur=cur, en=en, pl=pl, pr=pr, raw=raw)


def follower(role, pos="0.500", pwm=0, raw=-534):
    legs = ("RL", "ML") if role == "LEFT" else ("RR", "MR")
    pre = "LEFT ;" if role == "LEFT" else "RIGHT;"
    segs = []
    for leg in legs:
        segs += [f"{leg}HY nan 19 0 0 0 0 0 0 2", f"{leg}HL {pos} 19 0 0 0 0 {pwm} {raw} 1",
                 f"{leg}KL 0.500 19 0 0 0 0 0 -400 1"]
    return pre + " " + ";".join(segs)


@pytest.fixture
def settings():
    from snr.config import Settings

    return Settings()


def feed_all(state, mon, t, lines):
    trig = []
    for ln in lines:
        ev = state.feed(ln, t)
        trig += mon.on_event(ev)
        if ev.kind == "telemetry":
            trig += mon.on_joints(state, ev.data["joints"])
    return trig


def armed(settings, stage="table"):
    from snr.monitor import Monitor

    m = Monitor(settings)
    m.armed = True
    m.boot_armed = True
    m.stage = stage
    return m


# ------------------------------------------------------------------ parser
def test_parser_roles_joints_imu_sens_knee_travel():
    from snr.telemetry import RobotState

    st = RobotState()
    st.feed(front(pl=0, pr=35, en=1, cur=12), 1.0)
    st.feed(follower("LEFT"), 1.01)
    st.feed(follower("RIGHT"), 1.02)
    st.feed("SENS LEFT RLHY:? RLHL:E RLKL:E MLHY:? MLHL:E MLKL:E", 1.03)
    st.feed("CAL FRONT KNEE FRKL home=-785 sw=0 travel=785 park=-264 pwm=128 (FL 785)", 1.04)
    assert st.board_t == {"FRONT": 1.0, "LEFT": 1.01, "RIGHT": 1.02}
    fl = st.joints["FLHL"]
    assert fl.pwm == 35 and fl.en == 1 and fl.current == 12 and fl.raw == -534 and fl.pos == 0.5
    assert st.joints["RLHL"].pos == 0.5 and st.joints["MRKL"].raw == -400
    assert math.isnan(st.joints["FLHY"].pos)
    assert st.imu is not None and st.imu.accel[2] == pytest.approx(9.806)
    assert st.sens["RLHL"] == "E" and "LEFT" in st.sens_roles
    assert st.knee_travel == {"FRKL": 785}
    st.feed(front(pl=40, pr=0, en=1), 1.05)
    assert st.joints["FLHL"].pwm == -40


def test_settled_rows_need_en0_and_pwm_below_20():
    from snr.telemetry import RobotState

    st = RobotState()
    for i in range(3):
        st.feed(front(pl=0, pr=19, en=0), 1.0 + 0.05 * i)
    assert st.settled(names=["FLHL"], frames=3)
    st.feed(front(pl=0, pr=19, en=1), 1.2)
    assert not st.settled(names=["FLHL"], frames=3)
    st.feed(front(pl=0, pr=25, en=0), 1.25)
    assert not st.settled(names=["FLHL"], frames=3)


# ------------------------------------------------------------------ line rules
def test_any_err_line(settings):
    from snr.monitor import Monitor
    from snr.telemetry import RobotState

    for line in ("ERR STALL FLHL", "ERR T refused FLHL (no position)", "ERR HOME FLKL lost",
                 "ERR FWD LEFT: something else"):
        m = Monitor(settings)          # even unarmed: every ERR line but the relay loss sends H
        trig = feed_all(RobotState(), m, 1.0, [line])
        assert [t.rule for t in trig] == ["err_line"]


ERR_FWD = "ERR FWD {}: line overflow (>337 B), discarded"     # the firmware's exact text (arduino.ino)


@pytest.mark.parametrize("role", ["LEFT", "RIGHT"])
def test_b4_err_fwd_overflow_is_one_lost_line(settings, role):
    """B4 (the host's policy): disarmed or in C SEEK (the monitor is disarmed there) the relay loss is logged and
    counted, never an H; armed it aborts (the lost line may have been an ERR STALL)."""
    from snr.monitor import Monitor
    from snr.telemetry import RobotState

    st, m = RobotState(), Monitor(settings)
    assert feed_all(st, m, 1.0, [ERR_FWD.format(role)]) == []
    assert feed_all(st, m, 2.0, [ERR_FWD.format(role)]) == []
    assert st.err_fwd[role] == 2
    m.armed = True
    trig = feed_all(st, m, 3.0, [ERR_FWD.format(role)])
    assert [t.rule for t in trig] == ["err_fwd_armed"] and st.err_fwd[role] == 3


def test_sens_leaving_E(settings):
    from snr.telemetry import RobotState

    st, m = RobotState(), armed(settings)
    assert feed_all(st, m, 1.0, ["SENS FRONT FLHY:? FLHL:E FLKL:E FRHY:? FRHL:E FRKL:E"]) == []
    trig = feed_all(st, m, 1.1, ["SENS FRONT FLHY:? FLHL:x FLKL:E FRHY:? FRHL:E FRKL:E"])
    assert [t.rule for t in trig] == ["sens_left_E"] and "FLHL" in trig[0].detail


def test_nan_position(settings):
    from snr.telemetry import RobotState

    trig = feed_all(RobotState(), armed(settings), 1.0, [front(fl="nan")])
    assert any(t.rule == "nan_position" and t.detail == "FLHL" for t in trig)


@pytest.mark.parametrize("line", ["Krabby Ready Rev3. FLHY", "ROLE_HINT: LEFT", "ROLE:LEFT", "SYNC",
                                  "No calibration record: defaults", "Calibration v2 loaded",
                                  "LSM6DSO not detected", "UNKWN; FLHY nan 19 0 0 0 0 0 0 2"])
def test_boot_or_role_only_once_armed(settings, line):
    from snr.monitor import Monitor
    from snr.telemetry import RobotState

    m = Monitor(settings)
    m.armed = True
    assert feed_all(RobotState(), m, 1.0, [line]) == []          # before the connect-time reset + C SEEK
    m.boot_armed = True
    trig = feed_all(RobotState(), m, 1.0, [line])
    assert [t.rule for t in trig] == ["boot_or_role"]


# ------------------------------------------------------------------ periodic rules
def _fresh(st, t):
    st.feed(front(), t)
    st.feed(follower("LEFT"), t)
    st.feed(follower("RIGHT"), t)


def test_follower_telemetry_age_counts_front_frames(settings):
    """B1: a follower is stale after MORE than follower_stale_frames (3) FRONT frames without a line, whatever the
    host receipt times say."""
    from snr.telemetry import RobotState

    st, m = RobotState(), armed(settings)
    _fresh(st, 10.0)
    for i in range(3):                                    # 3 FRONT frames without RIGHT: still fine
        st.feed(front(), 10.0 + 0.001 * i)
        st.feed(follower("LEFT"), 10.0 + 0.001 * i)
    assert m.periodic(10.01, st, S.STROKES) == []
    st.feed(front(), 10.004)                              # the 4th
    trig = m.periodic(10.01, st, S.STROKES)               # 10 ms of host time: only board time can see it
    assert [t.rule for t in trig] == ["telemetry_age"] and "RIGHT" in trig[0].detail and "4 FRONT" in trig[0].detail
    st.feed(follower("RIGHT"), 10.005)
    assert m.periodic(10.01, st, S.STROKES) == []


def test_batched_delivery_never_trips_the_staleness_rules(settings):
    """B1: the laptop's batching (run 4: gaps to 0.41 s, 3-8 frames per batch, all stamped at once) trips nothing
    while every board keeps sending."""
    from snr.telemetry import RobotState

    st, m = RobotState(), armed(settings)
    t = 10.0
    for gap in (0.156, 0.41, 0.05, 0.33, 0.36, 0.156, 0.41):
        n = max(1, round(gap * 19.5))                     # the frames the boards made during the gap
        t += gap
        for k in range(n):
            _fresh(st, t + 1e-4 * k)
        assert m.periodic(t + 0.4, st, S.STROKES) == [], gap   # checked just before the next batch lands


def test_link_silence_is_host_time_for_every_board(settings):
    from snr.telemetry import RobotState

    st, m = RobotState(), armed(settings)
    _fresh(st, 10.0)
    assert m.periodic(10.59, st, S.STROKES) == []         # under link_silence_s 0.6 (above the 0.41 s batch max)
    trig = m.periodic(10.61, st, S.STROKES)
    assert sorted(t.rule for t in trig) == ["link_silence"] * 3
    st.feed(follower("LEFT"), 10.62)
    st.feed(follower("RIGHT"), 10.62)
    trig = m.periodic(10.63, st, S.STROKES)               # FRONT alone silent: no frames to count, host time says
    assert [t.rule for t in trig] == ["link_silence"] and "FRONT" in trig[0].detail


def test_loop_stall_is_plans_absolute_100_ms(settings):
    m = armed(settings)
    assert m.loop_tick(1.0, 0.1) == []
    assert m.loop_tick(1.09, 0.1) == []                    # 90 ms
    assert [t.rule for t in m.loop_tick(1.20, 0.1)] == ["loop_stall"]    # 110 ms > 100, whatever the net period
    assert m.loop_tick(1.25, 0.02) == []
    assert [t.rule for t in m.loop_tick(1.36, 0.02)] == ["loop_stall"]


def test_pre_stall_rule_and_its_c1_exemption(settings):
    from snr.telemetry import RobotState

    st, m = RobotState(), armed(settings)
    t = 10.0
    for i in range(12):                                    # PWM 80, raw within 2 edges, 0.55 s
        st.feed(follower("LEFT"), t)
        st.feed(follower("RIGHT"), t)
        st.feed(front(en=1, pr=80, raw=-534 - (i % 3)), t)
        t += 0.05
    trig = m.prestall(st)
    assert [x.rule for x in trig] == ["pre_stall"] and "FLHL" in trig[0].detail
    m.prestall_exempt = {"FLHL"}
    assert m.prestall(st) == [] and m.logged and m.logged[-1].rule == "pre_stall"
    st2, m2 = RobotState(), armed(settings)                # moving: no trigger
    t = 10.0
    for i in range(12):
        st2.feed(front(en=1, pr=80, raw=-534 - 4 * i), t)
        t += 0.05
    assert m2.prestall(st2) == []
    st3, m3 = RobotState(), armed(settings)                # PWM 59: not this rule (the firmware's quiet stop)
    for i in range(12):
        st3.feed(front(en=1, pr=59, raw=-534), 10 + 0.05 * i)
    assert m3.prestall(st3) == []


def test_wrong_way_moving_and_still(settings):
    m = armed(settings)
    m.set_targets({"FLHL": 534.0}, 0.0, {"FLHL": 534.0})
    assert m.wrong_way(0.5, {"FLHL": 534.0}) == []          # still
    m.set_targets({"FLHL": 500.0}, 1.0, {"FLHL": 534.0})     # a ramp starts: planned travel 34
    assert m.wrong_way(1.05, {"FLHL": 534.0}) == []
    assert m.wrong_way(1.1, {"FLHL": 560.0}) == []          # error 60 = 34 + 20 + 6: not past it
    assert [t.rule for t in m.wrong_way(1.15, {"FLHL": 562.0})] == ["wrong_way"]
    m = armed(settings)
    m.set_targets({"FLHL": 500.0}, 0.0, {"FLHL": 500.0})
    m.wrong_way(0.5, {"FLHL": 510.0})                        # still; error 10
    assert m.wrong_way(0.6, {"FLHL": 515.0}) == []           # 15 < stop band 20
    assert [t.rule for t in m.wrong_way(0.7, {"FLHL": 525.0})] == ["wrong_way"]   # 25 > 20 and grew by 15


def test_measured_envelopes(settings):
    m = armed(settings)
    assert m.envelope({"FLHL": 575.0}) == []
    assert [t.rule for t in m.envelope({"FLHL": 581.0})] == ["envelope"]
    m.stage = "floor"
    assert m.envelope({"FLHL": 590.0}) == [] and m.envelope({"FLHL": 340.0}) == []
    assert m.envelope({"FLHL": 600.0}) and m.envelope({"FLHL": 330.0})


def test_floor_residual_either_sign_before_send(settings):
    m = armed(settings)
    mu = [0.0] * 18
    mu[9] = -0.26
    assert m.net_output(mu) == []                           # table: not a trigger
    m.stage = "floor"
    assert [t.rule for t in m.net_output(mu)] == ["residual"]
    mu[9] = 0.0
    mu[15] = 0.30
    assert m.net_output(mu)
    mu[15] = 0.249
    mu[2] = 0.9                                             # cams never count
    assert m.net_output(mu) == []


def test_leg_spread_floor_only(settings):
    from snr import layout as L

    m = armed(settings, "floor")
    start = {h: 534.0 for h in L.HIPS}
    m.set_targets({h: 534.0 for h in L.HIPS}, 0.0, start)
    m.wrong_way(0.5, start)                                  # tracks become still
    m.set_targets({h: 480.0 for h in L.HIPS}, 1.0, start)
    meas = dict(start)
    meas["FLHL"] = 534.0 - 70
    assert [t.rule for t in m.leg_spread(meas)] == ["leg_spread"]
    meas["FLHL"] = 534.0 - 50
    assert m.leg_spread(meas) == []


def test_tilt_only_with_live_imu_on_the_floor(settings):
    from snr.telemetry import ImuRecord, RobotState

    m = armed(settings, "floor")
    imu = ImuRecord((0.0, 9.81 * math.sin(0.12), 9.81 * math.cos(0.12)), (0, 0, 0), 25.0, True, 1.0)
    assert [t.rule for t in m.tilt(imu)] == ["tilt"]
    st = RobotState()
    _fresh(st, 1.0)
    st.imu = imu
    assert not any(t.rule == "tilt" for t in m.periodic(1.01, st, S.STROKES))   # imu_live is off (D3 zeros)
    m.imu_live = True
    assert any(t.rule == "tilt" for t in m.periodic(1.01, st, S.STROKES))


# ------------------------------------------------------------------ config
def test_stroke_rules():
    from snr.config import Session

    s = Session(strokes=dict(S.STROKES))
    assert s.stroke_problems() == ([], [])
    s.strokes["FLKL"] = 760.0
    refuse, warn = s.stroke_problems()
    assert refuse == [] and warn and "FLKL" in warn[0]
    s.strokes["FLKL"] = 830.0
    assert s.stroke_problems()[0]
    del s.strokes["FLKL"]
    assert "no stroke" in s.stroke_problems()[0][0]


def test_settings_file_loads_and_lists_provisional():
    from snr import layout
    from snr.config import PROVISIONAL, Settings

    s = Settings.load(layout.DEFAULT_SETTINGS_JSON)
    assert s.follower_stale_frames == 3 and s.link_silence_s == 0.6 and s.post_h_skip_frames == 2
    assert s.ckpt_sha256.startswith("57d8e8bb") and s.deadband == 0.25 and s.problems() == []
    assert s.floor_hip_band == (337.0, 594.0) and s.table_hip_max == 560.0
    assert set(PROVISIONAL) <= set(Settings().to_dict())
    with pytest.raises(ValueError):
        Settings.load(None, not_a_setting=1)
    with pytest.raises(ValueError, match="retired"):           # a round-3 settings file is refused with a hint
        Settings.load(None, follower_age_s=0.15)


def test_plant_env_setdefault_and_restore():
    from snr import layout

    env = {}
    set_now = layout.apply_plant_env(env)
    assert env == layout.PLANT_ENV and set(set_now) == set(layout.PLANT_ENV)
    layout.restore_env(set_now, env)
    assert env == {}
    with pytest.raises(RuntimeError):
        layout.apply_plant_env({"KRABBY_PLANT": "A15+B"})
    assert all(os.environ.get(k) == S.ENV_BEFORE[k] for k in S.PLANT_KEYS)


def test_settled_rows_ignore_frames_from_before_the_command():
    from snr.telemetry import RobotState

    st = RobotState()
    for i in range(3):
        st.feed(front(), 1.0 + 0.05 * i)
    assert st.settled(names=["FLHL"], frames=3)
    assert not st.settled(names=["FLHL"], frames=3, since=1.05)     # one frame predates the command
    for i in range(3):
        st.feed(front(), 1.2 + 0.05 * i)
    assert st.settled(names=["FLHL"], frames=3, since=1.2)


def test_leg_spread_keeps_watching_while_hips_still_drive(settings):
    from snr import layout as L

    m = armed(settings, "floor")
    start = {h: 534.0 for h in L.HIPS}
    m.set_targets({h: 534.0 for h in L.HIPS}, 0.0, start)
    m.wrong_way(0.5, start)
    m.set_targets({h: 397.0 for h in L.HIPS}, 1.0, start)
    m.wrong_way(1.5, start)                                  # the target has stopped: tracks are still
    meas = dict(start)
    meas["FRHL"] = 534.0 - 100
    meas["FLHL"] = 534.0 - 30
    assert m.leg_spread(meas) == []                          # no step in progress by targets alone
    assert [t.rule for t in m.leg_spread(meas, driving=True)] == ["leg_spread"]   # the hips still lag and drive


# ------------------------------------------------------------------ round 5 (HOST_REVIEW_4.md)
def test_n26_a_follower_never_seen_is_infinitely_stale(settings):
    """N26: a follower that never sent a line is stale (inf FRONT frames behind), not fresh."""
    from snr.telemetry import RobotState

    st, m = RobotState(), armed(settings)
    st.feed(front(), 10.0)
    st.feed(follower("LEFT"), 10.0)                       # RIGHT never seen
    assert st.follower_frames_behind("RIGHT") == math.inf
    trig = m.periodic(10.01, st, S.STROKES)
    assert any(t.rule == "telemetry_age" and "RIGHT" in t.detail for t in trig)


def test_n27_a_joint_never_seen_is_infinitely_stale(settings):
    """N27: a hip / knee whose segment never parsed is stale (inf lines behind)."""
    from snr.telemetry import RobotState

    st, m = RobotState(), armed(settings)
    _fresh(st, 10.0)
    st2 = RobotState()
    st2.feed(front().replace("FLKL 0.500 1015 0 0 0 0 0 -400 1;", ""), 10.0)    # FLKL never in a FRONT line
    st2.feed(follower("LEFT"), 10.0)
    st2.feed(follower("RIGHT"), 10.0)
    assert st2.joint_lines_behind("FLKL") == math.inf and st.joint_lines_behind("FLKL") == 0
    trig = m.joint_age(st2)
    assert [t.rule for t in trig] == ["joint_age"] and "FLKL inf" in trig[0].detail


def test_n28_an_imu_never_seen_is_infinitely_stale(settings):
    """N28: before any IMU segment, the IMU is inf FRONT frames behind; with imu_mode live on the floor that is
    imu_lost even when the IMU record exists without a frame count."""
    from snr.telemetry import ImuRecord, RobotState

    st = RobotState()
    assert st.imu_frames_behind() == math.inf
    m = armed(settings, stage="floor")
    m.imu_live = True
    _fresh(st, 10.0)
    st.imu_front_at = None                                # a record but no frame count: never fresh
    st.imu = ImuRecord((0.0, 0.0, 9.8), (0.0, 0.0, 0.0), 25.0, True, 10.0)
    assert any(t.rule == "imu_lost" for t in m.periodic(10.01, st, S.STROKES))


def test_n33_link_silence_range_is_pinned():
    from snr.config import Settings

    for bad in (0.44, 0.71):
        assert any("link_silence_s" in p for p in Settings(link_silence_s=bad).problems()), bad
    for ok in (0.45, 0.7):
        assert not any("link_silence_s" in p for p in Settings(link_silence_s=ok).problems()), ok


def test_b2_series_since_a_mark_survives_the_cap():
    """B2: a capped history sliced at len() comes back empty once full; marks on the total do not."""
    from snr.telemetry import Series

    s = Series(cap=100)
    for i in range(250):
        s.append(i)
    m = s.mark()
    for i in range(250, 260):
        s.append(i)
    assert len(s) == 100 and s.since(m) == list(range(250, 260)) and s.since(s.mark()) == []
    m2 = s.total - 150                                    # more appended since the mark than the cap keeps
    assert s.since(m2) == list(range(160, 260))


def test_b2_b3_window_stats_after_more_than_20000_follower_lines(settings):
    """B2: after > 20000 lines per follower (about 17 minutes), a window's stats still see the window's lines."""
    from snr.telemetry import RobotState

    st = RobotState()
    t = 0.0
    for _ in range(20500):
        _fresh(st, t)
        t += 0.05
    assert len(st.follower_front_gaps["LEFT"]) == 20000
    marks = st.marks()
    for _ in range(40):
        _fresh(st, t)
        t += 0.05
    for b in ("LEFT", "RIGHT"):
        g = st.follower_frame_gap_stats(b, marks)
        assert g["n"] == 40 and g["max"] == 1
    assert st.gap_stats("FRONT", marks)["n"] == 40 and st.batch_stats(marks)["gaps_s"]["n"] == 40


def test_b1_gap_hist_quantiles():
    from snr.telemetry import GapHist

    h = GapHist(0.1)
    for _ in range(990):
        h.add(0.004)
    for _ in range(9):
        h.add(0.03)
    h.add(0.102)
    st = h.stats()
    assert st["n"] == 1000 and st["p50"] == pytest.approx(0.0045) and st["max"] == pytest.approx(0.102)
    assert st["over_limit"] == 1 and 0.0045 <= st["p99"] <= 0.0305
    assert GapHist().stats() == {"n": 0}


def test_c3_gap_hist_keeps_the_top_gaps_and_a3_reads_the_true_max():
    """HOST_REVIEW_5 C3: the armed max without the injected stall is the true max (round 5 read p99.9 when the
    runner's over-30 ms list held no more than the injected stall)."""
    import importlib.util
    import sys

    from snr.telemetry import GapHist

    h = GapHist(0.1)
    for _ in range(5000):
        h.add(0.004)
    h.add(0.0137)                                       # a real 13.7 ms gap, under the 30 ms floor of the old list
    h.add(0.35)                                         # A3's SIGSTOP
    assert "top" not in h.stats()                       # review r6: the console prints carry no top list
    st = h.stats(top=True)
    assert st["top"][:2] == [0.35, 0.0137] and len(st["top"]) == GapHist.TOP_N
    mod = _rehearse()
    try:
        out = mod._service_gap_summary({"s": {"service_gaps": {"dist_armed": st}, "injected_stalls": 1},
                                        "t": {"service_gaps": {"dist_armed": GapHist(0.1).stats() | {"n": 0}}},
                                        "u": {"service_gaps": {"dist_armed": _hist([0.004] * 100 + [0.0072])}}})
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert out["per_session"]["s"]["armed_max_without_injected_s"] == pytest.approx(0.0137)
    assert out["per_session"]["u"]["armed_max_without_injected_s"] == pytest.approx(0.0072)   # k = 0: the max
    assert out["worst"]["armed_max_without_injected_s"] == pytest.approx(0.0137)


def _hist(gaps):
    from snr.telemetry import GapHist

    h = GapHist(0.1)
    for g in gaps:
        h.add(g)
    return h.stats(top=True)


def _runner_dir():
    from tests.unit.stand_runner_support import RUNNER

    return RUNNER


def _rehearse():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("a3_rehearse_t", str(_runner_dir() / "a3" / "rehearse.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["a3_rehearse_t"] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeChild:
    def __init__(self, lines):
        self.lines_out = list(lines)
        self.sent = []

    def send(self, x):
        self.sent.append(x)

    host = None
    ab_offset = 0.0                                      # the ABORT line read this long after the trigger

    def expect(self, pat, timeout, answer=None):
        import time

        t = time.time()
        if self.host is not None:
            self.host.t0 = t                             # the runner's H for this abort, logged h_delay from here
        return t + self.ab_offset, self.lines_out.pop(0)

    def menu(self, *a, **kw):
        pass


class _FakeHost:
    def __init__(self, h_delay, *, extra=(), t_after=False):
        import types

        self.h_delay = h_delay
        self.extra = list(extra)                         # other H's, offsets from the trigger
        self.t_after = t_after                           # a T logged after the H
        self.t0 = None
        self.plant = types.SimpleNamespace(breakaway_pwm=60)
        self.breakaway_pwm = 60

    def runner_lines(self, since=0.0, prefix=None):
        import time

        if self.t0 is None:
            return []
        out = [(self.t0 + d, "H") for d in self.extra]
        if self.h_delay is not None:
            out.append((self.t0 + self.h_delay, "H"))
            if self.t_after:
                out.append((self.t0 + self.h_delay + 0.2, "T FLHL 0.500"))
        return [(t, ln) for t, ln in out if t >= since and (prefix is None or ln.startswith(prefix))]


def _session(mod, lines, h_delay=0.0, **kw):
    ab_offset = kw.pop("ab_offset", 0.0)
    s = mod.Session.__new__(mod.Session)
    s.name, s.results, s.child, s.host = "t", {"checks": {}}, _FakeChild(lines), _FakeHost(h_delay, **kw)
    s.child.host = s.host
    s.child.ab_offset = ab_offset
    return s


class _NoSleepTime:
    """The rehearse module's ``time`` with a no-op sleep (the global ``time.sleep`` stays real for other threads)."""

    @staticmethod
    def sleep(_s):
        return None

    def __getattr__(self, name):
        import time

        return getattr(time, name)


@pytest.mark.parametrize("batched", [False, True])
def test_r6_c1_a3_residual_redo_only_when_batched(batched, monkeypatch):
    """HOST_REVIEW_5 C1: an immediate run fails a case whose floor residual rule fired first; a batched one redoes
    it (listed). No A3 run needed: the harness's own decision, with a fake runner and host."""
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "BATCHED", batched)
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        res = "SAY ABORT -> H sent: residual: FLHL 0.26"
        s = _session(mod, [res, "SAY ABORT -> H sent: bridge: floor envelope"])
        called = []
        ok = s.abort_case("k", "bridge", lambda: None, rearm=False, residual_retry=lambda: called.append(1))
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert ok is batched and bool(called) is batched
    assert bool(s.results.get("accommodations")) is batched
    if batched:
        assert s.results["residual_redos"][0]["t_after_h"] == 0


@pytest.mark.parametrize("forced", [False, True])
def test_r6_c2_a3_fails_an_h_logged_late_after_the_abort_line(forced, monkeypatch):
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "FORCE_STEP_STALL", forced)
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        s = _session(mod, ["SAY ABORT -> H sent: pre_stall: FLHL"], h_delay=0.6)
        late = s.abort_case("rule_pre_stall_step_target", "pre_stall", lambda: None, rearm=False)
        s2 = _session(mod, ["SAY ABORT -> H sent: err_line"], h_delay=0.6)
        other = s2.abort_case("rule_err_line", "err_line", lambda: None, rearm=False)
        s3 = _session(mod, ["SAY ABORT -> H sent: err_line"], h_delay=0.05)
        prompt = s3.abort_case("rule_err_line", "err_line", lambda: None, rearm=False)
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert late is forced                    # the held-back case only, and only in the forced run
    assert other is False and prompt is True


def test_r6_c2_a_residual_redo_fails_when_its_first_abort_let_a_t_through(monkeypatch):
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "BATCHED", True)
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        s = _session(mod, ["SAY ABORT -> H sent: residual: FLHL 0.26"], t_after=True)
        called = []
        ok = s.abort_case("k", "bridge", lambda: None, rearm=False, residual_retry=lambda: called.append(1))
        s2 = _session(mod, ["SAY ABORT -> H sent: residual: FLHL 0.26"], h_delay=None)        # no H at all
        ok2 = s2.abort_case("k", "bridge", lambda: None, rearm=False, residual_retry=lambda: called.append(1))
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert ok is False and ok2 is False and not called
    assert s.results["residual_redos"][0]["t_after_h"] == 1 and s2.results["residual_redos"][0]["t_after_h"] is None


def test_r6_c2_an_earlier_h_is_not_the_aborts_own(monkeypatch):
    """An H logged between the trigger and 0.5 s before the ABORT line (not the abort's) never passes the case when
    the abort's own H is missing or late."""
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        s = _session(mod, ["SAY ABORT -> H sent: err_line"], h_delay=None, extra=[0.05], ab_offset=1.0)
        missing = s.abort_case("rule_err_line", "err_line", lambda: None, rearm=False)
        s2 = _session(mod, ["SAY ABORT -> H sent: err_line"], h_delay=1.6, extra=[0.05], ab_offset=1.0)
        late = s2.abort_case("rule_err_line", "err_line", lambda: None, rearm=False)
        s3 = _session(mod, ["SAY ABORT -> H sent: err_line"], h_delay=0.9, extra=[0.05], ab_offset=1.0)
        prompt = s3.abort_case("rule_err_line", "err_line", lambda: None, rearm=False)
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert missing is False and late is False and prompt is True
    assert s3.results["checks"]["rule_err_line"]["h_after_abort_line_s"] == pytest.approx(-0.1, abs=0.02)


# ------------------------------------------------------------------ HOST_REVIEW_6 B / C: the A3 harness's gates
def test_r7_b_residual_redo_decision_both_ways():
    """N60: S4's plain 0.80 ramp and abort_case share one decision: a redo only under batched delivery, only after
    the floor residual rule, never for the residual rule's own case."""
    import sys

    mod = _rehearse()
    try:
        f = mod.residual_redo_allowed
        res = "ABORT -> H sent: residual: FLHL 0.26"
        assert f(res, batched=True) is True and f("SAY " + res, "bridge", batched=True) is True
        assert f(res, batched=False) is False                          # immediate: the case fails
        assert f(res, "residual", batched=True) is False               # the residual rule's own case
        assert f(None, batched=True) is False and f("timeout: hips [1, 2]", batched=True) is False
        assert f("ABORT -> H sent: leg_spread: FLHL", batched=True) is False
        mod.BATCHED = True
        assert f(res) is True                                          # the module flag is the default
        mod.BATCHED = False
        assert f(res) is False
    finally:
        sys.modules.pop("a3_rehearse_t", None)


def test_r7_c_a_residual_redo_fails_when_its_first_abort_h_is_late(monkeypatch):
    """S6-3: the first abort's own H 1.6 s after its ABORT line fails the case before any redo; the delay is kept in
    residual_redos. An H 0.1 s after it redoes the case."""
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "BATCHED", True)
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        called = []
        s = _session(mod, ["SAY ABORT -> H sent: residual: FLHL 0.26"], h_delay=1.6)
        late = s.abort_case("k", "bridge", lambda: None, rearm=False, residual_retry=lambda: called.append(1))
        s2 = _session(mod, ["SAY ABORT -> H sent: residual: FLHL 0.26", "SAY ABORT -> H sent: bridge: envelope"],
                      h_delay=0.1)
        prompt = s2.abort_case("k", "bridge", lambda: None, rearm=False, residual_retry=lambda: called.append(2))
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert late is False and prompt is True and called == [2]
    assert s.results["residual_redos"][0]["h_after_abort_line_s"] == pytest.approx(1.6, abs=0.02)
    assert "first_abort" in s.results["checks"]["k"] and "accommodations" not in s.results
    assert s2.results["residual_redos"][0]["h_after_abort_line_s"] == pytest.approx(0.1, abs=0.02)


class _ScriptChild:
    """A fake runner child for floor_ready / rearm / rehome: ``expect`` pops ``lines``; ``send(cmd)`` of a command
    in ``ok_after`` makes its success event appear only from that command's ``ok_after[cmd]``-th send on."""

    def __init__(self, lines=(), ok_after=None, refusal=None):
        import collections

        self.out = list(lines)
        self.sent = []
        self.ok_after = dict(ok_after or {})
        self._ev = []
        self.lines = collections.deque()
        self.refusal = refusal

    def send(self, x):
        import time

        self.sent.append(x)
        n = self.sent.count(x)
        kind = {"arm": "armed", "seek": "homed"}.get(x)
        if kind and n >= self.ok_after.get(x, 1):
            self._ev.append({"kind": kind, "t": time.time() + 1.0})
        elif kind and self.refusal:
            self.lines.append((time.time() + 1.0, self.refusal))

    def expect(self, pat, timeout, answer=None):
        import time

        return time.time(), self.out.pop(0)

    def menu(self, *a, **kw):
        pass

    def events(self):
        return list(self._ev)


def _script_session(mod, child):
    import types

    s = mod.Session.__new__(mod.Session)
    s.name, s.results, s.child = "t", {"checks": {}}, child
    s.host = types.SimpleNamespace(set_speed=lambda x: None)
    return s


@pytest.mark.parametrize("batched,load", [(False, 0), (False, 16), (True, 0)])
def test_r7_b_d2_loop_stall_retry_only_under_batching_or_load(batched, load, monkeypatch):
    """N61 / N62: D1 PASS, a loop_stall ABORT in D2, D1 PASS, D2 PASS: an immediate unloaded run raises; a batched or
    loaded one redoes it once, listed in loop_stall_retries and the accommodations."""
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "BATCHED", batched)
        monkeypatch.setattr(mod, "LOAD", load)
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        s = _script_session(mod, _ScriptChild(["SAY D1 gate PASS", "SAY ABORT -> H sent: loop_stall: gap 0.12 s",
                                               "SAY D1 gate PASS", "SAY D2 gate PASS"]))
        if not (batched or load):
            with pytest.raises(RuntimeError, match="D2 did not pass.*loop_stall"):
                s.floor_ready()
            assert "loop_stall_retries" not in s.results and "accommodations" not in s.results
            return
        s.floor_ready()
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert len(s.results["loop_stall_retries"]) == 1 and "loop_stall" in s.results["loop_stall_retries"][0]
    assert len(s.results["accommodations"]) == 1 and s.child.sent == ["d1", "d2", "d1", "d2"]


def test_r7_b_a_d2_abort_other_than_a_loop_stall_is_never_retried(monkeypatch):
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "BATCHED", True)
        monkeypatch.setattr(mod, "LOAD", 16)
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        s = _script_session(mod, _ScriptChild(["SAY D1 gate PASS", "SAY ABORT -> H sent: residual: FLHL 0.26",
                                               "SAY D1 gate PASS", "SAY D2 gate PASS"]))
        with pytest.raises(RuntimeError, match="residual"):
            s.floor_ready()
    finally:
        sys.modules.pop("a3_rehearse_t", None)


def test_r7_b_a_rearm_retry_is_listed_as_an_accommodation(monkeypatch):
    """N63: the first arm is refused (no armed event): one rearm_retries entry with the refusal line and try 1, one
    accommodation, and rearm() returns the one refusal."""
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        refusal = "SAY arm refused: the last post-H watch was not clean"
        s = _script_session(mod, _ScriptChild(ok_after={"arm": 2}, refusal=refusal))
        n = s.rearm()
        s0 = _script_session(mod, _ScriptChild())
        n0 = s0.rearm()
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert n == 1 and s.results["rearm_retries"] == [{"try": 1, "line": refusal[4:]}]
    assert len(s.results["accommodations"]) == 1 and "arm refused (try 1 of 3)" in s.results["accommodations"][0]
    assert n0 == 0 and "rearm_retries" not in s0.results and "accommodations" not in s0.results


def test_r7_b_c_a_rehome_retry_is_listed_and_every_rehome_has_its_case(monkeypatch):
    """N64 and S6-2: the first seek does not home: one rehome_retries entry with the refusal line and try 1, one
    accommodation; the re-home is recorded with its case and try count."""
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        refusal = "SAY seek refused: the last post-H watch was not clean"
        s = _script_session(mod, _ScriptChild(ok_after={"seek": 2}, refusal=refusal))
        mod.rehome(s, case="ramped_blocked_joint_aborts")
        s0 = _script_session(mod, _ScriptChild())
        mod.rehome(s0, case="step_target_pre_stall_before_firmware_stall")
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert s.results["rehome_retries"] == [{"try": 1, "line": refusal[4:]}]
    assert len(s.results["accommodations"]) == 1 and "seek did not home (try 1 of 3)" in s.results["accommodations"][0]
    assert s.results["rehomes"] == [{"case": "ramped_blocked_joint_aborts", "tries": 2}]
    assert s0.results["rehomes"] == [{"case": "step_target_pre_stall_before_firmware_stall", "tries": 1}]
    assert "accommodations" not in s0.results


def test_r7_c_a_residual_redo_first_abort_h_bound_is_0_3_s(monkeypatch):
    """Round 7 review: the first abort's H 0.4 s after its ABORT line already fails (a 1.0 s bound would pass it)."""
    import sys

    mod = _rehearse()
    try:
        monkeypatch.setattr(mod, "BATCHED", True)
        monkeypatch.setattr(mod, "time", _NoSleepTime())
        called = []
        s = _session(mod, ["SAY ABORT -> H sent: residual: FLHL 0.26"], h_delay=0.4)
        ok = s.abort_case("k", "bridge", lambda: None, rearm=False, residual_retry=lambda: called.append(1))
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert ok is False and not called


def test_r7_c_a3_summary_names_a_ramped_target_home_loss():
    import sys

    mod = _rehearse()
    try:
        base = {"n_pass": 55, "n_checks": 55, "failed": [], "accommodations": {}, "wall_s": 1.0}
        ramped = mod.summary_line({**base, "rehomes": {"main": [{"case": "ramped_blocked_joint_aborts", "tries": 1}]}})
        step = mod.summary_line({**base, "rehomes": {"main": [{"case": "step_target_pre_stall_before_firmware_stall",
                                                              "tries": 1}]}})
        none = mod.summary_line(base)
    finally:
        sys.modules.pop("a3_rehearse_t", None)
    assert "accommodations none; ramped-target home lost (PLAN-expected, D4)" in ramped
    assert "home lost" not in step and "home lost" not in none
