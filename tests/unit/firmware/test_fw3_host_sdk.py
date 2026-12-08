"""fw3 host SDK: WDOG parsing and status, the keep-alive thread, leg-selectable C,
VER pin revision, ERR/WARN capture. No serial port is ever opened: the SDK gets a fake."""

import logging
import queue
import threading
import time
from unittest.mock import Mock

import pytest

pytest.importorskip("serial")

from firmware import krabby_mcu
from firmware.krabby_mcu import (
    KEEPALIVE_COMMAND,
    KEEPALIVE_HEARTBEAT_MAX_AGE_S,
    KEEPALIVE_MAX_GAP_S,
    KEEPALIVE_PERIOD_S,
    LEG_NAMES,
    WATCHDOG_ROLES,
    WATCHDOG_STATUS_COMMAND,
    WATCHDOG_TIMEOUT_MS,
    KrabbyMCUSDK,
    build_calibrate_command,
    commit_token_matches,
    normalize_calibration_legs,
    parse_wdog_line,
    pin_revision,
)

from tests.unit.firmware.fw3_sdk_fakes import BootingPort, keep_front_fresh, use_fake_boot_clock

WDOG_FRONT = "WDOG FRONT on timeout_ms=750 state=idle cal=on fw=hallcal-1130 pins=REV3"
WDOG_LEFT = "WDOG LEFT on timeout_ms=750 state=armed cal=on fw=hallcal-1130 pins=REV3"
WDOG_RIGHT = "WDOG RIGHT on timeout_ms=750 state=stopped cal=exempt fw=hallcal-1130 pins=REV3"
ALL_WDOG = (WDOG_FRONT, WDOG_LEFT, WDOG_RIGHT)


class _FakePort:
    """A serial port that records every write call and lets a test script the replies."""

    def __init__(self, write_delay=0.0):
        self.is_open = True
        self.writes = []  # (monotonic time, bytes) per write() call
        self.flushes = 0
        self.rx = queue.Queue()
        self.write_delay = write_delay
        self.on_write = None
        self.fail_after = None
        self._stream = bytearray()  # what the board would see, byte by byte
        self._lock = threading.Lock()

    def write(self, data):
        if self.fail_after is not None and len(self.writes) >= self.fail_after:
            raise OSError("port gone")
        # Two halves with a pause between them: any unlocked second writer would land
        # its bytes inside this line.
        half = len(data) // 2
        self._stream += data[:half]
        if self.write_delay:
            time.sleep(self.write_delay)
        self._stream += data[half:]
        self.writes.append((time.monotonic(), bytes(data)))
        if self.on_write is not None:
            self.on_write(bytes(data))

    def flush(self):
        self.flushes += 1

    def readline(self):
        try:
            return self.rx.get(timeout=0.02)
        except queue.Empty:
            return b"\n"

    def cancel_read(self):
        pass

    def close(self):
        self.is_open = False

    def feed(self, *lines):
        for line in lines:
            self.rx.put(line.encode() + b"\n")

    def sent_lines(self):
        return bytes(self._stream).split(b"\n")[:-1]


def _sdk(with_reader=False, fresh=True, **port_kwargs):
    sdk = KrabbyMCUSDK(target=Mock())
    sdk.ser = _FakePort(**port_kwargs)
    if with_reader:
        sdk.running = True
        sdk.thread = threading.Thread(target=sdk._reader_loop, daemon=True)
        sdk.thread.start()
    if fresh:
        # Round 6 (item 3): the keep-alive, C WDOG and V go out only while the reader
        # runs and FRONT's frames are fresh. These tests are about other rules.
        keep_front_fresh(sdk)
    return sdk


def _stop(sdk):
    sdk.running = False
    sdk.stop_keepalive()
    if sdk.thread:
        sdk.thread.join(timeout=1.0)


def _record_all(sdk, lines=ALL_WDOG):
    for line in lines:
        sdk._record_wdog_line(line)


class TestConstants:
    def test_values_match_the_wire_spec(self):
        assert KEEPALIVE_COMMAND == "C KA"
        assert KEEPALIVE_PERIOD_S == 0.1
        assert KEEPALIVE_MAX_GAP_S == 0.25
        assert WATCHDOG_TIMEOUT_MS == 750
        assert WATCHDOG_STATUS_COMMAND == "C WDOG"
        assert LEG_NAMES == ("FL", "FR", "RL", "ML", "RR", "MR")
        assert WATCHDOG_ROLES == ("FRONT", "LEFT", "RIGHT")

    def test_the_period_leaves_the_watchdog_a_wide_margin(self):
        # laptop worst batch gap 0.41 s + the period + ~0.1 s relay latency < 0.75 s
        assert 0.41 + KEEPALIVE_PERIOD_S + 0.1 < WATCHDOG_TIMEOUT_MS / 1000
        assert KEEPALIVE_PERIOD_S < KEEPALIVE_MAX_GAP_S < WATCHDOG_TIMEOUT_MS / 1000

    def test_x1_hip_limit_is_documented_as_a_constant(self):
        assert krabby_mcu.X1_HIP_LIMIT_EDGES == 760
        assert krabby_mcu.X1_HIP_LIMIT_FRACTION == pytest.approx(0.711, abs=0.001)
        assert krabby_mcu.HIP_STAND_LIMIT_EDGES == 560
        assert krabby_mcu.HIP_STAND_LIMIT_FRACTION == pytest.approx(0.524, abs=0.001)

    def test_the_policy_notes_are_in_the_source(self):
        src = open(krabby_mcu.__file__, encoding="utf-8").read()
        for phrase in (
            "ONLY SEND IT AFTER A WDOG LINE",
            "NEVER send V while any",
            "relay loss",
            "log it and carry on",
            "match the commit token by PREFIX",
            "re-measure",
            "ERR WDOG <ROLE> no host command",
            "WARN T clamped",
            "(hip limit 760)",
        ):
            assert phrase.lower() in src.lower(), phrase


class TestParseWdogLine:
    def test_on_form(self):
        rec = parse_wdog_line(WDOG_LEFT)
        assert rec == {
            "role": "LEFT",
            "enabled": True,
            "timeout_ms": 750,
            "state": "armed",
            "cal": "on",
            "fw": "hallcal-1130",
            "pins": "REV3",
            "extra": {},
        }

    def test_off_form(self):
        rec = parse_wdog_line("WDOG RIGHT off fw=hallcal-1130 pins=REV2")
        assert rec["role"] == "RIGHT"
        assert rec["enabled"] is False
        assert rec["timeout_ms"] is None and rec["state"] is None and rec["cal"] is None
        assert rec["fw"] == "hallcal-1130" and rec["pins"] == "REV2"

    @pytest.mark.parametrize("state", ["idle", "armed", "stopped"])
    @pytest.mark.parametrize("cal", ["on", "exempt"])
    def test_every_state_and_cal_value(self, state, cal):
        rec = parse_wdog_line(f"WDOG FRONT on timeout_ms=1000 state={state} cal={cal} fw=x pins=REV3")
        assert (rec["state"], rec["cal"], rec["timeout_ms"]) == (state, cal, 1000)

    def test_extra_tokens_are_tolerated_and_kept(self):
        rec = parse_wdog_line(
            "WDOG FRONT on timeout_ms=750 state=idle cal=on fw=a pins=REV3 future=7 bareword"
        )
        assert rec["enabled"] is True and rec["timeout_ms"] == 750
        assert rec["extra"] == {"future": "7"}

    def test_fields_in_another_order(self):
        rec = parse_wdog_line("WDOG LEFT on pins=REV3 fw=a cal=on state=idle timeout_ms=750")
        assert rec["timeout_ms"] == 750 and rec["pins"] == "REV3"

    def test_a_bad_timeout_is_none_not_an_error(self):
        assert parse_wdog_line("WDOG LEFT on timeout_ms=abc state=idle")["timeout_ms"] is None

    def test_trailing_whitespace(self):
        assert parse_wdog_line(WDOG_FRONT + "   \r")["role"] == "FRONT"

    @pytest.mark.parametrize(
        "line",
        [
            None,
            "",
            "WDOG",
            "WDOG FRONT",
            "WDOG FRONT maybe",
            "WDOGX FRONT on",
            "FRONT; FLHY 0.5 500 0 0 0 0 0 0",
            "CAL ROBOT DONE",
            "ERR WDOG FRONT no host command for 760 ms: motors off, homes kept; send H to re-arm",
            "VER a b c",
        ],
    )
    def test_other_lines_are_none(self, line):
        assert parse_wdog_line(line) is None


class TestVerPinRevision:
    @pytest.mark.parametrize(
        "token,rev",
        [("abc1234-REV3", 3), ("dev-local-REV3", 3), ("abc1234-REV2", 2), ("a-b-REV10", 10)],
    )
    def test_pin_revision(self, token, rev):
        assert pin_revision(token) == rev

    @pytest.mark.parametrize("token", ["abc1234", "", "-", "-REV3", "abc-REV", "abc-REVx", "-"])
    def test_no_revision(self, token):
        assert pin_revision(token) is None

    def test_commit_token_matches_by_prefix(self):
        assert commit_token_matches("6cb51640-REV3", "6cb51640")
        assert commit_token_matches("6cb51640", "6cb51640")  # a pre-fw3 token still matches
        assert commit_token_matches("dev-local-REV3", "dev-local")
        assert not commit_token_matches("0b2ccfe4-REV3", "6cb51640")
        assert not commit_token_matches("6cb51640-REV3", "")

    def test_the_version_token_is_still_the_exact_tag(self):
        reply = (
            "VER hallcal-1130|hallcal-1130|hallcal-1130 br|br|br "
            "abc1234-REV3|abc1234-REV3|abc1234-REV3"
        )
        boards = krabby_mcu.parse_ver_reply(reply)
        assert [b[0] for b in boards] == ["hallcal-1130"] * 3
        assert [pin_revision(b[2]) for b in boards] == [3, 3, 3]


class TestLegSelectionCommand:
    @pytest.mark.parametrize(
        "pwm,passes,legs,expected",
        [
            (None, None, None, "C"),
            (128, None, None, "C 128"),
            (128, "SEEK", None, "C SEEK 128"),
            (None, None, [], "C"),
            (None, None, (), "C"),
            (None, None, "", "C"),
            (128, None, LEG_NAMES, "C 128"),
            (None, "SEEK", list(LEG_NAMES), "C SEEK"),
            (150, "SWEEP", ["FL", "RR"], "C FL,RR SWEEP 150"),
            (150, "SWEEP", ["rr", "fl"], "C FL,RR SWEEP 150"),
            (None, None, ["FL"], "C FL"),
            (None, "SEEK", "mr", "C MR SEEK"),
            (128, None, "FL,RR", "C FL,RR 128"),
            (128, None, "fl, rr ml", "C FL,ML,RR 128"),
            (120, None, ["MR", "MR", "FL"], "C FL,MR 120"),
            (110, None, ["RL", "ML", "FR"], "C FR,RL,ML 110"),
            (None, None, ["FL", "FR", "RL", "ML", "RR"], "C FL,FR,RL,ML,RR"),
        ],
    )
    def test_forms(self, pwm, passes, legs, expected):
        assert build_calibrate_command(pwm, passes, legs) == expected

    @pytest.mark.parametrize(
        "legs", ["XX", ["FL", "ZZ"], ["FLHL"], [1], ["FL", None], "FL;RR", 5, ["", "FL"]]
    )
    def test_unknown_legs_raise(self, legs):
        with pytest.raises(ValueError):
            build_calibrate_command(128, None, legs)

    def test_all_legs_and_none_give_no_token(self):
        assert normalize_calibration_legs(None) is None
        assert normalize_calibration_legs([]) is None
        assert normalize_calibration_legs(LEG_NAMES) is None
        assert normalize_calibration_legs(["FR", "FL"]) == ("FL", "FR")

    def test_legs_follow_the_wire_order_not_the_input_order(self):
        assert build_calibrate_command(None, None, ["MR", "RR", "ML", "RL", "FR", "FL"]) == "C"
        assert build_calibrate_command(None, None, ["MR", "RR", "ML"]) == "C ML,RR,MR"

    def test_a_bad_pwm_or_pass_still_raises_with_legs(self):
        with pytest.raises(ValueError):
            build_calibrate_command(109, None, ["FL"])
        with pytest.raises(ValueError):
            build_calibrate_command(128, "NOPE", ["FL"])

    def test_docstring_documents_the_leg_token(self):
        doc = build_calibrate_command.__doc__
        assert "C FL,RR SWEEP 150" in doc
        assert "``C 128``" in doc and "``C SEEK 128``" in doc and "``C SWEEP 128``" in doc
        assert "110-150" in doc

    def test_sdk_sends_the_leg_list_in_one_write(self):
        sdk = _sdk()
        assert sdk.send_command_calibrate(150, "SWEEP", legs=["rr", "FL"]) == "C FL,RR SWEEP 150"
        assert [w[1] for w in sdk.ser.writes] == [b"C FL,RR SWEEP 150\n"]

    def test_sdk_without_legs_is_byte_for_byte_what_it_was(self):
        sdk = _sdk()
        sdk.send_command_calibrate(128)
        sdk.send_command_calibrate(None, "SEEK", None)
        sdk.send_command_calibrate()
        assert [w[1] for w in sdk.ser.writes] == [b"C 128\n", b"C SEEK\n", b"C\n"]

    def test_sdk_bad_leg_writes_nothing_even_with_the_port_closed(self):
        sdk = _sdk()
        with pytest.raises(ValueError):
            sdk.send_command_calibrate(128, None, ["XX"])
        sdk.ser.is_open = False
        with pytest.raises(ValueError):
            sdk.send_command_calibrate(128, None, ["XX"])
        assert sdk.ser.writes == []


class TestReaderCapturesFw3Lines:
    def _read(self, lines, level=logging.INFO, caplog=None):
        sdk = _sdk(with_reader=True)
        sdk.ser.feed(*lines)
        deadline = time.time() + 2
        while not sdk.ser.rx.empty() and time.time() < deadline:
            time.sleep(0.01)
        time.sleep(0.1)
        _stop(sdk)
        return sdk

    def test_wdog_lines_are_recorded_per_role_and_stay_out_of_cal_and_telemetry(self):
        sdk = self._read(list(ALL_WDOG))
        status = sdk.watchdog_status()
        assert sorted(status) == ["FRONT", "LEFT", "RIGHT"]
        assert status["LEFT"]["state"] == "armed"
        assert status["RIGHT"]["cal"] == "exempt"
        assert sdk.recent_cal_lines() == []
        assert sdk.joints == {}
        assert sdk.recent_notice_lines() == []

    def test_a_later_line_replaces_the_role_record(self):
        sdk = self._read([WDOG_LEFT, WDOG_LEFT.replace("armed", "idle")])
        assert sdk.watchdog_status()["LEFT"]["state"] == "idle"

    def test_status_is_a_copy(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.watchdog_status()["FRONT"]["state"] = "mutated"
        assert sdk.watchdog_status()["FRONT"]["state"] == "idle"

    def test_cal_handling_is_unchanged(self):
        sdk = self._read(["CAL ROBOT START pwm=128 passes=SEEK legs=FL", WDOG_FRONT, "CAL ROBOT DONE passes=SEEK legs=FL"])
        assert sdk.recent_cal_lines() == [
            "CAL ROBOT START pwm=128 passes=SEEK legs=FL",
            "CAL ROBOT DONE passes=SEEK legs=FL",
        ]

    def test_err_lines_are_logged_as_errors_and_kept_for_uis(self, caplog):
        lines = [
            "ERR WDOG FRONT no host command for 760 ms: motors off, homes kept; send H to re-arm",
            "ERR T refused FLKL (hip FLHL left out at 812: jog it home)",
            "ERR FWD LEFT: line overflow (>337 B), discarded",
        ]
        with caplog.at_level(logging.INFO, logger="KrabbySDK"):
            sdk = self._read(lines)
        errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
        assert errors == [f"[MCU] {line}" for line in lines]
        assert sdk.recent_notice_lines() == lines
        assert sdk.notice_line_count == 3
        assert sdk.recent_cal_lines() == []

    def test_warn_lines_are_logged_and_carried_on_past(self, caplog):
        with caplog.at_level(logging.INFO, logger="KrabbySDK"):
            sdk = self._read(["WARN T clamped FLHL (to its limits)"])
        assert [r.levelno for r in caplog.records if "clamped" in r.getMessage()] == [logging.WARNING]
        assert sdk.recent_notice_lines() == ["WARN T clamped FLHL (to its limits)"]
        assert sdk.running is False  # only because the test stopped it

    def test_an_overflow_line_never_stops_the_reader(self):
        sdk = _sdk(with_reader=True)
        sdk.ser.feed("ERR FWD RIGHT: line overflow (>337 B), discarded", "CAL ROBOT DONE")
        deadline = time.time() + 2
        while sdk.cal_line_count < 1 and time.time() < deadline:
            time.sleep(0.01)
        assert sdk.running
        assert sdk.recent_cal_lines() == ["CAL ROBOT DONE"]
        _stop(sdk)

    def test_notice_buffer_is_bounded_and_the_count_keeps_rising(self):
        sdk = _sdk()
        for i in range(krabby_mcu.NOTICE_RECENT_LINES + 5):
            sdk._record_notice_line(f"ERR STALL J{i}")
        assert len(sdk.recent_notice_lines()) == krabby_mcu.NOTICE_RECENT_LINES
        assert sdk.notice_line_count == krabby_mcu.NOTICE_RECENT_LINES + 5
        assert sdk.recent_notice_lines(1) == [f"ERR STALL J{krabby_mcu.NOTICE_RECENT_LINES + 4}"]
        assert sdk.recent_notice_lines(0) == []

    def test_the_cal_buffer_holds_a_whole_run(self):
        assert krabby_mcu.CAL_RECENT_LINES >= 512


class TestQueryWatchdog:
    def test_collects_the_three_roles(self):
        sdk = _sdk(with_reader=True)
        sdk.ser.on_write = lambda data: sdk.ser.feed(*ALL_WDOG) if data == b"C WDOG\n" else None
        status = sdk.query_watchdog(timeout=2.0)
        assert sorted(status) == ["FRONT", "LEFT", "RIGHT"]
        assert [w[1] for w in sdk.ser.writes] == [b"C WDOG\n"]
        assert sdk.watchdog_ready()
        _stop(sdk)

    def test_returns_early_once_all_three_answered(self):
        sdk = _sdk(with_reader=True)
        sdk.ser.on_write = lambda data: sdk.ser.feed(*ALL_WDOG)
        t0 = time.monotonic()
        sdk.query_watchdog(timeout=5.0)
        assert time.monotonic() - t0 < 2.0
        _stop(sdk)

    def test_old_records_are_cleared_first(self):
        sdk = _sdk(with_reader=True)
        _record_all(sdk)
        sdk.ser.on_write = lambda data: sdk.ser.feed(WDOG_FRONT)  # only FRONT answers now
        status = sdk.query_watchdog(timeout=0.3)
        assert sorted(status) == ["FRONT"]
        assert not sdk.watchdog_ready()
        _stop(sdk)

    def test_old_firmware_returns_nothing_after_the_timeout(self):
        sdk = _sdk(with_reader=True)
        t0 = time.monotonic()
        assert sdk.query_watchdog(timeout=0.3) == {}
        assert 0.25 <= time.monotonic() - t0 < 1.5
        assert not sdk.watchdog_ready()
        _stop(sdk)

    def test_partial_answers_are_returned(self):
        sdk = _sdk(with_reader=True)
        sdk.ser.on_write = lambda data: sdk.ser.feed(WDOG_FRONT, WDOG_RIGHT)
        status = sdk.query_watchdog(timeout=0.3)
        assert sorted(status) == ["FRONT", "RIGHT"]
        _stop(sdk)

    def test_closed_port_sends_nothing(self):
        sdk = _sdk()
        sdk.ser.is_open = False
        assert sdk.query_watchdog(timeout=0.1) == {}
        assert sdk.ser.writes == []
        sdk.ser = None
        assert sdk.query_watchdog(timeout=0.1) == {}


class TestWatchdogReady:
    def test_needs_every_role_on(self):
        sdk = _sdk()
        assert not sdk.watchdog_ready()
        _record_all(sdk, ALL_WDOG[:2])
        assert not sdk.watchdog_ready()
        _record_all(sdk, ALL_WDOG[2:])
        assert sdk.watchdog_ready()

    def test_an_off_board_is_not_ready(self):
        sdk = _sdk()
        _record_all(sdk, (WDOG_FRONT, WDOG_LEFT, "WDOG RIGHT off fw=x pins=REV3"))
        assert not sdk.watchdog_ready()

    def test_custom_roles(self):
        sdk = _sdk()
        _record_all(sdk, (WDOG_FRONT,))
        assert sdk.watchdog_ready(roles=("FRONT",))
        assert not sdk.watchdog_ready(roles=())
        assert not sdk.watchdog_ready(roles=("FRONT", "LEFT"))

    def test_connect_forgets_old_records(self):
        sdk = KrabbyMCUSDK(target=Mock())
        _record_all(sdk)
        port = BootingPort()  # round 6: connect() needs a FRONT frame after its boot wait
        sdk.target.open = Mock(return_value=port)
        use_fake_boot_clock(sdk)  # the 5 s boot wait runs on a fake clock
        assert sdk.connect()
        assert sdk.watchdog_status() == {}
        _stop(sdk)


class TestKeepAlive:
    def test_send_keepalive_is_exactly_one_write_of_c_ka(self):
        sdk = _sdk()
        assert sdk.send_keepalive() is True
        assert [w[1] for w in sdk.ser.writes] == [b"C KA\n"]
        assert sdk.ser.flushes == 1

    def test_send_keepalive_without_a_port(self):
        sdk = _sdk()
        sdk.ser.is_open = False
        assert sdk.send_keepalive() is False
        sdk.ser = None
        assert sdk.send_keepalive() is False

    def test_refuses_to_start_without_wdog_lines(self, caplog):
        sdk = _sdk()
        with caplog.at_level(logging.WARNING, logger="KrabbySDK"):
            assert sdk.start_keepalive() is False
        assert not sdk.keepalive_running
        time.sleep(0.15)
        assert sdk.ser.writes == []  # old firmware would answer C KA with CAL ROBOT ERROR
        assert any("keep-alive not started" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize(
        "lines",
        [
            ALL_WDOG[:2],
            (WDOG_FRONT, WDOG_LEFT, "WDOG RIGHT off fw=x pins=REV3"),
            (WDOG_FRONT,),
        ],
    )
    def test_refuses_until_every_board_reports_on(self, lines):
        sdk = _sdk()
        _record_all(sdk, lines)
        assert sdk.start_keepalive() is False
        time.sleep(0.15)
        assert sdk.ser.writes == []

    def test_refuses_without_an_open_port(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.ser.is_open = False
        assert sdk.start_keepalive() is False

    def test_sends_exact_bytes_at_the_period_with_no_gap_over_the_limit(self):
        sdk = _sdk()
        _record_all(sdk)
        assert sdk.start_keepalive() is True
        assert sdk.keepalive_running
        for _ in range(15):  # the host loop beats every 50 ms
            sdk.keepalive_heartbeat()
            time.sleep(0.05)
        sdk.stop_keepalive()
        writes = sdk.ser.writes
        assert 6 <= len(writes) <= 10  # first at once, then every 100 ms
        assert {w[1] for w in writes} == {b"C KA\n"}
        gaps = [b[0] - a[0] for a, b in zip(writes, writes[1:])]
        assert all(g < KEEPALIVE_MAX_GAP_S for g in gaps), gaps
        assert sum(gaps) / len(gaps) == pytest.approx(KEEPALIVE_PERIOD_S, abs=0.03)

    def test_first_keepalive_is_sent_at_once(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.start_keepalive()
        deadline = time.time() + 0.5
        while not sdk.ser.writes and time.time() < deadline:
            time.sleep(0.005)
        sdk.stop_keepalive()
        assert sdk.ser.writes

    def test_stop_stops_the_writes(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.start_keepalive(period_s=0.02)
        time.sleep(0.15)
        sdk.stop_keepalive()
        assert not sdk.keepalive_running
        count = len(sdk.ser.writes)
        time.sleep(0.12)
        assert len(sdk.ser.writes) == count
        sdk.stop_keepalive()  # a second stop is harmless

    def test_start_twice_runs_one_thread(self):
        sdk = _sdk()
        _record_all(sdk)
        assert sdk.start_keepalive(period_s=0.02)
        thread = sdk._keepalive_thread
        assert sdk.start_keepalive(period_s=0.02)
        assert sdk._keepalive_thread is thread
        sdk.stop_keepalive()
        assert sum(t.name == "krabby-keepalive" for t in threading.enumerate()) == 0

    def test_restart_after_stop(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.start_keepalive(period_s=0.02)
        sdk.stop_keepalive()
        assert sdk.start_keepalive(period_s=0.02)
        time.sleep(0.08)
        sdk.stop_keepalive()

    @pytest.mark.parametrize("period", [0, -0.1, KEEPALIVE_MAX_GAP_S + 0.01, 1.0])
    def test_period_outside_the_safe_range_is_refused(self, period):
        sdk = _sdk()
        _record_all(sdk)
        with pytest.raises(ValueError):
            sdk.start_keepalive(period_s=period)

    def test_thread_is_a_daemon(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.start_keepalive()
        assert sdk._keepalive_thread.daemon
        sdk.stop_keepalive()

    def test_close_stops_it(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.start_keepalive(period_s=0.02)
        sdk.close()
        assert not sdk.keepalive_running
        count = len(sdk.ser.writes)
        time.sleep(0.1)
        assert len(sdk.ser.writes) == count

    def test_a_closed_port_ends_the_thread(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.start_keepalive(period_s=0.02)
        time.sleep(0.06)
        sdk.ser.is_open = False
        deadline = time.time() + 1
        while sdk.keepalive_running and time.time() < deadline:
            time.sleep(0.01)
        assert not sdk.keepalive_running

    def test_a_failed_write_ends_the_thread_and_is_reported(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.ser.fail_after = 2
        sdk.start_keepalive(period_s=0.02)
        deadline = time.time() + 1
        while sdk.keepalive_running and time.time() < deadline:
            time.sleep(0.01)
        assert not sdk.keepalive_running
        assert isinstance(sdk.last_error, OSError)

    def test_a_stalled_host_does_not_burst(self):
        # after a long write the loop resumes its period instead of catching up
        sdk = _sdk(write_delay=0.0)
        _record_all(sdk)
        stalls = []

        def slow_once(data):
            if not stalls:
                stalls.append(1)
                time.sleep(0.3)

        sdk.ser.on_write = slow_once
        sdk.start_keepalive(period_s=0.05)
        time.sleep(0.6)
        sdk.stop_keepalive()
        gaps = [b[0] - a[0] for a, b in zip(sdk.ser.writes, sdk.ser.writes[1:])]
        assert min(gaps) > 0.03, gaps

    def test_a_heartbeat_gated_keepalive_stops_feeding_when_the_host_loop_hangs(self):
        sdk = _sdk()
        _record_all(sdk)
        assert sdk.start_keepalive(period_s=0.02, heartbeat_max_age_s=0.1)
        for _ in range(10):  # the host loop runs: keep-alives flow
            sdk.keepalive_heartbeat()
            time.sleep(0.02)
        flowing = len(sdk.ser.writes)
        assert flowing >= 5
        time.sleep(0.3)  # the loop hangs: at most the ones within 0.1 s more
        hung = len(sdk.ser.writes)
        assert hung - flowing <= 6
        time.sleep(0.2)
        assert len(sdk.ser.writes) == hung  # none while it hangs
        assert sdk.keepalive_running  # paused, not ended
        sdk.keepalive_heartbeat()  # the loop is back
        time.sleep(0.1)
        assert len(sdk.ser.writes) > hung
        sdk.stop_keepalive()

    def test_an_ungated_keepalive_needs_no_heartbeat(self):
        sdk = _sdk()
        _record_all(sdk)
        sdk.start_keepalive(period_s=0.02, heartbeat_max_age_s=None)
        time.sleep(0.8)
        assert len(sdk.ser.writes) >= 25  # still sending well past the gate's 0.5 s
        sdk.stop_keepalive()

    def test_the_default_is_gated_on_the_heartbeat(self):
        # review F-5: a caller that never beats stops feeding about 0.5 s in
        sdk = _sdk()
        _record_all(sdk)
        sdk.start_keepalive(period_s=0.02)
        time.sleep(0.8)
        count = len(sdk.ser.writes)
        assert count <= int(KEEPALIVE_HEARTBEAT_MAX_AGE_S / 0.02) + 3
        time.sleep(0.2)
        assert len(sdk.ser.writes) == count
        sdk.keepalive_heartbeat()
        time.sleep(0.1)
        assert len(sdk.ser.writes) > count
        sdk.stop_keepalive()

    def test_the_heartbeat_age_must_be_positive(self):
        sdk = _sdk()
        _record_all(sdk)
        with pytest.raises(ValueError):
            sdk.start_keepalive(heartbeat_max_age_s=0)

    def test_keepalive_never_interleaves_with_other_lines(self):
        # Each fake write takes 5 ms between its two halves: without the write lock the
        # keep-alive's bytes would land inside a T line.
        sdk = _sdk(write_delay=0.005)
        _record_all(sdk)
        sdk.start_keepalive(period_s=0.01)
        for i in range(25):
            # Beat the heartbeat (the keep-alive is gated on it) and let the thread at the
            # lock between batches: on a loaded machine the writes alone outlasted the
            # heartbeat age and starved the thread (round-3 review F7: 2 of 21 runs).
            sdk.keepalive_heartbeat()
            sdk.send_command_joints({"FLHL": 0.5, "FLKL": 0.25})
            sdk.send_commands_jog({"FLHL": 100 + i, "FLKL": 0})
            sdk.send_command_jog("FRHL", -50)
            sdk.send_command_joints_hold()
            sdk.send_command_calibrate(128, None, ["FL"]) if i == 3 else None
            time.sleep(0.002)
        deadline = time.time() + 5
        while sdk.ser.sent_lines().count(b"C KA") < 5 and time.time() < deadline:
            sdk.keepalive_heartbeat()
            sdk.send_command_joints({"FLHL": 0.5, "FLKL": 0.25})  # still contending
            time.sleep(0.005)
        sdk.stop_keepalive()
        allowed = {
            b"C KA",
            b"T FLHL 0.500 FLKL 0.250",
            b"JFRHL -50",
            b"H",
            b"C FL 128",
        }
        lines = sdk.ser.sent_lines()
        assert lines.count(b"C KA") >= 5
        for line in lines:
            assert line in allowed or line.startswith(b"B FLHL "), line
        assert len(lines) == len(sdk.ser.writes)  # one newline per write call

    def test_every_send_method_writes_whole_lines(self):
        sdk = _sdk()
        sdk.send_command_joints({"FLHL": 0.5})
        sdk.send_commands_jog({"FLHL": 10})
        sdk.send_command_jog("FLHL", 10)
        sdk.send_command_joints_hold()
        sdk.send_command_calibrate(128)
        sdk.send_keepalive()
        for _t, data in sdk.ser.writes:
            assert data.endswith(b"\n") and data.count(b"\n") == 1

    def test_start_keepalive_if_watchdog_queries_then_starts(self):
        sdk = _sdk(with_reader=True)
        sdk.ser.on_write = lambda d: sdk.ser.feed(*ALL_WDOG) if d == b"C WDOG\n" else None
        status = sdk.start_keepalive_if_watchdog(timeout=2.0)
        assert sorted(status) == ["FRONT", "LEFT", "RIGHT"]
        assert sdk.keepalive_running
        _stop(sdk)

    def test_start_keepalive_if_watchdog_leaves_old_firmware_alone(self):
        sdk = _sdk(with_reader=True)
        assert sdk.start_keepalive_if_watchdog(timeout=0.2, tries=1) == {}
        assert not sdk.keepalive_running
        assert [w[1] for w in sdk.ser.writes] == [b"C WDOG\n"]  # and no C KA
        _stop(sdk)


class TestReadVersionDocumentation:
    def test_docstring_says_never_while_a_joint_is_live(self):
        doc = KrabbyMCUSDK.read_version.__doc__
        assert "NEVER" in doc and "joint is live" in doc and "-REV" in doc

    def test_calibrate_docstring_names_the_end_lines_and_the_watchdog(self):
        doc = KrabbyMCUSDK.send_command_calibrate.__doc__
        # Round 6, item 7: ERROR ends the wait only before the run's START.
        assert "CAL ROBOT DONE|FAIL|ABORTED" in doc and "CAL ROBOT ERROR" in doc
        assert "only\n        before its ``CAL ROBOT START``" in doc
        assert "keep-alive" in doc and "250 ms" in doc

    def test_keepalive_docstrings_state_the_format_period_and_rule(self):
        assert "C KA" in KrabbyMCUSDK.send_keepalive.__doc__
        doc = KrabbyMCUSDK.start_keepalive.__doc__
        assert "100 ms" in doc and "watchdog_ready" in doc


class TestRound2Helpers:
    """fw3 review round 2: query retries, trip lines, cut-short lines, V alone."""

    def test_retry_stops_at_the_first_complete_answer(self):
        calls = []

        def query():
            calls.append(1)
            return {r: {} for r in WATCHDOG_ROLES} if len(calls) == 2 else {"FRONT": {}}

        status = krabby_mcu.query_watchdog_retrying(query, 3)
        assert len(calls) == 2 and sorted(status) == ["FRONT", "LEFT", "RIGHT"]

    def test_retry_gives_up_after_the_tries_and_returns_the_last_answer(self):
        results = iter([{"FRONT": {}}, {"FRONT": {}, "LEFT": {}}, {"RIGHT": {}}])
        calls = []

        def query():
            calls.append(1)
            return next(results)

        assert krabby_mcu.query_watchdog_retrying(query, 3) == {"RIGHT": {}}
        assert len(calls) == 3  # exactly the tries, no more

    def test_retry_treats_a_non_dict_as_an_empty_answer_and_always_tries_once(self):
        assert krabby_mcu.query_watchdog_retrying(lambda: None, 0) == {}
        assert krabby_mcu.WATCHDOG_QUERY_TRIES == 3

    def test_old_firmware_costs_exactly_the_tries(self):
        sdk = _sdk(with_reader=True)
        assert sdk.start_keepalive_if_watchdog(timeout=0.1, tries=3) == {}
        assert [w[1] for w in sdk.ser.writes] == [b"C WDOG\n"] * 3
        assert not sdk.keepalive_running
        _stop(sdk)

    def test_a_lost_first_reply_is_recovered_by_the_second_try(self):
        sdk = _sdk(with_reader=True)
        seen = []

        def on_write(data):
            seen.append(data)
            if data == b"C WDOG\n" and len(seen) >= 2:
                sdk.ser.feed(*ALL_WDOG)

        sdk.ser.on_write = on_write
        status = sdk.start_keepalive_if_watchdog(timeout=0.2, tries=3)
        assert sorted(status) == ["FRONT", "LEFT", "RIGHT"]
        assert sdk.keepalive_running
        _stop(sdk)

    def test_the_default_is_the_documented_three_tries(self):
        import inspect

        default = inspect.signature(KrabbyMCUSDK.start_keepalive_if_watchdog).parameters["tries"].default
        assert default == krabby_mcu.WATCHDOG_QUERY_TRIES == 3
        sdk = _sdk(with_reader=True)
        assert sdk.start_keepalive_if_watchdog(timeout=0.1) == {}  # old firmware, no tries=
        assert [w[1] for w in sdk.ser.writes] == [b"C WDOG\n"] * 3
        _stop(sdk)

    def test_wdog_notice_role(self):
        f = krabby_mcu.wdog_notice_role
        assert f("ERR WDOG FRONT no host command for 760 ms: motors off, homes kept; send H to re-arm") == "FRONT"
        assert f("ERR WDOG LEFT stopped: T refused, send H") == "LEFT"
        assert f("ERR WDOG RIGHT stopped: jog refused, send H") == "RIGHT"
        assert f("ERR WDOG BOGUS x") is None
        assert f("ERR T refused FLHL (no position)") is None
        assert f("WDOG FRONT on timeout_ms=750") is None
        assert f(None) is None and f("") is None

    @pytest.mark.parametrize("cmd", ["T", "B", "J", "C"])
    def test_cut_short_lines_name_their_command(self, cmd):
        line = f"ERR {cmd} refused (line cut short): send each line in one write"
        assert krabby_mcu.cut_short_command(line) == cmd

    def test_cut_short_is_not_matched_by_other_refusals(self):
        f = krabby_mcu.cut_short_command
        assert f("ERR T refused FLHL (no position)") is None
        assert f("ERR X refused (line cut short): send each line in one write") is None
        assert f("CAL ROBOT ERROR usage") is None and f(None) is None

    def test_a_cut_c_line_never_ends_a_calibration_wait(self):
        line = "ERR C refused (line cut short): send each line in one write"
        assert not krabby_mcu.cal_robot_finished(line)

    def test_a_cut_c_line_is_recorded_as_a_notice_not_a_cal_line(self):
        sdk = _sdk()
        sdk._record_notice_line("ERR C refused (line cut short): send each line in one write")
        assert sdk.recent_notice_lines(1)[0].startswith("ERR C refused")
        assert sdk.cal_line_count == 0


class TestReadVersionIsSentAlone:
    def test_the_keepalive_thread_sends_nothing_while_v_is_in_flight(self):
        sdk = _sdk(with_reader=True)
        _record_all(sdk)
        assert sdk.start_keepalive(heartbeat_max_age_s=None)
        time.sleep(0.25)
        n_before = sdk.ser.sent_lines().count(b"C KA")
        assert n_before >= 2
        reply_after = 0.35

        def deliver():
            time.sleep(reply_after)
            sdk.ser.feed("VER a|a|a b|b|b c-REV3|c-REV3|c-REV3")

        threading.Thread(target=deliver, daemon=True).start()
        t_v = time.monotonic()
        reply = sdk.read_version(timeout=2.0)
        t_done = time.monotonic()
        assert reply.startswith("VER ")
        lines = sdk.ser.sent_lines()
        v_index = lines.index(b"V")
        # nothing at all between the V and the end of read_version (reply + settle)
        after_v = [d for t, d in sdk.ser.writes[v_index + 1:] if t < t_done - 0.01]
        assert after_v == []
        assert t_done - t_v >= reply_after + krabby_mcu.VER_SETTLE_S - 0.05
        # and the thread resumes afterwards
        time.sleep(0.3)
        assert sdk.ser.sent_lines()[-1] == b"C KA"
        _stop(sdk)

    def test_a_c_ka_already_waiting_for_the_lock_is_dropped_not_written_behind_the_v(self):
        # F9: the thread had passed its quiet check and was waiting for the write lock
        # while the V was written. The flag is now read under the lock, so that C KA
        # sees quiet and writes nothing until the settle ends.
        sdk = _sdk()
        late = []

        def on_write(data):
            if data == b"V\n":
                t = threading.Thread(target=lambda: late.append(sdk._send_keepalive_unless_quiet()))
                t.start()
                late.append(t)
                sdk._last_ver_line = "VER a|a|a b|b|b c-REV3|c-REV3|c-REV3"

        sdk.ser.on_write = on_write
        assert sdk.read_version(timeout=1.0).startswith("VER")
        thread = next(x for x in late if isinstance(x, threading.Thread))
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        lines = sdk.ser.sent_lines()
        assert lines == [b"V"]  # no C KA behind the V
        # the settle is over: a C KA goes out again
        assert sdk._send_keepalive_unless_quiet() is True
        assert sdk.ser.sent_lines() == [b"V", b"C KA"]

    def test_the_quiet_flag_is_set_and_cleared_under_the_write_lock(self):
        sdk = _sdk()
        seen = {}

        def on_write(data):
            # the V write runs under the lock: the lock is held and quiet is already set
            seen["locked"] = sdk._get_write_lock().locked()
            seen["quiet"] = sdk._keepalive_quiet
            sdk._last_ver_line = "VER a|a|a b|b|b c-REV3|c-REV3|c-REV3"

        sdk.ser.on_write = on_write
        sdk.read_version(timeout=1.0)
        assert seen == {"locked": True, "quiet": True}
        assert sdk._keepalive_quiet is False
        assert not sdk._get_write_lock().locked()

    def test_the_keepalive_helper_writes_exactly_c_ka_and_stops_on_a_closed_port(self):
        sdk = _sdk()
        assert sdk._send_keepalive_unless_quiet() is True
        assert sdk.ser.sent_lines() == [b"C KA"]
        sdk._keepalive_quiet = True
        assert sdk._send_keepalive_unless_quiet() is True
        assert sdk.ser.sent_lines() == [b"C KA"]  # quiet: nothing written, thread carries on
        sdk.ser.is_open = False
        assert sdk._send_keepalive_unless_quiet() is False

    def test_read_version_waits_for_ferront_to_settle_after_the_reply(self):
        sdk = _sdk()
        sdk._last_ver_line = None
        sdk.ser.on_write = lambda d: setattr(sdk, "_last_ver_line", "VER a|a|a b|b|b c-REV3|c-REV3|c-REV3")
        t0 = time.monotonic()
        assert sdk.read_version(timeout=1.0).startswith("VER")
        assert time.monotonic() - t0 >= krabby_mcu.VER_SETTLE_S - 0.01
        assert krabby_mcu.VER_SETTLE_S >= 0.15  # FRONT's C cut-short window is 100 ms

    def test_no_reply_means_no_extra_wait_and_the_thread_is_released(self):
        sdk = _sdk()
        t0 = time.monotonic()
        assert sdk.read_version(timeout=0.1) is None
        assert time.monotonic() - t0 < 0.1 + krabby_mcu.VER_SETTLE_S
        assert sdk._keepalive_quiet is False

    def test_the_quiet_flag_is_cleared_when_the_write_fails(self):
        sdk = _sdk()
        sdk.ser.fail_after = 0
        with pytest.raises(OSError):
            sdk.read_version(timeout=0.1)
        assert sdk._keepalive_quiet is False

    def test_quiet_does_not_count_as_a_stall(self, caplog):
        sdk = _sdk(with_reader=True)
        _record_all(sdk)
        assert sdk.start_keepalive(heartbeat_max_age_s=0.2)
        sdk.keepalive_heartbeat()
        sdk._keepalive_quiet = True
        with caplog.at_level(logging.ERROR, logger="KrabbySDK"):
            time.sleep(0.5)  # older than the heartbeat age, but V owns the line
        assert "Keep-alive paused" not in caplog.text
        sdk._keepalive_quiet = False
        _stop(sdk)


class TestBlockingCallsBeatTheHeartbeat:
    def test_query_watchdog_beats_while_it_waits(self):
        sdk = _sdk(with_reader=True)
        sdk.keepalive_heartbeat()
        first = sdk._keepalive_heartbeat_at
        time.sleep(0.05)
        sdk.query_watchdog(timeout=0.2, beat_heartbeat=True)  # nobody answers: it waits the whole time
        assert sdk._keepalive_heartbeat_at > first + 0.15
        _stop(sdk)

    def test_query_watchdog_does_not_beat_unless_asked(self):
        # A worker thread (the GUI's re-check) must not mask a hung Tk loop.
        sdk = _sdk(with_reader=True)
        sdk.keepalive_heartbeat()
        first = sdk._keepalive_heartbeat_at
        time.sleep(0.05)
        sdk.query_watchdog(timeout=0.2)
        assert sdk._keepalive_heartbeat_at == first
        _stop(sdk)

    def test_read_version_beats_while_it_waits(self):
        sdk = _sdk()
        sdk.keepalive_heartbeat()
        first = sdk._keepalive_heartbeat_at
        time.sleep(0.05)
        sdk.read_version(timeout=0.2)
        assert sdk._keepalive_heartbeat_at > first + 0.15


class TestRound2SourceNotes:
    def _src(self):
        src = open(krabby_mcu.__file__, encoding="utf-8").read()
        return " ".join(src.replace("\n#", " ").split())

    def test_t_alone_is_not_a_safe_feed(self):
        src = self._src()
        assert "T ALONE IS NOT A SAFE FEED" in src
        assert "0.641 s" in src and "runs 114016 and 140421" in src
        assert "Every host must run the own-thread keep-alive" in src

    def test_terminal_rules_and_the_c_on_the_table_rule(self):
        src = self._src()
        assert "A terminal must send whole lines (line mode)" in src
        assert "nothing moves from a terminal for more than 0.75 s without a keep-alive" in src
        assert "Never send C unless the robot is on the table" in src
        assert "at the 11-30 stand pose (hips 434) or at 535 a stray C curls a loaded knee" in src

    def test_stop_latency_is_typical_not_a_bound(self):
        src = self._src()
        assert "about 0.9-1.0 s typical" in src and "not a bound" in src
        assert "FRONT's loop pass is the unbounded term" in src
        assert "1.25-1.45 s" in src

    def test_t_law_constants(self):
        src = self._src()
        for phrase in (
            "5 PWM per 10 ms",
            "PWM = error x 1.0, capped at 150",
            "starts at PWM 30 and ramps to at most 59",
            "stop band 4",
            "hold band 8",
            "1 reversal per target",
            "a rest of 0.5 s and a push of 4 edges restores the budget (at most 3 restores per target)",
            "at most 3 small-correction starts",
            "ERR STALL at about 1.00-1.05 s",
            "quiet stop",
            "Item 9 (a correction of an error under 60) is done in the AIR only",
            "run 7: 60-100",
        ):
            assert phrase in src, phrase

    def test_cut_short_b_j_c_lines_and_host1_scope(self):
        src = self._src()
        for cmd in "BJC":
            assert f"ERR {cmd} refused (line cut short): send each line in one write" in src
        assert "nothing starts and nothing stops" in src
        assert 'send V alone' in src
        assert "a knee CURL jog is not, and a FRONT reset clears the mark" in src
        assert "bring the hip home first and do not jog that knee at all" in src
