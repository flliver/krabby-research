"""firmware/SETUP.md and docs/GLOSSARY.md state the fw3 wire contract and the review fixes."""

from pathlib import Path

import pytest

from firmware import krabby_mcu

ROOT = Path(__file__).resolve().parents[3]
SETUP = ROOT / "firmware" / "SETUP.md"
GLOSSARY = ROOT / "docs" / "GLOSSARY.md"


@pytest.fixture(scope="module")
def setup_text():
    if not SETUP.is_file():
        pytest.skip("firmware/SETUP.md is not in this checkout")
    return SETUP.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def glossary_text():
    if not GLOSSARY.is_file():
        pytest.skip("docs/GLOSSARY.md is not in this checkout")
    return GLOSSARY.read_text(encoding="utf-8")


def _bullet(text, prefix):
    lines = [l.strip() for l in text.splitlines() if l.strip().startswith(prefix)]
    assert len(lines) == 1, prefix
    return lines[0]


def _section(text):
    start = text.index("**Host-silence watchdog and keep-alive (fw3)**")
    return text[start : text.index("**Status lines**", start)]


class TestWatchdogSection:
    def test_timeout_and_what_feeds_and_arms_it(self, setup_text):
        sec = _section(setup_text)
        assert f"**Timeout {krabby_mcu.WATCHDOG_TIMEOUT_MS} ms**" in sec
        assert "the alternative is 1000 ms" in sec
        assert "**Calibration is covered** by default (`cal=on`; the compile-time alternative is `cal=exempt`" in sec
        assert "every `T`, `B`, `J` and `H` line and every `C` line (any `C` subcommand, errors included)" in sec
        assert "`V` and unknown letters do not feed it" in sec
        assert "a reached target stays live until `H`, `J`/`B` or a refusal clears it" in sec
        assert "or while a calibration pass runs on that board" in sec

    def test_follower_behaviour(self, setup_text):
        sec = _section(setup_text)
        assert "relays `C KA` and `C WDOG` to both follower links" in sec
        assert "A follower whose leader goes silent (host dead, USB pulled, FRONT reset) trips the same way" in sec

    def test_trip_line_and_effects(self, setup_text):
        sec = _section(setup_text)
        assert (
            "`ERR WDOG <ROLE> no host command for <ms> ms: motors off, homes kept; send H to re-arm`" in sec
        )
        assert "`CAL <ROLE> ABORTED W`" in sec and "`CAL ROBOT FAIL <ROLE>: ABORTED W`" in sec
        assert "sets PWM 0 and EN low on all six of its joints" in sec
        assert "**keeps every home**" in sec

    def test_latch_and_rearm(self, setup_text):
        sec = _section(setup_text)
        assert "`ERR WDOG <ROLE> stopped: T refused, send H`, at most one per second" in sec
        assert "`ERR WDOG <ROLE> stopped: jog refused, send H`; a jog of 0 is accepted" in sec
        assert "leader `CAL ROBOT ERROR watchdog stopped: send H first`" in sec
        assert "follower `CAL <ROLE> ERROR watchdog stopped: send H first`" in sec
        assert "**Re-arm with any `H`**" in sec
        assert "the `H` the leader's robot calibration sends its followers at its START" in sec
        assert "the `H` a leader sends its followers when it boots" in sec
        assert "a follower tripped by a FRONT reset is re-armed by FRONT's boot `H`" in sec

    def test_keepalive_format_period_and_the_250_ms_rule(self, setup_text):
        sec = _section(setup_text)
        assert "exactly `C KA\\n`, one write" in sec
        assert "**Send it at least every 100 ms**" in sec and "from its own thread" in sec
        assert "never let more than **250 ms** pass between any two lines" in sec
        assert "never stops a calibration run (unlike `T`/`B`/`J`/`H`, which abort one)" in sec
        assert (krabby_mcu.KEEPALIVE_COMMAND, krabby_mcu.KEEPALIVE_PERIOD_S, krabby_mcu.KEEPALIVE_MAX_GAP_S) == (
            "C KA", 0.1, 0.25,
        )

    def test_only_after_a_wdog_line(self, setup_text):
        sec = _section(setup_text)
        assert "**Send it only after a `WDOG` line.**" in sec
        assert "hallcal-1125 answers any unknown `C` subcommand with `CAL ROBOT ERROR usage...`" in sec

    def test_detection_line_and_three_replies(self, setup_text):
        sec = _section(setup_text)
        assert (
            "`WDOG <ROLE> on timeout_ms=750 state=<idle|armed|stopped> cal=<on|exempt> fw=<version> pins=REV<n>`"
            in sec
        )
        assert "`WDOG <ROLE> off fw=<version> pins=REV<n>`" in sec
        assert "**three lines: FRONT, LEFT, RIGHT**" in sec
        assert "exactly `C WDOG\\n`" in sec
        assert "No `WDOG` line from a board within about 1 s means that board has no watchdog (old firmware)" in sec
        assert "on an old leader the query itself prints `CAL ROBOT ERROR`" in sec

    def test_stop_latency_per_board(self, setup_text):
        sec = _section(setup_text)
        assert "last host line to motors off: about 0.9-1.0 s typical** (not a bound)" in sec
        assert "= about 0.91 s" in sec
        assert "up to about 0.97 s after the host's last line" in sec
        assert "100 ms Stream timeout" in sec
        assert "**FRONT's loop pass is the unbounded term**" in sec
        assert "stops after about **1.25-1.45 s**" in sec

    def test_v_rule_and_the_one_write_rule(self, setup_text):
        sec = _section(setup_text)
        assert "**Never send `V` while a joint is live or a calibration runs**" in sec
        assert "2 x 300 ms in `readVerLine`" in sec
        assert "`ERR T refused (line cut short): send each line in one write`" in sec
        assert "the command ports' Stream timeout is now **100 ms** (it was 1000 ms)".lower() in sec.lower()

    def test_cut_short_t_holds_every_board(self, setup_text):
        sec = _section(setup_text)
        assert "FRONT also writes a bare `H` to each follower link" in sec
        assert "`HT  <cut payload>`" in sec and "No board ever applies a cut-short `T` as a different target" in sec
        assert "must treat every board as held" in sec
        assert "treat every board as held" in setup_text.split("| `ERR T refused (line cut short)")[1].split("\n")[0].lower().replace("treat every board", "treat every board")
        src = Path(krabby_mcu.__file__).read_text(encoding="utf-8")
        assert "treat EVERY board as held" in src.replace("\n#       ", " ").replace("\n# ", " ")

    def test_operator_lines_table_has_the_new_lines(self, setup_text):
        for row in (
            "| `ERR T refused <names> (hip limit 760)` |",
            "| `ERR T refused <KNEE> (hip <HIP> left out at <x>: jog it home)` / `ERR J refused <KNEE> (hip <HIP> left out at <x>: jog it home)` |",
            "| `WARN T clamped <names> (to its limits)` |",
            "| `ERR FWD LEFT\\|RIGHT: line overflow (>337 B), discarded` |",
            "| `IMU: <LSM6DSO\\|LSM6DS3\\|LSM6DS3TR-C> id 0x<id> at 0x<addr>` / `IMU: unknown id 0x<id> at 0x<addr>, not used` |",
        ):
            assert row in setup_text, row
        assert "`I2C scan: 0x6A <ok\\|-\\|timeout\\|skipped> 0x6B ... 0x3D ... 0x40 ... 0x41 ...`" in setup_text


class TestLegSelectionAndLines:
    def test_c_command_rows(self, setup_text):
        assert "| `C <LEGS> [SEEK\\|SWEEP] [pwm]` |" in setup_text
        assert "for example `C FL,RR SWEEP 150`" in setup_text
        assert "unselected legs never move (no press, nudge or return)" in setup_text
        assert "a SWEEP saves only the selected legs' EEPROM records" in setup_text
        assert "`CAL ROBOT ERROR usage: C [LEGS] [SEEK|SWEEP] [pwm], pwm 110-150, LEGS like FL,RR`" in setup_text
        assert "| `C KA` |" in setup_text and "| `C WDOG` |" in setup_text

    def test_start_done_and_pass_lines(self, setup_text):
        assert "| `CAL ROBOT START pwm=<p> passes=<SEEK\\|SWEEP\\|SEEK,SWEEP> legs=<FL,FR,...>` |" in setup_text
        assert "| `CAL ROBOT DONE passes=<...> legs=<...>` |" in setup_text
        assert "`CAL LEFT PASS SEEK pwm=128 legs=RL`" in setup_text

    def test_knee_and_f2_lines(self, setup_text):
        assert "pwm=<pwm> (nominal <N>)`" in setup_text
        assert "pwm=<pwm> (FL 785)`" not in setup_text
        assert (
            "`CAL <ROLE> FAIL <j> travel <S> edges, outside <lo>-<hi>: stopped before the park, inspect`"
            in setup_text
        )
        assert "(F2, the shipped default)" in setup_text
        assert "(The compile-time alternative, not shipped, is hallcal-1125's `CAL <ROLE> WARN" in setup_text

    def test_follower_result_line_repeat(self, setup_text):
        assert "repeats its pass's result line" in setup_text
        assert "the leader ignores the repeat" in setup_text

    def test_overflow_is_a_relay_loss(self, setup_text):
        assert "during `C` is a relay loss, not a board fault" in setup_text
        assert "log it and carry on during `C` instead of aborting" in setup_text
        assert "135 s silence watchdog still fails a run that really lost one" in setup_text

    def test_stops_versus_reports(self, setup_text):
        assert "`CAL ROBOT DONE|FAIL|ABORTED|ERROR` ends a calibration run" in setup_text
        assert "Every `ERR` line is a stop" in setup_text and "`WARN T clamped ...`" in setup_text


class TestX1AndTheStandLimit:
    def test_both_forms_of_both_limits(self, setup_text):
        assert "760 edges from its curl switch (T above about 0.711 of its 1069-edge range)" in setup_text
        assert "(T 0.524)" in setup_text
        assert "at or below 560 edges (T 0.524)" in setup_text
        assert "X1's 760 edges, T 0.711" in setup_text
        assert krabby_mcu.X1_HIP_LIMIT_EDGES == 760 and krabby_mcu.HIP_STAND_LIMIT_EDGES == 560
        assert round(krabby_mcu.HIP_STAND_LIMIT_FRACTION, 3) == 0.524
        assert round(krabby_mcu.X1_HIP_LIMIT_FRACTION, 3) == 0.711

    def test_hallcal_1125_let_t_reach_1059(self, setup_text):
        assert "hallcal-1125 let `T` reach 1059" in setup_text


class TestHost1Doc:
    def test_operator_rule_8(self, setup_text):
        rule = _bullet(setup_text, "8. **After Hold All")
        assert "press no Neutral and send no `T` until every left-out joint is jogged to its curl end" in rule
        assert "**Hold All does not lift it**" in rule
        assert "the firmware cannot see a hip whose position it does not know" in rule
        assert "(T 0.524)" in rule

    def test_hip_left_out_interlock_bullet(self, setup_text):
        b = _bullet(setup_text, "- **Hip-left-out interlock (fw3, HOST-1), outside calibration.**")
        assert "`ERR T refused <KNEE> (hip <HIP> left out at <x>: jog it home)`" in b
        assert "`ERR J refused <KNEE> (hip <HIP> left out at <x>: jog it home)`" in b
        assert "Hip `T` and hip jogs are not refused: they are the recovery" in b
        assert "A plain `H` outside calibration marks nothing" in b

    def test_the_knee_rule_is_not_presented_as_a_general_interlock(self, setup_text):
        b = _bullet(setup_text, "- **A knee never moves while its hall hip is known to be out past 560 edges.**")
        assert "This is the calibration run's own rule" in b

    def test_rule_5_no_longer_offers_hold_all_as_the_way_to_neutral(self, setup_text):
        rule = _bullet(setup_text, "5. After each power-up run **Curl only**")
        assert "Hold All does not lift the Neutral refusal that follows (rule 8)" in rule
        assert "ESC, which sends `H` and quits" in rule
        assert "never use one to stop a run" in rule


class TestReviewFixes:
    def test_host_3_in_acceptance_and_rule_6(self, setup_text):
        assert "inside 0-560" not in setup_text

    def test_host_7_floor_and_check_by_eye(self, setup_text):
        assert "a hip's `by=stop` END line also prints ` floor=<f>`" in setup_text
        assert setup_text.count("**First check by eye that the hip sits on its curl switch, else jog it there**") == 2

    def test_measurement_bullet_is_restricted_to_knees(self, setup_text):
        b = _bullet(setup_text, "- **Measurement**")
        assert "other legs' **knees only, with the hip curled**" in b
        assert "**never jog a hip full-stroke on a stand**" in b
        assert "PWM 200 only" in b and "10 edges/s" in b

    def test_follower_left_on_old_firmware_check(self, setup_text):
        rule = _bullet(setup_text, "1. **Flash all three boards together**")
        assert "`V` must show `-REV3` on the commit of all three boards" in rule
        assert "`C WDOG` must be answered by a `WDOG` line from each of FRONT, LEFT and RIGHT" in rule
        assert "A follower left on an old build passes the `SENS` gate" in rule
        step0 = _bullet(setup_text, "0. Before step 1")
        assert "-REV3" in step0 and "C WDOG" in step0

    def test_ed_2(self, setup_text):
        assert "**ED-2:** a knee curl into its actuator's extend switch that starts within about 100-150 edges of it ends Still with `open=1` and is homed there; a longer one ends stuck and fails." in setup_text

    def test_f1(self, setup_text):
        assert "crawling at 5 edges/s or less for 3 s" in setup_text and "is Stuck**" in setup_text
        assert "on a switch-end drive the stall wait is 0.6 s" in setup_text
        assert "an edge at least every 0.4 s is never stuck" not in setup_text

    def test_neutral_pose_is_on_the_margin_boundary(self, setup_text):
        assert "**on the 1 in margin boundary**" in setup_text
        assert "inside that limit" not in setup_text

    def test_flashing_the_committed_hex(self, setup_text):
        assert "avrdude -p m2560 -c wiring -P <port> -b 115200 -D -U flash:w:<hex>:i" in setup_text
        assert "firmware/fixround-outputs/<tag>/" in setup_text
        assert "an agent never runs it" in setup_text

    def test_ver_suffix_and_prefix_match(self, setup_text):
        assert " <sha>-REV3|<sha>-REV3|<sha>-REV3`" in setup_text
        assert "**match the commit token by prefix**" in setup_text
        assert "`dev-local-REV3`" in setup_text

    def test_hallcal_1125_record_loads_unchanged(self, setup_text):
        assert "a hallcal-1125 record loads unchanged, and no recalibration is needed" in setup_text

    def test_t_law_change_is_documented_in_the_sdk_source(self):
        src = Path(krabby_mcu.__file__).read_text(encoding="utf-8")
        assert "cuts a joint's PWM at once" in src.replace("\n# ", " ")


class TestGlossary:
    @pytest.mark.parametrize(
        "term",
        [
            "| **Keep-alive** |",
            "| **Watchdog (host-silence)** |",
            "| **Leg selection (`LEGS`)** |",
            "| **Pin revision (`-REV3`)** |",
            "| **X1 (hip T envelope)** |",
            "| **Hip-left-out interlock** |",
        ],
    )
    def test_new_terms(self, glossary_text, term):
        assert term in glossary_text

    def test_keepalive_entry(self, glossary_text):
        row = _bullet(glossary_text, "| **Keep-alive**")
        assert "exactly `C KA\\n`" in row and "100 ms" in row and "250 ms" in row
        assert "only after a `WDOG` line" in row

    def test_watchdog_entry(self, glossary_text):
        row = _bullet(glossary_text, "| **Watchdog (host-silence)**")
        assert "750 ms" in row and "ABORTED W" in row and "Latched until an `H`" in row
        assert "WDOG <ROLE> on timeout_ms=750 state=<idle\\|armed\\|stopped> cal=<on\\|exempt> fw=<version> pins=REV<n>" in row

    def test_table_rows_keep_three_cells(self, glossary_text):
        for line in glossary_text.splitlines():
            if line.startswith("| **"):
                # unescaped pipes outside the three-cell structure would add cells
                assert line.replace("\\|", "").count(" | ") == 2, line[:60]

    def test_the_hip_out_rule_is_not_stated_as_a_general_interlock(self, glossary_text):
        assert "During a run a knee never moves while its hall hip is known to be out past 560 counts" in glossary_text
        assert "during a run a knee never moves while its hip is known" in glossary_text
