"""fw3 review round 2: SETUP.md and GLOSSARY.md state the terminal rules, the fw3 T law,
the cut-short lines, the host gating and the host rules the host review asked for."""

from pathlib import Path

import pytest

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


def _watchdog(text):
    start = text.index("**Host-silence watchdog and keep-alive (fw3)**")
    return text[start : text.index("**Status lines**", start)]


class TestTerminalRules:
    def test_a_terminal_must_send_whole_lines(self, setup_text):
        b = _bullet(setup_text, "- A serial terminal on the leader's USB port")
        assert "**A terminal must send whole lines** (line mode" in b
        assert "a line whose characters arrive 100 ms or more apart is cut short" in b
        assert "Typing `C WDOG` key by key therefore no longer starts a full-robot calibration" in b
        assert "such a terminal still cannot drive anything" in b

    def test_nothing_moves_from_a_terminal_without_a_keepalive(self, setup_text):
        b = _bullet(setup_text, "- A serial terminal on the leader's USB port")
        assert "**Nothing moves from a terminal for more than 0.75 s without a keep-alive**" in b
        assert "`C KA` every 250 ms or less" in b
        assert "python -m firmware.scripts.single_joint_t" in b

    @pytest.mark.parametrize(
        "prefix",
        ["| `C` |", "| `C <pwm>` |", "| `C SEEK [pwm]` |", "| `C SWEEP [pwm]` |", "| `C <LEGS> [SEEK\\|SWEEP] [pwm]` |"],
    )
    def test_every_terminal_c_row_says_it_needs_c_ka(self, setup_text, prefix):
        rows = [l for l in setup_text.splitlines() if l.startswith(prefix)]
        assert len(rows) == 1, prefix
        assert "`C KA` every 250 ms or less" in rows[0]

    def test_the_c_ka_row_is_what_a_terminal_c_needs(self, setup_text):
        row = _bullet(setup_text, "| `C KA` |")
        assert "it is what a terminal `C` needs" in row and "whenever a joint is live" in row

    def test_rule_9_never_send_c_unless_the_robot_is_on_the_table(self, setup_text):
        rule = _bullet(setup_text, "9. **Never send `C` unless the robot is on the table")
        assert "refuses a knee move only when a hip is *known* to be out past 560 edges" in rule
        assert "at the 11-30 stand pose (hips 434) or at 535" in rule
        assert "curls a loaded knee, as on hallcal-1125" in rule


class TestKeepAliveIsNeededWheneverAJointIsLive:
    def test_t_alone_is_not_a_safe_feed(self, setup_text):
        sec = _watchdog(setup_text)
        b = _bullet(sec, "- **A `T` stream alone is not a safe feed.**")
        assert "reach **0.641 s** (runs 114016 and 140421), not the 0.41 s earlier assumed" in b
        assert "(0.36 + 0.36, or 0.41 + 0.33) would pass 0.75 s" in b
        assert "**Every host must run the own-thread `C KA` whenever a joint is live" in b
        assert "not only during `C`" in b

    def test_the_old_margin_claim_is_gone(self, setup_text):
        assert "worst measured batch gap 0.41 s + the 0.1 s period" not in setup_text

    def test_the_sdk_paragraph_says_so_too(self, setup_text):
        assert "must run the keep-alive from their own thread **whenever a joint is live, not only during `C`**" in setup_text
        assert "`start_keepalive_if_watchdog(tries=3)`" in setup_text


class TestTLawConstants:
    def _law(self, setup_text):
        return _bullet(setup_text, "- Encoder `T` is capped at PWM 150")

    def test_the_old_paragraphs_are_gone(self, setup_text):
        assert "within about 20 edges" not in setup_text
        assert "12-edge deadband" not in setup_text
        assert "Driven at PWM 20-59" not in setup_text
        assert "a small error commands PWM 20-59" not in setup_text

    def test_fw3_constants(self, setup_text):
        law = self._law(setup_text)
        for phrase in (
            "**5 PWM per 10 ms** (0 to 150 in 0.3 s",
            "**PWM = error x 1.0, capped at 150**",
            "(an error under 60) starts at **PWM 30** and ramps to at most **59**",
            "from an error of 8 (or 4 right after the target moved by 8 or more)",
            "**stop band is 4**",
            "**hold band is 8**",
            "**1 reversal per target**",
            "**rest of 0.5 s and a push of 4 edges** restores that budget, **at most 3 restores** per target",
            "**at most 3 small-correction starts**",
            "until the target moves by 8 edges or more",
            "which stops a spring-back buzz",
            "**`ERR STALL <name>` at about 1.00-1.05 s**",
            "**quiet stop at 3 s**",
        ):
            assert phrase in law, phrase

    def test_item_9_is_done_in_the_air_only(self, setup_text):
        law = self._law(setup_text)
        assert "**Item 9 (correcting a small error) is done in the air only.**" in law
        assert "(run 7: 60-100) is **not corrected**" in law
        assert "driven at PWM 59 for 3 s and the quiet stop then clears its target with no line" in law

    def test_err_stall_row(self, setup_text):
        row = _bullet(setup_text, "| `ERR STALL <name>` |")
        assert "about 1.00-1.05 s" in row and "PWM 59 or less, 3 s" in row


class TestCutShortLines:
    def test_one_write_bullet_covers_b_j_and_c(self, setup_text):
        b = _bullet(_watchdog(setup_text), "- **One write per line.**")
        for cmd in "BJC":
            assert f"`ERR {cmd} refused (line cut short): send each line in one write`" in b
        assert "For a cut `T`, `B` or `J` the board stops all six of its joints and FRONT holds LEFT and RIGHT" in b
        assert "For a cut `C` **nothing starts and nothing stops** (a running calibration continues)" in b
        assert "is not a `CAL ROBOT` line, so it never ends a host's calibration wait, but it starts with `ERR`" in b
        assert "a `V` sent in the same batch just before a `C` makes that `C` look cut: send `V` alone" in b
        assert "dispatched 100 ms or more after its last loop work" in b
        assert "a `T` cut before its first complete name/value pair" in b

    def test_operator_lines_table_rows(self, setup_text):
        assert "| `ERR B refused (line cut short): send each line in one write` / `ERR J refused (line cut short): send each line in one write` |" in setup_text
        assert "| `ERR C refused (line cut short): send each line in one write` |" in setup_text
        assert "(or that was cut before its first complete name/value pair)" in setup_text

    def test_the_stops_versus_reports_paragraph_mentions_the_cut_c(self, setup_text):
        assert "`ERR C refused (line cut short)` starts with `ERR` (hosts abort) but is not a `CAL ROBOT` line" in setup_text


class TestStopLatencyWording:
    def test_typical_not_a_bound_and_the_hung_host_case(self, setup_text):
        b = _bullet(_watchdog(setup_text), "- **Stop latency")
        assert "about 0.9-1.0 s typical** (not a bound)" in b
        assert "**FRONT's loop pass is the unbounded term**" in b
        assert "the follower sum is 0.92 s" in b
        assert "stops after about **1.25-1.45 s**" in b
        assert "heartbeat-gated keep-alive" in b

    def test_glossary_matches(self, glossary_text):
        row = _bullet(glossary_text, "| **Watchdog (host-silence)**")
        assert "about 0.9-1.0 s typical" in row and "unbounded term" in row and "1.25-1.45 s" in row
        assert "Worst-case stop latency" not in row


class TestHost1ScopeAndRecovery:
    def test_scope_sentence_in_the_interlock_bullet(self, setup_text):
        b = _bullet(setup_text, "- **Hip-left-out interlock (fw3, HOST-1), outside calibration.**")
        assert "a knee `T` and a knee **uncurl** jog are refused, but a knee **curl** jog is not" in b
        assert "a FRONT reset (opening the port resets FRONT) clears the mark" in b
        assert "bring the hip home first, and do not jog that knee at all" in b

    def test_glossary_scope(self, glossary_text):
        row = _bullet(glossary_text, "| **Hip-left-out interlock**")
        assert "knee curl jogs are not, and a FRONT reset clears the mark" in row
        assert "bring the hip home first and do not jog that knee at all" in row


class TestHostGatingDocs:
    def test_menu_bullet(self, setup_text):
        b = _bullet(setup_text, "- Keyboard menu (`python -m firmware`): press `9`")
        assert "ESC **always** sends `H`, run or no run, and quits the menu" in b
        assert "SPACE sends `H` without quitting" in b and "`K` re-checks the watchdog" in b
        assert "`H` is a jog key, so the hold key is SPACE" in b
        assert "three tries" in b and "`python -m firmware --allow-version-mismatch` overrides that on purpose" in b
        assert "`9`, `0` and every nonzero jog are refused with a note" in b
        assert "waits 0.3 s after it sends `C`" in b and "false `Keep-alive paused` error" in b

    def test_gui_bullet(self, setup_text):
        b = _bullet(setup_text, "- Joint GUI: the **Calibrate** button")
        assert "again on **Hold All** and from the **Re-check watchdog** button" in b
        assert "is never left green" in b
        assert "Calibrate, Neutral and every nonzero jog are refused with a note" in b
        assert "ask for confirmation (a dialog, default No) unless all three boards report the same version and `-REV3`" in b

    def test_host_gating_bullet(self, setup_text):
        b = _bullet(_watchdog(setup_text), "- **Host gating (GUI and menu).**")
        assert "up to three times at connect" in b
        assert "**refuse Calibrate, Neutral and every nonzero jog**" in b
        assert "**block Calibrate and Neutral unless all three boards report the same version and `-REV3`**" in b
        assert "the menu takes `--allow-version-mismatch`" in b

    def test_recover_from_a_trip(self, setup_text):
        b = _bullet(_watchdog(setup_text), "- **Recover from a trip:**")
        assert "SPACE in the menu (ESC also sends `H`, but quits)" in b

    def test_rule_5_names_the_hold_key(self, setup_text):
        rule = _bullet(setup_text, "5. After each power-up run **Curl only**")
        assert "SPACE, which sends `H` and stays" in rule
        assert "ESC, which sends `H` and quits" in rule

    def test_step_0_blocks_other_version_sets(self, setup_text):
        step0 = _bullet(setup_text, "0. Before step 1")
        assert "The GUI and the menu block Calibrate and Neutral on any other set" in step0


class TestAcceptanceStep5:
    def _step(self, setup_text):
        return _bullet(setup_text, "5. `T` to one joint, near its curl end")

    def test_it_no_longer_uses_a_terminal(self, setup_text):
        step = self._step(setup_text)
        assert "use a serial terminal on FRONT's USB port" not in step
        assert "Then send `T FLHL 0.1`" not in step
        assert "a serial terminal cannot do this step" in step
        assert "aborts at 0.76 s" in step

    def test_it_names_the_script_and_the_command(self, setup_text):
        step = self._step(setup_text)
        assert "`firmware/scripts/single_joint_t.py`" in step
        assert "python -m firmware.scripts.single_joint_t --on-table --seek FLHL=0.1 FLHL=0.03 FLKL=0.9 FLKL=1" in step
        assert "starts the heartbeat-gated keep-alive, beats it from its own wait loops" in step
        assert "sends `H` at the end and on Ctrl-C" in step

    def test_it_states_the_new_law_in_its_expectations(self, setup_text):
        step = self._step(setup_text)
        assert "final error under 8 edges" in step
        assert "the stop band of 4" in step
        assert "item 9 is done in the air only" in step
        assert "silent quiet stop at 3 s" in step

    def test_the_script_exists_and_is_importable(self):
        script = ROOT / "firmware" / "scripts" / "single_joint_t.py"
        assert script.is_file()
        pytest.importorskip("serial")
        from firmware.scripts import single_joint_t

        assert callable(single_joint_t.main)


class TestGlossaryRows:
    @pytest.mark.parametrize("term", ["| **T law (fw3)** |", "| **Line cut short** |"])
    def test_new_rows(self, glossary_text, term):
        assert term in glossary_text

    def test_t_law_row(self, glossary_text):
        row = _bullet(glossary_text, "| **T law (fw3)**")
        for phrase in (
            "5 PWM per 10 ms",
            "PWM = error x 1.0, capped at 150",
            "starts at PWM 30 and ramps to at most 59",
            "Stop band 4",
            "hold band 8",
            "1 reversal per target",
            "a rest of 0.5 s with a push of 4 edges restores that budget (at most 3 restores)",
            "at most 3 small-correction starts",
            "about 1.00-1.05 s",
            "the quiet stop at 3 s",
            "Item 9 is done in the air only",
        ):
            assert phrase in row, phrase

    def test_line_cut_short_row(self, glossary_text):
        row = _bullet(glossary_text, "| **Line cut short**")
        assert "`T`, `B`, `J` and `C` are all refused whole" in row
        assert "a cut `C` starts nothing and stops nothing" in row
        assert "send `V` alone" in row

    def test_keepalive_row(self, glossary_text):
        row = _bullet(glossary_text, "| **Keep-alive**")
        assert "A `T` stream alone is not a safe feed" in row and "0.641 s" in row
        assert "whenever a joint is live, not only during `C`" in row
        assert "nothing moves from a terminal for more than 0.75 s without a keep-alive" in row

    def test_cal_row_has_the_c_rule(self, glossary_text):
        row = _bullet(glossary_text, "| **CAL**")
        assert "never send `C` unless the robot is on the table" in row
        assert "hips 434" in row

    def test_watchdog_row_mentions_the_host_gates(self, glossary_text):
        row = _bullet(glossary_text, "| **Watchdog (host-silence)**")
        assert "re-check the watchdog (three tries) on Hold All (menu: SPACE)" in row
        assert "refuse Calibrate, Neutral and nonzero jogs" in row
