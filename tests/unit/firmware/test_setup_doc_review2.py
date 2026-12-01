"""Round-2 review fixes in the docs: the cut-B refusal, the small-error refill, the C
refusals (first loop pass, OLED, PWR_SENSE), the long-knee park, the quiet-stop latch band,
the commit check of the version gate and the single_joint_t gates."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SETUP = ROOT / "firmware" / "SETUP.md"
GLOSSARY = ROOT / "docs" / "GLOSSARY.md"
MCU = ROOT / "firmware" / "krabby_mcu.py"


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


@pytest.fixture(scope="module")
def mcu_src():
    # comment markers removed so a phrase wrapped over several comment lines still matches
    text = MCU.read_text(encoding="utf-8")
    return " ".join(re.sub(r"^\s*#", " ", text, flags=re.M).split())


def _line(text, prefix):
    lines = [l.strip() for l in text.splitlines() if l.strip().startswith(prefix)]
    assert len(lines) == 1, prefix
    return lines[0]


def _flat(text):
    return " ".join(text.split())


class TestCutB:
    def test_setup_states_the_end_of_pass_refusal_and_the_h_line(self, setup_text):
        b = _flat(_line(setup_text, "- **One write per line.**"))
        assert "before its first complete name/pwm pair" in b
        assert "the stop `B FLKL` with its ` 0` arriving late" in b
        assert "refused **at the end of that loop pass**" in b
        assert "sends LEFT and RIGHT an `H` line (not the bare-`H` prefix, since the line has already been forwarded)" in b
        assert "prints `ERR B refused (line cut short): send each line in one write`" in b
        # not more than that: held at the end of the pass, not at once
        assert "not at once" in b

    def test_the_error_table_row_names_it(self, setup_text):
        row = _flat(_line(setup_text, "| `ERR B refused (line cut short)"))
        assert "refused at the end of that loop pass" in row and "sends LEFT and RIGHT an `H` line" in row

    def test_glossary_and_source_notes(self, glossary_text, mcu_src):
        row = _flat(_line(glossary_text, "| **Line cut short**"))
        assert "refused at the end of that loop pass" in row
        assert "sends LEFT and RIGHT an `H` line, not the bare-`H` prefix" in row
        assert "BEFORE ITS FIRST COMPLETE name/pwm pair" in mcu_src
        assert "refused at the end of that loop pass instead" in mcu_src


class TestCRefusals:
    def test_setup(self, setup_text):
        b = _flat(_line(setup_text, "- **One write per line.**"))
        assert "**first loop pass after boot**" in b and "**wait for the boot lines before sending `C`**" in b
        assert "the OLED write is now stamped like the other loop work" in b
        assert "A `C PWR_SENSE ...` line cut short is **not** refused: it is applied truncated" in b
        assert "send it whole" in b
        row = _flat(_line(setup_text, "| `C PWR_SENSE ...`"))
        assert "cut short is **not** refused" in row and "applies it truncated" in row
        assert "first loop pass after boot" in _flat(_line(setup_text, "| `ERR C refused (line cut short)"))

    def test_glossary_and_source(self, glossary_text, mcu_src):
        row = _flat(_line(glossary_text, "| **Line cut short**"))
        assert "first loop pass after boot" in row and "wait for the boot lines" in row
        assert "the OLED write is stamped too" in row
        assert "A cut `C PWR_SENSE ...` line is not refused: it is applied truncated (bench-only)" in row
        assert "wait for the boot lines before sending C" in mcu_src
        assert 'A "C PWR_SENSE ..." line cut short is NOT refused' in mcu_src


class TestSmallErrorRefill:
    def test_setup(self, setup_text):
        law = _flat(_line(setup_text, "- Encoder `T` is capped at PWM 150"))
        assert "`ACTUATOR_ENC_CORRECTION_REFILL_MS` = 2000" in law
        assert "regains **one start every 2 s**" in law
        assert "corrected again, at most once per 2 s" in law
        assert "at most one short drive every 2 s instead of buzzing at 2-3 Hz" in law
        assert "The hold still prints no line." in law
        assert "**A host re-arms the full budget by moving the target by 8 or more edges.**" in law
        # the old pins stay
        assert "**at most 3 small-correction starts**" in law and "which stops a spring-back buzz" in law

    def test_glossary_and_source(self, glossary_text, mcu_src):
        row = _flat(_line(glossary_text, "| **T law (fw3)**"))
        assert "one start every 2 s" in row and "`ACTUATOR_ENC_CORRECTION_REFILL_MS` = 2000" in row
        assert "2-3 Hz" in row
        assert "regains ONE start every 2 s" in mcu_src
        assert "A host re-arms the full budget by moving the target by 8 or more edges" in mcu_src


class TestParkAndLatch:
    def test_long_knee_park(self, setup_text):
        step = _flat(_line(setup_text, "5. **knee park**"))
        assert "`<switch> + 521`" in step
        assert "for a knee travel S above 817 the park is `S − 296` from the switch" in step
        assert "at most 304 edges out of the knee's home" in step
        row = _flat(_line(setup_text, "| `CAL <ROLE> KNEE <knee> home="))
        assert "`<switch> + (S − 296)` for a travel S above 817" in row and "304 edges out of its home" in row
        park = _flat(_line(setup_text, "| `CAL <ROLE> PARK <knee>"))
        assert "`S − 296` from the switch" in park and "at most 304 edges out of its home" in park

    def test_latch_band_is_the_hall_hold_band(self, setup_text):
        law = _flat(_line(setup_text, "- Encoder `T` is capped at PWM 150"))
        assert "within 12 edges" not in law
        assert "(for a Hall joint that deadband is the hold band, 8 edges: `ACTUATOR_ENC_ERR_DEADBAND_EDGES`, so a target within 7 edges;" in law
        assert "a pot joint keeps its own deadband, the sketch's `PWM_ERROR_DEADBAND` of 10 counts)" in law

    def test_the_code_says_the_same(self):
        header = ROOT / "firmware" / "arduino" / "actuator_manager.h"
        sketch = ROOT / "firmware" / "arduino" / "arduino.ino"
        constants = ROOT / "firmware" / "arduino" / "src" / "actuator" / "actuator_constants.h"
        if not (header.is_file() and sketch.is_file() and constants.is_file()):
            pytest.skip("firmware sources are not in this checkout")
        h = header.read_text(encoding="utf-8")
        assert "labs(target - (long)stallLatchTarget) < deadband" in h
        assert "sensor == JointSensor::Hall ? ACTUATOR_ENC_ERR_DEADBAND_EDGES" in h
        assert "ACTUATOR_ENC_ERR_DEADBAND_EDGES = 8;" in constants.read_text(encoding="utf-8")
        assert "10, // PWM_ERROR_DEADBAND" in sketch.read_text(encoding="utf-8")


class TestVersionGateDocs:
    def test_setup_names_the_commit_check(self, setup_text):
        b = _flat(_line(setup_text, "- **Host gating (GUI and menu).**"))
        assert "**block Calibrate and Neutral unless all three boards report the same version and `-REV3`**" in b
        assert "commit tokens (without their `-REVn` suffix) must be identical on FRONT, LEFT and RIGHT" in b
        assert "reuse the version tag `hallcal-1130` with a different commit" in b

    def test_single_joint_t_step(self, setup_text):
        step = _flat(_line(setup_text, "5. `T` to one joint, near its curl end"))
        assert "refuses to move unless all three boards report the watchdog on" in step
        assert "`--allow-old-firmware`" in step and "`--allow-version-mismatch`" in step
        assert "exits nonzero when any `ERR` line arrived during the run" in step
