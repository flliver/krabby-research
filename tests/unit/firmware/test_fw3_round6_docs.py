"""fw3 round 6 docs (HOST_REVIEW_5.md items 13 and 14, plus the SETUP text for this round's
code changes): SETUP.md, krabby_mcu.py's policy comment and DECISIONS.md section D10.

Every pin below is a sentence that has to stay in the docs. ``PINS`` is the table of them,
so a mutation run can remove each one in turn from a copy of the docs. Point the test at
the copy with ``FW3_ROUND6_DOCS_DIR`` (a directory holding ``SETUP.md``, ``DECISIONS.md``
and, if wanted, ``krabby_mcu.py``); without it the repository's own files are read. No
serial port is opened."""

import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REPO_FILES = {
    "SETUP.md": ROOT / "firmware" / "SETUP.md",
    "DECISIONS.md": ROOT / "firmware" / "fixround-outputs" / "hallcal-1130" / "DECISIONS.md",
    "krabby_mcu.py": ROOT / "firmware" / "krabby_mcu.py",
}


def _flat(text):
    return " ".join(text.split())


def _read(name):
    override = os.environ.get("FW3_ROUND6_DOCS_DIR")
    path = Path(override) / name if override and (Path(override) / name).exists() else REPO_FILES[name]
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def setup_text():
    return _read("SETUP.md")


@pytest.fixture(scope="module")
def flat_setup(setup_text):
    return _flat(setup_text)


def _comment_text(source):
    """krabby_mcu.py's comment lines with the leading ``#`` dropped, whitespace flattened."""
    return _flat(re.sub(r"^[ \t]*#", "", source, flags=re.M))


def _d10(decisions):
    start = decisions.index("### D10. Relay overflow during C")
    return _flat(decisions[start : decisions.index("### D11.", start)])


def _step(setup_text, label):
    lines = [ln.strip() for ln in setup_text.splitlines() if ln.strip().startswith(label)]
    assert len(lines) == 1, label
    return _flat(lines[0])


# (file, region, sentence, what it is). Region "all" is the flattened file; "d10" is D10;
# "comment" is krabby_mcu.py's comments.
PINS = [
    # item 13: H1
    ("SETUP.md", "all", "avrdude -p m2560 -c wiring -P <port> -b 117647 -D -V -U flash:w:<hex>:i", "H1 LEFT line"),
    ("SETUP.md", "all", "avrdude's own verify fails on LEFT every time; this is the laptop's measurement and was not checked on the host", "H1 laptop measurement"),
    ("SETUP.md", "all", "compared the flash with the hex in a separate read-back (a pyserial byte-verify: 85,024 bytes, 0 mismatches", "H1 read-back compare"),
    ("SETUP.md", "all", "`make flash-remote` (`firmware/Makefile`: `-b 115200`, avrdude's own verify) is not for LEFT", "H1 flash-remote"),
    # item 13: H4 (acceptance step 5a)
    ("SETUP.md", "step5a", "`ERR WDOG <ROLE> no host command ...`", "H4 trip line"),
    ("SETUP.md", "step5a", "`ERR WDOG FRONT stopped: T refused, send H`", "H4 probe T refused by FRONT"),
    ("SETUP.md", "step5a", "so the refusal names FRONT, not `<ROLE>` (by code reading, not run)", "H4 N-1 note"),
    ("SETUP.md", "step5a", "`ERR WDOG FRONT stopped: follower watchdog`, in either order (F4)", "H4 follower line, F4"),
    ("SETUP.md", "step5a", "for a FRONT knee, FRONT's trip line only", "H4 FRONT knee"),
    ("SETUP.md", "step5a", "`C WDOG` afterwards shows `state=stopped` on FRONT only (N-1)", "H4 C WDOG state"),
    ("SETUP.md", "step5a", "The laptop's tool has a check mode for this step; no tool in this repo does", "H4 no in-tree tool"),
    # item 13: H12, H13
    ("SETUP.md", "all", "on Windows it reads keys with `msvcrt` instead", "H12 msvcrt"),
    ("SETUP.md", "all", "a hall hip record older than hallcal-1125 is rejected at boot", "H12 record older than 1125"),
    ("SETUP.md", "all", "a hallcal-1125 record loads unchanged", "H12 1125 record loads"),
    ("SETUP.md", "all", "step 4's full calibration still runs, for its KNEE travel and JOINT checks", "H12 step 4 still runs"),
    ("SETUP.md", "all", "There is no `--port`: the parser also has `--virtual`, `--baud` and `--debug`", "H12 GUI parser"),
    ("SETUP.md", "all", "**The bench harness is Linux-only and cannot run on the Windows laptop:** it uses `sudo` (`bench/krabby_bench/_harness.py:205`) and `/dev/tty*` device paths (`:316`). Its `hallcal_refuse_flash` refusal was reviewed, not run on boards.", "H13 sentence"),
    # item 14: N-1, F4, F6, F1/N-3, F10
    ("SETUP.md", "all", "a following `C WDOG` shows `state=stopped` on FRONT and `state=idle` on LEFT and RIGHT: read FRONT's state, or always send `H`", "N-1"),
    ("SETUP.md", "all", "**Do not expect one trip line per board (F4).**", "F4 heading"),
    ("SETUP.md", "all", "Treat any `ERR WDOG` line as robot stopped and send `H`.", "F4 rule"),
    ("SETUP.md", "all", "It does not repeat after a host `H`, because FRONT sends that follower two", "F6 host H"),
    ("SETUP.md", "all", "the host's cross-check refutes that on the normal path, only an `H` lost on the UART allows it, and these docs follow the cross-check", "F6 NOTE"),
    ("SETUP.md", "all", "**home = raw + min + pos·(max − min)**", "F1 home formula"),
    ("SETUP.md", "all", "For a hip that is `raw + 1069·pos`; for a knee, `raw − S·(1 − pos)`", "F1 hip and knee"),
    ("SETUP.md", "all", "Expect an error of ±1 edge while the joint moves, and for a hip at rest too", "F1 plus or minus 1"),
    ("SETUP.md", "all", "With no stored stroke `pos` is NaN and the formula gives nothing", "F1 NaN"),
    ("SETUP.md", "all", "Take `S` from the `KNEE` travel line, from `−min` in the `JOINT` line, or from two frames", "N-3 S sources"),
    ("SETUP.md", "all", "A `HOME` line can legitimately be absent", "HOME can be absent"),
    ("SETUP.md", "item13", "starts the sketch only about **9 s after the last byte**; these figures were computed from the shipped bootloader hex, not measured", "F10 9 s"),
    ("SETUP.md", "item13", "**write nothing automatic while FRONT is silent**", "F10 write nothing"),
    ("SETUP.md", "item13", "the followers trip (they hear nothing from their leader), and FRONT's boot `H` re-arms them (`firmware/arduino/arduino.ino:655-660`)", "F10 followers trip"),
    # item 14: krabby_mcu.py's policy comment
    ("krabby_mcu.py", "comment", "After a trip only FRONT stays latched (N-1)", "policy N-1"),
    ("krabby_mcu.py", "comment", "state=stopped on FRONT and state=idle on LEFT and RIGHT", "policy state=idle"),
    ("krabby_mcu.py", "comment", "There is no \"one trip line per board\" (F4)", "policy F4"),
    ("krabby_mcu.py", "comment", "F6: a follower's \"CAL <ROLE> ABORTED <cause>\" repeats about 1 s later when exactly one H reached it", "policy F6"),
    ("krabby_mcu.py", "comment", "home = raw + min + pos*(max - min)", "policy home formula"),
    ("krabby_mcu.py", "comment", "starts the sketch only about 9 s after the last one (computed from the shipped hex, not measured; F10)", "policy F10"),
    ("krabby_mcu.py", "comment", "SETUP.md's list (13 items)", "policy checklist length"),
    # item 14: D10
    ("DECISIONS.md", "d10", "`HOME`, both `WARN` home-moved lines", "D10 names HOME"),
    ("DECISIONS.md", "d10", "the `C WDOG` reply, the `ERR WDOG` trip line", "D10 names the C WDOG reply"),
    ("DECISIONS.md", "d10", "**Printed at once, outside the status window (LL-5).** The `C WDOG` reply, the follower trip line, `SENSOR`, `PASS` with its first `MOVE`, and the abort lines.", "D10 LL-5 list"),
    ("DECISIONS.md", "d10", "`HOME` lost about 0.22 per full `C`; the `WDOG` reply 3 % (74 B) to 5 % (90 B) with the IMU; the quiet-stop line about 6 % with the IMU", "D10 laptop's rates"),
    ("DECISIONS.md", "d10", "quoted as its own and not re-fitted on the host", "D10 rates are the laptop's"),
    ("DECISIONS.md", "d10", "N-2's caveat for the ring", "D10 N-2"),
    # C.1 to C.10: SETUP text for this round's code
    ("SETUP.md", "all", "the SDK's next write of any kind starts with `~\\n` in the same single `write`, no sooner than 150 ms after the torn write returned", "C.1 resync"),
    ("SETUP.md", "all", "`ERR HOST unrequested calibration, H sent (...)`", "C.2 notice"),
    ("SETUP.md", "all", "Result lines (`PASS_DONE`, `FAIL`, `ABORTED`, `ERROR`, `BUSY`) never trigger it", "C.2 result lines"),
    ("SETUP.md", "all", "makes the SDK send `~\\nH\\n` (again after 1 s if the run goes on)", "C.2 auto hold"),
    ("SETUP.md", "all", "Calibrate and Neutral are refused, a jog is sent, aborts the run and arms the hip check", "C.2 GUI live run"),
    ("SETUP.md", "all", "then nothing until a FRONT (or lone-board `UNKWN`) telemetry frame has arrived that was received after those 5 s, for at most 18 s", "C.3 connect"),
    ("SETUP.md", "all", "the boot lines and the `--- SYNC ---` banner do not count", "C.3 banner"),
    ("SETUP.md", "all", "With no frame by then it sends nothing, stops the reader, closes the port, sets `last_error` and returns False", "C.3 no frame"),
    ("SETUP.md", "all", "While FRONT's last frame is more than 0.7 s old", "C.3 frame age"),
    ("SETUP.md", "all", "**Hold All, SPACE and ESC still send `H`**, with a note that it restarts a reset FRONT's 9 s bootloader wait", "C.3 operator H"),
    ("SETUP.md", "all", "A held button re-sends its `J<joint> <pwm>` every 100 ms", "C.4 resend"),
    ("SETUP.md", "all", "sends `J<joint> 0` and the same zero again 150 ms later", "C.4 repeat zero"),
    # Round 7, item 1: round 6's sentence ("and a silent FRONT end the hold with nothing
    # sent") was the host's spec error; only an H ends the hold silently.
    ("SETUP.md", "all", "Hold All (or the SDK's automatic hold of an unrequested calibration) ends the hold with nothing sent, since an `H` stops every joint", "C.4 holds end"),
    ("SETUP.md", "all", "A `CAL ROBOT ERROR` after the run's `START` is not its end (round 6, item 7)", "C.5 ERROR after START"),
    ("SETUP.md", "all", "refuse a knee `T` or a knee uncurl jog (the jog sign opposite to the knee's curl sign) while that leg's hall hip reads more than 560 edges", "C.6 knee guard"),
    ("SETUP.md", "all", "a hip with no position does not block this guard", "C.6 no position"),
    ("SETUP.md", "all", "Neutral is refused whole while any hall hip reads past 560 edges, armed or not", "C.6 Neutral"),
    ("SETUP.md", "all", "switch the console's QuickEdit mode off when they start", "C.7 QuickEdit"),
    ("SETUP.md", "all", "The `Error: <message>` status of a failed write clears on the next whole write or when the keep-alive restarts", "C.8 error clears"),
    ("SETUP.md", "all", "Hold All's re-check clears the last `ERR`/`WARN` notice when it is answered and no board reports `stopped`", "C.8 notice clears"),
    ("SETUP.md", "all", "the GUI Calibrate dialog's speed defaults to 150", "C.9 GUI default"),
    ("SETUP.md", "all", "`--seek` sends `C SEEK 150` first (`--pwm` changes the speed; the firmware's own default stays 128)", "C.9 single_joint_t"),
    ("SETUP.md", "all", "menu key `9` still sends a bare `C`, which runs at 128", "C.9 key 9"),
    ("SETUP.md", "all", "a tolerated relay loss (an `ERR FWD ... overflow` line during `C SEEK`, before the first target) is printed as its own count and leaves the exit status 0, while any other `ERR` line, or a relay loss after the first target, still gives 1", "C.10 exit status"),
]


def _region(name, region, setup_text):
    if name == "SETUP.md":
        if region == "all":
            return _flat(setup_text)
        if region == "step5a":
            return _step(setup_text, "5a. ")
        if region == "item13":
            return _step(setup_text, "13. **A reset FRONT")
    if name == "DECISIONS.md" and region == "d10":
        return _d10(_read("DECISIONS.md"))
    if name == "krabby_mcu.py" and region == "comment":
        return _comment_text(_read("krabby_mcu.py"))
    raise AssertionError((name, region))


@pytest.mark.parametrize("name,region,sentence,what", PINS, ids=[p[3] for p in PINS])
def test_the_sentence_is_in_the_docs(setup_text, name, region, sentence, what):
    assert sentence in _region(name, region, setup_text), what


class TestStructure:
    def test_the_gui_line_names_device_not_port(self, setup_text):
        lines = [ln for ln in setup_text.splitlines() if ln.startswith("# optional: python -m firmware.gui")]
        assert len(lines) == 1
        assert "--device" in lines[0] and "--port" not in lines[0]

    def test_the_left_line_has_the_baud_and_no_verify(self, setup_text):
        lines = [ln for ln in setup_text.splitlines() if ln.startswith("avrdude -p m2560") and "117647" in ln]
        assert len(lines) == 1
        assert "-b 117647" in lines[0] and "-D" in lines[0].split() and "-V" in lines[0].split()
        # the all-boards line keeps avrdude's own verify
        general = [ln for ln in setup_text.splitlines() if ln.startswith("avrdude -p m2560") and "115200" in ln]
        assert len(general) == 1 and "-V" not in general[0].split()

    def test_step_5a_sits_between_steps_5_and_6(self, setup_text):
        i5 = setup_text.index("   5. `T` to one joint")
        i5a = setup_text.index("   5a. **Watchdog trip")
        i6 = setup_text.index("   6. Then Neutral for the whole robot.")
        assert i5 < i5a < i6

    def test_the_bench_sentence_is_in_step_0(self, setup_text):
        step0 = _step(setup_text, "0. Before step 1")
        assert "**The bench harness is Linux-only and cannot run on the Windows laptop:**" in step0
        assert "`hallcal_refuse_flash` refusal was reviewed, not run on boards" in step0

    def test_the_followers_idle_line_is_in_the_watchdog_section(self, setup_text):
        start = setup_text.index("**Host-silence watchdog and keep-alive (fw3)**")
        wd = _flat(setup_text[start : setup_text.index("**Status lines**", start)])
        assert "`state=idle` on LEFT and RIGHT" in wd
        assert "13. **A reset FRONT sits in its bootloader" in wd

    def test_the_round_6_list_is_inside_d10(self):
        decisions = _read("DECISIONS.md")
        assert decisions.count("the round 6 list (HOST_REVIEW_5.md item 14") == 1
        assert "the round 6 list (HOST_REVIEW_5.md item 14" in _d10(decisions)


class TestTheDocsMatchTheCode:
    def test_the_numbers_the_docs_quote_are_the_sdk_constants(self):
        from firmware import krabby_mcu as mcu

        assert mcu.RESYNC_LINE == b"~\n" and mcu.RESYNC_PAUSE_S == 0.15
        assert mcu.FRONT_FRAME_MAX_AGE_S == 0.7
        assert mcu.CONNECT_MIN_WAIT_S == 5.0 and mcu.CONNECT_FRAME_TIMEOUT_S == 18.0
        assert mcu.AUTO_HOLD_REARM_S == 1.0
        assert mcu.HIP_STAND_LIMIT_EDGES == 560
        assert mcu.HOST_CAL_DEFAULT_PWM == 150 and mcu.CAL_DEFAULT_PWM == 128

    def test_the_notice_text_is_the_sdk_constant(self, flat_setup):
        from firmware import krabby_mcu as mcu

        assert f"`{mcu.UNREQUESTED_CAL_NOTICE} (...)`" in flat_setup

    def test_the_setup_checklist_length_matches_the_sdk_comment(self, setup_text):
        start = setup_text.index("**Host-silence watchdog and keep-alive (fw3)**")
        section = setup_text[start : setup_text.index("**Status lines**", start)]
        numbers = [
            int(m.group(1))
            for m in (re.match(r"\s+(\d+)\. \*\*", ln) for ln in section.splitlines())
            if m
        ]
        assert max(numbers) == 13 and numbers == sorted(numbers)
        assert "SETUP.md's list (13 items)" in _comment_text(_read("krabby_mcu.py"))
