"""fw3 round 8 docs (HOST_REVIEW_7.md): SETUP.md's sentences for items 1, 2, 3, 4, 6 and 7,
the docstrings items 6 and 7 changed, and DECISIONS.md §16.

``PINS`` is the table, so a mutation run can remove each sentence in turn from a copy of
the docs. Point the test at the copy with ``FW3_ROUND8_DOCS_DIR`` (a directory holding
any of ``SETUP.md``, ``DECISIONS.md``, ``jog_hold.py`` and ``krabby_mcu.py``); without it
the repository's own files are read. No serial port is opened."""

import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
REPO_FILES = {
    "SETUP.md": ROOT / "firmware" / "SETUP.md",
    "DECISIONS.md": ROOT / "firmware" / "fixround-outputs" / "hallcal-1130" / "DECISIONS.md",
    "jog_hold.py": ROOT / "firmware" / "gui" / "jog_hold.py",
    "krabby_mcu.py": ROOT / "firmware" / "krabby_mcu.py",
}


def _flat(text):
    return " ".join(text.split())


def _read(name):
    override = os.environ.get("FW3_ROUND8_DOCS_DIR")
    path = Path(override) / name if override and (Path(override) / name).exists() else REPO_FILES[name]
    return path.read_text(encoding="utf-8")


def _setup_line(label):
    lines = [ln.strip() for ln in _read("SETUP.md").splitlines() if ln.strip().startswith(label)]
    assert len(lines) == 1, label
    return _flat(lines[0])


def _section_16():
    text = _read("DECISIONS.md")
    start = text.index("## 16. Host review 7 (HOST_REVIEW_7.md, on 4092fc0a) and what round 8 did")
    return _flat(text[start:])


def _docstring(name, func):
    source = _read(name)
    at = source.index(f"def {func}(")
    start = source.index('"""', at)
    return _flat(source[start + 3:source.index('"""', start + 3)])


def _region(name, region):
    if name == "SETUP.md":
        if region == "keys":
            return _setup_line("- Keyboard menu (`python -m firmware`): press `9`.")
        if region == "connect":
            return _setup_line("- **Connect, and a silent FRONT")
        if region == "jog":
            return _setup_line("**A held jog button does not outlive the hold")
        if region == "all":
            return _flat(_read("SETUP.md"))
    if name == "DECISIONS.md" and region == "s16":
        return _section_16()
    if name == "krabby_mcu.py" and region in ("front_frames_fresh", "_write_hold"):
        return _docstring(name, region)
    if name == "jog_hold.py" and region == "source":
        return _flat(re.sub(r"^[ \t]*#", "", _read(name), flags=re.M))
    raise AssertionError((name, region))


# (file, region, sentence, what it is)
PINS = [
    # item 1: the GUI (jog paragraph) and the menu (SPACE)
    ("SETUP.md", "jog", "a Hold All whose `H` write raised or came back short (round 8, item 1) owes the held joint's zero and every unpaid zero the same way and shows `Hold (H) failed: ... Press Hold All again.`", "1 GUI short Hold All"),
    ("SETUP.md", "jog", "and closing the window tries the `H` twice on either", "1 close twice on either"),
    ("SETUP.md", "keys", "**A SPACE whose `H` did not go out whole (round 8, item 1)**, a write that came back short, says so (`Hold (H) did not go out whole. Press SPACE again.`) and leaves the joints as they were, so press SPACE again", "1 SPACE short"),
    ("SETUP.md", "keys", "That SPACE sends no `C WDOG`, and the next pass stops a joint still driven before anything else goes out", "1 SPACE no query"),
    ("jog_hold.py", "source", "When it raised or came back short (it returned False: the H did not go out whole), the joint that was held, any pending zero and anything already owed become owed zeros", "1 hold_all docstring"),
    ("jog_hold.py", "source", "Only False is a failure: None (the STM adapter's H, a fake) counts as whole.", "1 None is whole"),
    # item 2
    ("SETUP.md", "jog", "Every owed zero goes out in the same tick, each with its 150 ms repeat, even when one zero's write raises (round 8, item 2)", "2 every owed zero"),
    # item 3
    ("SETUP.md", "jog", "a press while FRONT is silent sends nothing. That holds in the tick period right after an `H` too (round 8, item 3).", "3 press after an H"),
    # item 4
    ("SETUP.md", "connect", "`connect()` leaves that waiting state on every exit, an exception or a Ctrl-C inside its wait included (round 8, item 4)", "4 ready flag"),
    # item 6
    ("SETUP.md", "all", "`ERR HOST unrequested calibration, H sent (...)`, once that `H` went out whole", "6 sent notice"),
    ("SETUP.md", "all", "An automatic `H` that raised, came back short or found the port closed records `ERR HOST unrequested calibration, H failed (retried after 1 s) (...)` instead (round 8, item 6)", "6 failed notice"),
    ("krabby_mcu.py", "_write_hold", "after a failed automatic H, the retry waits for AUTO_HOLD_REARM_S", "6 _write_hold docstring"),
    # item 7
    ("SETUP.md", "connect", "the GUI and the menu send no re-check, the menu sends only its one zero frame (below), the GUI's jog hold ends with one `J<joint> 0`", "7 connect clause"),
    ("krabby_mcu.py", "front_frames_fresh", "and the menu's one whole zero frame when a joint is still driven (round 7, item 6", "7 front_frames_fresh docstring"),
    # DECISIONS §16
    ("DECISIONS.md", "s16", "| 1 (S7-1 major) |", "s16 row 1"),
    ("DECISIONS.md", "s16", "**A deviation in item 1.**", "s16 SPACE deviation"),
    ("DECISIONS.md", "s16", "| S-7 | DEFERRED", "s16 S-7 deferred"),
]


@pytest.mark.parametrize("name,region,sentence,what", PINS, ids=[p[3] for p in PINS])
def test_the_sentence_is_in_the_docs(name, region, sentence, what):
    assert sentence in _region(name, region), what


def test_the_menu_no_longer_sends_no_jog_frame():
    flat = _flat(_read("SETUP.md"))
    assert "the GUI and the menu send no re-check, the menu sends no jog frame," not in flat
    assert "Three writes still go out" in _docstring("krabby_mcu.py", "front_frames_fresh")


def test_the_failed_notice_in_setup_is_the_sdks():
    from firmware.krabby_mcu import AUTO_HOLD_REARM_S, UNREQUESTED_CAL_FAILED_NOTICE

    assert AUTO_HOLD_REARM_S == 1.0
    assert "`" + UNREQUESTED_CAL_FAILED_NOTICE + " (...)`" in _flat(_read("SETUP.md"))


def test_the_notes_are_the_codes():
    # Read from the source: firmware.gui.app imports tkinter, which this desktop lacks.
    flat = _flat(_read("SETUP.md"))
    app = (ROOT / "firmware" / "gui" / "app.py").read_text(encoding="utf-8")
    assert 'HOLD_NOT_WHOLE_REASON = "the H did not go out whole"' in app
    assert 'f"Hold (H) failed: {HOLD_NOT_WHOLE_REASON}. Press Hold All again."' in app
    main = (ROOT / "firmware" / "__main__.py").read_text(encoding="utf-8")
    assert 'print("Hold (H) did not go out whole. Press SPACE again.")' in main
    assert "`Hold (H) did not go out whole. Press SPACE again.`" in flat


def test_every_section_16_row_is_there():
    s16 = _section_16()
    for item in range(1, 8):
        assert f"| {item} (" in s16 or f"| {item} |" in s16, item
