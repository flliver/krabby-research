"""fw3 round 7 docs (HOST_REVIEW_6.md): SETUP.md's sentences for items 1, 2, 5, 6, 7, 10
and 11, the docstrings that carried round 6's "nothing sent", DECISIONS.md §15, and the
three sentences the mutation lens found unpinned (item 9, mutation D-1: D4, D7, D11).

``PINS`` is the table, so a mutation run can remove each sentence in turn from a copy of
the docs. Point the test at the copy with ``FW3_ROUND7_DOCS_DIR`` (a directory holding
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
    override = os.environ.get("FW3_ROUND7_DOCS_DIR")
    path = Path(override) / name if override and (Path(override) / name).exists() else REPO_FILES[name]
    return path.read_text(encoding="utf-8")


def _setup_line(label):
    lines = [ln.strip() for ln in _read("SETUP.md").splitlines() if ln.strip().startswith(label)]
    assert len(lines) == 1, label
    return _flat(lines[0])


def _section_15():
    text = _read("DECISIONS.md")
    start = text.index("## 15. Host review 6 (HOST_REVIEW_6.md, on 62e60739) and what round 7 did")
    return _flat(text[start:])


def _region(name, region):
    if name == "SETUP.md":
        if region == "all":
            return _flat(_read("SETUP.md"))
        if region == "step5a":
            return _setup_line("5a. ")
        if region == "item13":
            return _setup_line("13. **A reset FRONT")
        if region == "connect":
            return _setup_line("- **Connect, and a silent FRONT")
        if region == "jog":
            return _setup_line("**A held jog button does not outlive the hold")
    if name == "DECISIONS.md" and region == "s15":
        return _section_15()
    if name in ("jog_hold.py", "krabby_mcu.py") and region == "source":
        return _flat(re.sub(r"^[ \t]*#", "", _read(name), flags=re.M))
    raise AssertionError((name, region))


# (file, region, sentence, what it is)
PINS = [
    # item 9, mutation D-1 (D4, D7, D11)
    ("SETUP.md", "step5a", "keep the host silent for 2 s", "D4 step 5a silent 2 s"),
    ("SETUP.md", "all", "`CAL_RESULT_REPEAT_MS` (1000 ms)", "D7 repeat ms"),
    ("SETUP.md", "all", "once, about 1 s later (unless a new pass starts first)", "D11 repeat once"),
    # item 1: the corrected sentences
    ("SETUP.md", "jog", "**A silent FRONT (frames more than 0.7 s old) ends the hold too, but not silently (round 7, item 1):** `J<joint> 0` goes out at once, and the zero is owed: it goes out again, with its 150 ms repeat, on the first tick that sees fresh frames.", "1 jog owed zero"),
    ("SETUP.md", "jog", "Round 6 said \"nothing sent\" here, and that was the host's spec error", "1 jog spec error"),
    ("SETUP.md", "jog", "A pending second zero waits for fresh frames and is never dropped", "1 jog pending zero"),
    # Round 8, item 1 widened this sentence to a short write ("raised or came back short").
    ("SETUP.md", "jog", "a Hold All whose `H` write raised or came back short (round 8, item 1) owes the held joint's zero", "1 jog Hold All raised"),
    ("SETUP.md", "jog", "and closing the window tries the `H` twice on either", "1 jog close twice"),
    ("SETUP.md", "jog", "Nothing nonzero resumes until the next press, and a press while FRONT is silent sends nothing.", "1 jog no resume"),
    ("SETUP.md", "connect", "the GUI's jog hold ends with one `J<joint> 0`", "1 connect jog zero"),
    ("SETUP.md", "item13", "**write nothing automatic while FRONT is silent**", "13 pinned sentence kept"),
    ("SETUP.md", "item13", "Two writes are the exception, each to stop a joint the firmware would otherwise keep driving (round 7, items 1 and 6): the GUI's one `J<joint> 0` when a jog hold ends on stale frames, and the menu's one whole zero frame when a joint is still driven as FRONT goes silent.", "13 two exceptions"),
    ("jog_hold.py", "source", "Round 6 said \"nothing sent\", which was the host's spec error", "1 docstring"),
    ("krabby_mcu.py", "source", "round 6's \"nothing sent\" was the host's spec error", "1 front_frames_fresh docstring"),
    # item 2
    ("SETUP.md", "all", "the guard skips a pot hip (SENS state `P`, which has no Hall edge count), and `single_joint_t` checks every knee target, not only the first", "2 every target"),
    ("SETUP.md", "all", "and again just before each target's `T`, so a hip that moved during an earlier target stops the run there with no further target sent", "2 in-loop check"),
    # item 5
    ("SETUP.md", "jog", "each nonzero `J` carries the `H` count its hold began with, and the SDK drops it under its write lock when an `H` has gone out since (round 7, item 5)", "5 epoch"),
    # item 6
    ("SETUP.md", "connect", "while FRONT is silent the menu sends one whole zero frame (all 18 joints) when a joint is still being driven, meaning a jog key held when the silence began or released since, or a live Neutral, and then nothing until frames return; an idle menu sends nothing", "6 menu zero frame"),
    ("SETUP.md", "connect", "that is wrong when the stall is on the host's receive side, since the firmware keeps the last frame", "6 comment corrected"),
    # item 7
    ("SETUP.md", "all", "When its write went out whole, an open window becomes a closing one: it stays open 2 s more, so the run's lines already in flight draw nothing", "7 closing window"),
    ("SETUP.md", "all", "a `CAL ROBOT START` inside a closing window (after our `H`, or after the run's end line) does not re-open it", "7 START does not re-open"),
    ("SETUP.md", "all", "An `H` whose write raised or came back short drops the window at once", "7 failed H"),
    # item 10
    ("SETUP.md", "connect", "**No automatic hold inside connect()'s wait (round 7, item 10):** until that first post-wait frame a calibration line that would draw the automatic hold (next bullet) is logged and kept, and nothing is written", "10 no hold in the wait"),
    # item 11
    ("SETUP.md", "all", "The GUI's CAL label shows such an `ERROR` as `damaged line, the run goes on: <line>` in the running colour, not as a failure (round 7, item 11)", "11 label"),
    # item 9: the Tk wiring note
    ("SETUP.md", "jog", "is pinned in the source and tested headless with a fake ttk (round 7, item 9)", "9 Tk wiring note"),
    # DECISIONS §15
    ("DECISIONS.md", "s15", "| 1 (S-1, D-3 critical; S-4) |", "s15 row 1"),
    ("DECISIONS.md", "s15", "**Correction to §14 row 4.**", "s15 corrects row 4"),
    ("DECISIONS.md", "s15", "| 8 (S-7) | DEFERRED", "s15 item 8 deferred"),
]


@pytest.mark.parametrize("name,region,sentence,what", PINS, ids=[p[3] for p in PINS])
def test_the_sentence_is_in_the_docs(name, region, sentence, what):
    assert sentence in _region(name, region), what


def test_the_damaged_line_text_is_the_sdks():
    from firmware.krabby_mcu import DAMAGED_LINE_TEXT

    assert DAMAGED_LINE_TEXT == "damaged line, the run goes on: "
    assert "`" + DAMAGED_LINE_TEXT.rstrip() + " <line>`" in _flat(_read("SETUP.md"))


def test_the_round_6_silent_end_sentence_is_gone():
    flat = _flat(_read("SETUP.md"))
    assert "and a silent FRONT end the hold with nothing sent" not in flat
    assert "the menu sends no jog frame, the GUI's jog hold ends (see" not in flat


def test_every_section_15_row_is_there():
    s15 = _section_15()
    for item in range(1, 12):
        assert f"| {item} (" in s15 or f"| {item} |" in s15, item
