"""fw3 round 9 docs (HOST_REVIEW_8.md): item 1's sentence in SETUP.md and the jog_hold module
docstring, item 3's lost-H text (SETUP.md's menu keys, the SPACE comment, the SDK's two log
lines and the hold docstrings), and DECISIONS.md §17.

``PINS`` is the table, so a mutation run can remove each sentence in turn from a copy of the
docs. Point the test at the copy with ``FW3_ROUND9_DOCS_DIR`` (a directory holding any of
``SETUP.md``, ``DECISIONS.md``, ``jog_hold.py``, ``krabby_mcu.py`` and ``__main__.py``);
without it the repository's own files are read. No serial port is opened, and nothing is
imported from firmware: the code's text is read as source."""

import ast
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
    "__main__.py": ROOT / "firmware" / "__main__.py",
}
REFUSED = "Refused: the last Hold (H) did not go out whole. Press SPACE again first."


def _flat(text):
    return " ".join(text.split())


def _read(name):
    override = os.environ.get("FW3_ROUND9_DOCS_DIR")
    path = Path(override) / name if override and (Path(override) / name).exists() else REPO_FILES[name]
    return path.read_text(encoding="utf-8")


def _setup_line(label):
    lines = [ln.strip() for ln in _read("SETUP.md").splitlines() if ln.strip().startswith(label)]
    assert len(lines) == 1, label
    return _flat(lines[0])


def _docstring(name, func):
    source = _read(name)
    at = source.index(f"def {func}(")
    start = source.index('"""', at)
    return _flat(source[start + 3:source.index('"""', start + 3)])


def _module_docstring(name):
    return _flat(ast.get_docstring(ast.parse(_read(name)), clean=False) or "")


def _source(name):
    """The source with comment markers dropped, flattened: a comment's sentence reads whole."""
    return _flat(re.sub(r"^[ \t]*#", "", _read(name), flags=re.M))


def _section_17():
    text = _read("DECISIONS.md")
    start = text.index("## 17. Host review 8 (HOST_REVIEW_8.md, on 683360fe) and what round 9 did")
    return _flat(text[start:])


def _region(name, region):
    if name == "SETUP.md":
        if region == "keys":
            return _setup_line("- Keyboard menu (`python -m firmware`): press `9`.")
        if region == "jog":
            return _setup_line("**A held jog button does not outlive the hold")
    if name == "jog_hold.py" and region == "module":
        return _module_docstring(name)
    if name == "DECISIONS.md" and region == "s17":
        return _section_17()
    if region == "source":
        return _source(name)
    return _docstring(name, region)


# (file, region, sentence, what it is)
PINS = [
    # item 1: the owed zero's repeat
    ("SETUP.md", "jog", "Each repeat is timed from when that zero's write returned or raised, so it still comes 150 ms after the zero when the write first waited out the SDK's 0.15 s resync pause after a torn `H` (round 9, item 1).", "1 SETUP repeat timed"),
    ("jog_hold.py", "module", "Each repeat is timed from when that zero's write returned or raised (round 9, item 1).", "1 module docstring"),
    # item 3 (i): SETUP's lost-H text in the menu keys
    ("SETUP.md", "keys", "says so (`Hold (H) did not go out whole. Press SPACE again.`): the `H` may not have reached the boards, and the menu treats it as lost", "3 may not have reached"),
    ("SETUP.md", "keys", "That SPACE sends nothing more in its pass (no `C WDOG`).", "3 nothing more"),
    ("SETUP.md", "keys", "Until a later SPACE's `H` goes out whole, `K`, `V`, `0` and `9` are refused with `" + REFUSED + "`, and their pass sends only what an idle pass sends; jog keys and ESC work as usual (round 9, item 2).", "3 refusal and its note"),
    ("SETUP.md", "keys", "With FRONT's frames fresh and no jog key held, the next pass with no key, or with a refused key, sends a whole zero frame: it stops a jogged joint and Neutral, and aborts a calibration run.", "3 fresh frames"),
    ("SETUP.md", "keys", "While FRONT is silent, the menu sends its one zero frame for a jogged joint or a live Neutral, and nothing for a run.", "3 silent FRONT"),
    ("SETUP.md", "keys", "A run is also stopped by the SDK, which answers the run's next progress line, when it arrives, with its own `H`.", "3 the SDK stops a run"),
    # item 3 (ii): the SPACE comment
    ("__main__.py", "source", "It may not have reached the boards (a short write can still deliver the H byte), so the menu treats it as lost", "3 SPACE comment lost"),
    ("__main__.py", "source", "until a later SPACE's H goes out whole, K, V, 0 and 9 are refused and their pass sends what an idle pass sends.", "3 SPACE comment refusal"),
    ("__main__.py", "source", "While FRONT is silent it is the one zero frame for a jogged joint or a live Neutral, and nothing for a run.", "3 SPACE comment silent"),
    # item 3 (iii): the logs and the docstrings
    ("krabby_mcu.py", "source", 'logger.error("CMD -> H did not go out whole (a short write): the H may not have reached the boards")', "3 H log"),
    ("krabby_mcu.py", "source", 'logger.error("The automatic H came back short: the H may not have reached the boards")', "3 automatic H log"),
    ("krabby_mcu.py", "send_command_joints_hold", "False when the write came back short (no exception): the H may not have reached the boards", "3 hold docstring short"),
    ("krabby_mcu.py", "send_command_joints_hold", "False too when the port is closed: no H was written.", "3 hold docstring closed"),
    ("jog_hold.py", "hold_all", "the H may not have reached the boards, and the firmware may keep the last J", "3 hold_all docstring"),
    # DECISIONS §17
    ("DECISIONS.md", "s17", "| 1 (S8-2 medium) |", "s17 row 1"),
    ("DECISIONS.md", "s17", "| 2 (M8-1 medium, C3 medium, S8-1 minor; a host decision) |", "s17 row 2"),
    ("DECISIONS.md", "s17", "**One path is slower than 683360fe, on purpose.** A run, a lost `H`, FRONT silent, every hall hip reading home, then `0`", "s17 the slower path"),
    ("DECISIONS.md", "s17", "**M8-1(b) is equivalent.**", "s17 M8-1(b)"),
    ("DECISIONS.md", "s17", "§16's sentence \"`K`, `V`, `0` and `9` send the stop frame first\" is replaced by item 2", "s17 the deviation amended"),
    ("DECISIONS.md", "s17", "§16's reading of item 1, \"the boards got no `H`\", is not exact", "s17 the reading corrected"),
    ("DECISIONS.md", "s17", "HOST_REVIEW_7.md's \"since the H changed nothing on the boards\" (its line 101) was the host's own wording", "s17 HOST_REVIEW_7's wording"),
    ("DECISIONS.md", "s17", "| S-7 | Still DEFERRED", "s17 S-7 deferred"),
]


@pytest.mark.parametrize("name,region,sentence,what", PINS, ids=[p[3] for p in PINS])
def test_the_sentence_is_in_the_docs(name, region, sentence, what):
    assert sentence in _region(name, region), what


def _main_constant(name):
    for node in ast.parse(_read("__main__.py")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(name)


def test_the_refusal_note_in_setup_is_the_menus():
    assert _main_constant("HOLD_NOT_WHOLE_REFUSED_TEXT") == REFUSED
    assert "`" + REFUSED + "`" in _region("SETUP.md", "keys")


def test_the_old_lost_h_wording_is_gone():
    for name in ("SETUP.md", "__main__.py"):
        assert "changed nothing on the boards" not in _flat(_read(name)), name
    for name in ("SETUP.md", "__main__.py", "krabby_mcu.py", "jog_hold.py"):
        assert "no H reached the boards" not in _flat(_read(name)), name
    keys = _region("SETUP.md", "keys")
    assert "send the stop frame first" not in keys
    assert "and leaves the joints as they were" not in keys
    assert "K, V, 0 and 9 send the stop frame first" not in _source("__main__.py")


def test_every_section_17_row_is_there():
    s17 = _section_17()
    for item in range(1, 6):
        assert f"| {item} (" in s17, item
    assert "## 16." not in s17  # §17 is the last section and §16 is before it
