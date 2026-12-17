"""P2 B6: the local page's control panel (``teleop/portal/static/control_panel.js``).

No browser runs in CI. These tests check what can be checked without one: the local page includes
the panel after ``teleop_session.js``, nothing under ``fleet/`` includes it, every element id the
panel looks up exists in the page, both scripts parse (``node --check``), and the panel's logic runs
under node against a fake DOM (``control_panel_harness.js``: STOP, Esc, zero-hold, warnings).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
STATIC = ROOT / "teleop" / "portal" / "static"
VIEWER = STATIC / "portal_viewer.html"
PANEL = STATIC / "control_panel.js"
SESSION = STATIC / "teleop_session.js"
HARNESS = Path(__file__).with_name("control_panel_harness.js")

node = shutil.which("node")
needs_node = pytest.mark.skipif(node is None, reason="node is not installed")


def test_local_page_includes_the_panel_after_the_session_script() -> None:
    html = VIEWER.read_text()
    scripts = re.findall(r'<script src="([^"]+)"', html)
    assert "/static/teleop_session.js" in scripts and "/static/control_panel.js" in scripts
    assert scripts.index("/static/teleop_session.js") < scripts.index("/static/control_panel.js")
    assert html.count('src="/static/control_panel.js"') == 1


def test_nothing_under_fleet_references_the_panel() -> None:
    hits = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "fleet").rglob("*")
        if path.is_file()
        and "node_modules" not in path.parts
        and path.suffix in {".html", ".js", ".ts", ".tsx", ".py", ".json", ".md", ".yml", ".yaml", ".svg"}
        and "control_panel.js" in path.read_text(errors="ignore")
    ]
    assert hits == []


def test_every_element_the_panel_looks_up_is_in_the_page() -> None:
    html = VIEWER.read_text()
    ids = set(re.findall(r"(?:\$|getElementById)\('([A-Za-z]+)'\)", PANEL.read_text()))
    assert "ctlStop" in ids and "applyCatalogStreams" in ids and "controlPanel" in ids
    missing = sorted(i for i in ids if f'id="{i}"' not in html)
    assert missing == []


def test_session_script_exposes_only_the_documented_hooks() -> None:
    text = SESSION.read_text()
    assert "window.KrabbyTeleopControl = {" in text
    for name in ("sendCmd", "isOpen", "onMessage", "onOpen", "onClose"):
        assert f"{name}:" in text
    assert "msg.type === 'ack' || msg.type === 'state'" in text


@needs_node
@pytest.mark.parametrize("script", [PANEL, SESSION], ids=lambda p: p.name)
def test_node_check(script: Path) -> None:
    proc = subprocess.run([node, "--check", str(script)], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


@needs_node
def test_panel_logic_under_a_fake_dom() -> None:
    proc = subprocess.run([node, str(HARNESS), str(VIEWER), str(PANEL)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "checks ok" in proc.stdout
