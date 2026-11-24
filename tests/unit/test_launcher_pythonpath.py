"""Systemd SERVICE launchers must hand the driver THIS checkout's PYTHONPATH (no Isaac / GPU / systemd needed).

``systemd-run --user --unit ...`` (no ``--scope``) starts the driver from the user manager's environment, so the
caller's PYTHONPATH is dropped; ``scripts.*`` and ``parkour_isaaclab.*`` then resolve through the isaac_venv editable
``.pth`` to the MAIN checkout -- a silent mixed tree when the launcher runs from a git worktree (site-teacher
preflight, 2026-10-29). Every such launcher passes ``--setenv=PYTHONPATH=<its own repo root>/parkour/parkour_tasks:
<root>/parkour``, the root derived from the script's location.

Pinned here: a fake ``systemd-run`` (records argv) and a fake ``pgrep`` (never a running Isaac) on PATH; each launcher
is copied into a scratch tree at its repo-relative path, so the expected root is the scratch tree -- a hard-coded
main path or a path read from the environment fails. A structural scan also fails any new ``--unit`` launcher that
forgets the setenv.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "parkour" / "parkour_tasks" / "parkour_tasks"
SERVICE_LAUNCHERS = sorted(
    p for p in TASKS.rglob("*.sh")
    if re.search(r"systemd-run\b[^\n]*--unit\b", p.read_text(errors="replace"))
    and not re.search(r"systemd-run\b[^\n]*--scope\b", p.read_text(errors="replace"))
    and "outputs" not in p.parts
)


def _fake_bin(tmp: Path) -> Path:
    b = tmp / "bin"
    b.mkdir()
    (b / "systemd-run").write_text('#!/bin/bash\nprintf "ARG %s\\n" "$@"\n')
    (b / "pgrep").write_text("#!/bin/bash\nexit 1\n")
    for f in b.iterdir():
        f.chmod(0o755)
    return b


def _run(script: Path, tmp: Path) -> list[str]:
    env = {"PATH": f"{_fake_bin(tmp)}:{os.environ['PATH']}", "HOME": str(tmp),
           "PYTHONPATH": "/caller/should/not/matter"}
    r = subprocess.run(["bash", str(script), "--campaign-dir", str(tmp / "camp")], env=env, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return [ln[4:] for ln in r.stdout.splitlines() if ln.startswith("ARG ")]


def test_service_launchers_found():
    names = {p.name for p in SERVICE_LAUNCHERS}
    assert {"launch_phases.sh", "launch_candidates.sh", "launch_morph.sh", "launch_exposure.sh", "launch_lineage.sh",
            "launch_phaseout.sh", "launch_round_search.sh"} <= names
    assert len(SERVICE_LAUNCHERS) >= 9


@pytest.mark.parametrize("script", SERVICE_LAUNCHERS, ids=lambda p: str(p.relative_to(TASKS)))
def test_service_launcher_pins_its_own_checkout(script, tmp_path):
    rel = script.relative_to(REPO)
    root = tmp_path / "checkout"
    copy = root / rel
    copy.parent.mkdir(parents=True)
    shutil.copy2(script, copy)
    want = f"--setenv=PYTHONPATH={root}/parkour/parkour_tasks:{root}/parkour"
    argv = _run(copy, tmp_path)
    assert want in argv, argv
    assert "--unit" in argv and "--scope" not in argv
    # the real file, in place, pins this checkout (or the worktree running the tests)
    (tmp_path / "real").mkdir()
    argv_real = _run(script, tmp_path / "real")
    assert f"--setenv=PYTHONPATH={REPO}/parkour/parkour_tasks:{REPO}/parkour" in argv_real
