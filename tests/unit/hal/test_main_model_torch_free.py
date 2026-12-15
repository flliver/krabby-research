"""Portal mode must import without torch (the bench Orin's HAL venv has none).

``hal.server.jetson.main_model`` used to import ``compute.parkour.inference_client`` and
``policy_interface`` at module top, and both import torch. They now load only in the
``--control-source inference`` branch. CI installs torch, so the check runs in a subprocess
whose import system refuses ``torch`` and ``rsl_rl``: with the old top-level imports it fails.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]

_SCRIPT = textwrap.dedent(
    """
    import importlib.abc
    import sys

    sys.path.insert(0, sys.argv[1])
    BLOCKED = ("torch", "rsl_rl")


    class _NoTorch(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in BLOCKED:
                raise ImportError(f"blocked for this test: {fullname}")
            return None


    sys.meta_path.insert(0, _NoTorch())

    import hal.server.jetson.main  # noqa: F401  (the unit's -m entry point)
    import hal.server.jetson.main_model  # noqa: F401  (what main routes portal mode to)

    loaded = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
    assert not loaded, loaded
    print("TORCH-FREE OK")
    """
)


def test_portal_path_imports_without_torch() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(_REPO)],
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "TORCH-FREE OK" in proc.stdout
