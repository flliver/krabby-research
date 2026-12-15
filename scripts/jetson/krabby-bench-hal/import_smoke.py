"""Import smoke for a staged commit, under krabby-bench-hal's exact environment.

Opens no CAN socket and no camera, and starts no HAL. Run it as the HAL user, in a scratch
worktree of the staged commit (never the HAL's checkout), with the new venv and the env file's
values. The runbook's "stage" step gives the exact command; in short:

    cd <scratch worktree>
    env -i HOME="$HOME" PATH=/usr/bin:/bin PYTHONUNBUFFERED=1 \\
        $(grep -E '^[A-Z_]+=' <env file>) PYTHONPATH="$PWD" \\
        <venv>/bin/python -u -c 'import runpy, sys; runpy.run_path(sys.argv[1], run_name="__main__")' \\
        scripts/jetson/krabby-bench-hal/import_smoke.py

``-c`` puts the working directory first on ``sys.path``, as the unit's ``-m`` does. Checks:
  - the portal path imports (``hal.server.jetson.main`` and ``main_model``, teleop signaling,
    the edge settings), and so do the ``--stm`` path's own imports, which the HAL only makes
    when it connects (``krabby_stm_mcusdk``, ``can``, ``cantools``, the STM codec and its
    DBC), and ``pyzed.sl``. A missing one at HAL start only logs "MCU commands will not be
    sent", so it is caught here;
  - every module it loaded from hal, compute, controller, teleop and firmware comes from the
    working directory, not from site-packages or another tree;
  - ``interfaces_for_mode(virtual=False) == ("can0",)`` and ``brs_enabled() is False``;
  - torch was never imported.
Prints ``IMPORT SMOKE OK`` and exits 0, or exits 1 naming what failed.
"""

from __future__ import annotations

import os
import sys

EXPECTED_INTERFACES = ("can0",)  # bench-orin.env; P2 adds can1 to both
PACKAGES = ("hal", "compute", "controller", "teleop", "firmware")


def main() -> int:
    wd = os.path.realpath(os.getcwd())
    problems: list[str] = []

    import hal.server.jetson.main  # noqa: F401  (the unit's -m entry point)
    import hal.server.jetson.main_model  # noqa: F401  (portal mode)
    import hal.server.teleop_portal_signaling  # noqa: F401
    import teleop.edge.robot_settings  # noqa: F401
    import hal.server.jetson.krabby_stm_mcusdk  # noqa: F401  (--stm)
    import can  # noqa: F401  (imported by the STM SDK at connect)
    import cantools  # noqa: F401
    from firmware.stm import can_transport, codec

    db = codec.load_database()  # parses the DBC; opens no socket
    print(f"stm codec: {len(db.messages)} DBC messages from {codec.dbc_path()}")

    import pyzed.sl as sl

    print(f"pyzed {getattr(sl, '__version__', '?')} from {sl.__file__}")

    for name, mod in sorted(sys.modules.items()):
        if name.split(".")[0] not in PACKAGES:
            continue
        path = getattr(mod, "__file__", None)
        if path is None:  # namespace package: check its search path instead
            paths = list(getattr(mod, "__path__", []) or [])
        else:
            paths = [path]
        for p in paths:
            rp = os.path.realpath(p)
            if not (rp == wd or rp.startswith(wd + os.sep)):
                problems.append(f"{name} loaded from {rp}, outside {wd}")
    print(f"module {hal.server.jetson.main_model.__name__} from {hal.server.jetson.main_model.__file__}")

    ifaces = tuple(can_transport.interfaces_for_mode(virtual=False))
    brs = can_transport.brs_enabled()
    print(f"interfaces {ifaces} brs {brs}")
    if ifaces != EXPECTED_INTERFACES:
        problems.append(f"interfaces {ifaces}, expected {EXPECTED_INTERFACES}")
    if brs is not False:
        problems.append(f"brs_enabled() is {brs}, expected False")

    torch_loaded = sorted(m for m in sys.modules if m.split(".")[0] == "torch")
    if torch_loaded:
        problems.append(f"torch imported: {torch_loaded[:5]}")

    for p in problems:
        print(f"IMPORT SMOKE FAIL: {p}")
    if problems:
        return 1
    print("IMPORT SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
