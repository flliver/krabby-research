#!/usr/bin/env python3
"""The laptop runner for the stand-net robot test (PLAN.md A1). One process owns the port from homing to exit.

    python stand_runner.py --session session.json [--settings config/runner_settings.json] [--port COM6]
                           [--ckpt C:\\path\\model_1500.pt]

``session.json`` carries the six ``KNEE ... travel=`` strokes from B1's full C (see config/session_template.json);
the runner refuses to start without them. Runtime imports: torch, numpy, pyserial and this repo only.
Hold All: press Esc at any time (any prompt, any mode); h does the same except while typing 'b2 <joints>'.
Run it from cmd, PowerShell or Windows Terminal: with stdin not a real console it refuses to start unless
--line-console is given (then Hold All is a line with Esc or h, then Enter). Every exit the runner survives sends
H; a hard kill, laptop sleep, a USB drop or closing the console window may leave the last command in force (the
power cut is the backstop).
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def _console_close_handler(runner) -> None:
    """Windows, best effort (untested on the laptop): on console close / logoff / shutdown, write H before Windows
    ends the process. Kept referenced so ctypes does not free the callback."""
    try:
        import ctypes  # noqa: PLC0415

        handler_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)

        def handler(event):
            if event in (2, 5, 6):          # CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT
                runner.emergency_h()
            return 0                        # let the default handling (and Python's signals) go on
        cb = handler_type(handler)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(cb, True)
        runner._console_close_cb = cb
    except Exception:  # noqa: BLE001
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="per-session JSON (knee strokes; results are written back)")
    ap.add_argument("--settings", default=str(HERE / "config" / "runner_settings.json"))
    ap.add_argument("--port", help="override settings.port (COM6, /dev/ttyACM0, socket://...)")
    ap.add_argument("--ckpt", help="override settings.ckpt_path (its sha256 must still match settings.ckpt_sha256)")
    ap.add_argument("--out", help="override settings.out_dir (the recorder's folder)")
    ap.add_argument("--line-console", action="store_true", help="use the line console (Hold All = Esc/h + Enter)")
    a = ap.parse_args(argv)

    from snr.config import Session, Settings  # noqa: PLC0415
    from snr.console import default_console  # noqa: PLC0415
    from snr.runner import Runner  # noqa: PLC0415

    over = {k: v for k, v in (("port", a.port), ("ckpt_path", a.ckpt), ("out_dir", a.out)) if v}
    settings = Settings.load(a.settings, **over)
    session = Session.load(a.session)
    runner = Runner(settings, session, default_console(line_console=a.line_console))

    def _term(signum, frame):  # SIGTERM / SIGBREAK: H at once, then SystemExit -> Runner.main's finally (H again)
        runner.emergency_h()
        raise SystemExit(f"signal {signum}")

    def _int(signum, frame):   # Ctrl-C: H at once, before any step's finally saves anything (S7)
        runner.emergency_h()
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _term)
    signal.signal(signal.SIGINT, _int)
    _console_close_handler(runner)
    try:
        runner.main()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
