#!/usr/bin/env python3
"""The laptop runner for the stand-net robot test (PLAN.md A1). One process owns the port from homing to exit.

    python stand_runner.py --session session.json [--settings config/runner_settings.json] [--port COM6]
                           [--ckpt C:\\path\\model_1500.pt]

``session.json`` carries the six ``KNEE ... travel=`` strokes from B1's full C (see config/session_template.json);
the runner refuses to start without them. Runtime imports: torch, numpy, pyserial and this repo only.
Press h at any time (any prompt, any mode) for Hold All. Every exit the runner survives sends H; a hard kill,
laptop sleep or a USB drop leaves the last command in force (the power cut is the backstop).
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="per-session JSON (knee strokes; results are written back)")
    ap.add_argument("--settings", default=str(HERE / "config" / "runner_settings.json"))
    ap.add_argument("--port", help="override settings.port (COM6, /dev/ttyACM0, socket://...)")
    ap.add_argument("--ckpt", help="override settings.ckpt_path (its sha256 must still match settings.ckpt_sha256)")
    ap.add_argument("--out", help="override settings.out_dir (the recorder's folder)")
    a = ap.parse_args(argv)

    from snr.config import Session, Settings  # noqa: PLC0415
    from snr.console import default_console  # noqa: PLC0415
    from snr.runner import Runner  # noqa: PLC0415

    over = {k: v for k, v in (("port", a.port), ("ckpt_path", a.ckpt), ("out_dir", a.out)) if v}
    settings = Settings.load(a.settings, **over)
    session = Session.load(a.session)
    runner = Runner(settings, session, default_console())

    def _term(signum, frame):  # SIGTERM / SIGBREAK -> SystemExit -> Runner.main's finally sends H
        raise SystemExit(f"signal {signum}")

    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _term)
    try:
        runner.main()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
