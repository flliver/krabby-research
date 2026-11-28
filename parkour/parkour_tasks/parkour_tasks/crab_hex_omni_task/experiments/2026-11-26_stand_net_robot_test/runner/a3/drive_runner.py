#!/usr/bin/env python3
"""A3: the runner as a child process of the rehearsal, on the host sim's PTY.

The same :class:`snr.runner.Runner` the laptop runs, with a line console on stdin (an ``h`` line is the H key) that
prints ``PROMPT <text>`` and ``SAY <text>`` lines for the harness, and the SDK's 5 s connect sleep shortened.
SIGTERM -> SystemExit -> the runner's finally sends H, as in ``stand_runner.py``.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from snr.config import Session, Settings  # noqa: E402
from snr.console import LineConsole  # noqa: E402
from snr.runner import Runner  # noqa: E402


class StdioConsole(LineConsole):
    def say(self, text: str) -> None:
        for ln in str(text).splitlines() or [""]:
            print("SAY " + ln, flush=True)

    def prompt_text(self, text: str) -> None:
        print("PROMPT " + text, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--settings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--connect-sleep", type=float, default=0.5)
    ap.add_argument("--crash-after-start", action="store_true", help="raise an exception after the start sequence")
    a = ap.parse_args()
    settings = Settings.load(a.settings, port=a.port, out_dir=a.out)
    runner = Runner(settings, Session.load(a.session), StdioConsole(), connect_sleep_s=a.connect_sleep,
                    rehearsal=True)                # A3 only: its shortened D2 durations

    def _term(signum, frame):
        runner.emergency_h()
        raise SystemExit(f"signal {signum}")

    def _int(signum, frame):
        runner.emergency_h()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _int)
    print("SAY recorder " + str(runner.recorder.dir), flush=True)
    if a.crash_after_start:
        try:
            runner.start()
            raise RuntimeError("rehearsal: an unhandled exception in the runner")
        finally:
            runner.shutdown()
    try:
        runner.main()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
