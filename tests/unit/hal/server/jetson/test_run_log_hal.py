"""The HAL with the run log (P2 B3, decision 9): main's portal HAL in a process of its own, on
B2's in-process rig, with the stand-in camera.

With ``KRABBY_RUN_LOG_DIR`` set, a SIGTERM gives a complete log through main's close path: the
manifest with the census, argv and duty scale, the closing zero SET_DUTY, ``closed`` last.
Unset, nothing is written. A folder the HAL can't use leaves the HAL running, SDK and all.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from firmware.stm.run_log_reader import read_run

REPO_ROOT = Path(__file__).resolve().parents[5]

_HAL_CHILD = textwrap.dedent(
    """
    import functools, signal, sys
    sys.path.insert(0, sys.argv[1])
    from firmware.sim.desk_rig import in_process_rig
    from firmware.stm import run_log

    # The 10 GB floor must not depend on the test machine's free space.
    run_log.open_run_log = functools.partial(run_log.open_run_log, floor_bytes=0)

    with in_process_rig("one"):
        sys.argv = ["hal", "--control-source", "portal", "--teleop-ip", "127.0.0.1",
                    "--stm", "--stm-max-duty", "0.3"]
        from hal.server.jetson.main_model import main
        main()
    print("wakeup_fd_set", signal.set_wakeup_fd(-1) != -1, flush=True)
    """
)


class Hal:
    def __init__(self, run_log_dir: Path | None) -> None:
        env = dict(os.environ)
        env.pop("KRABBY_RUN_LOG_DIR", None)
        if run_log_dir is not None:
            env["KRABBY_RUN_LOG_DIR"] = str(run_log_dir)
        env.update(
            PYTHONPATH=os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
            KRABBY_CAN_INTERFACES="vcan0",
            KRABBY_CAN_BRS="0",
            KRABBY_RIG_CAMERA="block_ms=10",
        )
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _HAL_CHILD, str(REPO_ROOT)],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.lines: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.append(line.rstrip())

    def wait_for(self, predicate, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            if self.proc.poll() is not None:
                break
            time.sleep(0.05)
        self.proc.kill()
        raise AssertionError("HAL never got there:\n" + "\n".join(self.lines[-40:]))

    def said(self, text: str) -> bool:
        return any(text in line for line in self.lines)

    def stop(self, timeout_s: float = 25.0) -> int:
        self.proc.send_signal(signal.SIGTERM)
        try:
            return self.proc.wait(timeout=timeout_s)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()


def _census_written(root: Path) -> bool:
    for folder in root.glob("0*"):
        events = folder / "events.jsonl"
        if events.exists() and '"kind": "census"' in events.read_text():
            return True
    return False


def test_the_hal_writes_a_complete_run_log_through_its_close(tmp_path) -> None:
    root = tmp_path / "runs"
    hal = Hal(root)
    hal.wait_for(lambda: _census_written(root))
    hal.wait_for(lambda: hal.said("Starting production loop"))
    assert hal.stop() == 0, "\n".join(hal.lines[-40:])
    (folder,) = [p for p in root.iterdir() if not p.name.startswith(".")]
    run = read_run(folder)
    manifest = run.manifest
    assert manifest["duty_scale"] == 0.3 and manifest["stm"] is True
    assert "--stm-max-duty" in manifest["argv"]
    assert manifest["interfaces"] == ["vcan0"]
    assert [b["leg_id"] for b in manifest["census"]["boards"]] == [1]
    assert manifest["census"]["boards"][0]["firmware"] is not None
    events = run.events()
    assert run.event_gaps() == [] and events[0]["kind"] == "start" and events[-1]["kind"] == "closed"
    assert any(e["kind"] == "signal" and e["signum"] == signal.SIGTERM for e in events)
    frames = run.frames(decode_rows=True)
    assert any(f.direction == "rx" and f.name and f.name.startswith("TELEMETRY") for f in frames)
    tx = [f for f in frames if f.direction == "tx"]
    assert tx and tx[-1].name == "SET_DUTY" and set(tx[-1].data) == {0}, "the closing zero frame"
    assert events[-1]["frames_dropped"] == 0 and events[-1]["state"] == "up"
    assert hal.said("wakeup_fd_set True"), "main hands the log the signal wakeup fd"


def test_without_the_variable_the_hal_writes_nothing(tmp_path) -> None:
    hal = Hal(None)
    hal.wait_for(lambda: hal.said("Starting production loop"))
    assert hal.stop() == 0
    assert not hal.said("run log")
    assert list(tmp_path.iterdir()) == []
    assert hal.said("wakeup_fd_set False")


def _runs_with_a_bad_folder(folder: Path) -> None:
    hal = Hal(folder)
    hal.wait_for(lambda: hal.said("Starting production loop"))
    assert hal.said("STM CAN SDK connected"), "the SDK is up"
    assert hal.said("run log not opened")
    assert hal.stop() == 0


def test_a_run_log_folder_that_is_a_file_leaves_the_hal_running(tmp_path) -> None:
    afile = tmp_path / "file"
    afile.write_text("x")
    _runs_with_a_bad_folder(afile)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores permissions")
def test_an_unwritable_run_log_folder_leaves_the_hal_running(tmp_path) -> None:
    folder = tmp_path / "ro"
    folder.mkdir(mode=0o500)
    try:
        _runs_with_a_bad_folder(folder)
    finally:
        folder.chmod(0o700)
