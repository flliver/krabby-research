"""A run log in a process of its own, for the SIGTERM and SIGKILL cases (``test_run_log_signals``).

Runs B2's in-process rig (``bench`` layout), an SDK with the run log attached, a 50 Hz SET_DUTY
stream whose duties step through distinct values inside the rig's deadband (no payload repeats,
nothing moves), an event every 10 ms acknowledged on stdout once ``event()`` returned, and an
independent capture of both rig channels written line by line.

    python run_log_child.py ROOT CAPTURE MODE

MODE: ``plain`` (SIGTERM: stop the stream, send the zero frame, close the log at once),
``delay-close`` (SIGTERM: stop the stream, wait 3 s as the HAL's thread joins may, then close)
or ``block`` (the main thread sits in the firmware's C wait, as the camera's grab does, so the
Python handler runs late).

Stdout lines: ``dir <path>``, ``ready``, ``ack <seq> <mono>``, ``signal-handled <mono>``,
``closed``.
"""

from __future__ import annotations

import ctypes
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from firmware.sim.desk_rig import in_process_rig  # noqa: E402
from firmware.stm.mcu_can import KrabbyMCUCANSDK  # noqa: E402
from firmware.stm.robot_state import robot_state  # noqa: E402
from firmware.stm.run_log import open_run_log  # noqa: E402
from tests.unit.firmware.stm.run_log_helpers import Capture  # noqa: E402


def duties_for(k: int) -> tuple[float, ...]:
    """Leg 1's three duties encode *k* in base 50 at the DBC's 0.001 step, all under the deadband."""
    j1 = (k % 50) * 0.001
    j2 = ((k // 50) % 50) * 0.001
    j3 = ((k // 2500) % 50) * 0.001
    return (j1, j2, j3) + (0.0,) * 15


def load_block_ms():
    from firmware.sim.can_board_bridge import _ensure_built, stm_host_library_candidates

    path = stm_host_library_candidates()[0]
    _ensure_built(path)
    fn = ctypes.CDLL(str(path)).krabby_rig_block_ms  # CDLL releases the GIL for the call
    fn.argtypes = [ctypes.c_uint32]
    fn.restype = None
    return fn


def say(text: str) -> None:
    print(text, flush=True)


def main() -> int:
    root, capture_path, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    stop = threading.Event()

    with in_process_rig("bench") as rig, open(capture_path, "w", buffering=1) as capture_out:
        cap = Capture(rig, out=capture_out)
        log = open_run_log(root, argv=sys.argv, floor_bytes=0)  # not the test machine's free space
        assert log.state == "up", log.health()
        say(f"dir {log.dir}")

        def on_signal(signum, _frame):
            log.note_signal(signum)
            stop.set()

        signal.signal(signal.SIGTERM, on_signal)
        signal.set_wakeup_fd(log.wakeup_fd, warn_on_full_buffer=False)

        sdk = KrabbyMCUCANSDK(interfaces=("can0", "can1"))
        log.attach_sdk(sdk)
        sdk.connect()
        log.sdk_connected(("can0", "can1"))
        deadline = time.monotonic() + 5.0
        while not all(robot_state(sdk)["boards"][n - 1]["present"] for n in (1, 2)):
            if time.monotonic() > deadline:
                raise SystemExit("boards never showed up")
            time.sleep(0.01)

        def stream() -> None:
            k = 0
            next_at = time.monotonic()
            while not stop.is_set():
                sdk.set_duties(duties_for(k))
                k += 1
                next_at += 0.02
                time.sleep(max(0.0, next_at - time.monotonic()))

        streamer = threading.Thread(target=stream, daemon=True)
        streamer.start()
        say("ready")

        if mode == "block":
            block_ms = load_block_ms()
            while not stop.is_set():
                block_ms(400)  # the handler can't run until this returns
                seq = log.event("tick")
                say(f"ack {seq} {time.monotonic():.6f}")
        else:
            i = 0
            while not stop.is_set():
                seq = log.event("tick", i=i)
                say(f"ack {seq} {time.monotonic():.6f}")
                i += 1
                time.sleep(0.01)
        say(f"signal-handled {time.monotonic():.6f}")
        streamer.join(timeout=2.0)
        if mode == "delay-close":
            time.sleep(3.0)  # the HAL's thread joins can take this long and more
        sdk.stop()  # the closing zero SET_DUTY, as the HAL's close sends it
        sdk.close()
        time.sleep(0.05)  # let the capture see the last frame
        log.close()
        cap.stop()
        say("closed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
