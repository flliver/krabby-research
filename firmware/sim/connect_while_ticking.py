"""Run ``connect()`` on a worker thread while the caller keeps ticking the simulated firmware.

``KrabbyMCUSDK.connect()`` waits for a FRONT telemetry frame that arrives after its
pause (``krabby_mcu.CONNECT_MIN_WAIT_S``). The in-process three-board sim emits
telemetry only when its owner ticks it, so a ``connect()`` made from the ticking thread
never sees a frame. The tick reads the Isaac articulation and so must stay on the
calling thread: only ``connect()`` moves to a daemon worker.

Imports without zmq (and without Isaac).
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

# Margin past ``krabby_mcu.CONNECT_FRAME_TIMEOUT_S`` before the caller gives up on a
# worker that has not returned (connect() itself fails at the frame timeout).
CONNECT_LOOP_MARGIN_S = 4.0
TICK_SLEEP_S = 0.002


def connect_while_ticking(
    connect: Callable[[], Any],
    tick: Callable[[], None],
    *,
    margin_s: float = CONNECT_LOOP_MARGIN_S,
) -> Any:
    """Call ``connect()`` on a daemon thread; call ``tick()`` (+2 ms sleep) here until it returns.

    Returns ``connect()``'s value. Re-raises its exception on the calling thread (a
    ``RuntimeError`` from ``HalKrabbyMCUSDK.connect()`` reaches the caller). Raises
    ``RuntimeError`` if the worker is still running ``CONNECT_FRAME_TIMEOUT_S + margin_s``
    after it started.
    """
    from firmware.krabby_mcu import CONNECT_FRAME_TIMEOUT_S

    outcome: dict[str, Any] = {}

    def _worker() -> None:
        try:
            outcome["value"] = connect()
        except BaseException as exc:  # noqa: BLE001 — handed to the calling thread
            outcome["error"] = exc

    worker = threading.Thread(target=_worker, name="connect-while-ticking", daemon=True)
    started = time.monotonic()
    deadline = started + CONNECT_FRAME_TIMEOUT_S + margin_s
    worker.start()
    ticks = 0
    while worker.is_alive():
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"connect() did not return within {CONNECT_FRAME_TIMEOUT_S + margin_s:.1f} s "
                f"(ticks {ticks})"
            )
        tick()
        ticks += 1
        time.sleep(TICK_SLEEP_S)
    worker.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")
