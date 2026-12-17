"""Desk rig only (P2 B2): a stand-in camera that blocks the HAL loop as the ZED's grab() does.

``ZedCamera.get_camera_frames`` waits in pyzed's ``grab()``: a C call that releases the GIL
and isn't cut short by a signal, so the HAL main thread can't run its SIGTERM handler until
the grab returns. This camera blocks the same way, through ``krabby_rig_block_ms`` in the
firmware host library (a C wait that restarts on EINTR), for ``block_ms`` each frame, and
once for ``stall_s`` after ``stall_at_s``. It returns zero RGB-D frames at the catalog shape.

The HAL uses it as the primary camera when ``KRABBY_RIG_CAMERA`` is set
(``block_ms=33,stall_at_s=5,stall_s=1``), and only when every CAN bus is virtual: see
``JetsonHalServer.initialize_cameras``. Unset, nothing changes.
"""

from __future__ import annotations

import ctypes
import logging
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

RIG_CAMERA_ENV = "KRABBY_RIG_CAMERA"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StandinSchedule:
    """How long each grab blocks, and one stall: ``stall_s`` long, ``stall_at_s`` after open."""

    block_ms: int = 33
    stall_at_s: Optional[float] = None
    stall_s: float = 0.0


def parse_rig_camera_spec(spec: str) -> StandinSchedule:
    """``block_ms=33,stall_at_s=5,stall_s=1`` (any subset; empty = defaults)."""
    fields: dict[str, str] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"{RIG_CAMERA_ENV}: expected key=value, got {part!r}")
        fields[key.strip()] = value.strip()
    unknown = set(fields) - {"block_ms", "stall_at_s", "stall_s"}
    if unknown:
        raise ValueError(f"{RIG_CAMERA_ENV}: unknown keys {sorted(unknown)}")
    schedule = StandinSchedule(
        block_ms=int(fields.get("block_ms", 33)),
        stall_at_s=float(fields["stall_at_s"]) if "stall_at_s" in fields else None,
        stall_s=float(fields.get("stall_s", 0.0)),
    )
    if schedule.block_ms < 0 or schedule.stall_s < 0:
        raise ValueError(f"{RIG_CAMERA_ENV}: times must be >= 0")
    return schedule


def rig_camera_schedule_from_env() -> Optional[StandinSchedule]:
    """The schedule ``KRABBY_RIG_CAMERA`` asks for, or None when it is unset or empty."""
    spec = os.environ.get(RIG_CAMERA_ENV, "").strip()
    return parse_rig_camera_spec(spec) if spec else None


def load_block_ms() -> Callable[[int], None]:
    """``krabby_rig_block_ms`` from the firmware host library (built on demand)."""
    from firmware.sim.can_board_bridge import _ensure_built, stm_host_library_candidates

    path = stm_host_library_candidates()[0]
    _ensure_built(path)
    lib = ctypes.CDLL(str(path))  # CDLL releases the GIL for the call
    try:
        fn = lib.krabby_rig_block_ms
    except AttributeError as exc:
        raise RuntimeError(
            f"{path} has no krabby_rig_block_ms: rebuild it (make -C firmware host-stm)"
        ) from exc
    fn.argtypes = [ctypes.c_uint32]
    fn.restype = None
    return lambda ms: fn(ctypes.c_uint32(max(0, int(ms))))


class RigStandinCamera:
    """``RgbDepthCamera`` for the desk rig: zero frames, each grab blocking in C."""

    def __init__(
        self,
        schedule: StandinSchedule,
        rgb_shape: Optional[tuple[int, int, int]],
        depth_shape: Optional[tuple[int, int]],
        *,
        block_ms: Optional[Callable[[int], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.schedule = schedule
        self._block = block_ms or load_block_ms()
        self._clock = clock
        self._opened = clock()
        self._stalled = False
        # When the one stall began (the clock's value as its grab started), for the tests.
        self.stall_started_mono: Optional[float] = None
        self._rgb = None if rgb_shape is None else np.zeros(rgb_shape, dtype=np.uint8)
        self._depth = None if depth_shape is None else np.zeros(depth_shape, dtype=np.float32)
        self._ready = True
        self.grabs = 0

    def _block_ms_now(self) -> float:
        ms = float(self.schedule.block_ms)
        at = self.schedule.stall_at_s
        if not self._stalled and at is not None and self._clock() - self._opened >= at:
            self._stalled = True
            self.stall_started_mono = self._clock()
            logger.info(
                "stand-in camera stall begins (mono=%.6f, %.3f s)",
                self.stall_started_mono,
                self.schedule.stall_s,
            )
            ms += self.schedule.stall_s * 1000.0
        return ms

    def get_camera_frames(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        self._block(int(round(self._block_ms_now())))
        self.grabs += 1
        return self._rgb, self._depth

    def is_ready(self) -> bool:
        return self._ready

    def close(self) -> None:
        self._ready = False
