"""Fixtures for tests/unit/firmware/stm."""

from __future__ import annotations

import threading
import time

import pytest

from tests.unit.firmware.stm.stm_sdk_virtual_peer import (
    StmSdkVirtualPeer,
    create_stm_sdk_virtual_peer,
)


@pytest.fixture
def stm_sdk_virtual_peer(monkeypatch) -> StmSdkVirtualPeer:
    peer = create_stm_sdk_virtual_peer()
    monkeypatch.setattr(
        "firmware.stm.can_transport.open_socketcan_fd",
        lambda _channel, **_kw: peer.host_bus,
    )
    yield peer
    peer.close()


def _pump(peer: StmSdkVirtualPeer, stop: threading.Event, samples: list | None) -> None:
    idle_since = time.monotonic()
    while not stop.is_set():
        if peer.drain():
            idle_since = time.monotonic()
        elif time.monotonic() - idle_since > 0.02:
            peer.idle_tick()
            idle_since = time.monotonic()
        if samples is not None:
            samples.append(
                tuple(peer.leg_duty(leg, motor) for leg in (1, 2) for motor in range(3))
            )
        time.sleep(0.002)


@pytest.fixture
def pumped_peer(stm_sdk_virtual_peer: StmSdkVirtualPeer):
    """The virtual peer serviced by a background thread: SET_DUTY, CALIBRATE and CONFIG_REQUEST
    frames reach the real core boards, replies and STATUS/TELEMETRY flow back, and the boards
    tick on their own while idle. ``peer.duty_samples`` holds (L1 J1..J3, L2 J1..J3) duties,
    one tuple per pump pass."""
    stop = threading.Event()
    samples: list = []
    stm_sdk_virtual_peer.duty_samples = samples
    thread = threading.Thread(
        target=_pump, args=(stm_sdk_virtual_peer, stop, samples), daemon=True
    )
    thread.start()
    yield stm_sdk_virtual_peer
    stop.set()
    thread.join(2.0)
