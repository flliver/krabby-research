"""PairingBroker pairs the oldest waiting browser with the NEWEST waiting robot.

A HAL that reconnects leaves its old robot socket queued, and that socket can stay open
(half-open) without ever reading again. Pairing robots FIFO handed the browser that dead
socket (bench patch 4, 12-13). These tests drive the broker's matcher directly with fake
sockets, so the pairing order is deterministic.
"""

from __future__ import annotations

import asyncio

import pytest

from teleop.portal import relay


class _FakeWs:
    """Stands in for ``web.WebSocketResponse``: the matcher only reads ``closed``."""

    def __init__(self, name: str, closed_after_reads: int | None = None) -> None:
        self.name = name
        self._reads = 0
        self._closed_after = closed_after_reads

    @property
    def closed(self) -> bool:
        self._reads += 1
        return self._closed_after is not None and self._reads > self._closed_after


async def _pairs_for(monkeypatch: pytest.MonkeyPatch, joins: list[tuple[str, _FakeWs]], n_pairs: int):
    pairs: list[tuple[str, str]] = []
    paired = asyncio.Event()

    async def _fake_relay(b_ws, r_ws) -> None:
        pairs.append((b_ws.name, r_ws.name))
        if len(pairs) >= n_pairs:
            paired.set()

    monkeypatch.setattr(relay, "_relay_ws", _fake_relay)
    broker = relay.PairingBroker()
    loop = asyncio.get_running_loop()
    for role, ws in joins:
        await broker._inbox.put((role, ws, loop.create_future()))
    await broker.start()
    try:
        await asyncio.wait_for(paired.wait(), timeout=2.0)
    finally:
        await broker.stop()
    return pairs


def test_browser_pairs_with_newest_robot(monkeypatch: pytest.MonkeyPatch) -> None:
    joins = [
        ("robot", _FakeWs("robot-old")),  # stale: the HAL reconnected, this one never reads again
        ("robot", _FakeWs("robot-new")),
        ("browser", _FakeWs("browser")),
    ]
    pairs = asyncio.run(_pairs_for(monkeypatch, joins, 1))
    assert pairs == [("browser", "robot-new")]


def test_robot_requeued_after_closed_browser_stays_newest(monkeypatch: pytest.MonkeyPatch) -> None:
    # browser-1 is open when queued (first ``closed`` read) and closed when paired (second read).
    # The robot it was popped with must go back on the newest end, so browser-2 still gets it.
    joins = [
        ("robot", _FakeWs("robot-old")),
        ("robot", _FakeWs("robot-new")),
        ("browser", _FakeWs("browser-1", closed_after_reads=1)),
        ("browser", _FakeWs("browser-2")),
    ]
    pairs = asyncio.run(_pairs_for(monkeypatch, joins, 1))
    assert pairs == [("browser-2", "robot-new")]
