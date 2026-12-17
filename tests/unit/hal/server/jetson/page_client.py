"""A scripted local page for the commander tests (P2 B4b): aiortc in a thread of its own,
through the portal's ``/ws/browser`` relay, as ``teleop/portal/static/teleop_session.js`` does.

It offers one video line (H.264, ``inactive``: the HAL's offer checks need the line, and no
frame is ever encoded), creates ``krabby-control-v1``, and once connected sends ``control``
frames at 50 Hz (``sent_browser_ms`` from the wall clock, as ``Date.now()``), with
``shift_ms`` taken off to make it late. Everything the robot sends on ``krabby-telemetry-v1`` is
kept with its ``time.monotonic()`` arrival. ``cmd`` sends one P2 command and returns its id.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import threading
import time
from typing import Any

import aiohttp
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

CONTROL_LABEL = "krabby-control-v1"
TELEMETRY_LABEL = "krabby-telemetry-v1"


def stick(on: bool = True) -> dict[str, Any]:
    """Every leg selected (both combos) with the left stick fully forward: every hip drives."""
    if not on:
        return {}
    return {"LT": True, "LB": True, "RT": True, "RB": True, "LY": -1.0}


class PageClient:
    _ids = itertools.count(1)

    def __init__(self, url: str, *, connect_timeout_s: float = 20.0) -> None:
        self.url = url
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, name="page-client", daemon=True)
        self._thread.start()
        self.received: list[tuple[float, str]] = []  # (arrival, raw text) on the telemetry channel
        self.signalling: list[dict] = []
        self.sending = False
        self.override = False
        self.state: dict[str, Any] = {}
        self.shift_ms = 0.0
        self.sent: list[tuple[float, float]] = []  # (time.monotonic(), sent_browser_ms) per control frame
        self.ws = None
        self.pc: RTCPeerConnection | None = None
        self.control = None
        self.telemetry = None
        self._answer: asyncio.Future | None = None
        self._session: aiohttp.ClientSession | None = None
        self.call(self._connect(), connect_timeout_s)

    # -- driving it from the test thread --

    def call(self, coro, timeout_s: float = 10.0):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout_s)

    def now_ms(self) -> float:
        return time.time() * 1000.0 - self.shift_ms

    def cmd(self, name: str, *, sent_ms: Any = "now", v: int = 1, **fields: Any) -> str:
        """Send one ``cmd``; *sent_ms* ``"now"`` stamps it (minus ``shift_ms``), None leaves it out."""
        cmd_id = f"c{next(self._ids)}"
        msg: dict[str, Any] = {"type": "cmd", "v": v, "id": cmd_id, "name": name, **fields}
        if sent_ms == "now":
            msg["sent_ms"] = self.now_ms()
        elif sent_ms is not None:
            msg["sent_ms"] = sent_ms
        self.call(self._send(msg))
        return cmd_id

    def messages(self, kind: str | None = None) -> list[tuple[float, dict]]:
        out = []
        for arrival, text in list(self.received):
            msg = json.loads(text)
            if kind is None or msg.get("type") == kind:
                out.append((arrival, msg))
        return out

    def ack(self, cmd_id: str, timeout_s: float = 3.0) -> dict:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            for _, msg in self.messages("ack"):
                if msg.get("id") == cmd_id:
                    return msg
            time.sleep(0.005)
        raise AssertionError(f"no ack for {cmd_id}: {self.messages('ack')}")

    def last_sent(self) -> tuple[float, float]:
        return self.sent[-1]

    def close_channel(self) -> float:
        return self.call(self._close_channel())

    def close_pc(self) -> float:
        return self.call(self._close_pc())

    def close_ws(self) -> float:
        return self.call(self._close_ws())

    def reoffer(self, timeout_s: float = 20.0) -> float:
        """A second offer on the same signalling socket (the camera's Apply); returns its send time."""
        return self.call(self._reoffer(), timeout_s)

    def close(self) -> None:
        try:
            self.call(self._shutdown(), 10.0)
        except Exception:  # noqa: BLE001 - teardown
            pass
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(5.0)

    # -- on the client's loop --

    async def _connect(self) -> None:
        self._session = aiohttp.ClientSession()
        self.ws = await self._session.ws_connect(self.url)
        self._tasks = [
            asyncio.ensure_future(self._read_signalling()),
            asyncio.ensure_future(self._control_loop()),
        ]
        await self.ws.send_str(json.dumps({"type": "hello", "version": 1}))
        await self._offer()

    async def _read_signalling(self) -> None:
        async for msg in self.ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            payload = json.loads(msg.data)
            self.signalling.append(payload)
            if payload.get("type") in ("answer", "error") and self._answer is not None and not self._answer.done():
                self._answer.set_result(payload)

    async def _offer(self) -> None:
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))  # host candidates only
        pc.addTransceiver("video", direction="inactive")
        control = pc.createDataChannel(CONTROL_LABEL, ordered=True)
        telemetry_open = asyncio.get_running_loop().create_future()

        @pc.on("datachannel")
        def _on_datachannel(channel) -> None:
            if channel.label != TELEMETRY_LABEL:
                return
            self.telemetry = channel

            @channel.on("message")
            def _on_message(message) -> None:
                self.received.append((time.monotonic(), message))

            if not telemetry_open.done():
                telemetry_open.set_result(None)

        await pc.setLocalDescription(await pc.createOffer())
        while pc.iceGatheringState != "complete":
            await asyncio.sleep(0.01)
        self._answer = asyncio.get_running_loop().create_future()
        self.offer_sent_at = time.monotonic()
        await self.ws.send_str(json.dumps({"type": "offer", "sdp": pc.localDescription.sdp, "catalog_ids": []}))
        answer = await asyncio.wait_for(self._answer, 15.0)
        if answer.get("type") != "answer":
            raise AssertionError(f"offer refused: {answer}")
        await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type="answer"))
        while control.readyState != "open":
            await asyncio.sleep(0.01)
        await asyncio.wait_for(telemetry_open, 15.0)
        self.pc, self.control = pc, control

    async def _control_loop(self) -> None:
        while True:
            await asyncio.sleep(0.02)
            if self.sending and self.control is not None and self.control.readyState == "open":
                sent_ms = self.now_ms()
                self.control.send(
                    json.dumps(
                        {
                            "type": "control",
                            "sent_browser_ms": sent_ms,
                            "operator_override": self.override,
                            "state": self.state,
                        }
                    )
                )
                self.sent.append((time.monotonic(), sent_ms))

    async def _send(self, msg: dict) -> None:
        self.control.send(json.dumps(msg))

    async def _close_channel(self) -> float:
        at = time.monotonic()
        self.control.close()
        return at

    async def _close_pc(self) -> float:
        at = time.monotonic()
        await self.pc.close()
        return at

    async def _close_ws(self) -> float:
        at = time.monotonic()
        await self.ws.close()
        return at

    async def _reoffer(self) -> float:
        old = self.pc
        self.control = None
        await self._offer()
        if old is not None:
            await old.close()
        return self.offer_sent_at

    async def _shutdown(self) -> None:
        self.sending = False
        for task in getattr(self, "_tasks", []):
            task.cancel()
        if self.pc is not None:
            await self.pc.close()
        if self.ws is not None:
            await self.ws.close()
        if self._session is not None:
            await self._session.close()
