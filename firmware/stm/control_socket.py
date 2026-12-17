"""The HAL's control socket (P2 B4b, decision 4): the SSH tool's commander.

A Unix stream socket at ``$KRABBY_CONTROL_SOCKET``, only when that names a path (decision 9),
owner-only (0600). One JSON object a line each way (``firmware.stm.control_msgs``): the tool
sends ``hello``, a heartbeat every 0.1 s and ``cmd`` lines; the HAL answers each ``cmd`` with an
``ack`` and, once asked, sends ``state`` every 0.1 s. Each connection is one owner
(``tool:<n>``). It is gone when the connection closes (the tool killed, its relay ended), and,
while it owns a routine, when no heartbeat has arrived on time for 0.5 s
(``control_link.Liveness``).

Each connection has a reader thread, which stamps every line on ``time.monotonic`` (the bus
owner's clock) as it is read, and a writer thread with a queue: nothing the bus owner's thread
calls ever waits on a client, so a stopped tool whose socket buffer is full can't stall it.
While a client isn't reading, state messages beyond a short queue are dropped; acks never are.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import queue
import socket
import stat
import struct
import threading
import time
from typing import Any, Mapping

from firmware.stm import control_msgs as msgs
from firmware.stm.control_link import Commanders, Freshness

logger = logging.getLogger(__name__)

SOCKET_ENV = "KRABBY_CONTROL_SOCKET"
STATE_QUEUE_MAX = 8  # state messages waiting on a client that isn't reading: more are dropped
_CLOSE = object()


class _Connection:
    def __init__(self, server: "ControlSocket", sock: socket.socket) -> None:
        self.server = server
        self.sock = sock
        self.freshness = Freshness()
        self.subscribed = False
        self.out: queue.Queue = queue.Queue()
        self.closed = threading.Event()
        info: dict[str, Any] = {}
        try:
            creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            info["peer_pid"], info["peer_uid"], _ = struct.unpack("3i", creds)
        except OSError:
            pass
        self.owner = server.commanders.open("tool", info)

    def start(self) -> None:
        threading.Thread(target=self._read, name=f"control-socket-read {self.owner}", daemon=True).start()
        threading.Thread(target=self._write, name=f"control-socket-write {self.owner}", daemon=True).start()

    # -- reading --

    def _read(self) -> None:
        buf = b""
        reason = "socket closed"
        try:
            while True:
                data = self.sock.recv(65536)
                arrival = time.monotonic()
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        self._line(line, arrival)
                if len(buf) > msgs.MAX_LINE_BYTES:
                    reason = f"socket closed: a line over {msgs.MAX_LINE_BYTES} bytes"
                    break
        except OSError as exc:
            reason = f"socket error: {exc}"
        except Exception:  # noqa: BLE001 - a reader that dies must still end its owner
            logger.exception("control socket %s: reader failed", self.owner)
            reason = "socket closed: reader failed"
        self.close(reason, time.monotonic())

    def _line(self, line: bytes, arrival: float) -> None:
        try:
            msg = json.loads(line)
        except (ValueError, RecursionError):  # UnicodeDecodeError is a ValueError
            msg = None
        if not isinstance(msg, dict):
            self.reply(msgs.ack(None, None, False, "not a JSON object"))
            return
        kind = msg.get("type")
        commanders = self.server.commanders
        if kind == "heartbeat":
            sent = msgs.send_time(msg.get("sent_ms"))
            commanders.liveness.frame(self.owner, arrival, sent)
            if sent is not None:
                self.freshness.judge(arrival, sent)
        elif kind == "cmd":
            commanders.handle(
                self.owner,
                msg,
                arrival,
                judge=lambda sent: self.freshness.judge(arrival, sent),
                since_first=lambda: self.freshness.since_first_ms(arrival),
                reply=self.reply,
                subscribe=self.subscribe,
            )
        elif kind == "hello":
            info = {k: msg.get(k) for k in ("pid", "tty", "host", "via")}
            commanders.update_info(self.owner, info)
        else:
            logger.debug("control socket %s: ignored a %r message", self.owner, kind)

    # -- writing --

    def reply(self, msg: dict[str, Any]) -> None:
        """Queue one message (any thread, never blocking)."""
        if not self.closed.is_set():
            self.out.put(msgs.dumps(msg).encode() + b"\n")

    def subscribe(self, on: bool) -> None:
        self.subscribed = on
        if on:
            self.send_state()

    def send_state(self) -> None:
        if self.out.qsize() >= STATE_QUEUE_MAX:
            return  # the client isn't reading
        self.reply(self.server.commanders.state(self.owner, self.freshness.dropped))

    def _write(self) -> None:
        while True:
            item = self.out.get()
            if item is _CLOSE:
                return
            try:
                self.sock.sendall(item)
            except OSError:
                return

    def close(self, reason: str, arrival: float) -> None:
        if self.closed.is_set():
            return
        self.closed.set()
        self.server.commanders.gone(self.owner, reason, arrival)
        self.server.forget(self)
        self.out.put(_CLOSE)
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


class ControlSocket:
    """The listening socket, its accept thread and its 10 Hz state thread."""

    def __init__(self, path: str, commanders: Commanders) -> None:
        self.path = os.path.abspath(path)
        self.commanders = commanders
        self._sock: socket.socket | None = None
        self._inode: int | None = None
        self._connections: set[_Connection] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def start(self) -> "ControlSocket":
        self._clear_stale()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o177)  # created 0600: no moment when others could connect
        try:
            sock.bind(self.path)
        finally:
            os.umask(old_umask)
        os.chmod(self.path, 0o600)
        self._inode = os.stat(self.path).st_ino
        sock.listen(8)
        self._sock = sock
        threading.Thread(target=self._accept, name="control-socket-accept", daemon=True).start()
        threading.Thread(target=self._states, name="control-socket-state", daemon=True).start()
        logger.info("control socket listening at %s (0600)", self.path)
        return self

    def _clear_stale(self) -> None:
        """Remove a socket a dead HAL left at the path; refuse anything else there."""
        try:
            st = os.lstat(self.path)
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(st.st_mode):
            raise RuntimeError(f"{SOCKET_ENV}: {self.path} exists and is not a socket")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(self.path)
        except OSError as exc:
            if exc.errno not in (errno.ECONNREFUSED, errno.ENOENT):
                raise
            os.unlink(self.path)  # nobody listening: a stale socket
            return
        finally:
            probe.close()
        raise RuntimeError(f"{SOCKET_ENV}: another process is listening at {self.path}")

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                if self._stop.is_set():
                    return
                logger.warning("control socket accept failed", exc_info=True)
                time.sleep(0.1)
                continue
            connection = _Connection(self, conn)
            with self._lock:
                self._connections.add(connection)
            connection.start()

    def _states(self) -> None:
        while not self._stop.wait(msgs.STATE_PERIOD_S):
            with self._lock:
                subscribed = [c for c in self._connections if c.subscribed]
            for connection in subscribed:
                try:
                    connection.send_state()
                except Exception:  # noqa: BLE001 - the next tick tries again
                    logger.debug("control socket state failed", exc_info=True)

    def forget(self, connection: _Connection) -> None:
        with self._lock:
            self._connections.discard(connection)

    def close(self) -> None:
        self._stop.set()
        if self._sock is not None:
            self._sock.close()
        with self._lock:
            connections = list(self._connections)
        for connection in connections:
            connection.close("HAL closing", time.monotonic())
        try:
            if self._inode is not None and os.stat(self.path).st_ino == self._inode:
                os.unlink(self.path)
        except OSError:
            pass


def start_from_env(commanders: Commanders, environ: Mapping[str, str] | None = None) -> ControlSocket | None:
    """The control socket at ``$KRABBY_CONTROL_SOCKET``, or None when it isn't set (decision 9).
    A socket that can't start is logged as an error; the HAL runs on without it."""
    path = (os.environ if environ is None else environ).get(SOCKET_ENV, "").strip()
    if not path:
        return None
    try:
        return ControlSocket(path, commanders).start()
    except Exception:  # noqa: BLE001 - the page and the unit's stop still work
        logger.error("control socket at %s did not start; the tool can't reach this HAL", path, exc_info=True)
        return None
