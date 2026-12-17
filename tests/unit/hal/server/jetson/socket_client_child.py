"""A scripted tool for the commander tests (P2 B4b): a process of its own on the HAL's control
socket, so a test can kill it (SIGKILL) or stop it (SIGSTOP).

``python socket_client_child.py <repo> <socket path>``. It sends ``hello`` then a heartbeat
every ``HEARTBEAT_PERIOD_S`` (``sent_ms`` from the wall clock, minus the shift). It reads one
JSON request a line on stdin:

- ``{"op": "cmd", "name": ..., "sent_ms": "now" | null | <number>, ...fields}``
- ``{"op": "shift", "ms": 600}``: heartbeats and later commands that much late;
- ``{"op": "heartbeat", "on": false}``: stop heartbeating (the process stays up).

With ``KCS_HEARTBEAT=0`` in its environment it starts with heartbeats off.

On stdout: ``CONNECTED <mono>`` once its hello is sent, ``SENT {json}`` for each command, ``HB <mono> <sent_ms>`` for each heartbeat,
``RECV <mono> <line>`` for each line from the HAL, and ``EOF <mono>`` if the HAL closes.
The child has a time limit of its own (60 s).
"""

from __future__ import annotations

import itertools
import json
import os
import socket
import sys
import threading
import time

REPO, PATH = sys.argv[1], sys.argv[2]
sys.path.insert(0, REPO)

from firmware.stm import control_msgs as msgs  # noqa: E402

threading.Timer(60.0, lambda: os._exit(3)).start()

out_lock = threading.Lock()
send_lock = threading.Lock()
shift_ms = 0.0
heartbeat_on = os.environ.get("KCS_HEARTBEAT", "1") != "0"
ids = itertools.count(1)


def say(line: str) -> None:
    with out_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def now_ms() -> float:
    return time.time() * 1000.0 - shift_ms


sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(PATH)


def send(msg: dict) -> None:
    with send_lock:
        sock.sendall((msgs.dumps(msg) + "\n").encode())


def read() -> None:
    buf = b""
    while True:
        data = sock.recv(65536)
        mono = time.monotonic()
        if not data:
            say(f"EOF {mono:.6f}")
            return
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            say(f"RECV {mono:.6f} {line.decode()}")


def heartbeats() -> None:
    while True:
        if heartbeat_on:
            sent = now_ms()
            send(msgs.heartbeat(sent))
            say(f"HB {time.monotonic():.6f} {sent:.3f}")
        time.sleep(msgs.HEARTBEAT_PERIOD_S)


send(msgs.hello(pid=os.getpid(), tty=None, host=socket.gethostname(), via="local"))
say(f"CONNECTED {time.monotonic():.6f}")
threading.Thread(target=read, daemon=True).start()
threading.Thread(target=heartbeats, daemon=True).start()

for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    op = req.pop("op")
    if op == "shift":
        shift_ms = float(req["ms"])
    elif op == "heartbeat":
        heartbeat_on = bool(req["on"])
    elif op == "cmd":
        name = req.pop("name")
        sent = req.pop("sent_ms", "now")
        msg = {"type": "cmd", "v": req.pop("v", msgs.VERSION), "id": f"t{next(ids)}", "name": name, **req}
        if sent == "now":
            msg["sent_ms"] = now_ms()
        elif sent is not None:
            msg["sent_ms"] = sent
        send(msg)
        say("SENT " + json.dumps({"id": msg["id"], "name": name, "mono": time.monotonic()}))
os._exit(0)
