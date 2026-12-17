"""A stand-in for the ssh client in the SSH tool's tests (P2 B5): it takes ssh's arguments
(``-T -o BatchMode=yes <alias> '<remote command>'``, whatever precedes the alias is ignored), runs
``python -m firmware.stm.control_tool relay`` with the remote command's relay arguments as a
process of its own, with no shell, and pipes its own stdin and stdout to the relay's, as ssh
does. Being a process between the tool and the relay, a test can stop or kill it.

``FAKE_SSH_PIDFILE`` names a file it writes its pid to; ``FAKE_SSH_LOG``, one it writes its argv
to as JSON. ``FAKE_SSH_DELAY_S`` waits that long before starting the relay, as ssh takes time to
connect: what the tool writes meanwhile waits in the pipe and reaches the HAL in one burst. It
has a time limit of its own (60 s): it exits hard, and the relay's stdin closes.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time

REPO = os.environ["FAKE_SSH_REPO"]

threading.Timer(60.0, lambda: os._exit(3)).start()

if os.environ.get("FAKE_SSH_PIDFILE"):
    with open(os.environ["FAKE_SSH_PIDFILE"], "w") as f:
        f.write(str(os.getpid()))
if os.environ.get("FAKE_SSH_LOG"):
    with open(os.environ["FAKE_SSH_LOG"], "w") as f:
        json.dump(sys.argv[1:], f)

tokens = shlex.split(sys.argv[-1])
if "firmware.stm.control_tool" not in tokens or "relay" not in tokens:
    sys.stderr.write(f"fake ssh: not a relay command: {sys.argv[-1]!r}\n")
    os._exit(255)
relay_args = tokens[tokens.index("relay") + 1 :]
time.sleep(float(os.environ.get("FAKE_SSH_DELAY_S") or 0.0))

relay = subprocess.Popen(
    [sys.executable, "-m", "firmware.stm.control_tool", "relay", *relay_args],
    cwd=REPO,
    env={**os.environ, "PYTHONPATH": REPO + os.pathsep + os.environ.get("PYTHONPATH", "")},
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
)


def up() -> None:
    try:
        while True:
            data = os.read(0, 65536)
            if not data:
                break
            relay.stdin.write(data)
            relay.stdin.flush()
    except OSError:
        pass
    try:
        relay.stdin.close()
    except OSError:
        pass


threading.Thread(target=up, daemon=True).start()
try:
    while True:
        data = os.read(relay.stdout.fileno(), 65536)
        if not data:
            break
        while data:
            data = data[os.write(1, data) :]
except OSError:
    pass
os._exit(relay.wait())
