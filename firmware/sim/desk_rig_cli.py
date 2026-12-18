"""The desk rig's vcan0 form (P2 B2): run the boards on vcan0, inject, read status.

    python -m firmware.sim.desk_rig_cli run --layout six --iface vcan0 --duration 600
    python -m firmware.sim.desk_rig_cli status
    python -m firmware.sim.desk_rig_cli inject fault --node 2 --joint 1
    python -m firmware.sim.desk_rig_cli inject imu --slot zed --roll 0.1
    python -m firmware.sim.desk_rig_cli inject joint --node 1 --joint 2 --preset yh8 --hall-sign -1
    python -m firmware.sim.desk_rig_cli inject no-config --node 1

``run`` refuses any interface that isn't vcan (``firmware.sim.rig_guard``) before it opens a
socket, needs a time limit (``--duration``), and serves injections on an owner-only Unix
socket (default ``$XDG_RUNTIME_DIR/krabby-desk-rig.sock``). Joints are 1..3 here, as on the
wire. See ``scripts/desk-rig/RUNBOOK.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import stat
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any

from firmware.sim.rig_guard import NotVirtualError, require_virtual

logger = logging.getLogger("desk_rig")

ONE_BUS_LAYOUTS = ("six", "one")


def default_socket_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime and Path(runtime).is_dir():
        return Path(runtime) / "krabby-desk-rig.sock"
    return Path(f"/tmp/krabby-desk-rig-{os.getuid()}.sock")


# --- commands (shared by the socket server and its tests) -----------------------------------


def apply_command(rig: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Run one injection or status request against a ``RigBoards``; returns the reply."""
    cmd = request.get("cmd")
    node = request.get("node")
    joint = request.get("joint")
    motor = None if joint is None else int(joint) - 1
    on = bool(request.get("on", True))
    if cmd == "status":
        return {"ok": True, "status": rig.snapshot()}
    if cmd == "fault":
        rig.set_driver_fault(int(node), motor, on)
    elif cmd == "sensor_error":
        rig.set_sensor_error(int(node), on)
    elif cmd == "current":
        rig.set_current(int(node), motor, request.get("ma"))
    elif cmd == "freeze":
        rig.freeze(int(node), on)
    elif cmd == "reboot":
        rig.reboot(int(node))
    elif cmd == "no_config":
        rig.erase_config(int(node))
    elif cmd == "joint":
        from dataclasses import replace

        from firmware.sim.desk_rig import PRESETS

        params = replace(
            PRESETS[str(request.get("preset", "default"))],
            **{k: int(request[k]) for k in ("drive_sign", "pot_sign", "hall_sign") if request.get(k) is not None},
        )
        x = request.get("x")
        rig.set_joint(int(node), motor, params, None if x is None else float(x))
    elif cmd == "jam":
        x = request.get("x")
        rig.jam(int(node), motor, None if x is None else float(x))
    elif cmd == "dead_bus":
        rig.kill_bus(str(request["bus"]), on)
    elif cmd == "delay":
        rig.delay_frames(
            float(request["ms"]) / 1000.0, node=None if node is None else int(node), bus=request.get("bus")
        )
    elif cmd == "imu":
        rig.imu_stream(
            str(request["slot"]),
            rate_hz=float(request.get("rate_hz", 100.0)),
            valid=bool(request.get("valid", True)),
            roll=float(request.get("roll", 0.0)),
            pitch=float(request.get("pitch", 0.0)),
            gyro=tuple(request.get("gyro", (0.0, 0.0, 0.0))),
            accel=tuple(request.get("accel", (0.0, 0.0, 9.81))),
        )
    elif cmd == "imu_stop":
        rig.imu_stop(str(request["slot"]))
    else:
        return {"ok": False, "error": f"unknown cmd {cmd!r}"}
    return {"ok": True}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        for line in self.rfile:
            try:
                reply = apply_command(self.server.rig, json.loads(line))  # type: ignore[attr-defined]
            except Exception as exc:  # noqa: BLE001 - a bad request gets an error reply
                reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            self.wfile.write((json.dumps(reply) + "\n").encode())
            self.wfile.flush()


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def serve_socket(rig: Any, path: Path) -> _Server:
    """Serve *rig*'s commands on an owner-only Unix socket at *path* (a thread)."""
    if path.exists() or path.is_symlink():
        if not stat.S_ISSOCK(path.lstat().st_mode):
            raise RuntimeError(f"{path}: exists and isn't a socket; not removing it")
        if _socket_alive(path):
            raise RuntimeError(f"{path}: another desk rig is already serving there")
        path.unlink()
    old = os.umask(0o077)
    try:
        server = _Server(str(path), _Handler)
    finally:
        os.umask(old)
    os.chmod(path, 0o600)
    server.rig = rig  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, name="desk-rig-socket", daemon=True).start()
    return server


def _socket_alive(path: Path) -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            sock.connect(str(path))
        return True
    except OSError:
        return False


def send_request(path: Path, request: dict[str, Any], timeout_s: float = 5.0) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        sock.connect(str(path))
        sock.sendall((json.dumps(request) + "\n").encode())
        data = b""
        while not data.endswith(b"\n"):
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data)


# --- run ------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> int:
    # The guard comes first: nothing is opened on an interface that isn't vcan.
    try:
        require_virtual(args.iface)
    except NotVirtualError as exc:
        print(f"desk rig: refused: {exc}", file=sys.stderr)
        return 2
    if args.duration <= 0:
        print("desk rig: --duration must be positive", file=sys.stderr)
        return 2

    from firmware.sim.desk_rig import LAYOUTS, RigBoards
    from firmware.stm import can_transport

    layout = LAYOUTS[args.layout].on_interface(args.iface)
    bus = can_transport.open_socketcan_fd(args.iface)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    rig = RigBoards(layout, {args.iface: bus})
    server = None
    try:
        with rig:
            server = serve_socket(rig, args.socket)
            logger.info(
                "desk rig up: layout %s on %s, nodes %s, socket %s, for %.0f s",
                layout.name,
                args.iface,
                list(layout.nodes),
                args.socket,
                args.duration,
            )
            deadline = time.monotonic() + args.duration
            while not stop.is_set() and time.monotonic() < deadline:
                if not rig.alive:
                    logger.error("desk rig pump died")
                    return 1
                stop.wait(0.2)
            logger.info("desk rig stopping (%s)", "signal" if stop.is_set() else "duration")
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
            args.socket.unlink(missing_ok=True)
    return 0


# --- the command line -----------------------------------------------------------------------


def _inject_request(args: argparse.Namespace) -> dict[str, Any]:
    what = args.what
    on = not getattr(args, "off", False)
    if what == "fault":
        return {"cmd": "fault", "node": args.node, "joint": args.joint, "on": on}
    if what == "sensor-error":
        return {"cmd": "sensor_error", "node": args.node, "on": on}
    if what == "current":
        return {"cmd": "current", "node": args.node, "joint": args.joint, "ma": None if args.clear else args.ma}
    if what == "freeze":
        return {"cmd": "freeze", "node": args.node, "on": on}
    if what == "reboot":
        return {"cmd": "reboot", "node": args.node}
    if what == "no-config":
        return {"cmd": "no_config", "node": args.node}
    if what == "joint":
        return {
            "cmd": "joint", "node": args.node, "joint": args.joint, "preset": args.preset, "x": args.x,
            "drive_sign": args.drive_sign, "pot_sign": args.pot_sign, "hall_sign": args.hall_sign,
        }
    if what == "jam":
        return {"cmd": "jam", "node": args.node, "joint": args.joint, "x": None if args.off else args.x}
    if what == "dead-bus":
        return {"cmd": "dead_bus", "bus": args.bus, "on": on}
    if what == "delay":
        return {"cmd": "delay", "node": args.node, "bus": args.bus, "ms": args.ms}
    if what == "imu":
        return {
            "cmd": "imu",
            "slot": args.slot,
            "rate_hz": args.rate,
            "valid": not args.invalid,
            "roll": args.roll,
            "pitch": args.pitch,
            "gyro": list(args.gyro),
            "accel": list(args.accel),
        }
    if what == "imu-stop":
        return {"cmd": "imu_stop", "slot": args.slot}
    raise ValueError(what)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m firmware.sim.desk_rig_cli", description=__doc__.split("\n\n")[0])
    parser.add_argument("--socket", type=Path, default=None, help="injection socket path")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run the rig's boards on a vcan interface")
    p_run.add_argument("--layout", choices=ONE_BUS_LAYOUTS, default="six")
    p_run.add_argument("--iface", default="vcan0")
    p_run.add_argument("--duration", type=float, required=True, help="time limit, seconds")

    sub.add_parser("status", help="the rig's boards and joints (JSON)")

    p_inj = sub.add_parser("inject", help="inject a fault, a freeze, IMU samples, ...")
    what = p_inj.add_subparsers(dest="what", required=True)
    for name in ("fault", "current"):
        p = what.add_parser(name)
        p.add_argument("--node", type=int, required=True)
        p.add_argument("--joint", type=int, choices=(1, 2, 3), required=True)
        if name == "fault":
            p.add_argument("--off", action="store_true")
        else:
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--ma", type=int)
            group.add_argument("--clear", action="store_true")
    for name in ("sensor-error", "freeze"):
        p = what.add_parser(name)
        p.add_argument("--node", type=int, required=True)
        p.add_argument("--off", action="store_true")
    what.add_parser("reboot").add_argument("--node", type=int, required=True)
    what.add_parser("no-config", help="erase the board's config page and reset it (NO_CONFIG)").add_argument(
        "--node", type=int, required=True
    )
    p = what.add_parser("joint", help="put a joint model on one motor (P3a A9)")
    p.add_argument("--node", type=int, required=True)
    p.add_argument("--joint", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--preset", choices=("default", "sla08", "yh8"), default="default")
    p.add_argument("--x", type=float, default=None, help="where on the stroke, 0..1 (default: where it is)")
    for sign in ("drive-sign", "pot-sign", "hall-sign"):
        p.add_argument(f"--{sign}", type=int, choices=(1, -1), default=None)
    p = what.add_parser("jam", help="jam a joint mid-stroke: it can't pass X, and draws the VREF limit there (P3a A7)")
    p.add_argument("--node", type=int, required=True)
    p.add_argument("--joint", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--x", type=float, default=None, help="where on the stroke, 0 < X < 1")
    p.add_argument("--off", action="store_true", help="clear the jam")
    p = what.add_parser("dead-bus")
    p.add_argument("--bus", required=True)
    p.add_argument("--off", action="store_true")
    p = what.add_parser("delay")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--node", type=int)
    target.add_argument("--bus")
    p.add_argument("--ms", type=float, required=True, help="0 clears")
    p = what.add_parser("imu")
    p.add_argument("--slot", choices=("zed", "separate"), required=True)
    p.add_argument("--rate", type=float, default=100.0)
    p.add_argument("--invalid", action="store_true")
    p.add_argument("--roll", type=float, default=0.0)
    p.add_argument("--pitch", type=float, default=0.0)
    p.add_argument("--gyro", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    p.add_argument("--accel", type=float, nargs=3, default=(0.0, 0.0, 9.81))
    what.add_parser("imu-stop").add_argument("--slot", choices=("zed", "separate"), required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    args.socket = args.socket or default_socket_path()
    if args.command == "run":
        return run(args)
    request = {"cmd": "status"} if args.command == "status" else _inject_request(args)
    try:
        reply = send_request(args.socket, request)
    except OSError as exc:
        print(f"desk rig: no rig at {args.socket}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(reply, indent=2))
    return 0 if reply.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
