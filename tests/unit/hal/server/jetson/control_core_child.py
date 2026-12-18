"""A HAL child for the control-core tests (P2 B4a): main's portal HAL in a process of its own,
on B2's in-process rig, with the bus owner behind ``--control-core``.

``python control_core_child.py <repo> <capture file> <layout>``. The HAL's arguments come from
``$CC_HAL_ARGS`` (a JSON list). The child writes an independent capture of every rig channel to
the capture file, unbuffered (``run_log_helpers.Capture``). Layout ``vcan0`` runs no rig and
writes no capture: the HAL opens ``vcan0`` itself, and the socketcan test runs the rig as its own
process and captures the bus. The child reads one JSON request a line on
stdin, answering each with a ``DRIVER {json}`` line on stdout: the bus owner's API and the rig's
injections, standing in for B4b's commanders. ``CC_FAIL_OWNER=1`` makes building the owner
raise. The child has a time limit of its own (``CC_TIME_LIMIT_S``, 120 s): it SIGTERMs itself
then, and exits hard 20 s later, so a SIGKILL from the test still reaches the HAL itself.
``{"op": "inject", "what": "freeze|reboot|sensor_error|driver_fault", "node": n}`` acts on the rig's
boards (B5's watch test). ``CC_CLOSE_JOIN_S`` shortens the owner's close() join. At the run log's close, from main's
``finally``, the child reports the process's wakeup fd (``DRIVER {"op": "wakeup_fd_at_log_close"}``).
``CC_COMMISSION=1`` (P3a): before the HAL starts, SAVE every rig board's config (the rig boots
them with NO_CONFIG) and point ``KRABBY_CALIBRATION_FILE`` at a file, beside the capture,
listing every joint at the boards' default 100 mV, so teleop isn't masked.
"""

from __future__ import annotations

import functools
import json
import os
import signal
import sys
import threading
import time

REPO, CAP_PATH, LAYOUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, REPO)


def _expire() -> None:
    """The child's time limit: SIGTERM itself (the HAL stops as for any SIGTERM), then exit hard."""
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(20.0)
    os._exit(3)


_limit = threading.Timer(float(os.environ.get("CC_TIME_LIMIT_S", "120")), _expire)
_limit.daemon = True
_limit.start()

import numpy as np  # noqa: E402

from firmware.sim.desk_rig import in_process_rig  # noqa: E402
from firmware.stm import bus_owner as bus_owner_mod  # noqa: E402
from firmware.stm import run_log  # noqa: E402
from tests.unit.firmware.stm.run_log_helpers import Capture  # noqa: E402

# The 10 GB floor must not depend on the test machine's free space.
_open_run_log = functools.partial(run_log.open_run_log, floor_bytes=0)


def _open_and_report(*args, **kwargs):
    """Open the run log; at its close (main's ``finally``, last), report the wakeup fd."""
    log = _open_run_log(*args, **kwargs)
    close = log.close

    def close_and_report() -> None:
        if threading.current_thread() is threading.main_thread():
            fd = signal.set_wakeup_fd(-1)
            signal.set_wakeup_fd(fd, warn_on_full_buffer=False)
            owner = getattr(holder.get("hal"), "bus_owner", None)
            say(op="wakeup_fd_at_log_close", fd=fd, run_log=log.wakeup_fd,
                owner=None if owner is None else owner.signal_fd)
        close()

    log.close = close_and_report
    return log


run_log.open_run_log = _open_and_report

if os.environ.get("CC_CLOSE_JOIN_S"):
    bus_owner_mod.CLOSE_JOIN_S = float(os.environ["CC_CLOSE_JOIN_S"])

if os.environ.get("CC_LOCAL_ICE") == "1":
    # The commander tests (B4b): host candidates only, so no test reaches a public STUN
    # server, and a quick reconnect to the test's portal after each page session.
    from teleop.edge import robot_settings  # noqa: E402

    robot_settings.BUILTIN_STUN_SERVERS = []
    robot_settings.STUN_TURN_SERVERS = []
    robot_settings.SERVER_RECONNECT_S = 0.5

if os.environ.get("CC_FAIL_OWNER") == "1":

    def _failing_owner(*_a, **_k):
        raise RuntimeError("test: building the bus owner failed")

    bus_owner_mod.BusOwner = _failing_owner  # type: ignore[misc,assignment]

import hal.server.jetson.main_model as main_model  # noqa: E402

holder: dict = {}
_create = main_model.create_hal_server


def _create_and_keep(*args, **kwargs):
    hal = _create(*args, **kwargs)
    holder["hal"] = hal
    return hal


main_model.create_hal_server = _create_and_keep


def say(**fields) -> None:
    print("DRIVER " + json.dumps(fields, default=repr), flush=True)


def _push(hal, n: int) -> dict:
    """Push *n* operator commands at 50 Hz through a HalClient PUSH (HWM 5), never blocking."""
    import zmq

    from hal.client.client import HalClient
    from hal.client.config import HalClientConfig
    from hal.client.data_structures.hardware import JointCommand, JointCommandSource

    client = HalClient(
        HalClientConfig(
            observation_endpoint=main_model.INPROC_OBSERVATION_ENDPOINT,
            command_endpoint=main_model.INPROC_COMMAND_ENDPOINT,
        ),
        context=hal.get_transport_context(),
    )
    client.initialize()
    names = hal.robot_definition.get_joint_names()
    blocked = 0
    for k in range(n):
        cmd = JointCommand(
            _joint_positions=np.full(len(names), 0.5, dtype=np.float32),
            timestamp_ns=time.time_ns(),
            observation_timestamp_ns=time.time_ns(),
            joint_names=tuple(names),
            source=JointCommandSource.OPERATOR,
        )
        try:
            client.command_socket.send(cmd.to_bytes(), zmq.NOBLOCK)
        except zmq.Again:
            blocked += 1
        time.sleep(0.02)
    client.close()
    return {"pushed": n, "blocked": blocked}


def _hold(hal, owner) -> None:
    """Hold the owner's thread in its teleop drain until its close() has given up on it."""
    holding = threading.Event()
    get = hal.get_joint_command

    def held_get(*args, **kwargs):
        while holding.is_set():
            time.sleep(0.005)
        return get(*args, **kwargs)

    close = owner.close

    def close_then_let_go(*args, **kwargs):
        ended = close(*args, **kwargs)
        say(op="close", ended=ended, alive=owner._thread.is_alive())
        holding.clear()
        owner._thread.join(2.0)
        return ended

    holding.set()
    hal.get_joint_command = held_get
    owner.close = close_then_let_go


def driver(rig) -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        op = req.pop("op")
        hal = holder.get("hal")
        owner = getattr(hal, "bus_owner", None)
        try:
            if op == "status":
                say(op=op, has_hal=hal is not None, has_owner=owner is not None,
                    status=None if owner is None else owner.status())
            elif op == "release":
                arrival = time.monotonic()
                ack = owner.release("driver", arrival=arrival).result(timeout=2.0)
                say(op=op, arrival=arrival, ack=ack.as_dict())
            elif op == "override_off":
                owner.teleop_override(False)
                say(op=op)
            elif op == "start":
                arrival = time.monotonic()
                ack = owner.routine_start(
                    req["name"], req.get("args", {}), limit_s=req["limit_s"],
                    owner="driver", source="driver", arrival=arrival,
                ).result(timeout=2.0)
                say(op=op, arrival=arrival, ack=ack.as_dict())
            elif op == "stop":
                arrival = time.monotonic()
                ack = owner.stop("driver", arrival=arrival).result(timeout=2.0)
                say(op=op, arrival=arrival, ack=ack.as_dict())
            elif op == "kill_bus":
                if rig is None:
                    raise RuntimeError("no in-process rig (vcan0 mode)")
                at = time.monotonic()
                rig.boards.kill_bus(req["bus"])
                say(op=op, at=at)
            elif op == "inject":  # a board fault, freeze or reboot on the rig (the SSH tool's watch test)
                if rig is None:
                    raise RuntimeError("no in-process rig (vcan0 mode)")
                what, node, on = req["what"], int(req["node"]), req.get("on", True)
                if what == "freeze":
                    rig.boards.freeze(node, on)
                elif what == "reboot":
                    rig.boards.reboot(node)
                elif what == "sensor_error":
                    rig.boards.set_sensor_error(node, on)
                elif what == "driver_fault":
                    rig.boards.set_driver_fault(node, int(req["motor"]), on)
                else:
                    raise ValueError(f"unknown injection {what!r}")
                say(op=op, what=what, node=node)
            elif op == "break_observation":
                def _raise() -> None:
                    say(op="raised", at=time.monotonic())
                    raise RuntimeError("test: set_observation failed")

                hal.set_observation = _raise
                say(op=op)
            elif op == "push":
                say(op=op, **_push(hal, int(req["n"])))
            elif op == "hold":
                _hold(hal, owner)
                say(op=op)
            elif op == "camera":
                stalls = [getattr(c, "stall_started_mono", None) for c in hal._hal_rgbd_cameras.values()]
                say(op=op, stall_started_mono=next((s for s in stalls if s is not None), None))
            else:
                say(op=op, error=f"unknown op {op!r}")
        except Exception as exc:  # noqa: BLE001 - report it; the test decides
            say(op=op, error=repr(exc))


def _commission(rig) -> None:
    """``CC_COMMISSION=1``: SAVE every board (nothing else sends yet) and write the file."""
    from firmware.stm import calibration_file, ids
    from firmware.stm.mcu_can import KrabbyMCUCANSDK

    channels = tuple(name for name, _ in rig.boards.layout.buses)
    nodes = [n for _, legs in rig.boards.layout.buses for n in legs]
    sdk = KrabbyMCUCANSDK(interfaces=channels)
    sdk.connect()
    try:
        for n in nodes:
            reply = sdk.config_save(n, timeout_s=2.0)
            assert reply.ok, reply
    finally:
        sdk.close()
    stamp = {"date": "2026-12-17T00:00:00Z", "commit": "cc-child", "run_log": None}
    doc = {
        "schema": calibration_file.SCHEMA,
        "joints": {calibration_file.joint_key(n, j): {**stamp, "saved_vref_mv": 100} for n in nodes for j in ids.JOINT_IDS},
        "types": {},
        "units": {},
    }
    path = os.path.join(os.path.dirname(os.path.abspath(CAP_PATH)), "calibration.json")
    with open(path, "w") as f:
        json.dump(doc, f)
    os.environ[calibration_file.CALIBRATION_FILE_ENV] = path


sys.argv = ["hal"] + json.loads(os.environ["CC_HAL_ARGS"])
if LAYOUT == "vcan0":
    assert os.environ.get("KRABBY_CAN_INTERFACES") == "vcan0", "vcan0 mode opens vcan0 only"
    threading.Thread(target=driver, args=(None,), name="cc-driver", daemon=True).start()
    main_model.main()
else:
    with in_process_rig(LAYOUT) as rig:
        if os.environ.get("CC_COMMISSION") == "1":
            _commission(rig)
        out = open(CAP_PATH, "w", buffering=1)
        capture = Capture(rig, out=out)
        threading.Thread(target=driver, args=(rig,), name="cc-driver", daemon=True).start()
        try:
            main_model.main()
        finally:
            capture.stop()  # its file is written from a thread of its own: drain it before exit
