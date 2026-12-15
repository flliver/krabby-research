"""Desk rig stand-in camera (P2 B2): blocks like pyzed's grab(), and the HAL hook that uses it."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from hal.server.jetson import rig_standin_camera as rsc
from hal.server.jetson.rig_standin_camera import (
    RIG_CAMERA_ENV,
    RigStandinCamera,
    StandinSchedule,
    load_block_ms,
    parse_rig_camera_spec,
    rig_camera_schedule_from_env,
)

REPO_ROOT = Path(__file__).resolve().parents[5]


# --- spec parsing ------------------------------------------------------------------------


def test_spec_parsing() -> None:
    assert parse_rig_camera_spec("") == StandinSchedule()
    assert parse_rig_camera_spec("block_ms=33,stall_at_s=5,stall_s=1") == StandinSchedule(33, 5.0, 1.0)
    assert parse_rig_camera_spec(" block_ms = 10 ") == StandinSchedule(block_ms=10)
    for bad in ("block_ms", "fps=30", "block_ms=-1", "stall_s=-0.5", "block_ms=fast"):
        with pytest.raises(ValueError):
            parse_rig_camera_spec(bad)


def test_schedule_from_env(monkeypatch) -> None:
    monkeypatch.delenv(RIG_CAMERA_ENV, raising=False)
    assert rig_camera_schedule_from_env() is None
    monkeypatch.setenv(RIG_CAMERA_ENV, "  ")
    assert rig_camera_schedule_from_env() is None
    monkeypatch.setenv(RIG_CAMERA_ENV, "block_ms=20")
    assert rig_camera_schedule_from_env() == StandinSchedule(block_ms=20)


# --- blocking ----------------------------------------------------------------------------


def test_block_ms_paces_a_loop_to_about_30_hz() -> None:
    cam = RigStandinCamera(StandinSchedule(block_ms=33), (4, 6, 3), (4, 6))
    start = time.monotonic()
    for _ in range(15):
        rgb, depth = cam.get_camera_frames()
    period = (time.monotonic() - start) / 15
    assert 0.033 <= period <= 0.040, period
    assert cam.grabs == 15
    assert rgb.shape == (4, 6, 3) and rgb.dtype == np.uint8 and not rgb.any()
    assert depth.shape == (4, 6) and depth.dtype == np.float32 and not depth.any()


def test_the_stall_happens_once_after_stall_at_s() -> None:
    now = [0.0]
    blocks: list[int] = []
    cam = RigStandinCamera(
        StandinSchedule(block_ms=33, stall_at_s=5.0, stall_s=1.0),
        None,
        (2, 2),
        block_ms=blocks.append,
        clock=lambda: now[0],
    )
    cam.get_camera_frames()
    now[0] = 5.0
    cam.get_camera_frames()
    now[0] = 6.5
    cam.get_camera_frames()
    assert blocks == [33, 1033, 33]
    assert cam.get_camera_frames()[0] is None  # no RGB channel declared


def test_a_python_thread_keeps_ticking_during_the_stall() -> None:
    """The block releases the GIL, as pyzed's grab() does: a 50 Hz thread keeps its rate."""
    block = load_block_ms()
    ticks: list[float] = []
    stop = threading.Event()

    def ticker() -> None:
        while not stop.is_set():
            ticks.append(time.monotonic())
            time.sleep(0.02)

    thread = threading.Thread(target=ticker)
    thread.start()
    time.sleep(0.05)
    start = time.monotonic()
    block(1000)
    end = time.monotonic()
    stop.set()
    thread.join()
    assert end - start >= 0.995
    during = [t for t in ticks if start <= t <= end]
    assert len(during) >= 40, len(during)
    assert max(b - a for a, b in zip(during, during[1:])) < 0.1


_SIGTERM_CHILD = textwrap.dedent(
    """
    import signal, sys, time
    from hal.server.jetson.rig_standin_camera import load_block_ms

    handled = []
    running = True

    def signal_handler(_signum, _frame):  # as main_model's: sets a flag, no logging
        global running
        running = False
        handled.append(time.monotonic())

    signal.signal(signal.SIGTERM, signal_handler)
    block = load_block_ms() if sys.argv[1] == "c" else (lambda ms: time.sleep(ms / 1000.0))
    print("blocking", flush=True)
    start = time.monotonic()
    block(1500)
    end = time.monotonic()
    print(f"{handled[0] - start:.3f} {end - start:.3f}", flush=True)
    """
)


def _sigterm_mid_block(kind: str) -> tuple[float, float]:
    """(handler time, block length) after the block start, with SIGTERM sent 0.3 s in."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]))
    proc = subprocess.Popen(
        [sys.executable, "-c", _SIGTERM_CHILD, kind],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "blocking"
        time.sleep(0.3)
        proc.terminate()  # SIGTERM
        out, err = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, err
    handler_s, block_s = (float(x) for x in out.split())
    return handler_s, block_s


def test_sigterm_mid_stall_runs_the_handler_only_after_the_block() -> None:
    handler_s, block_s = _sigterm_mid_block("c")
    assert block_s >= 1.49, block_s  # EINTR didn't cut the wait short
    assert handler_s >= 1.49, handler_s  # the handler waited for the block to end


def test_control_time_sleep_would_run_the_handler_mid_sleep() -> None:
    """Why the stand-in blocks in C: Python's sleep runs the handler at once (PEP 475)."""
    handler_s, block_s = _sigterm_mid_block("py")
    assert handler_s < 1.0, handler_s
    assert block_s >= 1.49, block_s


# --- the HAL hook --------------------------------------------------------------------------


@pytest.fixture
def jetson_server():
    from compute.parkour.model_definition import PARKOUR_MODEL_OBSERVATION_DEFINITION
    from hal.client.config import HalServerConfig
    from hal.server.jetson import JetsonHalServer

    uid = uuid.uuid4().hex
    cfg = HalServerConfig(observation_bind=f"inproc://rig_cam_obs_{uid}", command_bind=f"inproc://rig_cam_cmd_{uid}")
    rd = MagicMock()
    rd.get_total_joint_count.return_value = 12
    rd.get_joint_names.return_value = tuple(f"j{i}" for i in range(12))
    rd.get_mcu_joints.return_value = ()
    rd.get_num_prop.return_value = 48
    rd.get_observation_joint_count.return_value = 12
    model_def = PARKOUR_MODEL_OBSERVATION_DEFINITION
    server = JetsonHalServer(
        cfg,
        observation_dimensions=model_def.get_observation_dimensions(rd),
        action_dim=model_def.action_dim,
        robot_definition=rd,
    )
    try:
        yield server
    finally:
        server._mcusdk = None
        server.close()


def _fake_sdk(virtual: bool) -> MagicMock:
    sdk = MagicMock()
    sdk.all_buses_virtual.return_value = virtual
    return sdk


@pytest.mark.parametrize("sdk", [None, "not-virtual", "no-method"])
def test_rig_camera_refuses_unless_every_bus_is_virtual(jetson_server, monkeypatch, sdk) -> None:
    monkeypatch.setenv(RIG_CAMERA_ENV, "block_ms=33")
    if sdk == "not-virtual":
        jetson_server._mcusdk = _fake_sdk(False)
    elif sdk == "no-method":
        jetson_server._mcusdk = MagicMock(spec=["send_commands"])
    opened = MagicMock(side_effect=AssertionError("no camera may open"))
    monkeypatch.setattr("hal.server.jetson.hal_server.create_front_rgb_depth_camera", opened)
    with pytest.raises(RuntimeError, match=RIG_CAMERA_ENV):
        jetson_server.initialize_cameras()
    assert not jetson_server._hal_rgbd_cameras


def test_rig_camera_is_the_primary_on_virtual_buses(jetson_server, monkeypatch) -> None:
    from hal.server.jetson.sensor_backend_jetson import JETSON_SENSOR_CATALOG

    monkeypatch.setenv(RIG_CAMERA_ENV, "block_ms=5")
    monkeypatch.setattr(rsc, "load_block_ms", lambda: (lambda _ms: None))
    jetson_server._mcusdk = _fake_sdk(True)
    others = MagicMock(return_value=MagicMock())
    monkeypatch.setattr("hal.server.jetson.hal_server.create_front_rgb_depth_camera", others)
    jetson_server.initialize_cameras()
    primary = next(e for e in JETSON_SENSOR_CATALOG if e.is_primary)
    cam = jetson_server._hal_rgbd_cameras[primary.id]
    assert isinstance(cam, RigStandinCamera)
    assert cam.schedule == StandinSchedule(block_ms=5)
    rgb, depth = cam.get_camera_frames()
    assert rgb is not None or depth is not None


def test_unset_changes_nothing(jetson_server, monkeypatch) -> None:
    monkeypatch.delenv(RIG_CAMERA_ENV, raising=False)
    jetson_server._mcusdk = None  # a bus that isn't virtual doesn't matter when unset
    sentinel = MagicMock()
    opened = MagicMock(return_value=sentinel)
    monkeypatch.setattr("hal.server.jetson.hal_server.create_front_rgb_depth_camera", opened)
    jetson_server.initialize_cameras()
    assert opened.called
    assert not any(isinstance(c, RigStandinCamera) for c in jetson_server._hal_rgbd_cameras.values())
