"""fw3 round 8 (HOST_REVIEW_7.md), item 5 (M7-5, tests only): connect_while_ticking's failure
paths (O15a, O15d, O15e) and start_serial_sdk_session's cleanup (O15b, O15c). No Isaac, no
serial port: connect and the tick are fakes. The session test needs zmq (hal.server imports
it); without zmq it is skipped, and the host's zmq stub runs it."""

import threading
import time
import types

import pytest

from firmware.sim import connect_while_ticking as cwt


def test_connects_value_comes_back_and_the_tick_runs_on_the_calling_thread():
    release = threading.Event()
    seen = {}

    def connect():
        seen["daemon"] = threading.current_thread().daemon
        release.wait(2.0)
        return "connected"

    ticks = []

    def tick():
        ticks.append(threading.current_thread())
        if len(ticks) >= 3:
            release.set()

    assert cwt.connect_while_ticking(connect, tick) == "connected"
    assert ticks and set(ticks) == {threading.current_thread()}
    assert seen["daemon"] is True  # O15e


def test_connects_exception_reaches_the_caller():  # O15a
    def connect():
        raise RuntimeError("Failed to connect to MCU")

    with pytest.raises(RuntimeError, match="Failed to connect to MCU"):
        cwt.connect_while_ticking(connect, lambda: None)


def test_a_connect_that_never_returns_raises_within_the_bound(monkeypatch):  # O15d, O15e
    import firmware.krabby_mcu as km

    monkeypatch.setattr(km, "CONNECT_FRAME_TIMEOUT_S", 0.05)
    release = threading.Event()
    seen = {}

    def connect():
        seen["daemon"] = threading.current_thread().daemon
        release.wait(5.0)
        return True

    ticks = []

    def tick():
        ticks.append(1)
        if len(ticks) > 400:  # a loop with no deadline: free the worker so the test ends
            release.set()

    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="did not return"):
            cwt.connect_while_ticking(connect, tick, margin_s=0.05)
    finally:
        release.set()
    assert time.monotonic() - started < 0.5
    assert len(ticks) < 400
    assert seen["daemon"] is True


def test_the_session_closes_the_pty_and_the_hal_when_connect_fails(monkeypatch):  # O15b, O15c
    pytest.importorskip("zmq")
    import firmware.sim.serial_pty_bridge as spb
    import hal.server.jetson.krabby_mcusdk as hk
    from hal.server.isaac import firmware_serial_loop as fsl
    from hal.server.robot_definition_krabby_hex import KRABBY_HEX_DEFINITION

    closed = []

    class Pty:
        def __init__(self, bridge):
            pass

        def start(self):
            return "/dev/null"  # never opened: the fake HAL below opens nothing

        def close(self):
            closed.append("pty")

    class Hal:
        def __init__(self, *a, **k):
            pass

        def connect(self):
            raise RuntimeError("Failed to connect to MCU")

        def close(self):
            closed.append("hal")

    monkeypatch.setattr(spb, "SimMcuPtyBridge", Pty)
    monkeypatch.setattr(hk, "KrabbyMCUSDK", Hal)
    core = types.SimpleNamespace(
        reset=lambda: None, bridge=None, tick_firmware_without_physics=lambda: None
    )
    with pytest.raises(RuntimeError, match="Failed to connect to MCU"):
        fsl.start_serial_sdk_session(core, KRABBY_HEX_DEFINITION)
    assert sorted(closed) == ["hal", "pty"]
