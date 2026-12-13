"""can_transport.send_fd_frame: the frame the boards accept (11-bit ID, FD, BRS)."""

from __future__ import annotations

import pytest

from firmware.stm import can_transport, codec, ids

pytest.importorskip("can")


class _CaptureBus:
    def __init__(self) -> None:
        self.sent = []

    def send(self, message) -> None:
        self.sent.append(message)


@pytest.mark.parametrize(
    "frame",
    [
        pytest.param(lambda: codec.encode_calibrate(1, 2), id="calibrate"),
        pytest.param(
            lambda: codec.encode_config_request(
                3, seq=1, op=ids.CONFIG_OP_SET, page=1, field=4, value=1000
            ),
            id="config_request",
        ),
        pytest.param(
            lambda: codec.encode_set_duty(
                codec.set_duty_values_from_grid(((0.5, 0.0, 0.0),) + ((0.0, 0.0, 0.0),) * 5)
            ),
            id="set_duty",
        ),
    ],
)
def test_send_fd_frame_uses_standard_11_bit_ids(frame) -> None:
    frame_id, data = frame()
    bus = _CaptureBus()
    can_transport.send_fd_frame(bus, frame_id, data)
    (msg,) = bus.sent
    assert msg.arbitration_id == frame_id
    assert msg.arbitration_id <= 0x7FF
    assert msg.is_extended_id is False
    assert msg.is_fd is True
    assert msg.bitrate_switch is True
    assert bytes(msg.data) == data


def _send_one(**kwargs):
    bus = _CaptureBus()
    frame_id, data = codec.encode_calibrate(1, 2)
    can_transport.send_fd_frame(bus, frame_id, data, **kwargs)
    (msg,) = bus.sent
    assert msg.is_extended_id is False
    assert msg.is_fd is True
    return msg


def test_brs_is_on_by_default(monkeypatch) -> None:
    monkeypatch.delenv("KRABBY_CAN_BRS", raising=False)
    assert can_transport.brs_enabled() is True
    assert _send_one().bitrate_switch is True


@pytest.mark.parametrize("value", ["0", "off", "false", " OFF "])
def test_krabby_can_brs_turns_brs_off(monkeypatch, value: str) -> None:
    """For a controller that cannot send a 5 Mbit/s data phase (the Orin's mttcan)."""
    monkeypatch.setenv("KRABBY_CAN_BRS", value)
    assert can_transport.brs_enabled() is False
    assert _send_one().bitrate_switch is False


@pytest.mark.parametrize("value", ["1", "on", "yes", ""])
def test_other_krabby_can_brs_values_keep_brs_on(monkeypatch, value: str) -> None:
    monkeypatch.setenv("KRABBY_CAN_BRS", value)
    assert _send_one().bitrate_switch is True


def test_explicit_bitrate_switch_overrides_the_env(monkeypatch) -> None:
    monkeypatch.setenv("KRABBY_CAN_BRS", "0")
    assert _send_one(bitrate_switch=True).bitrate_switch is True
    monkeypatch.delenv("KRABBY_CAN_BRS")
    assert _send_one(bitrate_switch=False).bitrate_switch is False
