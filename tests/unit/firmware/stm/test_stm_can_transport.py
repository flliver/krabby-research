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
