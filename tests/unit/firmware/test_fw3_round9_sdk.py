"""fw3 round 9 (HOST_REVIEW_8.md), the SDK: item 4(a) (M8-2), the automatic hold's re-arm on a
closed port. No serial port is opened: the port is round 6's fake, closed."""

from firmware import krabby_mcu
from tests.unit.firmware.test_fw3_round6_sdk import MOVE, START, _sdk


def _failed_notices(sdk):
    return [n for n in sdk.recent_notice_lines()
            if n.startswith(krabby_mcu.UNREQUESTED_CAL_FAILED_NOTICE)]


def test_a_closed_port_keeps_the_rearm_wait():  # M8-2
    sdk, clock = _sdk()
    sdk.ser.is_open = False
    clock.now = 1000.0
    sdk._on_cal_line(START)
    assert sdk.auto_hold_count == 1
    clock.now = 1000.5  # a matching MOVE inside AUTO_HOLD_REARM_S
    assert 0.5 < krabby_mcu.AUTO_HOLD_REARM_S
    sdk._on_cal_line(MOVE)
    assert sdk.auto_hold_count == 1  # no second attempt yet
    assert len(_failed_notices(sdk)) == 1, sdk.recent_notice_lines()
    assert sdk.ser.data() == []  # nothing written to a closed port
