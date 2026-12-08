"""The GUI's jog-hold state machine, with no tkinter (HOST_REVIEW_5 items 4 and 5).

A jog button held down must not outlive the hold:

* while held, the same ``J<name> <pwm>`` line is re-sent about every 100 ms;
* a release, ``<Leave>``, the window's ``<FocusOut>``, a tick that finds the button no
  longer pressed (a lost grab) or a gate refusal ends the hold with ``J<name> 0``, and
  the same ``J<name> 0`` goes out once more 150 ms later (one lost line must not leave the
  joint driving), unless that joint is jogged again by then (another joint does not
  cancel it);
* any H this process writes (Hold All, the SDK reader's automatic hold: ``hold_count``
  changes) and stale FRONT frames end every hold with nothing sent. They do not pause it:
  after a hold ends, no nonzero J goes out until the next ``on_press``;
* a stop event with no hold active sends nothing at all (any J line, a 0 included,
  aborts a calibration run on the firmware).

Every line goes through ``send(name, pwm) -> bool`` (the GUI's ``_jog_joint``, so the jog
gate runs on every send, re-sends included). ``send`` returns False when a gate refused;
a 0 always passes the gate.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Tuple

RESEND_PERIOD_S = 0.1  # the held button's J line is repeated this often
REPEAT_ZERO_DELAY_S = 0.15  # the second J<name> 0 after a stop
_EPS = 1e-9


class JogHold:
    """Holds at most one jog (a mouse has one button down), plus pending delayed zeros."""

    def __init__(
        self,
        send: Callable[[str, int], object],
        clock: Callable[[], float] = time.monotonic,
        is_pressed: Optional[Callable[[str], bool]] = None,
        hold_count: Optional[Callable[[], int]] = None,
        frames_fresh: Optional[Callable[[], bool]] = None,
        resend_period_s: float = RESEND_PERIOD_S,
        repeat_zero_delay_s: float = REPEAT_ZERO_DELAY_S,
    ):
        self._send = send
        self._clock = clock
        self._is_pressed = is_pressed
        self._hold_count = hold_count
        self._frames_fresh = frames_fresh
        self._resend_period_s = resend_period_s
        self._repeat_zero_delay_s = repeat_zero_delay_s
        self._active: Optional[Tuple[str, int]] = None  # (joint, pwm) while held
        self._last_sent = 0.0
        self._pending_zero: Dict[str, float] = {}  # joint -> time its second 0 is due
        self._seen_hold_count = self._read_hold_count()

    # --- queries -------------------------------------------------------------------
    @property
    def active(self) -> Optional[Tuple[str, int]]:
        """(joint, pwm) of the hold in progress, or None."""
        return self._active

    @property
    def pending_zero_joints(self):
        return sorted(self._pending_zero)

    def _read_hold_count(self) -> int:
        if self._hold_count is None:
            return 0
        try:
            return int(self._hold_count())
        except Exception:
            return 0

    def _fresh(self) -> bool:
        if self._frames_fresh is None:
            return True
        try:
            return bool(self._frames_fresh())
        except Exception:
            return True

    def _sent(self, name: str, pwm: int) -> bool:
        return self._send(name, pwm) is not False

    # --- events (called by the Tk bindings) ------------------------------------------
    def on_press(self, name: str, pwm: int) -> bool:
        """ButtonPress: send ``J<name> <pwm>`` and start the hold. False when nothing
        was started (a gate refused, or FRONT's frames are stale)."""
        self._check_automatic_ends()
        if self._active is not None and self._active[0] != name:
            # The release of the earlier hold was missed: end it, do not orphan it.
            self._stop(self._active[0])
        if not self._fresh():
            return False
        if not self._sent(name, pwm):
            return False
        self._active = (name, pwm)
        self._last_sent = self._clock()
        self._pending_zero.pop(name, None)  # this joint is jogged again
        return True

    def on_release(self, name: str) -> None:
        """ButtonRelease-1 on a button of ``name``."""
        self._stop(name)

    def on_leave(self, name: str) -> None:
        """<Leave> of a button of ``name``."""
        self._stop(name)

    def on_focus_out(self) -> None:
        """The toplevel lost the keyboard focus."""
        self._stop(None)

    def end_for_hold(self) -> None:
        """Call BEFORE this process writes an H: ends every hold, sends nothing."""
        self._end_all_silently()

    def tick(self) -> None:
        """Call about every 50 ms: re-sends, lost-grab and stale-frame checks, delayed 0s."""
        if self._check_automatic_ends():
            return
        now = self._clock()
        if self._active is not None:
            name, pwm = self._active
            if self._is_pressed is not None and not self._pressed(name):
                self._stop(name)
            elif now - self._last_sent >= self._resend_period_s - _EPS:
                if self._sent(name, pwm):
                    self._last_sent = now
                else:
                    self._stop(name)  # gate refusal: J<name> 0 passes the gate
        for joint in sorted(self._pending_zero):
            if self._pending_zero.get(joint, float("inf")) <= now + _EPS:
                del self._pending_zero[joint]
                self._send(joint, 0)

    # --- internals ---------------------------------------------------------------------
    def _pressed(self, name: str) -> bool:
        try:
            return bool(self._is_pressed(name))
        except Exception:
            return False  # a destroyed widget is not pressed

    def _check_automatic_ends(self) -> bool:
        """End everything, silently, when an H was written or FRONT's frames are stale.
        Returns True when it did."""
        count = self._read_hold_count()
        changed = count != self._seen_hold_count
        self._seen_hold_count = count
        if changed or not self._fresh():
            self._end_all_silently()
            return True
        return False

    def _end_all_silently(self) -> None:
        # Pending zeros go too: after an H every joint is stopped, and a J line sent
        # later would abort a calibration run started since.
        self._active = None
        self._pending_zero.clear()

    def _stop(self, name: Optional[str]) -> None:
        """End the hold on ``name`` (any joint when None) with J<name> 0 and arm the
        repeat. Sends nothing when no such hold is active."""
        if self._active is None or (name is not None and self._active[0] != name):
            return
        joint = self._active[0]
        self._active = None
        if self._sent(joint, 0):
            self._pending_zero[joint] = self._clock() + self._repeat_zero_delay_s
