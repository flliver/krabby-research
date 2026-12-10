"""The GUI's jog-hold state machine, with no tkinter (HOST_REVIEW_5 items 4 and 5,
HOST_REVIEW_6 items 1 and 5).

A jog button held down must not outlive the hold:

* while held, the same ``J<name> <pwm>`` line is re-sent about every 100 ms;
* a release, ``<Leave>``, the window's ``<FocusOut>``, a tick that finds the button no
  longer pressed (a lost grab) or a gate refusal ends the hold with ``J<name> 0``, and
  the same ``J<name> 0`` goes out once more 150 ms later (one lost line must not leave the
  joint driving), unless that joint is jogged again by then (another joint does not
  cancel it). The repeat is armed even when the zero's write raised;
* an H this process wrote (``hold_count`` moved) ends every hold, settles every owed and
  pending zero and sends nothing: the H stopped every joint, and a J line sent later
  would abort a calibration run started since;
* stale FRONT frames end the hold too, but NOT silently (round 7, item 1). Round 6 said
  "nothing sent", which was the host's spec error: the firmware keeps the last J, and the
  keep-alive resumes on the first new frame, so a gap of about 0.7-1.45 s left the joint
  driving at PWM 200 after its release. The hold's ``J<name> 0`` goes out at once (the
  one write allowed while stale), and the zero is OWED: it goes out again, with its 150 ms
  repeat, on the first call that sees fresh frames, before anything else is sent. A
  pending second zero is deferred while stale, never dropped. A Hold All whose H write
  raised or came back short (round 8, item 1) owes a zero for the joint that was held and
  for every unpaid zero (``hold_all``). Every owed joint is paid in the same call, each
  with its repeat armed, even when one zero's write raised (round 8, item 2). Each repeat
  is timed from when that zero's write returned or raised (round 9, item 1). After a hold
  ends, for any reason, no nonzero J goes out until the next ``on_press``, and a press
  while stale sends nothing, also right after an H (round 8, item 3);
* a stop event with no hold active and nothing owed sends nothing at all (any J line, a
  0 included, aborts a calibration run on the firmware).

Every line goes through ``send(name, pwm, hold_epoch)`` (the GUI's ``_jog_joint``, so the
jog gate runs on every send, re-sends included). ``hold_epoch`` is the ``hold_count`` this
hold saw when it began (None for a zero): the SDK drops a nonzero line whose epoch is
older than its current one, under its write lock (round 7, item 5), so no re-send can land
after an H. ``send`` returns False when a gate refused (a 0 always passes); a line the
SDK dropped for its epoch is not a refusal (any other return), and the next tick ends the
hold on the moved ``hold_count``.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Set, Tuple

RESEND_PERIOD_S = 0.1  # the held button's J line is repeated this often
REPEAT_ZERO_DELAY_S = 0.15  # the second J<name> 0 after a stop
_EPS = 1e-9


class JogHold:
    """Holds at most one jog (a mouse has one button down), plus pending and owed zeros."""

    def __init__(
        self,
        send: Callable[..., object],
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
        self._epoch = 0  # the hold_count this hold saw when it began
        self._last_sent = 0.0
        self._pending_zero: Dict[str, float] = {}  # joint -> time its second 0 is due
        self._owed: Set[str] = set()  # joints whose hold ended with no H: a 0 to pay
        self._seen_hold_count = self._read_hold_count()

    # --- queries -------------------------------------------------------------------
    @property
    def active(self) -> Optional[Tuple[str, int]]:
        """(joint, pwm) of the hold in progress, or None."""
        return self._active

    @property
    def pending_zero_joints(self):
        return sorted(self._pending_zero)

    @property
    def owed_zero_joints(self):
        return sorted(self._owed)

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

    def _sent(self, name: str, pwm: int, epoch: Optional[int] = None) -> bool:
        return self._send(name, pwm, epoch) is not False

    # --- events (called by the Tk bindings) ------------------------------------------
    def on_press(self, name: str, pwm: int) -> bool:
        """ButtonPress: send ``J<name> <pwm>`` and start the hold. False when nothing
        was started (a gate refused, or FRONT's frames are stale)."""
        status = self._check_automatic_ends()  # settles an H and pays owed zeros first
        if status == "stale" or not self._fresh():
            # Stale: nothing goes out, also when an H came in the same tick period
            # ("hold" is checked before freshness; round 8, item 3). With fresh frames a
            # press after an H is a new intent.
            return False
        if self._active is not None and self._active[0] != name:
            # The release of the earlier hold was missed: end it, do not orphan it.
            self._stop(self._active[0])
        epoch = self._seen_hold_count
        if not self._sent(name, pwm, epoch):
            return False
        self._active = (name, pwm)
        self._epoch = epoch
        self._last_sent = self._clock()
        self._pending_zero.pop(name, None)  # this joint is jogged again
        return True

    def on_release(self, name: str) -> None:
        """ButtonRelease-1 on a button of ``name``."""
        self._stop_event(name)

    def on_leave(self, name: str) -> None:
        """<Leave> of a button of ``name``."""
        self._stop_event(name)

    def on_focus_out(self) -> None:
        """The toplevel lost the keyboard focus."""
        self._stop_event(None)

    def end_for_hold(self) -> None:
        """Call BEFORE this process writes an H that will go out whole: ends every hold
        and drops every pending and owed zero, sending nothing."""
        self._end_all_silently()

    def hold_all(self, write_h: Callable[[], object]) -> object:
        """Hold All (round 7, item 1; round 8, item 1): end every hold, then call
        ``write_h()`` (the SDK's send_command_joints_hold) and return its value unchanged.
        When it raised or came back short (it returned False: the H did not go out
        whole), the joint that was held, any pending zero and anything already owed
        become owed zeros (paid on the next fresh call): the H may not have reached the
        boards, and the firmware may keep the last J. An exception propagates. Only False is
        a failure: None (the STM adapter's H, a fake) counts as whole."""
        held = self._active[0] if self._active is not None else None
        unpaid = set(self._pending_zero) | set(self._owed)
        self._end_all_silently()
        try:
            result = write_h()
        except BaseException:
            self._owe(held, unpaid)
            raise
        if result is False:
            self._owe(held, unpaid)
        return result

    def tick(self) -> None:
        """Call about every 50 ms: owed zeros, re-sends, lost-grab and stale-frame checks,
        delayed 0s."""
        if self._check_automatic_ends() != "fresh":
            return  # an H settled everything, or stale: nothing more goes out
        now = self._clock()
        if self._active is not None:
            name, pwm = self._active
            if self._is_pressed is not None and not self._pressed(name):
                self._stop(name)
            elif now - self._last_sent >= self._resend_period_s - _EPS:
                if self._sent(name, pwm, self._epoch):
                    self._last_sent = now
                else:
                    self._stop(name)  # gate refusal: J<name> 0 passes the gate
        for joint in sorted(self._pending_zero):
            if self._pending_zero.get(joint, float("inf")) <= now + _EPS:
                del self._pending_zero[joint]
                self._send(joint, 0, None)

    # --- internals ---------------------------------------------------------------------
    def _pressed(self, name: str) -> bool:
        try:
            return bool(self._is_pressed(name))
        except Exception:
            return False  # a destroyed widget is not pressed

    def _check_automatic_ends(self) -> str:
        """"hold" when an H was written since the last call (everything settled, nothing
        sent), "stale" while FRONT's frames are stale (a hold ends with one J<name> 0 and a
        zero owed), else "fresh" (owed zeros are paid first, each with its repeat)."""
        count = self._read_hold_count()
        changed = count != self._seen_hold_count
        self._seen_hold_count = count
        if changed:
            # The H wins over stale frames: it stopped every joint, and a later J would
            # abort a run started since.
            self._end_all_silently()
            return "hold"
        if not self._fresh():
            if self._active is not None:
                joint = self._active[0]
                self._active = None
                self._owed.add(joint)
                # The one write allowed while stale: the keep-alive wrote within its last
                # period, so a reset FRONT's bootloader wait grows by well under a second.
                self._send(joint, 0, None)
            return "stale"
        if self._owed:
            owed = sorted(self._owed)
            self._owed.clear()
            # Round 8, item 2: every owed joint is paid in this call, each with its repeat
            # armed (S-4), and the first error is raised after the loop: no owed joint is
            # left neither sent, owed nor pending. Round 9, item 1: each repeat is timed
            # from when that zero's write returned or raised (the clock is read after the
            # send, as _stop does). A write after a torn H waits out the SDK's 0.15 s
            # resync pause, so a clock read before the loop put the repeat 0-50 ms after
            # the zero.
            first_error: Optional[BaseException] = None
            for joint in owed:
                try:
                    self._send(joint, 0, None)
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
                finally:
                    self._pending_zero[joint] = self._clock() + self._repeat_zero_delay_s
            if first_error is not None:
                raise first_error
        return "fresh"

    def _owe(self, held: Optional[str], unpaid: Set[str]) -> None:
        """A Hold All whose H did not go out whole: the held joint and every unpaid zero
        are owed."""
        if held is not None:
            self._owed.add(held)
        self._owed.update(unpaid)

    def _end_all_silently(self) -> None:
        self._active = None
        self._pending_zero.clear()
        self._owed.clear()

    def _stop_event(self, name: Optional[str]) -> None:
        """A release, Leave or FocusOut: stale frames first end the hold their own way
        (one zero, owed), so nothing extra goes out while stale."""
        if self._check_automatic_ends() != "fresh":
            return
        self._stop(name)

    def _stop(self, name: Optional[str]) -> None:
        """End the hold on ``name`` (any joint when None) with J<name> 0 and arm the
        repeat, also when that zero's write raised (S-4: the SDK resyncs the repeat).
        Sends nothing when no such hold is active."""
        if self._active is None or (name is not None and self._active[0] != name):
            return
        joint = self._active[0]
        self._active = None
        try:
            self._send(joint, 0, None)
        finally:
            self._pending_zero[joint] = self._clock() + self._repeat_zero_delay_s
