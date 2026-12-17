"""The control core's HAL wiring (P2 B4a), behind ``--control-core`` (off by default).

``start_control_core`` builds the bus owner (``firmware.stm.bus_owner``) on the HAL's CAN SDK
and starts its thread. From then on the owner makes every SET_DUTY send: it drains the HAL's
command socket on every wake (the teleop source), and main's loop only publishes observations.

With no CAN SDK (the interface couldn't open) there is no owner and main's loop runs as
today, sending nothing. With an SDK, any failure to build or start the owner raises, and the
HAL exits 1 (decision 9): the flag never falls back to main's loop driving.

Remove the flag once P7 has moved the fleet page onto the control core and main's loop no
longer applies commands itself.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def start_control_core(
    hal_server: Any,
    *,
    on_fatal: Callable[[BaseException], None],
) -> Optional[Any]:
    """Build and start the bus owner on *hal_server*'s CAN SDK; set ``hal_server.bus_owner``.

    Returns the owner, or None when the HAL has no CAN SDK. Raises if the owner can't be built
    or started. *on_fatal* is called from the owner's thread after a fatal error.
    """
    stm = getattr(hal_server, "_mcusdk", None)
    if stm is None or not hasattr(stm, "duties_for"):
        logger.warning("--control-core: no STM CAN SDK, so no bus owner (nothing is sent)")
        return None

    from firmware.stm.bus_owner import FATAL_EXIT_GRACE_S, BusOwner

    run_log = hal_server.run_log

    def teleop_source():
        """The newest command from the HAL's command socket, as 18 wire duties (or None)."""
        command = hal_server.get_joint_command(timeout_ms=0)
        if command is None:
            return None
        try:
            return stm.duties_for(command)
        except (TypeError, ValueError, KeyError):
            return ()  # the owner drops it as malformed, with its rate-limited warning

    owner = BusOwner(
        stm.can_sdk,
        cap=stm.max_duty,
        teleop_source=teleop_source,
        run_log=run_log,
        on_fatal=on_fatal,
        fatal_exit_grace_s=FATAL_EXIT_GRACE_S,
        forward_signal_fd=getattr(run_log, "wakeup_fd", None),
    )
    owner.start()
    hal_server.bus_owner = owner
    logger.info(
        "control core: bus owner started (cap %.2f, allowed routines %s); it starts Stopped",
        owner.cap,
        list(owner.allowed) or "none",
    )
    return owner
