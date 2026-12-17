"""The control core's HAL wiring (P2 B4a), behind ``--control-core`` (off by default).

``start_control_core`` builds the bus owner (``firmware.stm.bus_owner``) on the HAL's CAN SDK
and starts its thread. From then on the owner makes every SET_DUTY send: it drains the HAL's
command socket on every wake (the teleop source), and main's loop only publishes observations.
Teleop is clamped to ``--stm-max-duty`` and routines to ``--stm-routine-max-duty`` (P3a A3), and
only the joints the calibration file (``$KRABBY_CALIBRATION_FILE``) lists are driven (A4, A5).

With no CAN SDK (the interface couldn't open) there is no owner and main's loop runs as
today, sending nothing. With an SDK, any failure to build or start the owner raises, and the
HAL exits 1 (decision 9): the flag never falls back to main's loop driving.

Remove the flag once P7 has moved the fleet page onto the control core and main's loop no
longer applies commands itself.

``start_commanders`` (P2 B4b) connects the two commanders: the local page's sessions and, when
``KRABBY_CONTROL_SOCKET`` names a path, the tool's socket. With the control core off they still
answer: every command but ``state`` is refused with "control core off".
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def start_control_core(
    hal_server: Any,
    *,
    on_fatal: Callable[[BaseException], None],
    routine_cap: Optional[float] = None,
) -> Optional[Any]:
    """Build and start the bus owner on *hal_server*'s CAN SDK; set ``hal_server.bus_owner``.

    Returns the owner, or None when the HAL has no CAN SDK. Raises if the owner can't be built
    or started. *on_fatal* is called from the owner's thread after a fatal error. *routine_cap*
    is ``--stm-routine-max-duty`` (None: the sticks' cap).
    """
    stm = getattr(hal_server, "_mcusdk", None)
    if stm is None or not hasattr(stm, "duties_for"):
        logger.warning("--control-core: no STM CAN SDK, so no bus owner (nothing is sent)")
        return None

    from firmware.stm import calibration_file
    from firmware.stm import run_log as run_log_mod
    from firmware.stm.bus_owner import FATAL_EXIT_GRACE_S, BusOwner

    run_log = hal_server.run_log
    commit: list[str] = []

    def provenance() -> dict:
        """What each calibration record is stamped with: this checkout's commit and the run log."""
        if not commit:
            commit.append(str(run_log_mod.commit_info().get("commit") or "unknown"))
        folder = getattr(run_log, "dir", None) if run_log is not None and getattr(run_log, "state", None) == "up" else None
        return {"commit": commit[0], "run_log": None if folder is None else str(folder)}

    calibration = calibration_file.CalibrationStore.from_env(provenance=provenance)
    loaded = calibration.current
    if loaded.state == "bad":
        logger.warning("control core: %s", loaded.warning)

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
        routine_cap=routine_cap,
        calibration=calibration,
        teleop_source=teleop_source,
        run_log=run_log,
        on_fatal=on_fatal,
        fatal_exit_grace_s=FATAL_EXIT_GRACE_S,
        forward_signal_fd=getattr(run_log, "wakeup_fd", None),
    )
    owner.start()
    hal_server.bus_owner = owner
    logger.info(
        "control core: bus owner started (sticks' cap %.2f, routine ceiling %.2f, allowed routines %s, "
        "calibration file %s: %s, commissioned %s); it starts Stopped",
        owner.cap,
        owner.routine_cap,
        list(owner.allowed) or "none",
        loaded.path or "unset",
        loaded.state,
        loaded.as_dict()["commissioned"] or "none",
    )
    return owner


def start_commanders(hal_server: Any, bus_owner: Any, run_log: Any) -> tuple[Optional[Any], Optional[Any]]:
    """The commanders (``firmware.stm.control_link``) and the control socket (or None when
    ``KRABBY_CONTROL_SOCKET`` is unset). Returns (None, None) when ``firmware.stm`` can't be
    imported: the page then works as on main."""
    try:
        from firmware.stm import control_socket
        from firmware.stm.control_link import Commanders
    except Exception:  # noqa: BLE001 - the firmware package missing must not stop the HAL
        logger.warning("firmware.stm can't be imported: no P2 commanders", exc_info=True)
        return None, None

    stm = getattr(hal_server, "_mcusdk", None)
    sdk = getattr(stm, "can_sdk", None)
    robot = None
    if sdk is not None:
        from firmware.stm.robot_state import robot_state

        def robot() -> dict:
            return robot_state(sdk)

    commanders = Commanders(bus_owner, robot_state=robot, run_log=run_log).start()
    socket_server = control_socket.start_from_env(commanders)
    return commanders, socket_server
