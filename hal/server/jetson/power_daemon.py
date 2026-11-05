"""Handle leader-MCU shutdown messages on the Orin."""
import logging
import os
from pathlib import Path
from typing import Callable, Optional

from firmware.interfaces.power_messages import PowerMessage, PowerMessageType

logger = logging.getLogger("KrabbyPowerDaemon")

HOST_POWEROFF_READY_PATH = Path("/run/krabby/poweroff.ready")
HOST_POWEROFF_REQUEST_PATH = Path("/run/krabby/poweroff.request")


def build_host_poweroff_requester(
    ready_path: Path = HOST_POWEROFF_READY_PATH,
    request_path: Path = HOST_POWEROFF_REQUEST_PATH,
) -> Callable[[], None]:
    """Return a requester that checks the host bridge when it is called."""

    def request_poweroff() -> None:
        if not ready_path.is_file():
            raise FileNotFoundError(f"host poweroff bridge is not ready: {ready_path}")
        try:
            fd = os.open(request_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return
        with os.fdopen(fd, "w") as request:
            request.write("poweroff\n")

    return request_poweroff


class OrinPowerDaemon:
    """Queues host poweroff and flushes disks before acknowledging the MCU."""

    def __init__(
        self,
        sdk,
        request_poweroff: Optional[Callable[[], None]] = None,
        sync: Callable[[], None] = os.sync,
    ):
        self._sdk = sdk
        self._request_poweroff = request_poweroff
        self._sync = sync
        self._is_shutdown_handled = False

    def start(self) -> None:
        self._sdk.on_power_message = self.handle
        if self._request_poweroff is None:
            logger.warning("Orin power daemon has no host-poweroff action; ACK disabled")
        else:
            logger.info("Orin power daemon armed; listening for POWERING_DOWN")

    def stop(self) -> None:
        cb = getattr(self._sdk, "on_power_message", None)
        if getattr(cb, "__self__", None) is self:
            self._sdk.on_power_message = None

    def handle(self, msg: PowerMessage) -> None:
        """Begin host poweroff once per shutdown cycle; ack only POWERING_DOWN."""
        if msg.type is PowerMessageType.POWERING_DOWN:
            self._handle_powering_down(msg)
        elif msg.type is PowerMessageType.RESUMING:
            self._is_shutdown_handled = False
        elif msg.type is PowerMessageType.EMERGENCY_SHUTDOWN:
            self._handle_emergency_shutdown(msg)

    def _handle_powering_down(self, msg: PowerMessage) -> None:
        reason = msg.reason.value
        if not self._begin_host_poweroff(reason):
            return
        logger.warning("Power-down received (%s); host poweroff requested; acking", reason)
        try:
            self._sdk.send_power_message(PowerMessage(PowerMessageType.SHUTDOWN_ACK))
        except OSError:
            logger.exception("Host poweroff requested, but SHUTDOWN_ACK failed")

    def _handle_emergency_shutdown(self, msg: PowerMessage) -> None:
        reason = msg.reason.value
        logger.critical("Emergency shutdown received (%s)", reason)
        if self._begin_host_poweroff(reason):
            logger.critical("Host poweroff requested; no ACK is defined for %s", reason)

    def _begin_host_poweroff(self, reason: str) -> bool:
        """Request host poweroff and flush disks; False if already handled or failed."""
        if self._is_shutdown_handled:
            return False
        if self._request_poweroff is None:
            logger.critical(
                "Shutdown received (%s), but host poweroff is not configured", reason)
            return False
        try:
            self._request_poweroff()
        except OSError:
            logger.exception("Shutdown received (%s), but the host request failed", reason)
            return False
        self._is_shutdown_handled = True
        # sync is kernel-wide, so this flushes host filesystems from the container.
        self._sync()
        return True
