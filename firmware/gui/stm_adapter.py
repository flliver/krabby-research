"""Mega-shaped GUI facade over ``KrabbyMCUCANSDK`` (TASK-2 GUI adapter)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

from firmware.interfaces.joint_telemetry import ActuatorConnection, JointTelemetry
from firmware.krabby_mcu import JOINT_GROUP_NAMES
from firmware.stm import ids
from firmware.stm.mcu_can import CalibrationOutcome, KrabbyMCUCANSDK

logger = logging.getLogger("KrabbyStmGuiAdapter")

_PWM_SCALE = 255.0

# Jog dead-man: a nonzero jog held longer than this is zeroed by ``keepalive``. With the 50 Hz
# resend a lost button-release would otherwise keep the joint driving (the board's 250 ms
# timeout no longer stops it).
MAX_JOG_S = 10.0

# Indirection so tests can run the dead-man on a fake clock.
_monotonic = time.monotonic


class _StmCanTarget:
    def __init__(self, *, virtual: bool) -> None:
        self._virtual = virtual

    def __str__(self) -> str:
        return "stm:vcan0" if self._virtual else "stm:can0+can1"


def _gui_name_to_leg_joint() -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    index = 0
    for _, names in JOINT_GROUP_NAMES:
        for name in names:
            leg_id = index // 3 + 1
            joint_id = index % 3 + 1
            out[name] = (leg_id, joint_id)
            index += 1
    return out


_GUI_JOINT_MAP: dict[str, tuple[int, int]] = _gui_name_to_leg_joint()


def _duty_from_pwm(pwm: int) -> float:
    clamped = max(-255, min(255, int(pwm)))
    return clamped / _PWM_SCALE


def _pwm_from_duty(duty: float) -> tuple[int, int]:
    scaled = int(round(float(duty) * _PWM_SCALE))
    if scaled >= 0:
        return scaled, 0
    return 0, -scaled


def _format_ver_line(board_info: dict[int, dict[str, Any]]) -> str:
    """Build a Mega-style ``VER`` line from six leg ``BOARD_INFO`` payloads."""
    versions: list[str] = []
    branches: list[str] = []
    commits: list[str] = []
    for leg_id in ids.LEG_IDS:
        info = board_info.get(leg_id) or {}
        if info:
            versions.append(
                f"{int(info.get('major', 0))}.{int(info.get('minor', 0))}.{int(info.get('patch', 0))}"
            )
            branches.append("-")
            commits.append(str(int(info.get("commit", 0))))
        else:
            versions.append("-")
            branches.append("-")
            commits.append("-")
    return (
        "VER "
        + "|".join(versions)
        + " "
        + "|".join(branches)
        + " "
        + "|".join(commits)
    )


def _board_info_ready(board_info: dict[int, dict[str, Any]]) -> bool:
    for leg_id in ids.LEG_IDS:
        info = board_info.get(leg_id) or {}
        if "major" in info or "commit" in info:
            return True
    return False


# One line per ``CalibrationOutcome`` for the GUI (state ``report`` -> the board's result).
_REPORT_TEXT = {
    ids.CONFIG_RESULT_OK: "OK: calibration_min/max written and saved",
    ids.CONFIG_RESULT_BUSY_ARMED: (
        "BUSY_ARMED: endpoints are in RAM only, the save was refused (a duty was applied); "
        "save the config from the CLI"
    ),
    ids.CONFIG_RESULT_HARDWARE: "HARDWARE: flash write failed, endpoints are not saved",
    ids.CONFIG_RESULT_RANGE_MODE: (
        "RANGE_MODE: span too small or negative (check the polarity); endpoints not saved"
    ),
}
_STATE_TEXT = {
    "ended": "ended: CALIBRATING dropped with no report (aborted, or the report was lost)",
    "not_started": (
        "not_started: the board never reported CALIBRATING (needs a provisioned node and "
        "no latched fault)"
    ),
    "timeout": "timeout: still calibrating when the wait ran out; the board stops on its own",
}


def describe_calibration(joint_name: str, outcome: CalibrationOutcome) -> str:
    """One-line result of ``KrabbyMCUCANSDK.calibrate`` for the GUI."""
    if outcome.state == "report" and outcome.report is not None:
        report = outcome.report
        text = _REPORT_TEXT.get(report.result, f"{report.result_name} ({report.result})")
        return f"{joint_name}: {text} (span {report.span})"
    return f"{joint_name}: {_STATE_TEXT.get(outcome.state, outcome.state)}"


def _joint_telemetry_from_leg(
    name: str, leg_fields: dict[str, Any], joint_id: int
) -> Optional[JointTelemetry]:
    prefix = f"J{joint_id}_"
    pot_key = f"{prefix}POT"
    if pot_key not in leg_fields and f"{prefix}HALL" not in leg_fields:
        return None
    duty = float(leg_fields.get(f"{prefix}DUTY", 0.0))
    return JointTelemetry(
        name=name,
        pos=float(leg_fields.get(f"{prefix}POSITION", 0.0)),
        pot=int(leg_fields.get(pot_key, 0)),
        current=0,
        en=(1, 1),
        pwm=_pwm_from_duty(duty),
        saf=int(leg_fields.get(f"{prefix}HALL", 0)),
        connection_state=ActuatorConnection.CONNECTED,
    )


class KrabbyStmGuiAdapter:
    """Thin adapter so ``firmware.gui`` can use the CAN SDK like ``KrabbyMCUSDK``."""

    def __init__(
        self,
        *,
        virtual: bool = False,
        sdk: KrabbyMCUCANSDK | None = None,
    ) -> None:
        self.target = _StmCanTarget(virtual=virtual)
        self._sdk = sdk if sdk is not None else KrabbyMCUCANSDK(virtual=virtual)
        self._joints: Dict[str, Optional[JointTelemetry]] = {}
        self.imu = None
        self.battery = None
        self.last_power_message = None
        self.last_feedback_ts: Optional[float] = None
        self.last_error: Optional[BaseException] = None
        self.last_cmd: Dict[str, Optional[float]] = {}
        self.role_last_seen: Dict[str, float] = {}
        # Set while ``sdk.calibrate`` runs: it sends its own all-zero keep-alives, so the GUI's
        # resend and jogs stay out of its way.
        self._calibrating = threading.Event()
        self._jog_since: Dict[str, float] = {}  # joint name -> monotonic time its nonzero jog began
        self._keepalive_failing = False

    @property
    def joints(self) -> Dict[str, Optional[JointTelemetry]]:
        self.refresh_joints_from_telemetry()
        return self._joints

    def connect(self) -> bool:
        try:
            self._sdk.connect()
            self.last_error = None
            self.send_command_joints_hold()
            logger.info("Connected to %s", self.target)
            return True
        except Exception as exc:
            logger.exception("Connection Failed")
            self.last_error = exc
            return False

    def close(self) -> None:
        """Final all-zero frame, then close the buses."""
        try:
            self.send_command_joints_hold()
        except Exception:
            logger.warning("closing zero SET_DUTY failed", exc_info=True)
        self._sdk.close()

    def keepalive(self) -> None:
        """Retransmit the cached duties (call at 50 Hz while connected).

        The board stops every motor 250 ms after its last SET_DUTY, so a held jog needs this
        stream; a released one is just zeros. Skipped while a calibration runs.
        """
        if self._calibrating.is_set():
            return
        now = _monotonic()
        for name, since in list(self._jog_since.items()):
            if now - since > MAX_JOG_S:
                logger.warning(
                    "jog %s held longer than %.0f s (lost button release?): zeroed", name, MAX_JOG_S
                )
                self.send_command_jog(name, 0)  # drops it from _jog_since: logs once
        try:
            self._sdk.resend_duties()
            if self._keepalive_failing:
                self._keepalive_failing = False
                self.last_error = None
        except Exception as exc:
            self.last_error = exc
            if not self._keepalive_failing:  # once per outage, not 50 times a second
                logger.warning("keep-alive SET_DUTY failed: %s", exc)
            self._keepalive_failing = True

    def read_version(self, timeout: float = 1.0) -> Optional[str]:
        """Wait for ``BOARD_INFO`` and return a Mega-shaped ``VER`` line."""
        if not self._sdk._connected:  # noqa: SLF001
            return None
        deadline = time.time() + timeout
        while time.time() < deadline:
            board_info = self._sdk.board_info
            if _board_info_ready(board_info):
                return _format_ver_line(board_info)
            time.sleep(0.02)
        return None

    def _leg_duties(self, leg_id: int) -> list[float]:
        with self._sdk._lock:  # noqa: SLF001 — read cached duties for single-joint jog
            row = self._sdk._duty[leg_id - 1]  # noqa: SLF001
            return [float(v) for v in row]

    def send_command_jog(self, joint_name: str, pwm: int) -> None:
        if joint_name not in _GUI_JOINT_MAP:
            raise ValueError(f"unknown joint name: {joint_name!r}")
        if self._calibrating.is_set():
            logger.warning("jog %s ignored: a calibration is running", joint_name)
            return
        leg_id, joint_id = _GUI_JOINT_MAP[joint_name]
        duties = self._leg_duties(leg_id)
        duties[joint_id - 1] = _duty_from_pwm(pwm)
        self._sdk.set_duty(leg_id, duties[0], duties[1], duties[2])
        self.last_cmd[joint_name] = _duty_from_pwm(pwm)
        if _duty_from_pwm(pwm) != 0.0:
            self._jog_since[joint_name] = _monotonic()
        else:
            self._jog_since.pop(joint_name, None)
        logger.debug(
            "CMD -> jog %s pwm=%s duty=%s", joint_name, pwm, self.last_cmd[joint_name]
        )

    def stop_all_jogs(self) -> None:
        """Safety net (focus lost, pointer left a held button, release anywhere): zero every
        duty; ``keepalive`` then streams the zeros."""
        self.send_command_joints_hold()

    def send_command_joints_hold(self) -> None:
        self._sdk.set_duties([0.0] * 18)
        self._jog_since.clear()
        for name in _GUI_JOINT_MAP:
            self.last_cmd[name] = 0.0
        logger.info("CMD -> hold (all duties zero)")

    @staticmethod
    def is_yaw_joint(joint_name: str) -> bool:
        """Joint 1 (hip yaw): calibration sweeps it between its stops, so the GUI confirms."""
        return _GUI_JOINT_MAP.get(joint_name, (0, 0))[1] == 1

    @property
    def calibrating(self) -> bool:
        return self._calibrating.is_set()

    def start_calibration(
        self,
        joint_name: str,
        on_done: Callable[[Optional[CalibrationOutcome], Optional[BaseException]], None],
    ) -> threading.Thread:
        """Run ``sdk.calibrate`` for one joint on a worker thread (any joint, yaw included).

        Call from the GUI thread: it zeroes every duty and pauses ``keepalive`` before the
        worker starts, so nothing else streams while the SDK sends its own zero keep-alives.
        ``on_done(outcome, error)`` runs on the worker thread, after the resend is back on.
        """
        if joint_name not in _GUI_JOINT_MAP:
            raise ValueError(f"unknown joint name: {joint_name!r}")
        if self._calibrating.is_set():
            raise RuntimeError("a calibration is already running")
        leg_id, joint_id = _GUI_JOINT_MAP[joint_name]
        self._calibrating.set()
        try:
            self.send_command_joints_hold()
        except Exception:
            self._calibrating.clear()
            raise
        logger.info("CMD -> calibrate leg %s joint %s (%s)", leg_id, joint_id, joint_name)

        def _work() -> None:
            outcome: Optional[CalibrationOutcome] = None
            error: Optional[BaseException] = None
            try:
                outcome = self._sdk.calibrate(leg_id, joint_id)
            except BaseException as exc:  # noqa: BLE001 - reported to the caller
                error = exc
            finally:
                self._calibrating.clear()
            on_done(outcome, error)

        thread = threading.Thread(target=_work, name=f"gui-calibrate-{joint_name}", daemon=True)
        thread.start()
        return thread

    def refresh_joints_from_telemetry(self) -> None:
        telem = self._sdk.telemetry
        updated = False
        for name, (leg_id, joint_id) in _GUI_JOINT_MAP.items():
            leg_fields = telem.get(leg_id) or {}
            jt = _joint_telemetry_from_leg(name, leg_fields, joint_id)
            if jt is not None:
                self._joints[name] = jt
                updated = True
        if updated:
            self.last_feedback_ts = time.time()