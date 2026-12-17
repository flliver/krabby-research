"""Pieces shared by the gamepad and model entry points of the Jetson HAL server.

Nothing here imports the policy (torch) or teleop stacks, so the gamepad entry
point can run on hosts that only have the HAL and firmware SDK installed.
"""

import argparse
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional

from hal.server import HalServerConfig
from hal.server.jetson import JetsonHalServer
from hal.server.robot_definition import RobotDefinition
from hal.server.robot_definition_krabby_hex import KRABBY_HEX_DEFINITION
from hal.server.robot_definition_unitree_go2 import UNITREE_GO2_DEFINITION
from compute.parkour.model_definition import PARKOUR_MODEL_OBSERVATION_DEFINITION

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

CONTROL_RATE_HZ = 100.0
# With no new joint command for this long, the loop sends zero duty once (STM boards).
# Covers override-off, a frozen stick and a lost browser alike; the board's own 250 ms
# command timeout stays the backstop. 0.2 s, not 0.1: the fleet teleop data channel's
# worst command gap is ~70-140 ms (bench re-check 2026-12-13), and 0.1 s cut in mid-drive.
IDLE_ZERO_S = 0.2
DEFAULT_STM_MAX_DUTY = 0.3


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Arguments accepted by every control source."""
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Python logging level for this process (default: INFO)",
    )
    parser.add_argument(
        "--robot",
        type=str,
        default="hex",
        choices=["hex", "go2"],
        help="Robot definition to use (default: hex).",
    )
    parser.add_argument("--observation-bind", type=str, default=None, help="ZMQ observation bind endpoint.")
    parser.add_argument("--command-bind", type=str, default=None, help="ZMQ command bind endpoint.")
    parser.add_argument(
        "--data-collector-output-dir",
        type=str,
        default=None,
        help=(
            "Enable second HalClient + rosbag2 (mcap) recording and write bags to this directory. "
            "Mount this path to host storage for persistence."
        ),
    )
    parser.add_argument(
        "--data-collector-config",
        type=str,
        default=None,
        help=(
            "Optional YAML config for collector settings (rates/topics/rotation/quota/output_dir). "
            "HAL endpoints from --observation-bind/--command-bind are enforced by this entrypoint."
        ),
    )
    parser.add_argument(
        "--stm",
        action="store_true",
        help="Use STM CAN leg boards (KrabbyStmMCUSDK) instead of Mega serial MCU SDK.",
    )
    parser.add_argument(
        "--stm-max-duty",
        type=float,
        default=DEFAULT_STM_MAX_DUTY,
        help=(
            "With --stm, full command (±1) maps to ±this duty, in (0, 1] "
            f"(default: {DEFAULT_STM_MAX_DUTY}). Raise it per robot for loaded runs."
        ),
    )


def configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name)
    logging.getLogger().setLevel(level)
    # aioice (aiortc ICE) logs every candidate-pair transition at INFO; keep operator logs readable.
    logging.getLogger("aioice").setLevel(logging.WARNING)
    logging.getLogger("aiortc").setLevel(logging.WARNING)


def select_robot(name: str) -> RobotDefinition:
    if name == "hex":
        logger.info("Using Krabby Hex robot definition (default)")
        return KRABBY_HEX_DEFINITION
    # Keep explicit option for Unitree-Go2 checkpoints.
    logger.info("Using Unitree Go2 robot definition")
    return UNITREE_GO2_DEFINITION


def create_hal_server(
    robot_definition: RobotDefinition,
    observation_bind: str,
    command_bind: str,
    *,
    stm: bool = False,
    stm_virtual: bool = False,
    stm_max_duty: float = 1.0,
    run_log: Any = None,
) -> JetsonHalServer:
    """Build and initialize the HAL server with sensors and actuators (cameras are left to the caller)."""
    model_definition = PARKOUR_MODEL_OBSERVATION_DEFINITION
    hal_server = JetsonHalServer(
        HalServerConfig(observation_bind=observation_bind, command_bind=command_bind),
        observation_dimensions=model_definition.get_observation_dimensions(robot_definition),
        action_dim=model_definition.action_dim,
        robot_definition=robot_definition,
        stm=stm,
        stm_virtual=stm_virtual,
        stm_max_duty=stm_max_duty,
        run_log=run_log,
    )
    hal_server.initialize()
    hal_server.initialize_sensors()
    hal_server.initialize_actuators()
    return hal_server


RUN_LOG_ENV = "KRABBY_RUN_LOG_DIR"


def open_run_log_from_env(args: argparse.Namespace) -> Any:
    """The session's run log under ``$KRABBY_RUN_LOG_DIR`` (P2 decision 6), or None when unset.

    Off by default (decision 9): only a HAL whose env file names a folder writes one. Never
    raises: a folder it can't use gives a log in state ``down`` (a warning; the HAL runs on).
    """
    root = os.environ.get(RUN_LOG_ENV, "").strip()
    if not root:
        return None
    try:
        from firmware.stm import run_log
    except Exception:  # noqa: BLE001 - the firmware package missing must not stop the HAL
        logger.warning("%s is set but firmware.stm.run_log can't be imported", RUN_LOG_ENV, exc_info=True)
        return None
    stm = bool(getattr(args, "stm", False))
    log = run_log.open_run_log(
        root,
        extra={
            "control_source": getattr(args, "control_source", None),
            "stm": stm,
            "duty_scale": getattr(args, "stm_max_duty", None) if stm else None,
            "teleop_ip": getattr(args, "teleop_ip", None),
        },
    )
    log.install_log_handler()
    health = log.health()
    if health["state"] == "up":
        logger.info("run log: %s", health["dir"])
    return log


def warn_if_mcu_missing(hal_server: JetsonHalServer) -> None:
    # Missing MCU is non-fatal: the stack still starts so fleet telemetry can
    # report mcu_present=false / mcu_missing. Joint commands are no-ops until
    # the board is connected (apply_command logs when the SDK is absent).
    if hal_server._mcusdk is None or not hal_server._mcusdk.is_connected():
        logger.warning(
            "MCU not available — check firmware and wiring. "
            "Continuing without MCU (joint commands will not be sent)."
        )


def start_data_collector(
    args: argparse.Namespace,
    observation_bind: str,
    command_bind: str,
    transport_context,
) -> tuple[Optional[threading.Event], Optional[threading.Thread]]:
    """Start the optional rosbag collector; returns (None, None) when not requested."""
    if args.data_collector_output_dir is None and args.data_collector_config is None:
        return None, None

    # data_collection is not installed in the production locomotion image, so import lazily.
    from data_collection.collector import start_collector_thread
    from data_collection.collector_settings import build_data_collector_config
    from data_collection.config import load_config

    from hal.server.zmq_endpoints import zmq_bind_to_connect_url

    obs_connect = zmq_bind_to_connect_url(observation_bind)
    cmd_connect = zmq_bind_to_connect_url(command_bind)
    if args.data_collector_config is not None:
        dc_cfg = load_config(args.data_collector_config)
        # Entry-point transport wiring is authoritative.
        dc_cfg.hal.observation_endpoint = obs_connect
        dc_cfg.hal.command_endpoint = cmd_connect
        if args.data_collector_output_dir is not None:
            dc_cfg.output_dir = Path(args.data_collector_output_dir).expanduser()
    else:
        dc_cfg = build_data_collector_config(
            observation_endpoint=obs_connect,
            command_endpoint=cmd_connect,
            output_dir=args.data_collector_output_dir,
        )
    stop_event = threading.Event()
    collector, thread = start_collector_thread(dc_cfg, transport_context, stop_event)
    collector.initialize()
    thread.start()
    logger.info("HalDataCollector thread started (output_dir=%s)", dc_cfg.output_dir)
    return stop_event, thread


def run_control_loop(
    hal_server: JetsonHalServer, is_running: Callable[[], bool], bus_owner: Any = None
) -> None:
    """Publish observations and apply the latest joint command at CONTROL_RATE_HZ until stopped.

    After IDLE_ZERO_S with no new command, the actuators get one zero command
    (``hal_server.stop_actuators()``); the next command resumes driving.

    With *bus_owner* (``--control-core``), the loop only publishes observations: the owner
    drains and applies commands on its own thread. The loop ends when the owner fails.
    """
    logger.info(f"Starting production loop at {CONTROL_RATE_HZ} Hz")
    period_s = 1.0 / CONTROL_RATE_HZ
    lag_warning_count = 0
    last_command_ns: Optional[int] = None
    zeroed = True  # nothing to stop before the first command

    try:
        while is_running():
            if bus_owner is not None and bus_owner.failed:
                logger.error("Bus owner failed: stopping the control loop")
                break
            loop_start_ns = time.time_ns()

            hal_server.set_observation()

            # Non-blocking: the loop sleeps out the period below, and a timed poll rounds
            # up to the ~15 ms OS timer tick on Windows, overrunning the 10 ms period.
            # With the control core on, the bus owner drains the commands instead.
            command = hal_server.get_joint_command(timeout_ms=0) if bus_owner is None else None
            if command is not None:
                hal_server.apply_command(command)
                last_command_ns = time.time_ns()
                zeroed = False
            elif (
                not zeroed
                and last_command_ns is not None
                and (time.time_ns() - last_command_ns) / 1e9 > IDLE_ZERO_S
            ):
                logger.info("No joint command for %.0f ms: sending zero duty", IDLE_ZERO_S * 1000.0)
                hal_server.stop_actuators()
                zeroed = True

            loop_duration_s = (time.time_ns() - loop_start_ns) / 1e9
            sleep_time = max(0.0, period_s - loop_duration_s)

            if sleep_time > 0:
                time.sleep(sleep_time)
                lag_warning_count = 0
            elif loop_duration_s > period_s * 1.1:
                lag_warning_count += 1
                if lag_warning_count == 1 or lag_warning_count % 100 == 0:
                    logger.warning(
                        "Loop unable to keep up! Frame time: %.2fms exceeds target: %.2fms (count=%d)",
                        loop_duration_s * 1000.0,
                        period_s * 1000.0,
                        lag_warning_count,
                    )
            else:
                lag_warning_count = 0

        logger.info("Received interrupt signal, stopping...")

    except KeyboardInterrupt:
        logger.info("Interrupted by user")


def stop_thread(stop_event: Optional[threading.Event], thread: Optional[threading.Thread], name: str) -> None:
    if stop_event is not None:
        stop_event.set()
    if thread is not None and thread.is_alive():
        thread.join(timeout=8.0)
        if thread.is_alive():
            logger.warning("%s thread did not exit within timeout", name)
