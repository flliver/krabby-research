"""Jetson HAL server, model mode (control sources ``inference`` and ``portal``).

- inference: an in-process ParkourInferenceClient drives the joints from a policy
  checkpoint; with --teleop-ip, portal video runs alongside it.
- portal: joint commands arrive from the teleop portal's WebRTC data channel.

Both use inproc HAL endpoints shared with their in-process clients and initialize
the RGB-D cameras for observations and teleop video.
"""

import argparse
import logging
import os
import signal
import sys
import threading

from hal.client.config import HalClientConfig
from hal.server.jetson.runtime import (
    CONTROL_RATE_HZ,
    add_common_args,
    configure_logging,
    create_hal_server,
    open_run_log_from_env,
    run_control_loop,
    select_robot,
    start_data_collector,
    stop_thread,
    warn_if_mcu_missing,
)
# inference_client and policy_interface import torch; they are imported in the
# inference branch below so portal mode runs on a torch-free venv (the bench Orin's).
from compute.parkour.model_definition import PARKOUR_MODEL_OBSERVATION_DEFINITION

logger = logging.getLogger(__name__)


def _duty_cap(text: str) -> float:
    """An argparse type: a duty cap in (0, 1]."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0.0 < value <= 1.0:  # also refuses nan
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text!r}")
    return value


INPROC_OBSERVATION_ENDPOINT = "inproc://hal_observation"
INPROC_COMMAND_ENDPOINT = "inproc://hal_commands"


def main() -> None:
    parser = argparse.ArgumentParser(description="Jetson HAL server with policy inference or portal teleop")
    add_common_args(parser)
    parser.add_argument(
        "--control-source",
        type=str,
        default="portal",
        choices=["portal", "inference"],
        help=(
            "'portal' uses WebRTC data-channel commands; 'inference' uses the policy inference client. "
            "Use --control-source gamepad for krabby-uno gamepad control."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (required when --control-source inference)",
    )
    parser.add_argument(
        "--teleop-ip",
        type=str,
        default=None,
        metavar="HOST",
        help=(
            "Teleop portal host (IP or hostname). Enables outbound WebRTC signaling to "
            "ws://HOST:9000/ws/robot using HAL RGB-D cameras. Required for --control-source portal. "
            "Optional for inference (video alongside policy)."
        ),
    )
    parser.add_argument(
        "--teleop-control-echo",
        action="store_true",
        help=(
            "Echo the input controller's current state onto the telemetry channel as "
            "`last_control`, so a test harness can confirm a control message was actually "
            "applied. Off by default -- no operator-facing feature reads it; only set this "
            "on a bench used for automated teleop control round-trip verification."
        ),
    )
    parser.add_argument(
        "--control-core",
        action="store_true",
        help=(
            "P2 control core (off by default): one bus owner thread makes every SET_DUTY send, "
            "starting Stopped; teleop drives only after a release. Needs --control-source portal "
            "and --stm. Routines it may start: KRABBY_ALLOWED_ROUTINES (empty by default). Joints it "
            "drives: those the calibration file KRABBY_CALIBRATION_FILE lists (none by default)."
        ),
    )
    parser.add_argument(
        "--stm-routine-max-duty",
        type=_duty_cap,
        default=None,
        help=(
            "With --control-core, the routines' duty ceiling, in (0, 1] (default: --stm-max-duty, "
            "the sticks' cap). Each routine grid is clamped to it; teleop stays at --stm-max-duty."
        ),
    )
    args = parser.parse_args()
    configure_logging(args.log_level)

    if args.control_source == "inference" and not args.checkpoint:
        parser.error("--checkpoint is required when --control-source inference")
    if args.control_source == "portal" and not args.teleop_ip:
        parser.error("--control-source portal requires --teleop-ip")
    if args.control_core and (args.control_source != "portal" or not args.stm):
        parser.error("--control-core needs --control-source portal and --stm")

    teleop_enabled = args.teleop_ip is not None
    robot_definition = select_robot(args.robot)
    model_definition = PARKOUR_MODEL_OBSERVATION_DEFINITION
    observation_dimensions = model_definition.get_observation_dimensions(robot_definition)

    observation_bind = args.observation_bind or INPROC_OBSERVATION_ENDPOINT
    command_bind = args.command_bind or INPROC_COMMAND_ENDPOINT

    running = True
    # The session's run log, only when $KRABBY_RUN_LOG_DIR is set (None otherwise).
    run_log = open_run_log_from_env(args)

    def signal_handler(_signum, _frame):
        nonlocal running
        running = False  # no logging — logger is not async-signal-safe
        if run_log is not None:
            run_log.note_signal(_signum)  # a plain store

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    if run_log is not None and run_log.wakeup_fd is not None:
        # The log sees the signal at once, even while the main thread waits in the camera's
        # C grab and this Python handler can't run yet.
        signal.set_wakeup_fd(run_log.wakeup_fd, warn_on_full_buffer=False)

    hal_server = None
    bus_owner = None
    parkour_client = None
    collector_stop = collector_thread = None
    teleop_stop: threading.Event | None = None
    teleop_thread: threading.Thread | None = None
    commanders = control_socket = None

    try:
        hal_server = create_hal_server(
            robot_definition,
            observation_bind,
            command_bind,
            stm=args.stm,
            stm_max_duty=args.stm_max_duty,
            run_log=run_log,
        )
        if args.control_core:
            # Before the cameras and the teleop thread: from here the bus owner makes every send.
            from hal.server.jetson import control_core

            def _owner_failed(_exc: BaseException) -> None:
                nonlocal running
                running = False  # the loop ends; main exits 1 below

            bus_owner = control_core.start_control_core(
                hal_server, on_fatal=_owner_failed, routine_cap=args.stm_routine_max_duty
            )
            if bus_owner is not None:
                # The owner sees SIGTERM at once, even while the main thread waits in the
                # camera's C grab; it forwards each signal byte to the run log's pipe.
                signal.set_wakeup_fd(bus_owner.signal_fd, warn_on_full_buffer=False)
        # Cameras feed RGB-D observations (inference) and teleop video.
        hal_server.initialize_cameras()
        warn_if_mcu_missing(hal_server)

        teleop_settings = None
        teleop_sensor_ids = None
        if teleop_enabled:
            # teleop.edge is not installed in the production locomotion image, so import lazily.
            from teleop.edge.robot_settings import build_teleop_edge_settings

            # Bootstrap HAL poll until the browser sends ``catalog_ids`` on hello/offer (portal viewer).
            from hal.server.rgbd_recording_catalog import hal_teleop_bootstrap_catalog_ids

            teleop_sensor_ids = list(hal_teleop_bootstrap_catalog_ids())
            teleop_settings = build_teleop_edge_settings(
                host_or_url=args.teleop_ip, control_echo_enabled=args.teleop_control_echo
            )
            if not hal_server._hal_rgbd_cameras:
                logger.warning(
                    "--teleop-ip: no HAL RGB-D cameras opened after initialize_cameras(); "
                    "teleop signaling still starts (video will be black until cameras work)",
                )

        logger.info("HAL server initialized")

        transport_context = hal_server.get_transport_context()
        teleop_send_commands = args.control_source == "portal"
        if teleop_send_commands or os.environ.get("KRABBY_CONTROL_SOCKET", "").strip():
            # P2 B4b: the page's sessions and the tool's socket, to the bus owner (or refusing
            # with "control core off" without it).
            from hal.server.jetson import control_core

            commanders, control_socket = control_core.start_commanders(hal_server, bus_owner, run_log)

        if teleop_settings is not None:
            from hal.server.teleop_portal_signaling import start_hal_teleop_signaling_thread

            teleop_stop = threading.Event()
            teleop_thread = start_hal_teleop_signaling_thread(
                HalClientConfig(
                    observation_endpoint=observation_bind,
                    command_endpoint=command_bind if teleop_send_commands else None,
                ),
                transport_context,
                hal_server.get_sensor_interface(),
                stop_event=teleop_stop,
                bootstrap_sensor_catalog_ids=teleop_sensor_ids,
                teleop_edge_settings=teleop_settings,
                robot_definition=robot_definition,
                send_hal_commands=teleop_send_commands,
                stm=args.stm,
                commanders=commanders if teleop_send_commands else None,
            )
            logger.info(
                "Teleop outbound signaling started: mode=%s url=%s reconnect_s=%.1f "
                "(bootstrap catalog ids=%s; viewer may override via signaling ``catalog_ids``); "
                "webrtc_hal_commands=%s",
                teleop_settings.mode,
                teleop_settings.server_signaling_ws_url,
                teleop_settings.server_reconnect_s,
                teleop_sensor_ids,
                teleop_send_commands,
            )

        if args.control_source == "inference":
            from compute.parkour.inference_client import ParkourInferenceClient
            from compute.parkour.policy_interface import ModelWeights

            parkour_client = ParkourInferenceClient(
                hal_client_config=HalClientConfig(
                    observation_endpoint=observation_bind,
                    command_endpoint=command_bind,
                ),
                model_weights=ModelWeights(
                    checkpoint_path=args.checkpoint,
                    observation_dimensions=observation_dimensions,
                    action_dim=model_definition.action_dim,
                ),
                observation_dimensions=observation_dimensions,
                robot_definition=robot_definition,
                control_rate=CONTROL_RATE_HZ,
                device="cuda",
                transport_context=transport_context,
                stm=args.stm,
            )
            parkour_client.initialize()
            logger.info("Parkour inference client initialized")
            parkour_client.start_thread(running_flag=lambda: running)
            if teleop_enabled:
                logger.info(
                    "Teleop video active; inference commands use source=inference; operator overrides when portal sends",
                )
        else:
            logger.info(
                "Portal controller mode active: waiting for teleop control data-channel "
                "commands on HAL command socket (%s)",
                command_bind,
            )

        collector_stop, collector_thread = start_data_collector(
            args, observation_bind, command_bind, transport_context
        )

        run_control_loop(hal_server, lambda: running, bus_owner=bus_owner)
        if bus_owner is not None and bus_owner.failed:
            logger.error("Bus owner failed (%s): exiting", bus_owner.status().get("failed"))
            sys.exit(1)

    except Exception as e:
        logger.error(f"Failed to run Jetson HAL server: {e}", exc_info=True)
        sys.exit(1)

    finally:
        try:
            if bus_owner is not None:
                # First: STOP (if not stopped) before the joins below. Once its thread has
                # ended its signal pipe has no reader: hand the wakeup fd back to the run log.
                # A thread still held keeps the pipe, so a signal can still reach it.
                if bus_owner.close():
                    signal.set_wakeup_fd(
                        run_log.wakeup_fd if run_log is not None and run_log.wakeup_fd is not None else -1,
                        warn_on_full_buffer=False,
                    )
            if control_socket is not None:
                control_socket.close()
            if commanders is not None:
                commanders.close()
            stop_thread(teleop_stop, teleop_thread, "Teleop HTTP")
            stop_thread(collector_stop, collector_thread, "HalDataCollector")
            if parkour_client:
                parkour_client.close()
            if hal_server:
                hal_server.close()  # sends the closing zero frame, which the run log keeps
        finally:
            if run_log is not None:
                run_log.close()  # last, in every case


if __name__ == "__main__":
    main()
