"""CLI entry for krabby-firmware-stm console script."""

from __future__ import annotations

import argparse
import sys

from firmware.stm import cli_stm


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="krabby-firmware-stm",
        description="Leg-board CAN-FD CLI (duty, calibrate, config, status, clear-fault, telemetry).",
    )
    parser.add_argument(
        "--virtual",
        action="store_true",
        help="Use vcan0 (sim boards) instead of can0+can1.",
    )
    parser.add_argument(
        "--no-brs",
        action="store_true",
        help=(
            "Send CAN-FD frames without the 5 Mbit/s data phase (same as KRABBY_CAN_BRS=0), "
            "for a controller that cannot send it, such as the Orin's built-in mttcan."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_duty = sub.add_parser(
        "duty",
        help="Stream duties for one leg at 50 Hz (-1..1 per joint).",
        description=(
            "Send duties for one leg (other legs held at 0). The board stops every motor "
            "250 ms after the last SET_DUTY, so by default this resends at 50 Hz until "
            "Ctrl-C or --duration, then sends one closing all-zero frame. --once sends a "
            "single frame (the joint then stops by itself 250 ms later)."
        ),
    )
    p_duty.add_argument("leg_id", type=int, help="Leg id 1..6")
    p_duty.add_argument("y", type=float, help="Hip yaw duty")
    p_duty.add_argument("h", type=float, help="Hip pitch duty")
    p_duty.add_argument("k", type=float, help="Knee duty")
    p_duty.add_argument(
        "--duration",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Stop streaming after this many seconds (default: until Ctrl-C).",
    )
    p_duty.add_argument(
        "--no-final-zero",
        action="store_true",
        help=(
            "End without the closing all-zero frame, so only the board's command timeout "
            "stops the joint (the timeout test rule)."
        ),
    )
    p_duty.add_argument(
        "--once",
        action="store_true",
        help="Send one SET_DUTY frame and exit (no streaming, no closing zero).",
    )

    p_cal = sub.add_parser(
        "calibrate",
        help="Run on-board stall calibration for one joint and print the report.",
        description=(
            "Start stall calibration for one joint. The board needs a live SET_DUTY stream, "
            "so this sends zero duties at 50 Hz (all legs held at 0) until the board reports "
            "the end of calibration. The joint is driven to both stops."
        ),
    )
    p_cal.add_argument("leg_id", type=int)
    p_cal.add_argument("joint", type=int, help="Joint id: 1 (yaw, needs --yaw-ok), 2 or 3")
    p_cal.add_argument(
        "--yaw-ok",
        action="store_true",
        help="Allow calibrating joint 1 (hip yaw): confirms the yaw sweep is clear.",
    )
    p_cal.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        metavar="SECONDS",
        help="Give up waiting for the calibration report (default 30).",
    )

    p_status = sub.add_parser("status", help="Print the latest STATUS_n (flags, current, DAC).")
    p_status.add_argument("leg_id", type=int, nargs="?", help="Leg id 1..6 (default: all)")
    p_status.add_argument(
        "--wait", type=float, default=2.0, help="Seconds to listen (default 2)."
    )
    p_status.add_argument("--json", action="store_true", help="Emit JSON snapshot.")

    p_cfg = sub.add_parser(
        "config",
        help="Read or write the board's configuration (schema 4) over CAN.",
        description=(
            "CONFIG_REQUEST/CONFIG_REPLY. Pages: 0 or node, 1..3 or motor1..motor3. "
            "Fields are numbers or schema-4 names (e.g. watchdog_timeout, current_vref_mv). "
            "SAVE and LOAD are refused (BUSY_ARMED) while a duty is applied; SET and DEFAULTS "
            "also clear a latched fault (as does LOAD)."
        ),
    )
    cfg_sub = p_cfg.add_subparsers(dest="config_op", required=True)

    def _cfg_parser(name: str, help_text: str) -> argparse.ArgumentParser:
        sp = cfg_sub.add_parser(name, help=help_text)
        sp.add_argument("leg_id", type=int, help="Leg id 1..6")
        sp.add_argument(
            "--timeout", type=float, default=1.0, help="Seconds to wait for the reply (default 1)."
        )
        return sp

    p_get = _cfg_parser("get", "Read one field.")
    p_get.add_argument("page", help="0/node or 1..3/motor1..motor3")
    p_get.add_argument("field", help="Field number or name")
    p_set = _cfg_parser("set", "Write one field (in RAM; 'config save' persists it).")
    p_set.add_argument("page", help="0/node or 1..3/motor1..motor3")
    p_set.add_argument("field", help="Field number or name")
    p_set.add_argument("value", type=int, help="int32 value")
    _cfg_parser("save", "Save the configuration to flash.")
    _cfg_parser("load", "Reload the saved configuration from flash.")
    p_def = _cfg_parser("defaults", "Reset a page, or all pages, to the compiled defaults.")
    p_def.add_argument(
        "page", nargs="?", default=None, help="Page to reset (default: all pages, 255)"
    )

    p_clear = sub.add_parser(
        "clear-fault",
        help=(
            "Clear a latched fault (a harmless CONFIG write): latch cleared; drivers asleep; "
            "a persisting driver fault will re-latch on the next drive."
        ),
        description=(
            "The fault latch is sticky: it clears only on reset or a CONFIG SET/DEFAULTS/LOAD. "
            "This reads node watchdog_timeout and SETs the same value back, then reports "
            "FAULT_LATCHED from STATUS before and after. Only the latch is cleared (latch "
            "cleared; drivers asleep; a persisting driver fault will re-latch on the next "
            "drive): the config write sleeps every driver (the DRV8262 fault reset), so a "
            "driver fault that is still present shows again only on the next drive. Exit "
            "status follows the latch."
        ),
    )
    p_clear.add_argument("leg_id", type=int, help="Leg id 1..6")
    p_clear.add_argument(
        "--timeout", type=float, default=1.0, help="Seconds to wait per reply (default 1)."
    )

    p_telem = sub.add_parser("telemetry", help="Print latest decoded RX after a short wait.")
    p_telem.add_argument(
        "--wait",
        type=float,
        default=2.0,
        help="Seconds to listen before printing (default 2).",
    )
    p_telem.add_argument("--json", action="store_true", help="Emit JSON snapshot.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.no_brs:
        import os

        os.environ["KRABBY_CAN_BRS"] = "0"
    handler = cli_stm._COMMANDS.get(args.command)
    if handler is None:
        parser.error(f"unknown command {args.command!r}")
    try:
        return handler(args)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"CAN error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())