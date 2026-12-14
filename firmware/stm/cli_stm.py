"""Subcommand handlers for krabby-firmware-stm."""

from __future__ import annotations

import argparse
import json
import sys
import time

from firmware.stm import ids, mcu_can
from firmware.stm.mcu_can import KrabbyMCUCANSDK


def _sdk_from_args(args: argparse.Namespace) -> KrabbyMCUCANSDK:
    return KrabbyMCUCANSDK(virtual=args.virtual)


def _check_leg(leg_id: int) -> None:
    if leg_id not in ids.LEG_IDS:
        raise ValueError(f"leg_id out of range: {leg_id!r} (1..6)")


def _page_label(page: int) -> str:
    if page == ids.CONFIG_PAGE_ALL:
        return "all"
    return "node" if page == 0 else f"motor{page}"


def _parse_page(text: str, *, allow_all: bool = False) -> int:
    value = str(text).strip().lower()
    if value == "node":
        return 0
    if value in ("all", str(ids.CONFIG_PAGE_ALL)):
        if not allow_all:
            raise ValueError("page 'all' (255) is only valid for 'config defaults'")
        return ids.CONFIG_PAGE_ALL
    for prefix in ("motor", "m"):
        if value.startswith(prefix) and value[len(prefix):].isdigit():
            value = value[len(prefix):]
            break
    try:
        page = int(value, 0)
    except ValueError:
        raise ValueError(f"unknown page {text!r} (0/node, 1..3/motor1..motor3)") from None
    if page not in ids.CONFIG_PAGES:
        raise ValueError(f"page out of range: {text!r} (0 = node, 1..3 = motors)")
    return page


def _describe_calibration_report(report: mcu_can.CalibrationReport) -> str:
    where = f"leg {report.leg_id} joint {report.joint_id}"
    result = f"{report.result_name} ({report.result})"
    if report.result == ids.CONFIG_RESULT_OK:
        return (
            f"{where}: calibration report: OK, span={report.span}; "
            "calibration_min/max written and saved"
        )
    if report.result == ids.CONFIG_RESULT_BUSY_ARMED:
        return (
            f"{where}: calibration report: {result}, span={report.span}; endpoints are in RAM "
            f"only, the SAVE was refused (a duty was applied); run: config save {report.leg_id}"
        )
    if report.result == ids.CONFIG_RESULT_HARDWARE:
        return (
            f"{where}: calibration report: {result}, span={report.span}; flash write failed, "
            "endpoints are not saved"
        )
    if report.result == ids.CONFIG_RESULT_RANGE_MODE:
        return (
            f"{where}: calibration report: {result}, span={report.span}; span too small or "
            "negative, nothing written (a negative span means positive duty decreased "
            "feedback: check output_reversed, motor field 12)"
        )
    return f"{where}: calibration report: {result}, span={report.span}"


def _print_calibration_reports(sdk: KrabbyMCUCANSDK) -> None:
    for report in sdk.calibration_reports:
        print(_describe_calibration_report(report))


def cmd_duty(args: argparse.Namespace) -> int:
    _check_leg(args.leg_id)
    if args.once and (args.duration is not None or args.no_final_zero):
        raise ValueError("--once cannot be combined with --duration or --no-final-zero")
    if args.duration is not None and args.duration <= 0.0:
        raise ValueError("--duration must be positive")
    sdk = _sdk_from_args(args)
    try:
        sdk.connect()
        if args.once:
            # One frame, no repeat: the board stops the joint 250 ms later (command timeout).
            sdk.set_duty(args.leg_id, args.y, args.h, args.k)
            return 0
        print(
            f"streaming duties to leg {args.leg_id} at {mcu_can.STREAM_HZ:g} Hz "
            + (f"for {args.duration:g} s" if args.duration is not None else "until Ctrl-C"),
            file=sys.stderr,
        )
        try:
            sdk.stream_duty(
                args.leg_id,
                args.y,
                args.h,
                args.k,
                duration_s=args.duration,
                final_zero=not args.no_final_zero,
            )
        except KeyboardInterrupt:
            pass
        if args.no_final_zero:
            print("stopped without a closing zero frame", file=sys.stderr)
    finally:
        sdk.close()
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    _check_leg(args.leg_id)
    if args.joint not in ids.JOINT_IDS:
        print("joint must be 1 (yaw), 2 (hip) or 3 (knee)", file=sys.stderr)
        return 2
    if args.joint == ids.JOINT_Y and not args.yaw_ok:
        print(
            "joint 1 (hip yaw) needs --yaw-ok: calibration drives the joint to both of its "
            "stops, so make sure the yaw sweep is clear",
            file=sys.stderr,
        )
        return 2
    sdk = _sdk_from_args(args)
    where = f"leg {args.leg_id} joint {args.joint}"
    try:
        sdk.connect()
        print(
            f"{where}: calibrating (zero SET_DUTY keep-alives at {mcu_can.STREAM_HZ:g} Hz; "
            "Ctrl-C stops them and the board aborts)",
            file=sys.stderr,
        )
        try:
            outcome = sdk.calibrate(args.leg_id, args.joint, timeout_s=args.timeout)
        except KeyboardInterrupt:
            print(f"{where}: interrupted; keep-alives stopped", file=sys.stderr)
            return 130
    finally:
        sdk.close()
    if outcome.state == "report":
        print(_describe_calibration_report(outcome.report))
        return 0 if outcome.report.ok else 1
    if outcome.state == "ended":
        print(
            f"{where}: calibration ended without a report (aborted, or the report was lost); "
            f"joint reports calibrated={int(outcome.calibrated)}",
            file=sys.stderr,
        )
    elif outcome.state == "not_started":
        why = (
            "CALIBRATING never appeared in TELEMETRY"
            if outcome.telemetry_seen
            else "no TELEMETRY received from the leg"
        )
        print(
            f"{where}: calibration did not start ({why}); the board needs a provisioned node, "
            "no latched fault and the live SET_DUTY stream sent here",
            file=sys.stderr,
        )
    else:
        print(f"{where}: no calibration report within {args.timeout:g} s", file=sys.stderr)
    return 1


def _format_status(leg_id: int, fields: dict) -> str:
    node = [name for name in ids.STATUS_NODE_FLAGS if fields.get(name)]
    lines = [
        f"leg {leg_id} status: uptime_ms={fields.get('uptime_ms')}  "
        f"node: {' '.join(node) if node else 'none'}"
    ]
    for joint in ids.JOINT_IDS:
        flags = [name for name in ids.STATUS_MOTOR_FLAGS if fields.get(f"J{joint}_{name}")]
        lines.append(
            f"  J{joint}: {' '.join(flags) if flags else 'none':<28} "
            f"current_ma={fields.get(f'J{joint}_CURRENT_MA')} "
            f"dac_code={fields.get(f'J{joint}_DAC_CODE')}"
        )
    return "\n".join(lines)


def cmd_status(args: argparse.Namespace) -> int:
    if args.leg_id is not None:
        _check_leg(args.leg_id)
    sdk = _sdk_from_args(args)
    legs = ids.LEG_IDS if args.leg_id is None else (args.leg_id,)
    try:
        sdk.connect()
        if args.leg_id is None:
            time.sleep(args.wait)
        else:
            sdk.wait_status(args.leg_id, timeout_s=args.wait)
        snapshot = {leg: fields for leg, fields in sdk.status.items() if fields and leg in legs}
        if args.json:
            print(json.dumps(snapshot, sort_keys=True, default=str))
        else:
            for leg_id, fields in snapshot.items():
                print(_format_status(leg_id, fields))
            _print_calibration_reports(sdk)
    finally:
        sdk.close()
    if not snapshot:
        print("no STATUS received", file=sys.stderr)
        return 1
    return 0


def _print_reply(leg_id: int, reply: mcu_can.ConfigReply) -> None:
    op = ids.CONFIG_OP_NAMES.get(reply.op, str(reply.op))
    target = (
        ""
        if reply.op in (ids.CONFIG_OP_SAVE, ids.CONFIG_OP_LOAD)
        else f" {_page_label(reply.page)}"
    )
    if reply.op in (ids.CONFIG_OP_GET, ids.CONFIG_OP_SET):
        name = ids.config_field_name(reply.page, reply.field)
        target = f" {_page_label(reply.page)}.{name} (page {reply.page} field {reply.field})"
    line = f"leg {leg_id} {op}{target}: {reply.result_name} ({reply.result})"
    if reply.op in (ids.CONFIG_OP_GET, ids.CONFIG_OP_SET) and reply.ok:
        line += f" value={reply.value}"
    print(line, file=sys.stdout if reply.ok else sys.stderr)


def cmd_config(args: argparse.Namespace) -> int:
    _check_leg(args.leg_id)
    op = args.config_op
    kw = {"timeout_s": args.timeout}
    if op in ("get", "set"):
        page = _parse_page(args.page)
        field = ids.config_field_index(page, args.field)
        if not 0 <= field <= ids.CONFIG_FIELD_MAX:
            raise ValueError(f"field out of range: {args.field!r} (0..{ids.CONFIG_FIELD_MAX})")
    sdk = _sdk_from_args(args)
    try:
        sdk.connect()
        try:
            if op == "get":
                reply = sdk.config_get(args.leg_id, page, field, **kw)
            elif op == "set":
                reply = sdk.config_set(args.leg_id, page, field, args.value, **kw)
            elif op == "save":
                reply = sdk.config_save(args.leg_id, **kw)
            elif op == "load":
                reply = sdk.config_load(args.leg_id, **kw)
            else:
                page_arg = _parse_page(args.page, allow_all=True) if args.page else None
                reply = sdk.config_defaults(
                    args.leg_id,
                    ids.CONFIG_PAGE_ALL if page_arg is None else page_arg,
                    **kw,
                )
        except mcu_can.ConfigTimeoutError as exc:
            print(exc, file=sys.stderr)
            return 1
    finally:
        sdk.close()
    _print_reply(args.leg_id, reply)
    return 0 if reply.ok else 1


def _latched(fields: dict | None) -> str:
    if not fields:
        return "unknown (no STATUS received)"
    return "yes" if fields.get("FAULT_LATCHED") else "no"


def cmd_clear_fault(args: argparse.Namespace) -> int:
    _check_leg(args.leg_id)
    sdk = _sdk_from_args(args)
    try:
        sdk.connect()
        try:
            result = sdk.clear_fault(args.leg_id, timeout_s=args.timeout)
        except mcu_can.ConfigTimeoutError as exc:
            print(exc, file=sys.stderr)
            return 1
    finally:
        sdk.close()
    for step in ("get", "set"):
        reply = result[step]
        if reply is not None:
            _print_reply(args.leg_id, reply)
    print(f"leg {args.leg_id}: FAULT_LATCHED before: {_latched(result['before'])}")
    print(f"leg {args.leg_id}: FAULT_LATCHED after: {_latched(result['after'])}")
    if result["after"] is not None and not result["after"].get("FAULT_LATCHED"):
        print(
            f"leg {args.leg_id}: latch cleared; drivers asleep; a persisting driver fault "
            "will re-latch on the next drive"
        )
    if result["set"] is None or not result["set"].ok:
        return 1
    after = result["after"]
    if not after:
        return 1
    if after.get("FAULT_LATCHED"):
        print(
            f"leg {args.leg_id}: still latched after the CONFIG write; the cause may still "
            "be present (see 'status')",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_telemetry(args: argparse.Namespace) -> int:
    sdk = _sdk_from_args(args)
    try:
        sdk.connect()
        deadline = time.monotonic() + args.wait
        while time.monotonic() < deadline:
            time.sleep(0.05)
        snapshot = {
            "telemetry": sdk.telemetry,
            "board_info": sdk.board_info,
        }
        if args.json:
            print(json.dumps(snapshot, sort_keys=True, default=str))
        else:
            for leg_id in ids.LEG_IDS:
                fields = snapshot["telemetry"].get(leg_id) or {}
                if not fields:
                    continue
                j1_duty = fields.get("J1_DUTY", "")
                j2_duty = fields.get("J2_DUTY", "")
                j3_duty = fields.get("J3_DUTY", "")
                print(f"leg {leg_id}: J1_DUTY={j1_duty} J2_DUTY={j2_duty} J3_DUTY={j3_duty}")
            _print_calibration_reports(sdk)
            for leg_id in ids.LEG_IDS:
                info = snapshot["board_info"].get(leg_id) or {}
                if not info:
                    continue
                print(
                    f"leg {leg_id} info: "
                    f"{info.get('major')}.{info.get('minor')}.{info.get('patch')} "
                    f"commit={info.get('commit')}"
                )
    finally:
        sdk.close()
    return 0


_COMMANDS = {
    "duty": cmd_duty,
    "calibrate": cmd_calibrate,
    "telemetry": cmd_telemetry,
    "status": cmd_status,
    "config": cmd_config,
    "clear-fault": cmd_clear_fault,
}