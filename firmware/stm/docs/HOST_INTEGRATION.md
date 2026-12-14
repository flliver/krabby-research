# Host integration (leg CAN)

## Purpose

Python package layout, **`krabby-firmware-stm`** CLI, and CAN SDK on the Orin or sim host.

## Components

- **`krabby-firmware`** PyPI package (`firmware/pyproject.toml`)
- Optional **`stm`** deps: `python-can`, `cantools`
- Console script **`krabby-firmware-stm`** → `firmware/stm/cli/`
- **`ids.py`**, **`codec.py`**, **`can_transport.py`**, **`mcu_can.py`** (`KrabbyMCUCANSDK`)
- Mega serial unchanged: `firmware/cli.py`, `firmware/krabby_mcu.py`

## Critical points

- **Two stacks:** default **USB Mega**; leg path via **`krabby-firmware-stm`** or **`krabby-firmware --stm`** when unified entry ships.
- **DBC:** `firmware/stm/dbc/krabby.dbc` only.
- **Connect:**
  - Robot: **`can0`** + **`can1`**, CAN-FD **1M/5M**. Host TX uses BRS unless `KRABBY_CAN_BRS=0` (CLI `--no-brs`): the Orin's built-in mttcan cannot send a 5 Mbit/s data phase (bus-off even with TDC), so it needs BRS off; the MCP2518FD can keep it on. Either way bring the link up with `dbitrate 5000000 fd on`, because the boards send with BRS.
  - Sim: **`vcan0`**, MTU **72**, `virtual=True`.
- **SDK:** `set_duty(leg, j1, j2, j3)` / `set_duties(18 values)` → one **`SET_DUTY`** per TX on **each** open bus; background thread decodes **`TELEMETRY_*`**, **`STATUS_*`**, **`CONFIG_REPLY_*`** and **`BOARD_INFO_*`**. A board stops 250 ms after the last `SET_DUTY`, so a caller must resend at 50 Hz (`stream_duty`) for as long as it wants motion.
- **CLI:**
  - `duty <leg> <y> <h> <k>` — duties **−1…1**; streams at 50 Hz until Ctrl-C or `--duration` (`--once` = one frame, `--no-final-zero` = no closing zero)
  - `calibrate <leg> <joint>` — joint 1 needs `--yaw-ok`; sends zero keep-alives while the board calibrates
  - `config get|set|save|load|defaults`, `status`, `clear-fault`
  - `telemetry`
  - `--virtual` — `vcan0` / sim boards
  - `--no-brs` — send without the 5 Mbit/s data phase (Orin mttcan)
  - usage and outputs: `LEG_BOARD_CONTROL.md`
- **Known limitation:** `firmware/gui/stm_adapter.py` still sends one-shot duties and an unsupervised `CALIBRATE`. The merged firmware stops 250 ms after the last `SET_DUTY` and calibration needs a live `SET_DUTY` stream, so that adapter needs a 50 Hz resend (and zero keep-alives during calibration) before it can drive the merged firmware. Not done yet.
- **CLI still to wire:** `show`, host `provision`, `update` (OpenBLT), `sweep_18_joints` — see `FLASH.md`, `PROVISIONING.md`.

### `firmware/stm/` layout

| Module | Role |
|--------|------|
| `ids.py` | `leg_id`, CAN ID helpers |
| `codec.py` | cantools load `krabby.dbc` |
| `can_transport.py` | SocketCAN FD open |
| `cli/` | `krabby-firmware-stm` |
| `include/krabby/board_ids.h` | Firmware ID helpers |

### Environment

| Variable | Purpose |
|----------|---------|
| `KRABBY_MCU_STM` | `1` → CAN SDK in HAL/GUI when wired |
| `KRABBY_CAN_INTERFACES` | Robot interfaces, comma-separated (default `can0,can1`; e.g. `can0` on a one-bus bench) |
| `KRABBY_CAN_IFACE` | Single iface / `vcan0` |
| `KRABBY_CAN_BRS` | Host TX bit-rate switch; `0` / `off` / `false` sends FD frames at 1 Mbit/s throughout (default on) |

## Reference

```bash
make -C firmware stm-dbc
krabby-firmware-stm --virtual duty 1 0.5 0 0 --duration 2   # streams at 50 Hz, then stops
```

HAL binding: `HAL_MCU_LAYER.md`. Orin link setup: `scripts/stm/can_setup_orin.sh` (when present).