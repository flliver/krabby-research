# CAN schema reference

## Purpose

How the schema docs fit together. Wire truth is always [`../dbc/krabby.dbc`](../dbc/krabby.dbc) (v1.1.0, 37 messages: `SET_DUTY` plus six each of `CALIBRATE`, `TELEMETRY`, `STATUS`, `CONFIG_REQUEST`, `CONFIG_REPLY`, `BOARD_INFO`).

## Artifacts

| Artifact | Role | Maintained |
|----------|------|------------|
| [`../dbc/krabby.dbc`](../dbc/krabby.dbc) | Signal layout; cantools on host (`codec.py`); MCU via `generated/krabby.{c,h}` | Edit DBC, then `make -C firmware stm-dbc` |
| [`../dbc/generated/krabby.schema.json`](../dbc/generated/krabby.schema.json) | Every message and signal (bits, scale, min/max) | Committed snapshot; re-export when DBC layout changes |
| [`../dbc/krabby.bus.pseudo.json`](../dbc/krabby.bus.pseudo.json) | Message **families**, joint fields, semantics | Hand-edited; keep in sync when behavior changes |
| [`../dbc/krabby.bus.pseudo.example.json`](../dbc/krabby.bus.pseudo.example.json) | Sample decoded payloads (bogus values) | Hand-edited; refresh when signal names change |
| [CAN_PROTOCOL.md](./CAN_PROTOCOL.md) | Buses, IDs, rates, host policy, leg/joint tables, `STATUS` / `CONFIG_*` byte maps, command timeout | Prose; integration and operations |
| [LEG_BOARD_CONTROL.md](./LEG_BOARD_CONTROL.md) | Safety behavior and the config field table behind `CONFIG_*` | Prose; firmware behavior |

`make stm-dbc` refreshes **`krabby.c`** / **`krabby.h`** and **`krabby.sha256`** only (see [`../dbc/README.md`](../dbc/README.md)).

## Pseudo-JSON (`krabby.bus.pseudo.json`)

- Groups `SET_DUTY`, `CALIBRATE`, `TELEMETRY`, `STATUS`, `CONFIG_REQUEST`, `CONFIG_REPLY`, and `BOARD_INFO` without duplicating six per-leg message blocks.
- Documents rates, direction, and field meaning (e.g. position on telemetry only, calibrate joints 1–3).

Not loaded by firmware or Python at runtime. Update it when families or semantics change even if `krabby.dbc` is unchanged.

## Example payloads (`krabby.bus.pseudo.example.json`)

Illustrates one host tick: full `SET_DUTY`, a `CALIBRATE` command, one `TELEMETRY` frame, one `STATUS` frame, a `CONFIG_REQUEST` / `CONFIG_REPLY` pair, and one `BOARD_INFO` frame. Field names match cantools decode (`codec.py`).

## After changing `krabby.dbc`

From repo root:

```bash
make -C firmware stm-dbc
```

Refreshes `krabby.sha256` and committed `generated/krabby.{c,h}`. In the same change, update **`krabby.schema.json`** (re-export from the DBC), and consider updating pseudo-JSON and [CAN_PROTOCOL.md](./CAN_PROTOCOL.md) when IDs, sizes, or rates shift.

## Bit-level inspection (local only)

```bash
.venv/bin/python -m cantools dump firmware/stm/dbc/krabby.dbc -m TELEMETRY_1
```