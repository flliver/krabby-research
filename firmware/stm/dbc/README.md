# `krabby.dbc`

Leg-board CAN bus schema: 37 CAN-FD messages (1.1.0), 11-bit IDs (`VFrameFormat` = StandardCAN_FD).

**Integrity pin:** `krabby.sha256`

## Related docs

| File | Role |
|------|------|
| `krabby.bus.pseudo.json` | Hand-maintained logical object model |
| `krabby.bus.pseudo.example.json` | Example decoded payloads (fictional values) |
| `generated/krabby.schema.json` | Bit-accurate snapshot (re-export when DBC changes) |
| `../docs/KRABBY_DBC_REFERENCE.md` | How the schema docs relate |
| `../docs/CAN_PROTOCOL.md` | Buses, IDs, integration |

## Regenerate

```bash
make -C firmware stm-dbc
pytest tests/unit/firmware/stm/test_krabby_dbc.py
```

Or:

```bash
.venv/bin/python firmware/stm/dbc/regenerate_c.py
sha256sum firmware/stm/dbc/krabby.dbc | awk '{print $1}' > firmware/stm/dbc/krabby.sha256
```

Generated **`generated/krabby.c`** and **`generated/krabby.h`** are committed so MCU builds need no Python.