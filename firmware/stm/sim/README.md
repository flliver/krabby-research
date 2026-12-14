# Host board simulation (`sim/`)

Isaac / unit-test backends for `board_pins_t` and virtual CAN.

| File | Role |
|------|------|
| `board_pins_isaac.c` | `board_pins_isaac_create(node_id)` — joint state for one board in sim (node 0..7; 0 and 7 are unprovisioned), plus an in-memory 4 KiB configuration page |
| `can_sim.c` | `vcan0` RX queue and TX FIFO (`can_init`, `can_send`, `can_receive`; drain with `krabby_sim_pop_tx`) |

The command timeout and stuck-pot timers run on the `now_ms` passed to `app_tick` (the sim clock).

Built into `libkrabby_stm_host.so` via `make -C firmware host-stm`. Test hooks: `board_pins_isaac.h`, `can_sim.h`.