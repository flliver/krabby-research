# Desk rig runbook (P2 B2)

The desk rig runs the firmware's host build as leg boards on `vcan0`, with a joint model behind each motor. Main's HAL drives it from the local teleop page, as on the bench Orin. It is desk-only: no Orin, no real CAN interface, no board port and no fleet page. The rig refuses any interface that isn't a `vcan`, and refuses to run at all on a Jetson.

Run every command from the repo root. Every process gets a time limit.

## 0. Once: the desk venv

```bash
bash scripts/desk-rig/build-desk-venv.sh
```

This builds `~/krabby/desk-venv` (Python 3.12) from the bench Orin's HAL lock, minus pyzed and Cython, and builds the firmware host library. Pass `--python python3.10` for the bench gates' desk run.

## 1. Check the interfaces

```bash
ip -details link
```

- `vcan0` must exist, be up and show `vcan`.
- No real CAN interface (`can0`, `can1`, a USB adapter) may be up. If one is, stop and tell Nick.
- Creating `vcan0` needs sudo, and Nick runs that himself:

  ```bash
  sudo ip link add dev vcan0 type vcan && sudo ip link set vcan0 up
  ```

Other sessions may use `vcan0` too. With nothing else running, this listen should count 0 frames:

```bash
timeout 5 ~/krabby/desk-venv/bin/python -c "import can,time; b=can.Bus(interface='socketcan',channel='vcan0',fd=True); t=time.monotonic(); n=sum(1 for _ in iter(lambda: b.recv(0.1) if time.monotonic()-t<1.5 else None, None)); print(n)"
```

## 2. Start the rig, the portal, the HAL (three terminals)

```bash
timeout 1000 env PYTHONPATH=$PWD KRABBY_CAN_BRS=0 ~/krabby/desk-venv/bin/python -m firmware.sim.desk_rig_cli run --layout six --iface vcan0 --duration 900
```

```bash
timeout 1000 env PYTHONPATH=$PWD ~/krabby/desk-venv/bin/python -m teleop.portal.main --host 127.0.0.1 --port 9100
```

```bash
timeout 600 env PYTHONPATH=$PWD KRABBY_CAN_INTERFACES=vcan0 KRABBY_CAN_BRS=0 KRABBY_RIG_CAMERA=block_ms=33 ~/krabby/desk-venv/bin/python -u -m hal.server.jetson.main --control-source portal --teleop-ip ws://127.0.0.1:9100/ws/robot --stm --stm-max-duty 0.3
```

- **`KRABBY_CAN_INTERFACES=vcan0` is required.** The HAL's default is `can0,can1`.
- **`KRABBY_RIG_CAMERA`** is optional. It swaps the ZED for a stand-in that blocks like `grab()`:
  - `block_ms` is the per-frame block;
  - `stall_at_s` and `stall_s` give one long stall, for example `block_ms=33,stall_at_s=5,stall_s=1`.

  The HAL refuses to start with it set unless every CAN bus is virtual. Without it, the HAL starts with no primary camera.
- **Expect these, all harmless on the desk:**
  - `Low valid depth ratio` warnings (the stand-in's depth is zero);
  - a `Loop unable to keep up` warning (the 33 ms block paces the loop, as the ZED does);
  - SEN0581 open errors (no ToF sensors).
- The HAL log should say `every CAN bus is virtual: accepting the desk rig's IMU frames`.

## 3. Drive from the local page

1. Open `http://localhost:9100` (loopback, never the fleet page). The first WebRTC connect can take about 40 s, while ICE tries the public STUN server. Wait for **Playing**.
2. **Manual control:** tick **Operator override**, then click a leg button. They toggle: **L2 / LT / FL** selects FL, which is node 1.
3. **Drag** the left virtual stick up and hold: hip pitch, joint 2. Releasing re-centres it.
   - Arrow keys work only while held. A single press is too short to show.
   - At `--stm-max-duty 0.3`, full stick is duty 0.3, about 70 counts/s on the model.
4. Watch the counts. Every joint starts at hall 533 (mid-stroke):

   ```bash
   timeout 20 env PYTHONPATH=$PWD ~/krabby/desk-venv/bin/python -m firmware.sim.desk_rig_cli status
   ```

## 4. Injections

All injections go through the rig's owner-only socket at `$XDG_RUNTIME_DIR/krabby-desk-rig.sock`. Prefix each with `timeout 20 env PYTHONPATH=$PWD ~/krabby/desk-venv/bin/python -m firmware.sim.desk_rig_cli`.

| What | Command (`--off` / `--clear` undoes it) |
|---|---|
| Driver fault (latches once the driver is awake) | `inject fault --node 2 --joint 1` |
| Sensor error | `inject sensor-error --node 2` |
| Current value | `inject current --node 2 --joint 1 --ma 3000` |
| Frozen board (silent, drops frames meanwhile) | `inject freeze --node 3` |
| Board reboot (uptime resets, encoder zero lost) | `inject reboot --node 4` |
| Dead bus (the rig goes silent on it) | `inject dead-bus --bus vcan0` |
| Delayed frames | `inject delay --node 5 --ms 80` (or `--bus vcan0`; `--ms 0` clears) |
| IMU samples into a slot | `inject imu --slot zed --roll 0.1 --rate 100` (`--invalid` for invalid samples) |
| Stop IMU samples | `inject imu-stop --slot zed` |

**A dead bus on `vcan0` is silence only.** A send can't be made to fail without sudo. To see the HAL's send error, Nick can run this himself:

```bash
sudo ip link set vcan0 down
```

That also breaks the rig's own receive. Bring the link up and restart the rig afterwards:

```bash
sudo ip link set vcan0 up
```

Warn other sessions first, since they may use `vcan0` too.

## 5. Stop

Ctrl-C each process: the HAL first, then the portal, then the rig. The rig removes its socket on exit. The time limits stop them anyway.

## 6. The control core (`--control-core`, P2 B4a)

`--control-core` (off by default) starts the bus owner: one 50 Hz thread that makes every SET_DUTY send. It needs `--control-source portal` and `--stm`; anything else is a usage error. Add it to the HAL command in section 2:

```bash
timeout 600 env PYTHONPATH=$PWD KRABBY_CAN_INTERFACES=vcan0 KRABBY_CAN_BRS=0 KRABBY_RIG_CAMERA=block_ms=33 KRABBY_ALLOWED_ROUTINES=zero_hold ~/krabby/desk-venv/bin/python -u -m hal.server.jetson.main --control-source portal --teleop-ip ws://127.0.0.1:9100/ws/robot --stm --stm-max-duty 0.3 --control-core
```

- **It starts Stopped,** with nothing sent. Until B4b wires the page's override and the release, the local page can't release it or drive: commands from the page are drained and dropped.
- **`KRABBY_ALLOWED_ROUTINES`** is the comma-separated list of routines it may start. It is empty by default, so nothing can start. It is read once at start and recorded in the run's manifest.
- **The cap** is `--stm-max-duty`. Every grid is clamped to it as it is sent.
- **Stops:** STOP, a SIGTERM, a stale or faulted board, a routine's time limit and a second sender each end the stream within 40 ms and latch Stopped. Release is refused until every board reads confirmed off; at 0.5 s without that, the status reads `NOT CONFIRMED OFF: CUT MAIN POWER`.
- **A failed send** (a dead bus) exits the HAL with code 1. It comes back up Stopped.

**B4a's `vcan0` cases** (a second sender on another socket, a SIGTERM mid-stall, a restart after SIGKILL) are in `tests/integration/firmware/test_control_core_vcan.py` (marker `socketcan`). With `vcan0` up (section 1) and nothing else on it:

```bash
timeout 600 env PYTHONPATH=$PWD:$(~/krabby/desk-venv/bin/python -c 'import site; print(site.getsitepackages()[0])') KRABBY_CAN_INTERFACES=vcan0 KRABBY_CAN_BRS=0 ~/krabby/fwtest-venv/bin/python -m pytest -q tests/integration/firmware/test_control_core_vcan.py -m socketcan -rs -p no:cacheprovider
```

The desk venv has the HAL's packages but no pytest, so pytest runs from `~/krabby/fwtest-venv` with the desk venv's packages on the path (both are Python 3.12). A skip is not a pass.

## In-process form (tests)

`firmware.sim.desk_rig.in_process_rig(layout)` runs the same boards on python-can virtual buses inside one process. It supports the layouts `six`, `one`, `bench` and `robot`. It patches the SDK's opener, so `can0`, `can1` and `vcan0` map to the rig's own virtual channels. The unit tests in `tests/unit/firmware/stm/test_desk_rig*.py` use it. The vcan0 test is `tests/integration/firmware/test_desk_rig_vcan.py` (marker `socketcan`).

## Note for B5

B5's relay tests need `ssh localhost` to work on the desktop. B5 checks that itself.
