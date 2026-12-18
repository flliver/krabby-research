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
| A freshly flashed board (config page erased, reset: NO_CONFIG) | `inject no-config --node 1` |
| A joint's model (P3a A9: switch or mechanical ends, VREF limit, no-load current; signs) | `inject joint --node 1 --joint 1 --preset sla08` (`--preset yh8 --hall-sign -1` for a count that falls as it extends, `--drive-sign -1` for a motor that retracts on +) |
| A jam mid-stroke (P3a A7's "stuck": the joint can't pass X and draws the VREF limit there) | `inject jam --node 1 --joint 2 --x 0.6` (`--off` clears it) |

**Rehearsing a P3a sitting (A7, A8).** The robot session runs that sitting's tool commands here first, at the same commit: an SLA08 on M1 and a YH8 on M2 (`inject joint --node 1 --joint 1 --preset sla08`, then `--joint 2 --preset yh8`), the HAL started with `--control-core --stm-routine-max-duty 1.0`, `KRABBY_ALLOWED_ROUTINES=commission,stroke,zero_hold` and `KRABBY_CALIBRATION_FILE` set to a file outside the checkout. Then, with `python -m firmware.stm.control_tool --local` (and `KRABBY_CONTROL_SOCKET`): `commission 1 2 --type yh8`; `stroke 1 2 --vref 1000 --duty 0.3` (a `stop` from a second terminal mid-stroke, then `release`, then the whole stroke); the scale strokes (`stroke 1 2 --vref V --duty D`, which ends at the + end; `--to-count C` for the mid point; `--minus-only` to stop at the - end, done last: a scale stroke whose - leg starts at its end has no - speed, and `record` refuses it); `stroke 1 2 --seek --ref-run N`; and `record type yh8 --run N --mid-run M --stroke-mm 203.2 --rod-minus .. --rod-plus .. --rod-mid .. --seek-run K`. The `yh8` preset moves at 0.25 strokes a second at full duty, so a stroke at duty 0.3 takes about 15 s each way. The `sla08` preset is the bench SLA08 as sitting 1 measured it: 0.6 strokes a second (about 6 s each way at duty 0.3), its pot 2 at the - end to 594 at the +, reading 0 over the rod's last 3 mm before the - switch. So its - end reads 0, in the pot's dead zone (the stroke's legs say so), and `record type sla08` gates on its ends only, with the mid point shown as a figure (answers 20 and 21, PR 4). The rig's calipers are whatever you say, so pick readings that agree. Check the duty sent (`run_log_reader <dir> stroke --run N`, "max duty sent"), the STATUS DAC codes, the end classes and `cal show`. `tests/unit/firmware/stm/test_stroke_rig.py::test_rehearsal_on_the_rig` runs the same flow in-process.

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

- **It starts Stopped,** with nothing sent. The local page's **Robot control** panel and B5's tool release it and start zero-hold (section 7); with `KRABBY_CONTROL_SOCKET` set the tool's socket runs too.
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

## 7. The end-to-end check (P2 B6: the page, the tool and `stop_check` together)

About an hour, at the desk, on the `vcan0` rig, on B6's branch head. It is desk-only: `vcan0`, no real CAN interface, no Orin, no fleet page. Each process gets a `timeout`. Before you start, do section 1 (no real CAN interface up; nothing else on `vcan0`).

**Setup (five terminals, from the repo root).** `OUT` holds the run logs and captures, outside the checkout, so nothing dirties it:

```bash
OUT=~/krabby/desk-e2e; mkdir -p $OUT; SOCK=$XDG_RUNTIME_DIR/krabby-e2e-control.sock
```

1. **The rig** and 2. **the portal:** as in section 2.
3. **The HAL, with the control core, the run log, the socket and zero-hold on the allow-list:**

   ```bash
   timeout 1500 env PYTHONPATH=$PWD KRABBY_CAN_INTERFACES=vcan0 KRABBY_CAN_BRS=0 KRABBY_RIG_CAMERA=block_ms=33 KRABBY_RUN_LOG_DIR=$OUT/run-logs KRABBY_CONTROL_SOCKET=$SOCK KRABBY_ALLOWED_ROUTINES=zero_hold ~/krabby/desk-venv/bin/python -u -m hal.server.jetson.main --control-source portal --teleop-ip ws://127.0.0.1:9100/ws/robot --stm --stm-max-duty 0.3 --control-core
   ```

   Its log names the run folder under `$OUT/run-logs/`. It starts Stopped.
4. **The listen-only capture** (B5's `stop_check`; it never sends):

   ```bash
   timeout 1500 env PYTHONPATH=$PWD ~/krabby/desk-venv/bin/python scripts/desk-rig/stop_check.py capture --iface vcan0 --out $OUT/capture.jsonl --duration 1400
   ```
5. **The tool** (B5's `control_tool`, through its relay over `ssh localhost`), for every tool case below. The tool needs only the standard library, so it runs with the system `python3`:

   ```bash
   TOOL="timeout 300 python3 -m firmware.stm.control_tool --host localhost --remote-checkout $PWD --remote-python $HOME/krabby/desk-venv/bin/python --socket $SOCK"
   $TOOL watch
   ```

Open the page at `http://localhost:9100` and wait for **Playing**. The **Robot control** panel should show the board grid within a second. Its **Release** button needs the stop to read confirmed off first; the HAL starts with nothing sent, so the first release is accepted.

**Case 1, status.** The page's grid and the tool's `watch` should agree. Inject each fault (section 4), read both, then clear it. A driver fault (`inject fault`) doesn't show at rest: it latches only once the driver is awake, so use the sensor error here. The sensor error stays latched in the board after `--off`, and every `routine_start` is refused ("faulted: board 2: SENSOR_ERROR") until it clears, so restart the rig (Ctrl-C it, start it again as in section 2) before case 2; the HAL shows each board REBOOTED, which is expected:

| Inject | Trigger | Read on the page and in `watch` |
|---|---|---|
| A fault | `inject sensor-error --node 2` | board 2's flags show `SENSOR_ERROR` and its joints `inhibited`, in red; `watch` shows `FAULT SENSOR_ERROR` |
| A current | `inject current --node 5 --joint 1 --ma 3000` | board 5's joint Y reads 3000 mA (`--clear` undoes it) |
| A frozen board | `inject freeze --node 3` | board 3 marked STALE with its telemetry age growing; its joint rows struck through |
| A reboot | `inject reboot --node 4` | board 4 reads `REBOOTED x1` and stays so |

**Case 2, stops.** Each case runs with zero-hold streaming. After each one, read the page's confirmed-off line (it should say `CONFIRMED OFF` within 0.5 s, else the red cut-power warning shows), then press **Release** before the next case. The bounds are P2's, each from the HAL's own stamp: 40 ms for a trigger the HAL sees (a command, a close, a new offer, a socket closing); 0.5 s + 40 ms from the last on-time frame for a silent or late owner.

Start zero-hold from the page (set **Zero-hold** seconds to 60, **Start zero-hold**) or from the tool (`$TOOL run zero-hold --duration 60`, in its own terminal), as each row says.

| Case | Start from | Trigger | What to read besides `stop_check` |
|---|---|---|---|
| STOP from the page | page | click **STOP**, once; then again with the stream off to see an ack with nothing to stop | the STOP ack in the panel (ok, its log seq); mode `stopped`, latch reason names `page:<n>` |
| Esc from the page | page | click into the Zero-hold seconds box, press Esc | the same as the button (Esc works from any focus) |
| STOP from the tool | tool | in another terminal, `$TOOL stop` | the `run` exits 1 with its reason; the page's owner line showed `tool:<n>` with its pid, tty, host and `relay` |
| The mode switch | page | tick **Operator override**, click a leg button, hold the left virtual stick forward (nonzero duty on the bus), then **Start zero-hold** | after the start's stamp + 40 ms, no nonzero `SET_DUTY` in the capture; after the routine's planned end, none until the override is unticked and ticked again. `report` lists stream ends; for this case read the capture's duties directly |
| The tab closed | page | start, close the tab | `$TOOL status`: mode `stopped`, reason `page:<n>` gone; ends within 40 ms of the close |
| The tab hidden | page | start, switch to another tab for about 2 s, come back | the panel's hidden-tab warning on return; the stop is `silent` or `late` within 0.5 s + 40 ms of the last on-time frame (the browser slows a hidden tab's 50 Hz frames). Use a real browser (Chrome): Claude's built-in browser pane never marks a background tab hidden, so the routine runs on there |
| The tool killed | tool | `kill -9 <tool pid>` (its pid is in the page's owner line; kill that one only) | ends within 40 ms of the socket closing |
| The tool stopped | tool | `kill -STOP <tool pid>`, wait 2 s, then `kill -KILL <tool pid>` to clean up | ends within 0.5 s + 40 ms of its last heartbeat |
| The tool Ctrl-C'd | tool | Ctrl-C in its terminal | it sends `routine_stop`, which latches; `run` exits after the ack |
| Its ssh link frozen | tool | `kill -STOP $(pgrep -P <tool pid> ssh)`, wait 2 s, then kill that ssh and the tool | the same 0.5 s + 40 ms bound; no heartbeats cross the frozen link |

For each row:

```bash
timeout 60 env PYTHONPATH=$PWD ~/krabby/desk-venv/bin/python scripts/desk-rig/stop_check.py report --capture $OUT/capture.jsonl --run-log $OUT/run-logs/<run folder>
```

It prints, for each stop, its cause, the HAL's stamp, the time from that stamp to the last `SET_DUTY` on the capture, whether that frame is zero, and the case's bound. Write the figures into the PR.

**Also check once:** while the page owns a routine, the camera **Apply selection** button is disabled (a second offer would end the routine), and it is enabled again after the routine ends.

**Not run by hand.** The time limit can't be reached from the page or the tool: both set the limit 2 s past the planned end, so zero-hold ends by itself first (no latch; check that once: a 10 s zero-hold ends with mode `teleop`, not `stopped`). The time-limit stop, and the cases that need a scripted client (a second offer, a data channel closed, a late but steady page or tool), run in CI (`tests/unit/hal/server/jetson/test_control_commanders.py`, `tests/unit/firmware/stm/test_bus_owner_rig.py`).

**Stop the processes** you started, in the order of section 5 (the tool and capture first). The `timeout`s end anything left.

## Note for B5

B5's relay tests need `ssh localhost` to work on the desktop. B5 checks that itself.
