# Stand-net robot test: operator sheet (B1-D3)

The spec is PLAN.md. **Hold All = Esc**, at any time, at any prompt and in any mode; **h** typed as the first key of a line does the same. No command starts with h, and an h later in a line is ordinary text (`b2 flhl`). After any H, the runner sends nothing until you type `arm`. Input typed before a question appears is thrown away, so answer only what is on screen.

Run it with:
`python stand_runner.py --session session_<date>.json --ckpt <laptop copy of model_1500.pt>`

## Before B1 (preconditions)

| Check | How |
|---|---|
| Firmware source | In the laptop checkout, `git rev-parse HEAD:firmware/arduino` must print `3aad42867ab855fcb2e5ce3ef424f94998bd54a3`, the sketch tree at 6cb51640 and 0b2ccfe4. Compare git blob or tree ids, never a sha1 of the CRLF files. Rev 3 hex sha256: `d1d33cea…7c21`. |
| Version line | The runner checks it at start: `VER hallcal-1125\|hallcal-1125\|hallcal-1125 … 6cb51640\|6cb51640\|6cb51640`. A mismatch is a stop-and-ask. |
| Strokes | Run a full `C` that ends `CAL ROBOT DONE` with no "wrong way" line. Copy the six `CAL … KNEE <name> … travel=<S>` values into `strokes` in the session file. The runner refuses S outside 745-825 and warns outside 765-801. |
| Net file | `sha256sum model_1500.pt` must give `57d8e8bb…9816`. The runner checks it again at load. |
| Power | Supply under 28 V (a full 24 V LiFePO4 pair is ~29.2 V). The power cut kills the motor rail and is within reach. |
| Table | ≤ ~28 in across the legs, reaches ~23 in, at its full 34 in for homing. |
| Commands | `status`, `arm`, `stage table\|floor`, `neutral`, `rehome`, `shadow <s>`, `fixed <s>` (hold mode), `run <s> [h]`, `b2`-`d3`, `?`, `quit` |
| Laptop | Sleep and USB power saving off. Note the IMU and battery-monitor lines at connect (`imu_mode` stays `zeros` unless the IMU reads ~0 on the level table with sane gravity axes). |

## Steps (command → what to read → stop and ask if)

| Step | Command | Read | Stop and ask if |
|---|---|---|---|
| Start | (automatic) | SENS from all 3 boards; VER; confirm feet clear (belly ≥ ~32 in); C SEEK; confirm; Neutral | any refusal; "Neutral settled outside the stop band" (a joint ≤ 59 edges off may never break away) |
| B2 | `b2` (or `b2 flhl 120` to resume one joint at one step) | Per step: did the named leg move as described? Lag, speed, final error, current by PWM | a leg moves wrong (swapped cable); no reliable knee step ≤ 83 edges (AUDIT 9: ask now, before D) |
| B3 | `b3` | Per-board gaps p99/max, loop gaps, latency, per rate | any ERR, any follower gap ≥ 150 ms (an age abort here is a B3 fail) → D4 |
| B4 | `b4` | Gate: angles at Neutral, no NaN, residual inside deadband, rate kept | gate FAIL |
| B5 | `b5` | Settled gates; at the first 0.80 m dwell the runner sends **H**, then asks for one LEFT and one RIGHT knee inclinometer angle (~79° → 68°) | knees differ (> 3°) or are off 68° (> 5°); settled-tracking fail → D4; any ramp-row residual exit → before D3; set `leg_spread_edges` from the reported hip spread |
| C1 | `c1 FL`, then `c1 <second leg>` | Scale live or locks; reading before; 4 pushes (80/100/128/150, 0.5 s, then H) with the settled reading after each; back-drive; the loaded T step | mount flex beyond the passive test, or the body lifting; a push not still in its last 0.25 s after 3 tries; no breakaway on the loaded step → before D |
| D1 | `stage floor`, then `d1` | Hall snapshot, lower the table (legs carry, table ~3 cm under the belly), gate: stop band, sag ≤ 12, EN 0, mounts | gate FAIL |
| D2 | `d2` | 5 min shadow + 10 min run, floor triggers armed; D1 gate at the end | gate FAIL |
| D3 | `d3` | Steps sized by B2's knee step; mount look before each; table prompt after each | B5 exits not cleared by Nick; knee step > 83 edges; C1 force at PWM 128 ≥ ~26 kg before the first up-step; a step gate fails |

## Hand rules

- Send **H** (key h) before hands go near a leg, including the B5 inclinometer check. A joint holding a T target drives back once it is pushed 20 edges off.
- During C1 pushes, keep a hand on the power cut. Cut it if a push runs past 2 s: a jog has no stall guard, stroke stop or timeout.
- A follower whose link is cut cannot hear H. Watch for a twitch if a follower resets: its pins sit in reset state for up to 3 s. The power cut is the backstop.

## Table rules

- Re-home only with the table at its full 34 in: a restart curls every leg, then drives Neutral.
- On the floor the table stays ~3 cm under the belly as the catch. Set the gap by eye on the real belly: the bare toe stands ~2.3 cm lower than the sim's pads.
- After **any H on the floor**, raise the table until it carries the body before `arm`. The runner asks.
- After any runner exit with the feet down (crash, sleep, USB drop), raise the table to 34 in before restarting.
- The body starts to tip at ~30 kg on the scale on a 20.5 in table, just above the ~26.5 kg per-foot share.

## Re-home after a stall (ERR STALL clears that joint's home)

1. Raise the table to its full 34 in.
2. Type `rehome`. The stage drops to `table`, since the feet hang clear. If a hip may be past 560, the runner asks whether its femur is visibly past level and offers to jog it back toward 540 first, because Curl only refuses a knee step while that leg's hip is past 560. Keep a hand on the power cut.
3. C SEEK runs, then Neutral. Back on the floor, run `stage floor`, then D1 again. D2 and D3 need D1 / D2 passed in this runner process.

## Known from the desktop rehearsal (A3; logic only, not timing or force)

- **A joint at rest 20-59 edges off its target gets PWM 20-59 and never breaks away.** The firmware quiet-stops it with no ERR line. Small steps from rest may do nothing.
- With a ~75-PWM breakaway, every knee stalled (ERR STALL, home lost) on the 0.08 m/s ramp before it broke free.
- On the floor, an ~80-edge lag on one hip pushed the net's residual past 0.25. The residual abort fired before the 60-edge leg-spread rule.
