# Stand-net robot test: operator sheet (B1-D3)

The spec is PLAN.md.

**Hold All is Esc**, at any time, at any prompt and in any mode. `h` does the same, except while you are typing `b2 <joints>` (no command contains an h). After any H the runner sends nothing until you answer a re-arm question (`arm`, a step's "Arm?", or C1's "ready for the push?"). Half-typed input is dropped at every new question, so answer only what is on screen.

Run it from cmd, PowerShell or Windows Terminal. It refuses a piped or IDE stdin unless `--line-console` is given; Hold All is then a line with Esc or h, then Enter.

`python stand_runner.py --session session_<date>.json --ckpt <laptop copy of model_1500.pt>`

**First, at A4: the port soak.** `python stand_runner.py soak --seconds 60` opens the port, sends nothing (opening may reset FRONT; nothing moves), and prints how the laptop's reads arrive: receipt-batch gaps ("5 ms join": p50 / p95 / p99 / max), lines per batch, frames per board per second, and the FRONT frames between follower lines. It prints the limits they imply for `link_silence_s` and `follower_stale_frames`, the port backlog's read-out spans (perf_counter; the implied `post_h_first_batch_s` from their p99, flagged outside 0.03-0.15), the stretches between backlog drains (a NOTE for any longer than a post-H watch can verify through), and the gaps between the main thread's service passes (p50 / p99 / max, against PLAN's 100 ms loop-stall limit: that limit is Nick's decision, this is the data for it); a NOTE line is a stop-and-ask. Send its folder (`<out_dir>/<date>_soak/`) to the desktop.

At start the runner prints the console and its hold key, then asks you to **press Esc (the self-test)**. It must say "Hold key OK" before C SEEK.

## Before B1 (preconditions)

| Check | How |
|---|---|
| Firmware source | In the laptop checkout, `git rev-parse HEAD:firmware/arduino` must print `3aad42867ab855fcb2e5ce3ef424f94998bd54a3`: the sketch tree at 6cb51640 and 0b2ccfe4. Compare git ids, never a sha1 of the CRLF files. Rev 3 hex sha256: `d1d33cea…7c21`. |
| Version line | The runner checks `VER hallcal-1125\|hallcal-1125\|hallcal-1125 … 6cb51640\|…` at start. A mismatch is a stop-and-ask; `arm` stays refused until it passes. |
| REVIEW fw2 | REVIEW fw2 done 2026-11-28; HOST-1 is open until fw3. If a full `C` ends FAIL or ABORTED, or you press Hold All during it, send no Neutral and no T from the GUI or menu, and don't start the runner, until every left-out hip is jogged to its curl end. The knee/hip-out interlock exists only inside calibration. |
| SETUP.md T acceptance | Passed on all 12 joints. Record it in the session notes, with the date. |
| Strokes | Run a full `C` that ends `CAL ROBOT DONE` with no "wrong way" line. Copy the six `CAL … KNEE <name> … travel=<S>` values into `strokes` in the session file. The runner refuses S outside 745-825 and warns outside 765-801. |
| Net file | `sha256sum model_1500.pt` must give `57d8e8bb…9816`. At load the runner checks it again and runs its own numeric self-check (posture at 0.80 m, Neutral residual 0.0198). |
| Power | Supply under 28 V (a full 24 V LiFePO4 pair is ~29.2 V). The power cut kills the motor rail and is within reach. |
| Hip mounts | Inspect them. FL's bolts flex at 115-150 N. |
| Table | ≤ ~28 in across the legs, reaches ~23 in, at its full 34 in for homing. |
| Laptop | Sleep and USB power saving off. The IMU and battery-monitor boot lines are in the recorder's `raw.log`; `status` shows the latest IMU sample. |
| IMU (AUDIT 11) | `imu_mode` stays `zeros` unless the IMU reads ~0 on the level table and its gravity axes are right. With zeros there is **no tilt trigger: watch tilt by eye on the floor**. |
| Commands | `status`, `arm`, `stage table\|floor`, `neutral`, `seek` (re-home), `observe <s>` (shadow), `fixed <s>` (hold), `run <s> [h]`, `b2`-`d3`, `?`, `quit` |

## Steps (command → what to read → stop and ask if)

| Step | Command | Read | Stop and ask if |
|---|---|---|---|
| Start | (automatic) | SENS from all 3 boards; VER; hold-key self-test; confirm feet clear (belly ≥ ~32 in); C SEEK (no abort rule runs during it; a board silent for `link_silence_s` prints `link silent during C SEEK`: an H cannot reach the robot, watch the legs, power cut at hand); confirm; Neutral | any refusal; "Neutral settled outside the stop band" (a joint 20-59 edges off never breaks away) |
| B2 | `b2` (resume one: `b2 flhl 120`) | Did the named leg move as described? Lag, speed, final error, current by PWM. A step that did not move is listed, not used for the stop band | a leg moves wrong (swapped cable); no reliable knee step ≤ 83 edges (AUDIT 9: ask now, before D) |
| B3 | `b3` | Per rate: the most FRONT frames between two lines of each follower (board time; the gate), the host read-batch gaps (reported, not gated: the input for `link_silence_s`), frames per board per second, ERR FWD count, read-out spans from the port's backlog (perf_counter, against `post_h_first_batch_s`; "no backlog reported" when the port has no `in_waiting`), service-pass gaps p50 / p99 / max (against the 100 ms loop-stall limit), latency as a frame range [after the first-batch window, from the send] (nothing gated on it) | any ERR other than ERR FWD; a follower more than `follower_stale_frames` (3) FRONT frames without a line (an abort here is a B3 fail) → D4 |
| B4 | `b4` | Gate: angles at Neutral, no NaN, residual inside the deadband, rate kept | gate FAIL |
| B5 | `b5` | Settled gates (every row of the hold and dwells); at the first 0.80 m dwell **H**, then the ML (left) and MR (right) knee inclinometer angles (~79° → 68°; the runner prints each knee's angle from telemetry at the H); the ramp max residual (expect ≤ ~0.15); the observation's age per stage (p50 / p95 / max: up to ~0.37 s on the laptop, against the action_delay 0 A2 checked) | a reading more than 2° from its knee's telemetry angle, or more than 5° from 68°; settled-tracking fail → D4; any ramp-row residual exit → before D3 |
| Settings | after the soak / B2 / B3 / B5 | Set `link_silence_s` / `follower_stale_frames` (the soak, B3), `stop_band_edges` (B2), `net_hz` / `max_step_counts` (B3) and `leg_spread_edges` (B5) in `runner_settings.json`. A round-3 file with `follower_age_s` or `front_age_s` is refused (they are retired). Then `quit` (H first), keep the table at 34 in, and restart. Values outside the allowed ranges are refused at start. | |
| C1 | `c1 fl`, then `c1 <second leg>` | Scale live or locks; reading before; 4 pushes (80/100/128/150, 0.5 s, then H) with the settled reading after each; a push counts only if telemetry showed the jog and its last 5 driven frames moved < 3 edges. Then back-drive, then the loaded T step. A refused or stopped `c1` keeps that leg's earlier pushes. Before each push the runner saves the push to the session file and waits up to 2 s for it to land; `c1 stopped: ... not sent: its tried-unverified mark did not reach the session file` means the disk or file is blocked (antivirus, indexer, full disk): fix it, then re-run `c1 <LEG>` | mount flex beyond the passive test, or the body lifting; a push not applied or not still after 3 tries; STILL DRIVEN after an H; no breakaway on the loaded step → before D |
| D1 | `stage floor`, then `d1` | Hall snapshot, lower the table (legs carry, table ~3 cm under the belly). Gate: stop band, sag ≤ 12, EN 0, mounts | gate FAIL; "refused: … raise the table to its full 34 in" (see the table rules) |
| D2 | `d2` | 5 min shadow + 10 min run, floor triggers armed; the D1 gate at the end; the run rate; the observation's age (shadow and run, p50 / p95 / max) | gate FAIL; a `loop_stall` abort (a service gap over 100 ms): stop and ask, the limit is Nick's |
| D3 | `d3` | Steps sized by knee c (each ≥ B2's knee step); a mount look before each; a table prompt after each. Expect lag (rods run at 0.58 of sim speed, AUDIT 19) | B5 incomplete or with exits (Nick decides); knee step > 83 edges; C1 force at PWM 128 ≥ ~26 kg on the scale (checked before any step); a step gate fails |

## Hand rules

- Press **Esc** (Hold All) before hands go near a leg, including the B5 inclinometer check. A joint holding a T target drives back once it is pushed 20 edges off.
- After any H the runner watches every joint for ~1 s. **A clean watch shows the joints undriven, not that the H arrived** (T4-2): it cannot prove H on a joint that was already at rest, and on the laptop it is blind for about the first 0.5 s after the H (the first read batch, up to ~0.41 s old, is never judged). A joint that drove less than that and reached its target still holds that target: pushed by hand it drives back. Keep the hand on the power cut at every hands-on step. The runner judges "after H" in the stream (frames from after the first read batch that follows the H, and after the port's backlog first empties), not on the clock. If the backlog is not seen to empty within ~0.3 s of the first line after the H, a joint still driving in the later frames still gets H and `J<joint> 0` re-sent ("STILL DRIVEN? ... could not be placed after it"), and the watch can only end unverified. After a dirty or unverified watch `arm` refuses, sends a fresh H and watches again; arm once that watch ends clean. If telemetry never comes back, **restart** (`seek` waits for the same clean watch, so it cannot help).
- At the table stage a hip above 560 counts, or with no fresh position, blocks every command that sends its knee. Bring the hip back first with `seek` (the supervised jog-back), as Curl only would.
- During C1 pushes keep a hand on the power cut. Cut it if a push runs past 2 s, or at any **`STILL DRIVEN - CUT POWER`** line. The runner re-sends H and `J<joint> 0` when a joint keeps driving after H.
- A follower whose link is cut cannot hear H, and a resetting follower's pins sit in reset state for up to 3 s (watch for a twitch). The power cut is the backstop.

## Table rules

- Re-home only with the table at its full 34 in (`seek`; the stage drops to `table`): a restart curls every leg, then drives Neutral.
- `quit` and Ctrl-C send H first. Ctrl-C typed as a key is a hold too. Closing the console window sends H only best-effort (untested on Windows): **don't rely on it**; press Esc and `quit`.
- `ERR FWD LEFT|RIGHT: line overflow` (FRONT's relay lost one follower line) is logged and counted (`status`, the exit line); it aborts only while armed. Every other ERR line aborts in every state. This is the host's default; Nick may overrule it.
- The recorder must write to a local fixed disk: the runner refuses a network path, a USB stick or a OneDrive / Dropbox folder.
- On the floor the table stays ~3 cm under the belly as the catch. Set the gap by eye on the real belly: the bare toe stands ~2.3 cm lower than the sim's pads.
- After **any H on the floor**, raise the table until it carries the body before re-arming (the runner asks).
- To stand up again after a floor H with the legs away from Neutral (for example near 0.80 m), d1, neutral, fixed and run are **refused**: they would step the loaded legs. Raise the table to its full 34 in (feet clear) and go back through the table stage: `seek`, or `stage table` → `neutral` → `stage floor` → `d1`. Any stage change asks its question and sends H.
- After any runner exit with the feet down (crash, sleep, USB drop, a closed console window), raise the table to 34 in before restarting.
- The body starts to tip at ~30 kg on the scale on a 20.5 in table, just above the ~26.5 kg per-foot share.

## Re-home after a stall (ERR STALL clears that joint's home)

1. Raise the table to its full 34 in.
2. Type `seek`. The stage drops to `table`. For every hip whose estimate is above 540 counts, a 20-count margin below Curl only's 560 limit, the runner asks whether the femur is visibly past level. After a board reset it asks for every hip, since the homes are stale. It offers a supervised retract jog, 1 s per yes when the homes are stale. Keep a hand on the power cut.
3. C SEEK runs, then Neutral. Back on the floor: `stage floor`, then D1 again. D2 and D3 need D1 / D2 passed in this runner process.

## Known from the desktop rehearsal (A3; logic only, not timing or force)

- **A joint at rest 20-59 edges off its target gets PWM 20-59 and never breaks away.** The firmware quiet-stops it with no ERR line. Small steps from rest may do nothing.
- With a ~75-PWM breakaway, every knee stalled (ERR STALL, home lost) on the 0.08 m/s ramp before it broke free.
- **Lag drives the residual.** A uniform 1 s lag on the down-ramp gives a residual of ~0.23, and 1.5 s exits the deadband. Expect floor residual aborts on loaded down-steps. A badly lagging hip tripped the residual rule before the leg-spread rule.
