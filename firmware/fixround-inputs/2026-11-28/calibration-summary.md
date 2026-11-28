# 2026-11-28 robot session: calibration runs (hallcal-1125, Rev 3 hex on all three boards)

Firmware: hallcal-1125 from source 6cb51640, Rev 3 sha256 d1d33cea…, on FRONT, LEFT and RIGHT. V showed hallcal-1125 / feat/hall-calibration-end-detection-fixround / 6cb51640 on all three.

Flashing:
- LEFT: avrdude -b117647 -D -V, then a pyserial byte-verify, 85,024 bytes, 0 mismatches. One write timeout was recovered.
- RIGHT and FRONT: avrdude with its own verify.

Setup: the robot sat on the solid 20.5 x 34 in table with Nick at the robot. The GUI ran from the laptop with `KRABBY_MCU_RAW_RX=1 ... -m firmware.gui --debug`.

## Logs (traces/)

- `gui-1125-session2.log.gz`: 13:54-14:27, GUI on COM7.
- `gui-1125-session3.log.gz`: 14:28-15:3x, GUI on COM6, after a USB power cycle that cleared the kept homes.

The logs hold:
- every serial line (`[serial rx] ...`): FRONT, LEFT and RIGHT telemetry at about 19.6 Hz each, plus every CAL line;
- every command sent (`CMD -> ...`, including GUI jogs `J<joint> ±200`);
- HH:MM:SS stamps on the INFO and DEBUG lines only. The rx lines carry no stamp: use the nearest stamped line.

Telemetry segment: `name pos pot current enL enR pwmL pwmR hallEdges state`.

## Runs

| # | Start | PWM | Passes | Outcome | Notes |
|---|---|---|---|---|---|
| 1 | 13:55:10 | 128 | SEEK | ABORTED H | Hold All stop test, pressed during the FLHL nudge (27 out). The WARN asked to jog FLHL home. |
| 2 | 14:06:00 | 128 | full | FAIL LEFT: MLKL stuck mid-stroke after 103 | FRONT saved. RL finished. The ML knee bound at about 70-103 out (current 7 → 14-16). |
| 3 | 14:22:48 | 128 | full | FAIL FRONT: FLKL stopped 50 short of its curl end | Run after Nick tightened mounts. FL rest moved about 11 shallower, with more drag over the last 80 counts. The kept home (-14) was stale. |
| 4 | 14:25:42 | 150 | full | ABORTED H | Aborted by the owner. |
| 5 | 14:29:34 | 128 | full | FAIL LEFT: MLKL stuck after 735 | Run after a USB power cycle (fresh homes). FRONT saved; FL final curl 28 short (limit 30). |
| 6 | 14:34:41 | 150 | full | FAIL LEFT: MLKL stuck after 760 | FRONT saved; FL final curl 19 short. |
| 7 | 14:38:26 | 128 | full | FAIL RIGHT: MRKL stroke 837 (FAIL > 825) | Run after Nick loosened ML's pivot: ML 784 by switch, LEFT saved. RR 811 WARN, swept cleanly. |
| 8 | 14:44:37 | 150 | full | FAIL RIGHT: MRKL stroke 836 | RR 810 WARN. |
| 9 | 15:06:10 | 150 | full | FAIL RIGHT: MRKL stroke 834 | Run after the MR actuator anchor bolt (loose) was tightened. |
| 10 | 15:16:39 | 150 | full | FAIL RIGHT: RRKL stuck after 807 (false: switch chatter) | Run after the MR pivot was tightened, moving the MR fold from count 2 to 30. |
| 11 | 15:21:14 | 150 | full | FAIL RIGHT: MRKL stuck after 807 (false: switch chatter) | RR 812 WARN by switch. |
| 12 | 15:26:20 | 150 | full | **CAL ROBOT DONE** | All six legs saved. |

## Final calibration (run 12, PWM 150)

| Leg | Knee home→switch travel | Park (from switch) | Hip sweep end | Hip return | Final knee curl short |
|---|---|---|---|---|---|
| FL | 777 | 525 | 843 | by=switch | 24 (by=stop; limit 30) |
| FR | 790 | 529 | 849 | by=switch | 0 |
| RL | 797 | 534 | 849 | by=switch | 1 |
| ML | 792 | 534 | 851 | by=switch | 3 |
| RR | 812 (WARN) | 524 | 856 | by=switch | 7 |
| MR | 807 (WARN) | 533 | 844 | by=switch | 0 |

## Measurement: MR knee at its uncurl switch (premise (i), the switch frame)

Taken at 14:5x, with MRKL at its switch and its hip home:
- femur +42.5°;
- tibia faces -8° and -2°, so the tibia points outboard, slightly down.

The k1 convention gives an interior angle of 355 - (180 + 42.5) = **132.5°** (129.5-135.5). FL read **132.75°** at its switch on 2026-11-24.

So MR's uncurl switch sits at FL's knee angle. Its then-extra travel (834-837) was at the curl end, and a loose pivot and anchor caused it. Once they were tightened, MR's travel read 807.

## Observations for fw3

1. **Switch chatter at the knee uncurl switch gives a false Stuck** (runs 10 and 11).
   - After the switch drop (current to 6), one sample spikes to 13-15, with a 1-count tick (837→838 or 810→811). The END line then reads `by=stuck cur=60/1xx floor=70`, and the run FAILs "stuck mid-stroke".
   - It happened 2 times in 7 right-side switch ends. Every other knee switch end today was clean.
   - See RRKL at 15:19:32-42 and MRKL at 15:24:43-52 in session3.
2. **The FL final curl from the park runs close to the 30-count limit** since the mount change: 28 at PWM 128, 19-24 at PWM 150. There was one FAIL at 50, against a stale kept home.
3. **ML knee near full uncurl is force-limited at PWM 128/150 when its pivot is tight:** it stalled at 735 and 760. The pivot was then loosened.
4. **Follower data now exists for every SWEEP rule** that FC-2 said was untested. It covers knee uncurl switch drops, hip curl-backs from 843-856 (all by=switch), and the knee Stop at the end of the curl from the park, on RL, ML, RR and MR, at PWM 128 and 150.
5. **Hip sweeps ended at 843-856 at PWM 150** (RR 855-856 the highest) and at 840-850 at PWM 128.
6. **Knee travel by leg** (FL-based window 765-801 quiet, 745-825 FAIL):

   | Leg | Travel | Notes |
   |---|---|---|
   | FL | 776-777 | 794 before the mounts were tightened |
   | FR | 789-790 | |
   | RL | 791-797 | |
   | ML | 784-792 | |
   | RR | 810-812 | |
   | MR | 807 | 834-837 before its fix |

   The two right legs sit in the WARN band.
7. The Calibrate dialog did not fit a 1600x1067 screen. It's fixed in commit "GUI: make the Calibrate dialog fit small screens".
