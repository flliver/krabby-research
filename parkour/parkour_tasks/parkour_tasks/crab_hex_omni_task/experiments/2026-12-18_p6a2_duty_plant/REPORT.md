# P6a2 PR A: the SLA08 hip on the measured leg, q(h) and the hip lever

2026-12-18. Plant `A15+B_hw1124_sla08` (`KRABBY_LEG_GEOMETRY=hw_2026_11_24_sla08`).

The robot's hips are SLA08s on the old mounts (Nick, 12-17), not the YH8 that plant `A15+B_hw1124` models. Their labels
(Nick, 12-18; `plans/orin-stand-net/P3-calibration/ANSWERS.md`, "Labels") read `SLA08-24-100-200-450`:

- stroke 200 mm (450-650 mm pin to pin);
- **load force 200 N, load speed 100 mm/s**, max current 10 A, 24 VDC;
- inner limit switches.

"There is no 2000N variant." The 2000 N / 28 mm/s figures in `crab_hex_dimensions.HIP_ACTUATOR_SLA08` belong to a
variant that does not exist. They stay as they are, because every trained policy and existing plant ran them; correcting
them is a follow-up. This plant's hip is `HIP_ACTUATOR_SLA08_24_100_200`. The plant keeps every measured-leg part of
`A15+B_hw1124` (links, masses, the femur-mounted YH8-523D knee at 500 N) and puts this hip on its legacy pins:

- the body pin is 21 in above the femur pivot, on the mid-line;
- the femur pin is 4.74 in out along the femur axis.

**No holding force is known for this hip.** The label gives none. The 2800 N "self-lock" in
`realized_plant.SELF_LOCK_N["sla08"]` came from the nonexistent 2000 N variant, so this plant's `self_lock_n` is `None`.
A 100 mm/s screw may well be backdrivable.

**In the sim, the 200 N does not limit anything.** The rod force enters only as a rating that readers compare against.
The joints hold with the scene's 1000 N·m effort cap, and the rod speed (now 100 mm/s) sets the slew. A force-limited
actuator is PR B's (the duty actuator).

Everything below is at the **nominal** pins. The per-robot pin draws (`KRABBY_DR_HIP_PINS`) are default-off and not
used here.

## Plant numbers

| | value | source |
|---|---|---|
| hip range (sim) | −48.71° (450 mm) … +74.04° (650 mm) | law of cosines on the pins; the USD hip limits |
| hip default | +1.557° (550 mm, mid-stroke) | `crab_hex_linkage.hip_default_rad` |
| hip actuator | 200 N, 0.100 m/s, self-lock unknown | the label |
| knee | the measured leg's YH8-523D, bit for bit (500 N, 33.5 mm/s measured; label 40 mm/s) | `tests/unit/test_p6a2_sla08_hip.py` |
| spawn height | 0.964 m | toe bottom 0.934 m at the default pose, + 0.029 m as on `A15+B_hw1124` |
| settled height | **0.9396 m** | `settle_isaac.py` reads 0.9359 m (`results/settle_hw1124_sla08.json`), + the 0.0037 m transfer `A15+B_hw1124` uses |

The settled height is the same with either hip spec (rerun with the labelled hip: 0.9359 m). The same day, the same
script read `A15+B_hw1124` at 0.9095 m; its recorded value is 0.9097 m.

## The hip lever over the rod window

`results/q_sla08_nominal.json` `hip_window_walk` (independent of h). "Torque at 200 N" is the most hip torque the
rated load can make at that rod length.

| rod (mm) | 450 | 480 | 500 | 520 | 550 | 580 | 600 | 620 | 640 | 650 |
|---|---|---|---|---|---|---|---|---|---|---|
| hip (°) | −48.7 | −32.3 | −22.4 | −12.9 | +1.6 | +16.9 | +28.4 | +41.7 | +59.4 | +74.0 |
| lever (mm) | 94.2 | 113.1 | 118.7 | 120.4 | 116.7 | 105.9 | 94.2 | 77.4 | 51.0 | **27.2** |
| torque at 200 N (N·m) | 18.8 | 22.6 | 23.7 | 24.1 | 23.3 | 21.2 | 18.8 | 15.5 | 10.2 | 5.4 |

The explorer's ~27 mm lever at L = 650 mm is confirmed (27.16 mm). The rod nears dead centre there: the maximum reach
|A| + a is 653.8 mm, 3.8 mm past the window's end.

## q(h) at nominal pins

`scripts/q_sla08.py` → `results/q_sla08_nominal.json`. The posture comes from `sh_kin.stance_angles(h)`: the toe at the
default reach, the body level, a flat floor, anchored to the settled height.

The forces are **static** and **vertical-only**. They count the robot's weight shared evenly over six feet (or a
tripod), plus the legs' own weight; they leave out toe friction forces. + means the rod pushes. The grid runs
0.40-1.50 m in 5 mm steps.

The forces are linear in the robot's mass M: F(M) = (per 100 kg) × M/100 + (legs only). This matters because the robot's
real mass is uncertain:
- `TOTAL_MASS_KG` today: 159.3 kg;
- the legacy model: 230.06 kg;
- the 11-16 estimate without batteries: ~128 kg.

**Feasible** (both rods in their windows, both joints inside the USD stops): **h = 0.500 … 1.345 m**.
- The low end is the hip rod reaching 450 mm.
- The high end is the knee rod reaching its 362.2 mm minimum.

Hip rod force, |N|:

| h (m) | six feet, 159.3 kg | margin to 200 N | × rating | tripod, 159.3 kg | per 100 kg, six feet | legs only | six feet, 128 kg | tripod, 128 kg |
|---|---|---|---|---|---|---|---|---|
| 0.500 | 980 | −780 | 4.9× | 2087 | 695 | −127 | 763 | 1652 |
| 0.600 | 816 | −616 | 4.1× | 1760 | 592 | −128 | 630 | 1389 |
| 0.730 (table low) | 741 | −541 | 3.7× | 1614 | 548 | −133 | 569 | 1271 |
| 0.800 | 731 | −531 | 3.7× | 1598 | 544 | −136 | 561 | 1257 |
| 0.870 (table high) | 735 | −535 | 3.7× | 1610 | 549 | −139 | 563 | 1266 |
| **0.940 (settled)** | 751 | −551 | 3.8× | 1645 | 561 | −143 | 576 | 1294 |
| 1.000 | 774 | −574 | 3.9× | 1695 | 578 | −146 | 593 | 1333 |
| 1.100 | 835 | −635 | 4.2× | 1821 | 619 | −152 | 641 | 1433 |
| 1.200 | 933 | −733 | 4.7× | 2025 | 685 | −159 | 719 | 1596 |
| 1.300 | 1106 | −906 | 5.5× | 2380 | 799 | −167 | 856 | 1879 |
| 1.345 | 1237 | −1037 | 6.2× | 2646 | 885 | −173 | 960 | 2092 |

Every 5 mm row is in the JSON, with its margin (`hip_margin_n`), the tripod columns and the knee.

### Flags

| flag | threshold | feasible h where it fires |
|---|---|---|
| hip over rating | > 200 N | **every h, 0.500-1.345 m**: 3.65× at the least (731 N at h = 0.81 m) |
| hip lever low | < 50 mm | none (the lever stays 74-120 mm) |
| knee over rating | > 500 N | 0.770-1.035 m, peak 537 N; includes the settled height (533 N) and the high table pose (536 N) |

The 50 mm lever threshold is ~0.43× the mid-stroke lever. Below it, the rod force per N·m and the hip's angle per mm of
rod are more than 2.3× mid-stroke's. The ~27 mm end lies only past h ≈ 1.47 m, outside the band.

**No stance fits under 200 N anywhere along q(h): on six feet, at 159.3 kg or at 128 kg.** Only the hip's own leg
fits, hanging with no toe load (≤ 173 N in the band). The heaviest robot whose static six-foot stance would fit under
200 N anywhere in the band is **62 kg** (at h = 0.84 m); on a tripod it is **31 kg**.

## Squaring this with "it stood" and "it rose"

Before the 11-16 swap to YH8 hips, the robot stood on these same SLA08 hips. **It rose from its belly under power**,
not only held a pose (Nick, 12-18). This is a consistency check on the numbers above, not a target: no figure here was
changed to meet it.

Holding and rising ask different things of the actuator:

- **Holding a pose at duty 0:** the screw's holding (back-driving) force must exceed the static force.
- **Rising under load:** the motor's push, at whatever duty and VREF it ran, must exceed the static force of every pose
  it rose through. To first order its stall force must too; friction and acceleration only add.

The label gives neither figure. Its 200 N is a rated load.

**The robot stood and rose, but no static stance fits under 200 N.** It needs 3.7-6.2× on six feet and more on a
tripod. So the label's 200 N is a rated (continuous) load, and both the screw's holding force and the motor's push at
the rise were well above it.

The rise gives a **lower bound on what these motors drove**, as evidence for P6b's stall-force band
(`rise_lower_bound` in the JSON). The bound is static, six feet, nominal pins. The rise's pose, mass, duty and VREF are
unknown. Uneven loading, a tripod phase, friction and acceleration only raise it.

| bound | h (m) | at 159.3 kg | per 100 kg + legs only | at 128 kg | tripod, 159.3 kg |
|---|---|---|---|---|---|
| any stance in the band (the rise ended standing somewhere) | 0.81 | **731 N** | 544 N/100 kg − 136 N | 560 N | 1598 N |
| along q(h) from its low end to the settled height | 0.50 | **980 N** | 695 N/100 kg − 127 N | 763 N | 2087 N |

- The first row assumes only that the robot ended in a feasible stance at the default toe reach.
- The second row also assumes the rise followed this posture map up from h = 0.50 m.
- The part of the rise below 0.50 m (from the belly, h ≈ 0.16 m) is outside this map, because the toes were not at the
  default reach. The map says nothing about the force there.

Bench measurements would turn these bounds into figures:
- the SLA08's back-driving force;
- its push at stall at 24 V and the duty in use.

### Against the 11-16 static estimate

The 11-16 note (`hip-actuator-500n-swap.md`) estimated the hip rod at neutral on the legacy SLA08 mount for ~128 kg:
425-460 N six feet, 870-940 N tripod, and 670 / 1320 N with the femur 10° up. `neutral_check` in the JSON recomputes
this with today's `sh_kin` at 128 kg (|N|):

| leg | pose | six feet | tripod | six feet, no knee coupling | tripod, no knee coupling |
|---|---|---|---|---|---|
| legacy (hip-plate knee) | neutral | 841 | 1834 | **420** | **977** |
| legacy | femur 10° up | 797 | 1739 | **634** | **1408** |
| measured (femur knee), this plant | neutral | 575 | 1294 | 575 | 1294 |
| measured | femur 10° up | 791 | 1727 | 791 | 1727 |
| 11-16 note | neutral / 10° up | 425-460 / 670 | 870-940 / 1320 | | |

- **The note left out the knee rod's pull on the hip.** On the legacy leg the knee actuator is anchored on the hip plate,
  so its force adds to the hip rod's through dLk/dθ = 0.064 m/rad at neutral (`facts.md`: 44 % of the hip force at
  1.064 m). Without that term, today's code reproduces the note within ~10 %: 420 vs 425-460, 977 vs 870-940, 634 vs
  670, 1408 vs 1320. The residue is the note's pose and the exact mass.
- **On the measured leg the knee rides on the femur,** so there is no coupling. The hip force at neutral is 575 N at
  128 kg: more than the legacy leg's uncoupled 420 N because of the measured links and pivot, less than its coupled
  841 N.
- **Mass:** 159.3 kg instead of 128 kg adds 561 × 0.313 ≈ 176 N on six feet (751 N at neutral).
- **Pose:** in the band, the measured leg's six-foot force is lowest near 0.81-0.84 m (731 N at 159.3 kg) and rises
  toward both ends.

Which rows describe the robot that rose depends on how its knee was mounted then. The legacy model's hip-plate knee was
a model, and the 11-24 measurement found the knee on the femur. If the knee was mounted then as it was measured, the
measured-leg rows apply. Either way, the hip load at neutral is 575-840 N at 128 kg on six feet, far over 200 N.

### Isaac's settle reads 2.3× higher still

The settle runs record the PD joint torques (`results/settle_*.json`):

| | hip torque (N·m) | hip rod (N) | knee rod (N) |
|---|---|---|---|
| Isaac, `A15+B_hw1124_sla08`, h = 0.936 | 200-209 | 1704-1788 | 633-807 |
| static model, h = 0.935 | 87.7 | 750 | 534 |

The model counts vertical foot loads only. The sim's six position-held legs can also push against each other through
toe friction. The stand campaign already logged an unexplained ~14 % excess in the sim's PD-torque reading on the legacy
leg (`2026-10-13_stand_height/REPORT.md`). Here the gap is ~2.3×, the same on `A15+B_hw1124` (1688-1733 N), so it is not
the SLA08's doing. Either reading is far over 200 N: 8.5-8.9× for Isaac's. **Which one holds is open for P4 / PR B.**

## Checks

See RECORD.md.
