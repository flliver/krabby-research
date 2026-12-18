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

**In the sim, the 200 N limits no force.** The joints hold with the scene's 1000 N·m effort cap, and the rod speed
(now 100 mm/s) sets the slew. A force-limited actuator is PR B's (the duty actuator).

The 200 N does reach one observation. The policy's current-sense channel (`observations.py:151-161`) divides the hip rod
force by `HIP_FORCE_N`. On this plant a stance reads 3.7× (static) to 8.9× (Isaac's PD) rated, so the channel sits at
its 1.5 clip. With pins drawn, that channel also uses the nominal lever. Changing `observations.py` is a follow-up.

Everything below is at the **nominal** pins. The per-robot pin draws (`KRABBY_DR_HIP_PINS`) are default-off and not
used here.

At the default widths the draws tip some robots in a 6 s zero-action hold (RECORD.md):
- 35 of 256 envs end by `crab_failure`, tilted past ~28.6°;
- 144 of the 221 survivors end more than 4° off level, and 6 more than 15°;
- at 0.25 / 0.25 / 0.1 in and 1°, 0 of 64 tip.

**The mount is unmeasured.** q(h) assumes the legacy SLA08 pins: body pin 21 in above the femur pivot on the plate's
mid-line (u = 0), femur pin 4.74 in on the femur axis. Nothing on the robot has checked them, and q(h) is sensitive to
them:
- 1 in of body-pin height moves the hip ~12° at mid-stroke (+12.6° for 20 in, −11.9° for 22 in).
- `crab_hex_dimensions` itself, on the measured leg, puts the CAD plate hole 21.15 in above the femur pivot and 0.54 in
  inboard of it. The hole is 2.08 in below the top of a 25.667 in plate whose bottom is 0.125 in above the belly; the
  pivot is 2.56 in above the belly and 3.04 in out.
- Carried with the plate, the body pin has two candidates, depending on which plate-fixed point the legacy 21 in pin
  stands for. At the bare CAD hole (21.15 in above the pivot) the window maps to −52.6° … +65.6°. At the legacy model
  pin, 0.746 in above the hole (the clevis), it lands 21.90 in above the pivot and maps to −66.5° … +45.9°, 18–28° from
  −48.7° … +74.0° here at the window's ends. Both sit inside the default draw band (d ± 1.5 in).
- With the body pin 20.2 in above the pivot (u = 0), the rod reaches at most 633.5 mm, so 650 mm is unreachable.

The mount check is Nick's.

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
tripod), plus the legs' own weight. They assume **zero toe shear**, and every hip force below depends strongly on that
("Toe shear" below). + means the rod pushes. The grid runs 0.40-1.50 m in 5 mm steps.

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
| knee over rating | > 500 N | 0.770-1.035 m, peak 537 N; includes the settled height (533 N) and the high table pose (536 N). This depends on mass and shear: at 128 kg the peak is 429 N (no flag), the flag flips near 149 kg, and a toe shear of ±0.02 × the foot load moves the 159.3 kg peak to 488 N (outboard) or 586 N (inboard) |

The 50 mm lever threshold is ~0.43× the mid-stroke lever. Below it, the rod force per N·m and the hip's angle per mm of
rod are more than 2.3× mid-stroke's. The ~27 mm end lies only past h ≈ 1.47 m, outside the band.

**With zero toe shear, no stance fits under 200 N anywhere along q(h): on six feet, at 159.3 kg or at 128 kg.** Only
the hip's own leg fits, hanging with no toe load (≤ 173 N in the band). At zero shear, the heaviest robot whose static
six-foot stance would fit under 200 N anywhere in the band is **62 kg** (at h = 0.84 m); on a tripod it is **31 kg**.

### Toe shear

A horizontal toe force enters the hip torque with about twice the lever of the vertical load. So the hip rod force
moves a lot with toe shear s, where the shear is s × the foot load (+ outboard; `shear_sensitivity` in the JSON; six
feet, 159.3 kg):

| s | −0.4 | −0.3 | −0.2 | −0.1 | 0 | +0.2 | +0.55 |
|---|---|---|---|---|---|---|---|
| hip rod at the settled height (N) | 18 | 201 | 385 | 568 | 751 | 1118 | 1759 |
| least \|hip rod\| in the band (N) | 0 | 1 | 343 | 568 | 731 | 1006 | 1437 |
| knee rod at the settled height (N) | −1495 | −1254 | −1014 | −773 | −533 | −52 | +790 |

Inboard shear of about 0.3 × the foot load (the feet pulled toward the body) brings the settled stance under 200 N.
Outboard shear raises it. Isaac's settle sits at about +0.53 (below). Every "no stance fits" and "≥" statement in this
report holds only for zero or outboard shear.

## Squaring this with "it stood" and "it rose"

Before the 11-16 swap to YH8 hips, the robot stood on these same SLA08 hips. **It rose from its belly under power**,
not only held a pose (Nick, 12-18). This is a consistency check on the numbers above, not a target: no figure here was
changed to meet it.

Holding and rising ask different things of the actuator:

- **Holding a pose at duty 0:** the screw's holding (back-driving) force must exceed the static force.
- **Rising under load:** the motor's push, at whatever duty and VREF it ran, must exceed the static force of every pose
  it rose through. To first order its stall force must too; friction and acceleration only add.

The label gives neither figure. Its 200 N is a rated load.

**The robot stood and rose, but with zero or outboard toe shear no static stance fits under 200 N.** It needs
3.7-6.2× on six feet and more on a tripod. Unless the feet were pulled inboard by ~0.3 × their load throughout, the
label's 200 N is a rated (continuous) load, and both the screw's holding force and the motor's push at the rise were
well above it.

The rise gives a **lower bound on what these motors drove, conditional on the toe shear during the rise being zero or
outboard**. It is evidence for P6b's stall-force band (`rise_lower_bound` in the JSON). The bound is static, six feet,
nominal pins. The rise's pose, mass, duty, VREF and shear are unknown. Uneven loading, a tripod phase, friction,
acceleration and outboard shear only raise it. Inboard shear lowers it: at s = −0.2 the band minimum is 343 N
("Toe shear" above).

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

### Isaac's settle: 2.3× the hip force, from outboard toe shear

The settle runs record the PD joint torques (`results/settle_*.json`). The knee is in the left convention (signed):

| | hip torque (N·m) | hip rod (N) | knee torque (N·m) | knee rod (N) |
|---|---|---|---|---|
| Isaac, `A15+B_hw1124_sla08`, h = 0.936 | +200 … +209 | 1704-1788 | **+55 … +71** | 633-807 |
| static model, zero shear, h = 0.940 | +87.7 | 751 | **−46.5** | −533 |

The knee torque has the opposite sign in Isaac. `settle_isaac.py` takes `.abs()` of the rod forces, which hides that.

Solved per leg from Isaac's hip and knee torques (`shear_sensitivity.isaac_settle`), each toe carries 255-279 N
vertical, summing to 1.012 × the weight. Each also carries **131-146 N outboard shear, 0.47-0.56 × its vertical load**.
The six position-held legs splay against toe friction. At s = +0.55, `sh_kin` reproduces both readings: hip rod 1759 N,
knee rod +790 N. The same holds on `A15+B_hw1124` (1688-1733 N).

So the 2.3× is not unexplained. It is the friction-locked splay of a position-held stance in the sim. Whether the robot
stands with such shear depends on how its feet were set down. Every reading is over 200 N: 751 N with zero shear, 1.7-1.8
kN with Isaac's shear.

## Checks

See RECORD.md.
