# 2026-11-26_stand_net_robot_test: experiment record

Recorded on main 2026-12-14. This is a test plan and its audit, not a completed run. Its files are not on main.
`PLAN.md` and `AUDIT.md` are on branch `stand-net-robot-runner` at `496761b8` (added unchanged in b8f63efd, 2026-11-26;
byte-identical to the copies below), under
`parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/`. The same three
files, `CARD_runner_A1-A3.md` included, are untracked in the main checkout on this machine at that path; the card is on no
branch. The branch is local only.

Tagged on origin 2026-12-14: `exp/stand-net-robot-runner-2026-12-02` (`496761b8`). The tag keeps this exact tree reachable if the branch is deleted.

- **Outcome:** inconclusive. The files record a provisional plan, its three audit passes and the card for the desktop part
  (A1-A3); as written they say nothing had been built, run or committed. The plan's robot stages (B-D) are not recorded as
  run. The desktop part was built afterwards: `runner/REPORT.md` on branch `stand-net-robot-runner` @ 496761b8 (REQ run1,
  rounds to 2026-12-02) reports the A1-A3 laptop runner built, A2 passing in both desktop venvs and A3 passing 55 of 55
  checks, immediate and batched. That subtree was not otherwise used for this record. Later real-robot stand work is recorded under `2026-12-09_sn3_real_stand`.
- **Question:** run the measured-leg stand net from the laptop on the real robot, safely, and learn whether the
  sense -> net -> command pipeline works on hardware, whether the net on the robot's own sensors leaves a passive stand
  alone on the floor, and what limits height changes under load (force, the firmware position loop, or rod speed).
- **What ran:** nothing on the robot, as of these files (desktop stages A1-A3: see Outcome). Planned setup:
  - Net (D1): the measured-leg fine-tune `SH_HW1124_FT_s19/model_1500.pt` (sha256 57d8e8bb...), with H19's stand net to
    drop in later. Plant `KRABBY_PLANT=A15+B_hw1124` (with `KRABBY_LEG_GEOMETRY=hw_2026_11_24`,
    `KRABBY_HIP_ACTUATOR=yh8_500`); stand code from `robot-stand-network-retrain` (facts at 67ae0b89; the card bases the
    runner branch on f6a19e90 merged with 0b2ccfe4).
  - Firmware (D4): hallcal-1125 (source 0b2ccfe4; on the boards, Rev 3 reporting hallcal-1125 / 6cb51640), kept frozen
    unless B2-B3 show the T loop can't follow.
  - Stages: A (desktop, no robot) A1 laptop runner, A2 offline port check, A3 firmware-in-loop rehearsal, A4 hand-over on
    Nick's yes; B (on the table, legs hanging) B1-B5; C1 rod force and self-lock on a bathroom scale; D (on the floor,
    lift table as the catch) D1 stand-up, D2 stand under the net, D3 height steps 0.9134 <-> 0.80 m, D4 analysis.
  - Abort rules: H on any ERR, a SENS code leaving E, NaN, boot/ROLE line, telemetry older than 150 ms, loop stall over
    100 ms, a pre-stall or wrong-way joint; on the floor also residual exit, leg spread and tilt over 0.1 rad.
- **Result:** the audit, not a test. Nick accepted the D1-D6 defaults on 2026-11-26. Blocking findings per pass: 13, 13,
  then 5; pass 3's fixes are applied but not re-audited, and Nick stopped the audit after pass 3. Premise numbers used:
  model_1500's hip/knee residual 0.02-0.03 at a synthesised neutral (deadband 0.25); hip rod statics 792-849 N at the
  net's neutral on six feet against actuators rated about 500 N; hips 534.5 -> 396.9 counts and knees 389.5 -> 306.5 over
  0.9134 -> 0.80 m. The card (REQ run1) sets the build: runner under `runner/`, tests `tests/unit/test_stand_runner_*.py`.
- **How we know:** PLAN.md's status line and AUDIT.md's header both say nothing had been built, run or committed.
- **Corrections in the records:** pass 2 corrected item 4's hip-yaw number (a probe artefact); pass 1 found the stated
  reason for "T and H only" wrong (a B or J line cancels T only on the joints it names); the card notes probe P1's
  `run3.py` hip-yaw perturbation also wrote the hip and knee columns (a bug) and names `yaw.py` to use instead.
- **What it means (the plan's own findings):** nothing in the repo could run this net on the robot (the Jetson HAL path
  must not be used; a new laptop runner was needed); the net is a sim teacher whose terrain, velocity, mass and tile
  inputs must be synthesised; force limits moving under load, not a passive stand (lifting the body with the legs was out of
  scope: it needs a force-aware net or stronger rods); a first run is effectively a Neutral hold.
- **Don't repeat / try instead:**
  - Don't run the net through the Jetson HAL path, and don't base a runner on origin/main (its sh_core silently uses the
    legacy 1.064 m); never call `crab_hex_phases.activate_phase` in the runner (it exports `KRABBY_HEX_USD_PATH`).
  - Don't feed the 159 kg plant mass to the net: pin the mass column at 88.5 kg (body alone), heights h - 0.3, velocity 0.
  - Don't measure force with a T push (it trips the stall guard and clears the home); C1 uses a timed jog then H.
  - Measure rod force and self-lock (C1) before any ground contact; read loaded behaviour from the loaded windows only.
- **Source records:** `PLAN.md`, `AUDIT.md` (branch `stand-net-robot-runner` @ `496761b8`, and untracked in the main
  checkout), `CARD_runner_A1-A3.md` (untracked in the main checkout on this machine only). The branch's `runner/` subtree
  (commits through 2026-12-02) was not used for this record.
