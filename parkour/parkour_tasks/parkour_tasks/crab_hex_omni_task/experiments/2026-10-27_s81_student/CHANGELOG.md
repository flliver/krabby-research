# CHANGELOG — 2026-10-27_s81_student

- 2026-10-27 PLAN drafted, audited (2 passes; `AUDIT.md`), DESIGN written.
- 2026-10-27 `810aaf90`: rig `M_ZED_S2_E1` + two-branch depth student (default off; v0 bitwise), experiment scripts
  and env files. `cameras_s81.yaml` → s81-v2 (adds the mixed rig; v1 numbers unchanged, but its sha256 moved, so
  earlier campaign probe outputs record the old hash).
- 2026-10-27 step 3 GPU checks PASS; `c180facb`: step-6 read-out (validated on F19 `sel`), verdict pre-registered
  (field_hard rule AND suite floors).
- 2026-10-28 steps 4–6 done (`S81ST_rig`, `S81ST_zero`, 14 eval rows); read-out: no regression PASS, camera use not
  detectable (window −0.007, SE 0.025); REPORT.md.
