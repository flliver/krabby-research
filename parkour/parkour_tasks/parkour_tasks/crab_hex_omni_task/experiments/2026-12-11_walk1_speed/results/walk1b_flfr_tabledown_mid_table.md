## arm S (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S_A_held | 64 | 1.00 | 0 | 0 | -0.01 (-0.02-0.00) | -0.02 | -0.0 | 0.865 | 1.00 | 5.12 | 0.6/2.0 |
| S_B_held | 64 | 1.00 | 0 | 0 | -0.01 (-0.04-0.00) | -0.02 | 0.0 | 0.864 | 1.00 | 5.12 | 0.6/1.1 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| S_A_held | hip | 555 -> 744 (x1.34 / x1.55) | 1110 -> 439 (x0.41 / x0.54) | 1241 -> 282 (x0.23 / x0.33) | 799 -> 840 (x1.04 / x1.21) | 984 -> 846 (x0.85 / x1.01) | 973 -> 261 (x0.24 / x0.43) |
| S_A_held | knee | 0 -> 1544 (x117.28 / x127.43) | 0 -> 203 (x12.05 / x24.74) | 0 -> 313 (x5.57 / x8.00) | 97 -> 1625 (x16.33 / x17.10) | 54 -> 1136 (x18.68 / x20.93) | 155 -> 700 (x4.54 / x6.57) |
| S_B_held | hip | 568 -> 705 (x1.21 / x1.50) | 1102 -> 357 (x0.34 / x0.55) | 1239 -> 345 (x0.28 / x0.49) | 804 -> 810 (x0.99 / x1.20) | 979 -> 792 (x0.80 / x0.99) | 969 -> 320 (x0.32 / x0.67) |
| S_B_held | knee | 0 -> 1620 (x50.09 / x57.89) | 0 -> 394 (x18.48 / x30.10) | 0 -> 275 (x6.17 / x9.64) | 108 -> 1584 (x14.46 / x15.68) | 38 -> 1156 (x21.70 / x24.99) | 159 -> 727 (x4.76 / x7.60) |

Contacts, cams, servo:

- S_A_held: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 6.62 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.01, 0.01, 0.01, 0.01, 0.01, 0.01] rad/s; TDR-phase servo clamps 300.9 pauses 2.3 skips 180.5 per env; paused at the hand-back J0 13, stop flags 0
- S_B_held: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 6.77 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.02, 0.02, 0.02, 0.02, 0.02, 0.02] rad/s; TDR-phase servo clamps 422.7 pauses 3.9 skips 258.8 per env; paused at the hand-back J0 14, stop flags 1

K1 gate (vs eval_v2 net-nominal, n=16): 

