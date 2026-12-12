## arm S (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S_A_held | 64 | 1.00 | 0 | 0 | 0.00 (-0.00-0.01) | -0.00 | 0.1 | 0.837 | 1.00 | 4.97 | 0.7/1.3 |
| S_B_held | 64 | 1.00 | 0 | 0 | 0.01 (-0.00-0.01) | -0.01 | 0.1 | 0.838 | 1.00 | 5.03 | 0.7/1.3 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| S_A_held | hip | 555 -> 1346 (x2.41 / x2.55) | 1110 -> 171 (x0.16 / x0.27) | 1241 -> 112 (x0.09 / x0.11) | 799 -> 1327 (x1.66 / x1.75) | 984 -> 1170 (x1.19 / x1.24) | 973 -> 590 (x0.58 / x0.72) |
| S_A_held | knee | 0 -> 682 (x48.83 / x53.62) | 0 -> 418 (x12.54 / x15.67) | 0 -> 0 (x0.00 / x0.07) | 97 -> 516 (x5.25 / x5.84) | 54 -> 364 (x5.82 / x6.29) | 155 -> 611 (x4.01 / x4.45) |
| S_B_held | hip | 568 -> 1364 (x2.41 / x2.55) | 1102 -> 212 (x0.19 / x0.33) | 1239 -> 32 (x0.03 / x0.11) | 804 -> 1333 (x1.65 / x1.74) | 979 -> 1161 (x1.19 / x1.24) | 969 -> 580 (x0.59 / x0.71) |
| S_B_held | knee | 0 -> 676 (x18.81 / x20.59) | 0 -> 377 (x14.89 / x19.19) | 0 -> 0 (x0.00 / x0.94) | 108 -> 491 (x4.59 / x5.15) | 38 -> 382 (x7.60 / x8.06) | 159 -> 585 (x3.58 / x4.14) |

Contacts, cams, servo:

- S_A_held: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 6.18 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.01, 0.01, 0.01, 0.01, 0.01, 0.01] rad/s; TDR-phase servo clamps 2301.4 pauses 5.5 skips 1738.5 per env; paused at the hand-back J0 6, stop flags 0
- S_B_held: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 6.24 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.01, 0.01, 0.01, 0.01, 0.01, 0.01] rad/s; TDR-phase servo clamps 4219.8 pauses 10.7 skips 3190.9 per env; paused at the hand-back J0 6, stop flags 0

K1 gate (vs eval_v2 net-nominal, n=16): 

