## arm S (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S_A_held | 64 | 1.00 | 0 | 0 | -0.08 (-0.15--0.03) | 0.06 | -0.0 | 0.846 | 1.00 | 5.12 | 0.9/3.1 |
| S_B_held | 64 | 1.00 | 0 | 0 | -0.10 (-0.15--0.05) | 0.05 | 0.1 | 0.842 | 1.00 | 5.12 | 0.9/4.0 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| S_A_held | hip | 695 -> 449 (x0.64 / x1.16) | 934 -> 964 (x1.05 / x1.64) | 1203 -> 909 (x0.70 / x1.10) | 1121 -> 575 (x0.51 / x0.81) | 1027 -> 548 (x0.55 / x1.00) | 725 -> 279 (x0.38 / x0.81) |
| S_A_held | knee | 275 -> 1164 (x4.26 / x5.60) | 188 -> 431 (x2.26 / x5.50) | 195 -> 531 (x2.64 / x4.94) | 280 -> 1027 (x3.86 / x5.29) | 0 -> 731 (xnan / xnan) | 349 -> 969 (x2.64 / x5.03) |
| S_B_held | hip | 693 -> 403 (x0.58 / x1.11) | 922 -> 689 (x0.74 / x1.54) | 1195 -> 814 (x0.66 / x1.04) | 1123 -> 696 (x0.64 / x0.88) | 1021 -> 569 (x0.58 / x0.98) | 724 -> 254 (x0.33 / x0.81) |
| S_B_held | knee | 287 -> 1322 (x4.71 / x6.54) | 208 -> 1019 (x5.41 / x7.98) | 175 -> 491 (x2.76 / x5.24) | 281 -> 1063 (x3.84 / x5.74) | 0 -> 746 (xnan / xnan) | 344 -> 797 (x2.29 / x4.33) |

Contacts, cams, servo:

- S_A_held: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 4.00 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.03, 0.03, 0.03, 0.03, 0.03, 0.03] rad/s; TDR-phase servo clamps 300.6 pauses 2.7 skips 77.7 per env; paused at the hand-back J0 7, stop flags 0
- S_B_held: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 1.76 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.04, 0.04, 0.04, 0.04, 0.04, 0.04] rad/s; TDR-phase servo clamps 436.4 pauses 3.5 skips 103.4 per env; paused at the hand-back J0 5, stop flags 0

K1 gate (vs eval_v2 net-nominal, n=16): 

