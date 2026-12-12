## arm S (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S_A_free | 64 | 0.80 | {'hold': 1} | 5 | -0.04 (-0.09-0.02) | -0.01 | 0.4 | 0.833 | 0.88 | 5.12 | 1.3/29.3 |
| S_B_free | 64 | 0.61 | {'TDR': 6} | 25 | -0.07 (-0.28-0.02) | 0.12 | 2.4 | 0.823 | 0.59 | 5.12 | 2.5/180.0 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| S_A_free | hip | 695 -> 333 (x0.47 / x1.07) | 934 -> 696 (x0.69 / x1.21) | 1203 -> 551 (x0.46 / x0.76) | 1121 -> 498 (x0.44 / x0.73) | 1027 -> 705 (x0.69 / x1.06) | 725 -> 461 (x0.66 / x1.47) |
| S_A_free | knee | 275 -> 1049 (x3.61 / x7.70) | 188 -> 547 (x2.91 / x8.31) | 195 -> 797 (x4.14 / x8.54) | 280 -> 1050 (x3.87 / x8.00) | 0 -> 593 (xnan / xnan) | 349 -> 795 (x2.25 / x4.86) |
| S_B_free | hip | 693 -> 440 (x0.60 / x1.37) | 922 -> 585 (x0.63 / x1.10) | 1195 -> 402 (x0.33 / x0.68) | 1123 -> 415 (x0.37 / x0.72) | 1021 -> 617 (x0.61 / x1.09) | 724 -> 507 (x0.71 / x1.61) |
| S_B_free | knee | 287 -> 1071 (x4.04 / x7.86) | 208 -> 799 (x3.99 / x11.43) | 175 -> 799 (x4.75 / x10.89) | 281 -> 1297 (x4.53 / x8.75) | 0 -> 688 (xnan / xnan) | 344 -> 634 (x1.80 / x4.77) |

Contacts, cams, servo:

- S_A_free: belly contact envs 5 (p50 0.00 s), min corner gap after hand-in -5.14 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [2.37, 2.49, 2.12, 2.31, 1.85, 2.21] rad/s; TDR-phase servo clamps 480.4 pauses 4.9 skips 51.1 per env; paused at the hand-back J0 8, stop flags 0
- S_B_free: belly contact envs 25 (p50 0.00 s), min corner gap after hand-in -17.84 in, non-foot contact envs 7 (peak 2547 N); cam peak |rate| [3.15, 3.15, 3.28, 3.17, 2.79, 3.2] rad/s; TDR-phase servo clamps 1051.1 pauses 8.8 skips 127.6 per env; paused at the hand-back J0 9, stop flags 2

K1 gate (vs eval_v2 net-nominal, n=16): 

