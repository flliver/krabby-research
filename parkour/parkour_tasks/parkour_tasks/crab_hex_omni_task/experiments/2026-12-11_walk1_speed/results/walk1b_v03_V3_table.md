## arm V (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V_A_free | 64 | 0.19 | {'hand-back': 5, 'TDR': 19} | 41 | -0.15 (-0.40--0.06) | 0.19 | 0.8 | 0.824 | 0.28 | 5.12 | 19.3/180.0 |
| V_B_free | 64 | 0.00 | {'TDR': 58} | 63 | -1.10 (-1.78-1.03) | 0.49 | 17.5 | 0.724 | 0.00 | 4.80 | 90.2/180.0 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| V_A_free | hip | 695 -> 984 (x1.43 / x1.94) | 934 -> 537 (x0.60 / x1.24) | 1203 -> 718 (x0.60 / x1.15) | 1121 -> 733 (x0.66 / x1.25) | 1027 -> 963 (x0.93 / x1.47) | 725 -> 371 (x0.53 / x1.27) |
| V_A_free | knee | 275 -> 534 (x1.85 / x3.88) | 188 -> 1232 (x6.22 / x14.33) | 195 -> 177 (x0.94 / x2.91) | 280 -> 1036 (x3.52 / x7.58) | 0 -> 336 (xnan / xnan) | 349 -> 1103 (x3.13 / x6.35) |
| V_B_free | hip | 693 -> 956 (x1.40 / x2.04) | 922 -> 472 (x0.49 / x1.20) | 1195 -> 755 (x0.62 / x1.17) | 1123 -> 651 (x0.57 / x1.22) | 1021 -> 967 (x0.91 / x1.48) | 724 -> 389 (x0.51 / x1.26) |
| V_B_free | knee | 287 -> 470 (x1.79 / x3.57) | 208 -> 1709 (x8.92 / x22.04) | 175 -> 170 (x0.98 / x3.13) | 281 -> 1517 (x5.17 / x10.43) | 0 -> 375 (xnan / xnan) | 344 -> 1603 (x4.60 / x12.64) |

Contacts, cams, servo:

- V_A_free: belly contact envs 41 (p50 41.72 s), min corner gap after hand-in -19.61 in, non-foot contact envs 31 (peak 25943 N); cam peak |rate| [4.76, 3.2, 3.28, 3.56, 3.13, 3.14] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 5, stop flags 0
- V_B_free: belly contact envs 63 (p50 63.27 s), min corner gap after hand-in -20.24 in, non-foot contact envs 64 (peak 41004 N); cam peak |rate| [4.19, 3.46, 3.67, 3.54, 4.48, 4.75] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 0, stop flags 0

