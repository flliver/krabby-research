## arm V (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V_A_free | 64 | 0.36 | {'TDR': 4} | 18 | -0.08 (-0.13--0.00) | 0.16 | 0.2 | 0.821 | 0.45 | 5.12 | 1.3/90.0 |
| V_B_free | 64 | 0.00 | {'TDR': 46} | 63 | 0.30 (-1.02-1.77) | 0.56 | -3.7 | 0.767 | 0.00 | 4.86 | 90.0/180.0 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| V_A_free | hip | 695 -> 826 (x1.20 / x1.78) | 934 -> 650 (x0.69 / x1.11) | 1203 -> 905 (x0.76 / x1.19) | 1121 -> 546 (x0.50 / x1.00) | 1027 -> 826 (x0.80 / x1.20) | 725 -> 573 (x0.81 / x1.69) |
| V_A_free | knee | 275 -> 450 (x1.67 / x3.85) | 188 -> 981 (x5.44 / x11.17) | 195 -> 176 (x0.87 / x2.71) | 280 -> 864 (x3.02 / x6.25) | 0 -> 265 (xnan / xnan) | 349 -> 1127 (x3.21 / x6.78) |
| V_B_free | hip | 693 -> 761 (x1.11 / x1.71) | 922 -> 515 (x0.56 / x1.06) | 1195 -> 921 (x0.76 / x1.18) | 1123 -> 478 (x0.42 / x1.00) | 1021 -> 892 (x0.89 / x1.34) | 724 -> 540 (x0.70 / x1.60) |
| V_B_free | knee | 287 -> 367 (x1.40 / x3.46) | 208 -> 1645 (x8.75 / x17.25) | 175 -> 216 (x1.24 / x3.63) | 281 -> 1580 (x5.45 / x11.44) | 0 -> 371 (xnan / xnan) | 344 -> 2211 (x6.33 / x17.17) |

Contacts, cams, servo:

- V_A_free: belly contact envs 18 (p50 0.00 s), min corner gap after hand-in -16.42 in, non-foot contact envs 5 (peak 2287 N); cam peak |rate| [3.07, 3.18, 2.88, 2.78, 2.53, 3.1] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 4, stop flags 0
- V_B_free: belly contact envs 63 (p50 24.34 s), min corner gap after hand-in -20.31 in, non-foot contact envs 63 (peak 29324 N); cam peak |rate| [3.83, 4.03, 3.86, 3.86, 3.71, 3.35] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 0, stop flags 0

