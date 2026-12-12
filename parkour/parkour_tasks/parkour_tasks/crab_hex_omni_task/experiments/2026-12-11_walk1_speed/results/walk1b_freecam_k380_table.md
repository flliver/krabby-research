## arm S (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S_A_free | 64 | 0.86 | 0 | 2 | -0.03 (-0.07-0.00) | 0.07 | 0.7 | 0.823 | 0.94 | 5.12 | 0.8/21.3 |
| S_B_free | 64 | 0.62 | 0 | 11 | -0.04 (-0.09--0.00) | 0.08 | 0.6 | 0.821 | 0.83 | 5.12 | 1.3/25.9 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| S_A_free | hip | 695 -> 577 (x0.85 / x1.36) | 934 -> 832 (x0.86 / x1.28) | 1203 -> 739 (x0.62 / x0.86) | 1121 -> 688 (x0.64 / x0.84) | 1027 -> 1060 (x1.04 / x1.32) | 725 -> 446 (x0.60 / x1.43) |
| S_A_free | knee | 275 -> 314 (x1.19 / x4.27) | 188 -> 703 (x3.64 / x7.86) | 195 -> 341 (x1.80 / x4.54) | 280 -> 725 (x2.66 / x5.11) | 0 -> 186 (xnan / xnan) | 349 -> 823 (x2.38 / x4.56) |
| S_B_free | hip | 693 -> 626 (x0.91 / x1.36) | 922 -> 805 (x0.86 / x1.30) | 1195 -> 643 (x0.55 / x0.83) | 1123 -> 556 (x0.49 / x0.76) | 1021 -> 999 (x0.98 / x1.31) | 724 -> 522 (x0.64 / x1.47) |
| S_B_free | knee | 287 -> 309 (x1.17 / x4.10) | 208 -> 766 (x3.85 / x7.92) | 175 -> 334 (x1.94 / x5.54) | 281 -> 785 (x2.89 / x5.57) | 0 -> 233 (xnan / xnan) | 344 -> 826 (x2.55 / x5.10) |

Contacts, cams, servo:

- S_A_free: belly contact envs 2 (p50 0.00 s), min corner gap after hand-in -2.98 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [2.25, 2.4, 1.84, 1.9, 1.86, 2.25] rad/s; TDR-phase servo clamps 1084.0 pauses 4.7 skips 302.2 per env; paused at the hand-back J0 13, stop flags 0
- S_B_free: belly contact envs 11 (p50 0.00 s), min corner gap after hand-in -9.42 in, non-foot contact envs 2 (peak 956 N); cam peak |rate| [2.41, 2.49, 2.01, 1.99, 1.94, 2.22] rad/s; TDR-phase servo clamps 2435.8 pauses 10.1 skips 728.7 per env; paused at the hand-back J0 7, stop flags 0

K1 gate (vs eval_v2 net-nominal, n=16): 

