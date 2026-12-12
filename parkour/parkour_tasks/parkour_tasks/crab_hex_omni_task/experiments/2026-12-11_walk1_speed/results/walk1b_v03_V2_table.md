## arm V (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V_A_free | 64 | 0.67 | {'TDR': 8, 'hand-back': 1} | 17 | -0.23 (-0.40--0.13) | -0.14 | 1.3 | 0.849 | 0.70 | 5.12 | 1.1/180.0 |
| V_B_free | 64 | 0.34 | {'TDR': 37, 'hold': 1} | 36 | -1.36 (-2.23--0.33) | -0.45 | 2.0 | 0.843 | 0.28 | 5.12 | 94.2/180.0 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| V_A_free | hip | 695 -> 495 (x0.73 / x1.41) | 934 -> 643 (x0.69 / x1.37) | 1203 -> 562 (x0.46 / x0.90) | 1121 -> 636 (x0.57 / x1.12) | 1027 -> 365 (x0.36 / x0.87) | 725 -> 358 (x0.50 / x1.34) |
| V_A_free | knee | 275 -> 1045 (x3.79 / x10.08) | 188 -> 530 (x3.01 / x8.71) | 195 -> 970 (x4.97 / x9.52) | 280 -> 838 (x3.06 / x7.46) | 0 -> 643 (xnan / xnan) | 349 -> 991 (x2.81 / x6.19) |
| V_B_free | hip | 693 -> 488 (x0.70 / x1.52) | 922 -> 788 (x0.85 / x1.60) | 1195 -> 488 (x0.41 / x0.88) | 1123 -> 632 (x0.56 / x1.10) | 1021 -> 372 (x0.34 / x0.84) | 724 -> 409 (x0.60 / x1.30) |
| V_B_free | knee | 287 -> 1229 (x5.21 / x12.49) | 208 -> 481 (x2.29 / x7.05) | 175 -> 1090 (x6.23 / x11.18) | 281 -> 759 (x2.75 / x6.80) | 0 -> 616 (xnan / xnan) | 344 -> 894 (x2.78 / x6.25) |

Contacts, cams, servo:

- V_A_free: belly contact envs 17 (p50 0.00 s), min corner gap after hand-in -19.73 in, non-foot contact envs 9 (peak 32050 N); cam peak |rate| [3.49, 3.2, 3.28, 3.22, 3.15, 3.19] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 9, stop flags 0
- V_B_free: belly contact envs 36 (p50 0.29 s), min corner gap after hand-in -20.35 in, non-foot contact envs 42 (peak 29052 N); cam peak |rate| [3.76, 3.61, 4.46, 3.5, 3.83, 3.22] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 4, stop flags 0

