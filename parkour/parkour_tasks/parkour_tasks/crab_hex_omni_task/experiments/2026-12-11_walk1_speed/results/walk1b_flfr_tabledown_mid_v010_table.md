## arm S (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S_A_held | 64 | 1.00 | 0 | 0 | -0.03 (-0.05--0.02) | -0.00 | -0.0 | 0.860 | 1.00 | 5.12 | 0.6/3.2 |
| S_B_held | 64 | 1.00 | 0 | 0 | -0.06 (-0.09--0.03) | -0.02 | -0.0 | 0.861 | 1.00 | 5.12 | 0.6/1.0 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| S_A_held | hip | 555 -> 658 (x1.18 / x1.47) | 1110 -> 236 (x0.20 / x0.43) | 1241 -> 84 (x0.00 / x0.09) | 799 -> 851 (x1.06 / x1.22) | 984 -> 827 (x0.83 / x1.03) | 973 -> 392 (x0.42 / x0.57) |
| S_A_held | knee | 0 -> 1625 (x124.82 / x143.16) | 0 -> 503 (x17.63 / x27.48) | 0 -> 227 (x7.17 / x10.51) | 97 -> 1635 (x16.84 / x17.68) | 54 -> 1190 (x18.69 / x20.60) | 155 -> 459 (x2.93 / x4.15) |
| S_B_held | hip | 568 -> 635 (x1.13 / x1.33) | 1102 -> 200 (x0.17 / x0.48) | 1239 -> 265 (x0.23 / x0.44) | 804 -> 818 (x1.00 / x1.18) | 979 -> 769 (x0.78 / x1.04) | 969 -> 422 (x0.44 / x0.58) |
| S_B_held | knee | 0 -> 1685 (x49.68 / x55.23) | 0 -> 685 (x25.82 / x38.08) | 0 -> 240 (x4.77 / x8.72) | 108 -> 1606 (x14.29 / x15.22) | 38 -> 1211 (x22.60 / x24.51) | 159 -> 440 (x2.76 / x4.89) |

Contacts, cams, servo:

- S_A_held: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 6.73 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.01, 0.01, 0.01, 0.01, 0.01, 0.01] rad/s; TDR-phase servo clamps 298.5 pauses 1.7 skips 224.6 per env; paused at the hand-back J0 11, stop flags 0
- S_B_held: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 6.37 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.02, 0.02, 0.02, 0.02, 0.02, 0.02] rad/s; TDR-phase servo clamps 431.1 pauses 3.1 skips 341.2 per env; paused at the hand-back J0 11, stop flags 0

K1 gate (vs eval_v2 net-nominal, n=16): 

