## arm S (asserts pass: False)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S_A_free | 64 | 0.52 | 0 | 31 | 0.04 (0.01-0.10) | -0.06 | 0.7 | 0.834 | 0.83 | 5.12 | 1.2/5.7 |
| S_A_held | 64 | 0.89 | 0 | 7 | 0.10 (0.03-0.14) | 0.03 | -0.3 | 0.849 | 1.00 | 5.12 | 0.9/4.4 |
| S_B_free | 64 | 0.42 | 0 | 37 | 0.04 (-0.01-0.14) | -0.07 | 1.6 | 0.834 | 0.78 | 5.12 | 1.3/9.0 |
| S_B_held | 64 | 0.80 | 0 | 13 | 0.10 (0.04-0.14) | -0.02 | -0.1 | 0.848 | 1.00 | 5.12 | 0.8/5.4 |
| K1_pads | 16 | 1.00 | 0 | 0 | nan (nan-nan) | nan | nan | nan | 1.00 | nan | 0.3/0.8 |
| K2_plane | 16 | 1.00 | 0 | 0 | nan (nan-nan) | nan | nan | nan | 1.00 | nan | 0.8/1.1 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| S_A_free | hip | 697 -> 334 (x0.49 / x1.11) | 930 -> 706 (x0.77 / x1.15) | 1197 -> 657 (x0.56 / x0.78) | 1123 -> 547 (x0.52 / x0.69) | 1029 -> 804 (x0.71 / x1.18) | 723 -> 658 (x0.92 / x1.55) |
| S_A_free | knee | 276 -> 808 (x3.01 / x5.22) | 204 -> 467 (x2.25 / x5.67) | 190 -> 940 (x5.04 / x8.39) | 282 -> 766 (x2.78 / x7.48) | 0 -> 553 (xnan / xnan) | 339 -> 762 (x2.11 / x5.42) |
| S_A_held | hip | 696 -> 591 (x0.82 / x1.35) | 924 -> 348 (x0.36 / x0.60) | 1206 -> 466 (x0.47 / x0.89) | 1124 -> 707 (x0.63 / x0.83) | 1028 -> 669 (x0.65 / x0.88) | 723 -> 676 (x0.96 / x1.52) |
| S_A_held | knee | 279 -> 1430 (x4.97 / x6.33) | 191 -> 278 (x1.42 / x4.32) | 203 -> 391 (x2.26 / x4.04) | 284 -> 1168 (x4.27 / x5.80) | 0 -> 850 (xnan / xnan) | 344 -> 1222 (x3.75 / x4.99) |
| S_B_free | hip | 699 -> 341 (x0.47 / x1.13) | 929 -> 640 (x0.70 / x1.11) | 1204 -> 553 (x0.45 / x0.74) | 1118 -> 498 (x0.44 / x0.70) | 1024 -> 746 (x0.73 / x1.16) | 729 -> 630 (x0.88 / x1.68) |
| S_B_free | knee | 275 -> 938 (x3.44 / x6.60) | 205 -> 486 (x2.42 / x5.90) | 195 -> 962 (x4.98 / x9.24) | 284 -> 905 (x3.46 / x7.68) | 0 -> 616 (xnan / xnan) | 345 -> 870 (x2.49 / x5.67) |
| S_B_held | hip | 696 -> 443 (x0.61 / x1.26) | 930 -> 295 (x0.30 / x0.64) | 1205 -> 560 (x0.50 / x0.90) | 1128 -> 686 (x0.62 / x0.84) | 1022 -> 603 (x0.60 / x0.87) | 725 -> 557 (x0.72 / x1.51) |
| S_B_held | knee | 274 -> 1428 (x5.25 / x6.53) | 185 -> 413 (x2.29 / x5.45) | 194 -> 519 (x2.69 / x4.88) | 280 -> 1098 (x3.98 / x5.83) | 0 -> 978 (xnan / xnan) | 351 -> 1492 (x4.58 / x6.06) |
| K1_pads | hip | 817 -> nan (xnan / xnan) | 829 -> nan (xnan / xnan) | 1139 -> nan (xnan / xnan) | 837 -> nan (xnan / xnan) | 870 -> nan (xnan / xnan) | 1117 -> nan (xnan / xnan) |
| K1_pads | knee | 58 -> nan (xnan / xnan) | 170 -> nan (xnan / xnan) | 198 -> nan (xnan / xnan) | 240 -> nan (xnan / xnan) | 0 -> nan (xnan / xnan) | 560 -> nan (xnan / xnan) |
| K2_plane | hip | 691 -> nan (xnan / xnan) | 929 -> nan (xnan / xnan) | 1195 -> nan (xnan / xnan) | 1128 -> nan (xnan / xnan) | 1031 -> nan (xnan / xnan) | 727 -> nan (xnan / xnan) |
| K2_plane | knee | 215 -> nan (xnan / xnan) | 204 -> nan (xnan / xnan) | 210 -> nan (xnan / xnan) | 272 -> nan (xnan / xnan) | 0 -> nan (xnan / xnan) | 343 -> nan (xnan / xnan) |

Contacts, cams, servo:

- S_A_free: belly contact envs 31 (p50 0.00 s), min corner gap after hand-in -2.69 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [1.97, 2.13, 1.55, 2.2, 2.08, 2.5] rad/s; TDR-phase servo clamps 331.2 pauses 3.2 skips 33.5 per env; paused at the hand-back J0 12, stop flags 0
- S_A_held: belly contact envs 7 (p50 0.00 s), min corner gap after hand-in -0.66 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.03, 0.03, 0.03, 0.03, 0.03, 0.03] rad/s; TDR-phase servo clamps 305.7 pauses 2.1 skips 96.9 per env; paused at the hand-back J0 4, stop flags 0
- S_B_free: belly contact envs 37 (p50 0.30 s), min corner gap after hand-in -3.05 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [2.29, 2.24, 1.96, 2.51, 2.25, 2.72] rad/s; TDR-phase servo clamps 477.9 pauses 4.3 skips 48.5 per env; paused at the hand-back J0 16, stop flags 0
- S_B_held: belly contact envs 13 (p50 0.00 s), min corner gap after hand-in -0.94 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.11, 0.11, 0.11, 0.11, 0.11, 0.11] rad/s; TDR-phase servo clamps 453.9 pauses 3.5 skips 151.1 per env; paused at the hand-back J0 8, stop flags 0
- K1_pads: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 1.58 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 0, stop flags 0
- K2_plane: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 1.24 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 0, stop flags 0

K1 gate (vs eval_v2 net-nominal, n=16): 
- K1_pads: rise -0.19 mm, roll -0.00 deg, pitch 0.07 deg vs ref; falls 0, stops 0; PASS (gate)
- K2_plane: rise -10.69 mm, roll 0.20 deg, pitch -0.40 deg vs ref; falls 0, stops 0; FAIL (informational)

## arm D (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D_A_free | 64 | 0.89 | 0 | 7 | 0.10 (0.07-0.14) | -0.08 | 0.1 | 0.859 | 0.98 | 5.12 | 0.8/3.6 |
| D_A_held | 64 | 0.72 | {'TDR': 2} | 18 | 0.16 (0.09-0.27) | -0.11 | 0.1 | 0.860 | 0.83 | 5.12 | 1.1/28.5 |
| D_B_free | 64 | 0.78 | 0 | 14 | 0.17 (0.12-0.23) | -0.16 | -0.4 | 0.862 | 0.95 | 5.12 | 1.0/6.1 |
| D_B_held | 64 | 0.28 | {'TDR': 15, 'hand-back': 1} | 46 | 0.31 (0.11-0.44) | -0.42 | 2.3 | 0.849 | 0.33 | 5.12 | 20.5/90.4 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| D_A_free | hip | 693 -> 610 (x0.87 / x1.62) | 925 -> 335 (x0.36 / x0.91) | 1197 -> 722 (x0.58 / x1.02) | 1129 -> 761 (x0.68 / x1.30) | 1026 -> 574 (x0.58 / x0.96) | 728 -> 364 (x0.52 / x1.21) |
| D_A_free | knee | 255 -> 374 (x1.55 / x5.05) | 201 -> 836 (x4.26 / x8.30) | 196 -> 765 (x3.95 / x7.48) | 281 -> 1110 (x3.95 / x8.39) | 0 -> 575 (xnan / xnan) | 340 -> 1071 (x3.23 / x6.73) |
| D_A_held | hip | 683 -> 520 (x0.75 / x1.73) | 923 -> 292 (x0.31 / x0.64) | 1203 -> 387 (x0.37 / x1.03) | 1127 -> 1185 (x1.06 / x1.35) | 1031 -> 851 (x0.83 / x1.22) | 718 -> 343 (x0.44 / x1.80) |
| D_A_held | knee | 277 -> 762 (x2.80 / x4.01) | 196 -> 264 (x1.29 / x4.43) | 199 -> 719 (x3.54 / x8.31) | 281 -> 1116 (x3.87 / x7.20) | 0 -> 770 (xnan / xnan) | 344 -> 919 (x2.55 / x4.99) |
| D_B_free | hip | 691 -> 599 (x0.91 / x1.56) | 933 -> 437 (x0.49 / x1.00) | 1201 -> 672 (x0.55 / x1.02) | 1120 -> 748 (x0.67 / x1.33) | 1023 -> 553 (x0.58 / x0.98) | 726 -> 437 (x0.58 / x1.36) |
| D_B_free | knee | 282 -> 436 (x1.72 / x5.33) | 197 -> 596 (x3.13 / x7.95) | 194 -> 849 (x4.45 / x7.89) | 279 -> 947 (x3.44 / x7.61) | 0 -> 692 (xnan / xnan) | 351 -> 893 (x2.63 / x6.35) |
| D_B_held | hip | 703 -> 364 (x0.53 / x1.53) | 920 -> 312 (x0.33 / x0.68) | 1195 -> 369 (x0.26 / x0.85) | 1128 -> 1128 (x1.02 / x1.38) | 1032 -> 739 (x0.71 / x1.27) | 727 -> 553 (x0.82 / x2.30) |
| D_B_held | knee | 278 -> 761 (x2.72 / x4.20) | 192 -> 298 (x1.42 / x3.39) | 202 -> 1076 (x5.10 / x10.18) | 277 -> 820 (x3.21 / x6.66) | 0 -> 1194 (xnan / xnan) | 346 -> 765 (x2.00 / x4.26) |

Contacts, cams, servo:

- D_A_free: belly contact envs 7 (p50 0.00 s), min corner gap after hand-in -0.60 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [1.79, 2.53, 1.72, 2.3, 2.33, 2.85] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 7, stop flags 0
- D_A_held: belly contact envs 18 (p50 0.00 s), min corner gap after hand-in -4.54 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.08, 0.08, 0.08, 0.08, 0.08, 0.08] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 2, stop flags 0
- D_B_free: belly contact envs 14 (p50 0.00 s), min corner gap after hand-in -2.30 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [1.91, 3.05, 1.82, 2.47, 2.85, 3.06] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 8, stop flags 0
- D_B_held: belly contact envs 46 (p50 70.07 s), min corner gap after hand-in -21.75 in, non-foot contact envs 1 (peak 3168 N); cam peak |rate| [0.22, 0.22, 0.22, 0.22, 0.22, 0.22] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 5, stop flags 0

