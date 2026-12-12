## arm S (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S_A_free | 64 | 0.52 | 0 | 29 | -0.03 (-0.06-0.01) | -0.06 | 0.1 | 0.833 | 0.92 | 5.12 | 1.1/5.2 |
| S_A_held | 64 | 0.58 | 0 | 27 | -0.09 (-0.14--0.04) | 0.06 | -0.0 | 0.847 | 1.00 | 5.12 | 0.8/3.3 |
| S_B_free | 64 | 0.20 | 0 | 51 | -0.04 (-0.11-0.00) | -0.03 | 0.2 | 0.834 | 0.78 | 5.12 | 1.1/6.8 |
| S_B_held | 64 | 0.23 | 0 | 49 | -0.12 (-0.16--0.05) | 0.07 | 0.2 | 0.842 | 1.00 | 5.12 | 1.0/3.8 |
| K1_pads | 16 | 1.00 | 0 | 0 | nan (nan-nan) | nan | nan | nan | 1.00 | nan | 0.3/0.8 |
| K2_plane | 16 | 1.00 | 0 | 0 | nan (nan-nan) | nan | nan | nan | 1.00 | nan | 0.8/1.1 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| S_A_free | hip | 697 -> 359 (x0.46 / x1.14) | 930 -> 785 (x0.83 / x1.24) | 1197 -> 638 (x0.52 / x0.77) | 1123 -> 516 (x0.47 / x0.67) | 1029 -> 728 (x0.69 / x1.13) | 723 -> 570 (x0.83 / x1.45) |
| S_A_free | knee | 276 -> 914 (x3.30 / x6.86) | 204 -> 444 (x2.04 / x7.00) | 190 -> 947 (x4.98 / x8.36) | 282 -> 853 (x3.15 / x7.68) | 0 -> 533 (xnan / xnan) | 339 -> 749 (x2.23 / x4.87) |
| S_A_held | hip | 696 -> 407 (x0.53 / x1.18) | 924 -> 929 (x1.01 / x1.64) | 1206 -> 847 (x0.68 / x1.10) | 1124 -> 623 (x0.55 / x0.82) | 1028 -> 568 (x0.55 / x0.98) | 723 -> 282 (x0.39 / x0.69) |
| S_A_held | knee | 279 -> 1181 (x3.96 / x5.37) | 191 -> 469 (x2.39 / x5.47) | 203 -> 537 (x2.73 / x4.87) | 284 -> 1014 (x3.73 / x5.28) | 0 -> 722 (xnan / xnan) | 344 -> 929 (x2.61 / x4.92) |
| S_B_free | hip | 699 -> 354 (x0.51 / x1.12) | 929 -> 660 (x0.68 / x1.22) | 1204 -> 533 (x0.41 / x0.75) | 1118 -> 503 (x0.45 / x0.74) | 1024 -> 697 (x0.69 / x1.10) | 729 -> 459 (x0.63 / x1.43) |
| S_B_free | knee | 275 -> 1052 (x3.72 / x8.21) | 205 -> 573 (x2.97 / x8.14) | 195 -> 877 (x4.69 / x9.03) | 284 -> 1012 (x3.71 / x8.01) | 0 -> 558 (xnan / xnan) | 345 -> 809 (x2.36 / x5.10) |
| S_B_held | hip | 696 -> 338 (x0.50 / x1.04) | 930 -> 704 (x0.74 / x1.52) | 1205 -> 804 (x0.65 / x1.07) | 1128 -> 638 (x0.59 / x0.85) | 1022 -> 556 (x0.52 / x0.98) | 725 -> 228 (x0.30 / x0.76) |
| S_B_held | knee | 274 -> 1343 (x4.93 / x6.81) | 185 -> 971 (x5.61 / x8.71) | 194 -> 477 (x2.54 / x4.62) | 280 -> 1064 (x3.89 / x5.74) | 0 -> 743 (xnan / xnan) | 351 -> 808 (x2.42 / x4.26) |
| K1_pads | hip | 817 -> nan (xnan / xnan) | 829 -> nan (xnan / xnan) | 1139 -> nan (xnan / xnan) | 837 -> nan (xnan / xnan) | 870 -> nan (xnan / xnan) | 1117 -> nan (xnan / xnan) |
| K1_pads | knee | 58 -> nan (xnan / xnan) | 170 -> nan (xnan / xnan) | 198 -> nan (xnan / xnan) | 240 -> nan (xnan / xnan) | 0 -> nan (xnan / xnan) | 560 -> nan (xnan / xnan) |
| K2_plane | hip | 691 -> nan (xnan / xnan) | 929 -> nan (xnan / xnan) | 1195 -> nan (xnan / xnan) | 1128 -> nan (xnan / xnan) | 1031 -> nan (xnan / xnan) | 727 -> nan (xnan / xnan) |
| K2_plane | knee | 215 -> nan (xnan / xnan) | 204 -> nan (xnan / xnan) | 210 -> nan (xnan / xnan) | 272 -> nan (xnan / xnan) | 0 -> nan (xnan / xnan) | 343 -> nan (xnan / xnan) |

Contacts, cams, servo:

- S_A_free: belly contact envs 29 (p50 0.00 s), min corner gap after hand-in -1.47 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [2.18, 2.13, 1.49, 2.04, 1.92, 2.15] rad/s; TDR-phase servo clamps 333.7 pauses 2.9 skips 30.3 per env; paused at the hand-back J0 11, stop flags 0
- S_A_held: belly contact envs 27 (p50 0.00 s), min corner gap after hand-in -0.64 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.07, 0.07, 0.07, 0.07, 0.07, 0.07] rad/s; TDR-phase servo clamps 305.2 pauses 2.3 skips 76.9 per env; paused at the hand-back J0 8, stop flags 0
- S_B_free: belly contact envs 51 (p50 0.43 s), min corner gap after hand-in -2.39 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [2.23, 2.31, 1.93, 2.06, 1.73, 2.16] rad/s; TDR-phase servo clamps 480.6 pauses 4.5 skips 53.6 per env; paused at the hand-back J0 9, stop flags 0
- S_B_held: belly contact envs 49 (p50 1.50 s), min corner gap after hand-in -0.71 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.06, 0.06, 0.06, 0.06, 0.06, 0.06] rad/s; TDR-phase servo clamps 439.2 pauses 3.5 skips 114.3 per env; paused at the hand-back J0 11, stop flags 0
- K1_pads: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 1.58 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 0, stop flags 0
- K2_plane: belly contact envs 0 (p50 0.00 s), min corner gap after hand-in 1.24 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 0, stop flags 0

K1 gate (vs eval_v2 net-nominal, n=16): 
- K1_pads: rise -0.19 mm, roll -0.00 deg, pitch 0.07 deg vs ref; falls 0, stops 0; PASS (gate)
- K2_plane: rise -10.69 mm, roll 0.20 deg, pitch -0.40 deg vs ref; falls 0, stops 0; FAIL (informational)

## arm D (asserts pass: True)

| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D_A_free | 64 | 0.89 | 0 | 7 | -0.07 (-0.13--0.03) | -0.16 | 0.5 | 0.856 | 1.00 | 5.12 | 0.5/3.3 |
| D_A_held | 64 | 0.27 | 0 | 47 | -0.12 (-0.16--0.08) | -0.11 | -0.2 | 0.859 | 1.00 | 5.12 | 0.9/2.3 |
| D_B_free | 64 | 0.39 | 0 | 39 | -0.16 (-0.23--0.09) | -0.20 | 1.0 | 0.860 | 0.94 | 5.12 | 0.9/4.8 |
| D_B_held | 64 | 0.00 | 0 | 64 | -0.13 (-0.17--0.10) | -0.23 | -0.7 | 0.859 | 0.98 | 5.12 | 0.9/4.2 |

Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):

| cell | joint | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|---|
| D_A_free | hip | 693 -> 530 (x0.79 / x1.30) | 925 -> 650 (x0.73 / x1.22) | 1197 -> 693 (x0.57 / x1.01) | 1129 -> 803 (x0.72 / x1.33) | 1026 -> 518 (x0.48 / x1.07) | 728 -> 258 (x0.39 / x0.90) |
| D_A_free | knee | 255 -> 645 (x2.42 / x9.03) | 201 -> 742 (x3.62 / x9.11) | 196 -> 860 (x4.41 / x8.05) | 281 -> 885 (x3.16 / x7.92) | 0 -> 478 (xnan / xnan) | 340 -> 1048 (x3.06 / x5.82) |
| D_A_held | hip | 683 -> 832 (x1.26 / x1.97) | 923 -> 536 (x0.61 / x1.28) | 1203 -> 702 (x0.53 / x1.21) | 1127 -> 975 (x0.97 / x1.35) | 1031 -> 314 (x0.32 / x0.98) | 718 -> 170 (x0.24 / x0.74) |
| D_A_held | knee | 277 -> 942 (x3.64 / x6.67) | 196 -> 822 (x4.43 / x7.99) | 199 -> 603 (x2.91 / x7.30) | 281 -> 1053 (x3.81 / x6.81) | 0 -> 639 (xnan / xnan) | 344 -> 686 (x2.03 / x3.50) |
| D_B_free | hip | 691 -> 452 (x0.65 / x1.21) | 933 -> 714 (x0.77 / x1.26) | 1201 -> 612 (x0.49 / x0.98) | 1120 -> 818 (x0.74 / x1.37) | 1023 -> 512 (x0.48 / x1.09) | 726 -> 286 (x0.41 / x0.99) |
| D_B_free | knee | 282 -> 830 (x2.99 / x9.35) | 197 -> 556 (x2.92 / x8.70) | 194 -> 931 (x4.94 / x8.72) | 279 -> 737 (x2.68 / x6.75) | 0 -> 588 (xnan / xnan) | 351 -> 888 (x2.49 / x5.65) |
| D_B_held | hip | 703 -> 777 (x1.13 / x1.88) | 920 -> 574 (x0.63 / x1.36) | 1195 -> 634 (x0.51 / x1.19) | 1128 -> 940 (x0.86 / x1.37) | 1032 -> 214 (x0.21 / x0.76) | 727 -> 197 (x0.26 / x0.74) |
| D_B_held | knee | 278 -> 1296 (x4.71 / x8.33) | 192 -> 796 (x4.31 / x7.45) | 202 -> 841 (x4.30 / x7.80) | 277 -> 735 (x2.65 / x6.19) | 0 -> 622 (xnan / xnan) | 346 -> 538 (x1.66 / x3.91) |

Contacts, cams, servo:

- D_A_free: belly contact envs 7 (p50 0.00 s), min corner gap after hand-in -0.88 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [2.28, 3.06, 2.3, 2.08, 1.98, 2.87] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 6, stop flags 0
- D_A_held: belly contact envs 47 (p50 0.17 s), min corner gap after hand-in -0.81 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.05, 0.05, 0.05, 0.05, 0.05, 0.05] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 3, stop flags 0
- D_B_free: belly contact envs 39 (p50 0.07 s), min corner gap after hand-in -2.24 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [2.55, 3.03, 2.63, 2.27, 2.23, 2.9] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 10, stop flags 0
- D_B_held: belly contact envs 64 (p50 2.07 s), min corner gap after hand-in -0.96 in, non-foot contact envs 0 (peak 0 N); cam peak |rate| [0.25, 0.25, 0.25, 0.25, 0.25, 0.25] rad/s; TDR-phase servo clamps 0.0 pauses 0.0 skips 0.0 per env; paused at the hand-back J0 4, stop flags 0

