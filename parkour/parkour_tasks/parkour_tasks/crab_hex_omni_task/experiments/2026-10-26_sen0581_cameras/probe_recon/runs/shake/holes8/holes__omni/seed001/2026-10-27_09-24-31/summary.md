```
=== crab-hex gait eval ===
scenario   : holes__omni  (Isaac-Crab-Hex-Omni-Student-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 8  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.6350643227753312  p25=0.6081633185349129  p75=0.6487500446022355
tippy_tap_fraction median=0.460689140174952
slip_ratio         median=0.2876798824908739
tracking_ratio     median=0.9445367595557541  (achieved/commanded vx, walking holds; n=8)
schedule_completion_rate=0.0
terminations={'fall': 8}
facing_error_rms   median=0.04254574075434751  (rad, whole episode; n=8)

by hold:
     stand: cmd 0.00 -> achieved 0.005 m/s | tripod median=0.7896822624905115 (n=8)
       fwd: cmd 0.25 -> achieved 0.239 m/s | tripod median=0.5596654641153338 (n=8)
     lat_l: cmd 0.22 -> achieved 0.208 m/s | tripod median=0.45962922112665483 (n=6)
      diag: cmd 0.25 -> achieved 0.251 m/s | tripod median=0.6366256266799126 (n=3)
      back: cmd 0.22 -> achieved 0.214 m/s | tripod median=0.742774444017194 (n=2)
  turn_l90: cmd 0.00 -> achieved -0.039 m/s | tripod median=0.5540755970118241 (n=2)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
     stand: err rms=0.019 initial=0.007 final=0.023 max=0.042 closed=n/a | settle=0.000 (n=8/8) | progress=n/a net=0.003 yaw_rate_ratio=n/a
       fwd: err rms=0.052 initial=0.023 final=0.052 max=0.111 closed=n/a | settle=0.000 (n=8/8) | progress=0.007 net=0.007 yaw_rate_ratio=0.732
     lat_l: err rms=0.053 initial=0.064 final=0.045 max=0.100 closed=n/a | settle=0.000 (n=6/6) | progress=n/a net=0.002 yaw_rate_ratio=n/a
      diag: err rms=0.039 initial=0.044 final=0.037 max=0.072 closed=n/a | settle=0.000 (n=4/4) | progress=n/a net=0.003 yaw_rate_ratio=n/a
      back: err rms=0.069 initial=0.050 final=0.103 max=0.128 closed=n/a | settle=0.000 (n=2/2) | progress=n/a net=0.008 yaw_rate_ratio=n/a
  turn_l90: err rms=0.851 initial=1.464 final=0.312 max=1.471 closed=0.789 | settle=7.540 (n=1/2) | progress=0.147 net=0.125 yaw_rate_ratio=0.616
  turn_r90: err rms=1.428 initial=1.551 final=1.325 max=1.551 closed=0.146 | settle=n/a (n=0/1) | progress=0.126 net=0.118 yaw_rate_ratio=0.463
  move_turn: err rms=n/a initial=n/a final=n/a max=n/a closed=n/a | settle=n/a (n=0/0) | progress=n/a net=n/a yaw_rate_ratio=n/a

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
