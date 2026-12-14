```
=== crab-hex gait eval ===
scenario   : field_hard__omni  (Isaac-Crab-Hex-Omni-Student-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 8  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.6588210213789183  p25=0.6336344763414378  p75=0.6988694602251284
tippy_tap_fraction median=0.4194188963210702
slip_ratio         median=0.2787032252375164
tracking_ratio     median=0.8707104239897742  (achieved/commanded vx, walking holds; n=7)
schedule_completion_rate=0.75
terminations={'fall': 2, 'schedule_complete': 6}
facing_error_rms   median=0.5923729823397594  (rad, whole episode; n=8)

by hold:
     stand: cmd 0.00 -> achieved 0.004 m/s | tripod median=0.803918735836306 (n=8)
       fwd: cmd 0.25 -> achieved 0.238 m/s | tripod median=0.5614472303894907 (n=7)
     lat_l: cmd 0.22 -> achieved 0.222 m/s | tripod median=0.5901256635638384 (n=7)
      diag: cmd 0.25 -> achieved 0.237 m/s | tripod median=0.626159324833558 (n=6)
      back: cmd 0.22 -> achieved 0.198 m/s | tripod median=0.6185660052434664 (n=6)
  turn_l90: cmd 0.00 -> achieved -0.005 m/s | tripod median=0.6877603809558357 (n=6)
  turn_r90: cmd 0.00 -> achieved 0.012 m/s | tripod median=0.7891484327122451 (n=6)
  move_turn: cmd 0.22 -> achieved 0.137 m/s | tripod median=0.5393158446580971 (n=6)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
     stand: err rms=0.021 initial=0.005 final=0.024 max=0.045 closed=n/a | settle=0.000 (n=8/8) | progress=n/a net=0.002 yaw_rate_ratio=n/a
       fwd: err rms=0.069 initial=0.032 final=0.024 max=0.141 closed=n/a | settle=0.000 (n=7/7) | progress=-0.009 net=0.006 yaw_rate_ratio=0.631
     lat_l: err rms=0.030 initial=0.027 final=0.026 max=0.093 closed=n/a | settle=0.000 (n=7/7) | progress=0.008 net=0.001 yaw_rate_ratio=0.396
      diag: err rms=0.056 initial=0.028 final=0.071 max=0.121 closed=n/a | settle=0.000 (n=6/7) | progress=0.047 net=0.004 yaw_rate_ratio=0.273
      back: err rms=0.089 initial=0.067 final=0.097 max=0.154 closed=n/a | settle=2.650 (n=6/6) | progress=-0.002 net=0.015 yaw_rate_ratio=0.366
  turn_l90: err rms=0.759 initial=1.473 final=0.050 max=1.476 closed=0.966 | settle=8.390 (n=6/6) | progress=0.161 net=0.119 yaw_rate_ratio=0.623
  turn_r90: err rms=0.778 initial=1.532 final=0.069 max=1.535 closed=0.956 | settle=8.490 (n=6/6) | progress=0.168 net=0.124 yaw_rate_ratio=0.628
  move_turn: err rms=1.207 initial=1.502 final=0.980 max=1.506 closed=0.358 | settle=n/a (n=0/6) | progress=0.068 net=0.068 yaw_rate_ratio=0.393

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
