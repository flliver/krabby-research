```
=== crab-hex gait eval ===
scenario   : field_hard__omni  (Isaac-Crab-Hex-Omni-Student-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 100  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.6546243038837223  p25=0.6225271971170809  p75=0.6807840759589859
tippy_tap_fraction median=0.42785843046939653
slip_ratio         median=0.2743407732707812
tracking_ratio     median=0.8862155994949428  (achieved/commanded vx, walking holds; n=100)
schedule_completion_rate=0.91
terminations={'schedule_complete': 91, 'fall': 9}
facing_error_rms   median=0.5999997926454042  (rad, whole episode; n=100)

by hold:
     stand: cmd 0.00 -> achieved 0.004 m/s | tripod median=0.791236463496799 (n=100)
       fwd: cmd 0.25 -> achieved 0.241 m/s | tripod median=0.5845558636643513 (n=100)
     lat_l: cmd 0.22 -> achieved 0.218 m/s | tripod median=0.604796840420554 (n=100)
      diag: cmd 0.25 -> achieved 0.229 m/s | tripod median=0.5516591911388202 (n=98)
      back: cmd 0.22 -> achieved 0.210 m/s | tripod median=0.6419028814892914 (n=95)
  turn_l90: cmd 0.00 -> achieved -0.007 m/s | tripod median=0.7478574538507623 (n=93)
  turn_r90: cmd 0.00 -> achieved 0.009 m/s | tripod median=0.752917826037031 (n=91)
  move_turn: cmd 0.22 -> achieved 0.150 m/s | tripod median=0.5771073383154508 (n=91)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
     stand: err rms=0.019 initial=0.008 final=0.016 max=0.045 closed=n/a | settle=0.000 (n=100/100) | progress=n/a net=0.001 yaw_rate_ratio=n/a
       fwd: err rms=0.058 initial=0.016 final=0.060 max=0.116 closed=n/a | settle=0.000 (n=95/100) | progress=0.000 net=0.007 yaw_rate_ratio=0.435
     lat_l: err rms=0.047 initial=0.058 final=0.027 max=0.096 closed=0.518 | settle=0.000 (n=100/100) | progress=0.002 net=0.005 yaw_rate_ratio=0.486
      diag: err rms=0.051 initial=0.028 final=0.056 max=0.105 closed=n/a | settle=0.000 (n=84/100) | progress=-0.002 net=0.004 yaw_rate_ratio=0.407
      back: err rms=0.065 initial=0.053 final=0.082 max=0.138 closed=0.610 | settle=0.000 (n=84/96) | progress=0.000 net=0.011 yaw_rate_ratio=0.499
  turn_l90: err rms=0.764 initial=1.491 final=0.024 max=1.496 closed=0.984 | settle=8.040 (n=91/93) | progress=0.165 net=0.124 yaw_rate_ratio=0.630
  turn_r90: err rms=0.794 initial=1.563 final=0.047 max=1.566 closed=0.969 | settle=8.440 (n=90/91) | progress=0.170 net=0.127 yaw_rate_ratio=0.640
  move_turn: err rms=1.209 initial=1.529 final=0.934 max=1.536 closed=0.399 | settle=n/a (n=0/91) | progress=0.075 net=0.076 yaw_rate_ratio=0.416

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
