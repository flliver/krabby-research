```
=== crab-hex gait eval ===
scenario   : field_hard__omni  (Isaac-Crab-Hex-Omni-Student-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 100  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.6500433608095728  p25=0.6132834259062279  p75=0.6797069417399291
tippy_tap_fraction median=0.43088657237193073
slip_ratio         median=0.28352729938248
tracking_ratio     median=0.8762600424398639  (achieved/commanded vx, walking holds; n=100)
schedule_completion_rate=0.9
terminations={'schedule_complete': 90, 'fall': 10}
facing_error_rms   median=0.6030393181478775  (rad, whole episode; n=100)

by hold:
     stand: cmd 0.00 -> achieved 0.004 m/s | tripod median=0.7888858440755033 (n=100)
       fwd: cmd 0.25 -> achieved 0.239 m/s | tripod median=0.5719007272180766 (n=100)
     lat_l: cmd 0.22 -> achieved 0.215 m/s | tripod median=0.6069676886895405 (n=100)
      diag: cmd 0.25 -> achieved 0.230 m/s | tripod median=0.5705712647838443 (n=100)
      back: cmd 0.22 -> achieved 0.206 m/s | tripod median=0.6239829195356416 (n=95)
  turn_l90: cmd 0.00 -> achieved -0.007 m/s | tripod median=0.7403437092326794 (n=91)
  turn_r90: cmd 0.00 -> achieved 0.010 m/s | tripod median=0.7563806589913665 (n=90)
  move_turn: cmd 0.22 -> achieved 0.151 m/s | tripod median=0.5805951953975339 (n=90)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
     stand: err rms=0.020 initial=0.007 final=0.022 max=0.046 closed=n/a | settle=0.000 (n=100/100) | progress=n/a net=-0.000 yaw_rate_ratio=n/a
       fwd: err rms=0.060 initial=0.022 final=0.080 max=0.122 closed=n/a | settle=0.000 (n=91/100) | progress=-0.003 net=0.008 yaw_rate_ratio=0.421
     lat_l: err rms=0.049 initial=0.079 final=0.028 max=0.106 closed=0.746 | settle=0.000 (n=99/100) | progress=0.004 net=0.007 yaw_rate_ratio=0.536
      diag: err rms=0.056 initial=0.027 final=0.058 max=0.108 closed=0.002 | settle=0.000 (n=82/100) | progress=-0.002 net=0.003 yaw_rate_ratio=0.432
      back: err rms=0.070 initial=0.052 final=0.074 max=0.135 closed=0.741 | settle=0.000 (n=88/95) | progress=-0.000 net=0.012 yaw_rate_ratio=0.418
  turn_l90: err rms=0.773 initial=1.498 final=0.026 max=1.502 closed=0.983 | settle=8.150 (n=90/91) | progress=0.166 net=0.124 yaw_rate_ratio=0.643
  turn_r90: err rms=0.786 initial=1.557 final=0.042 max=1.561 closed=0.973 | settle=8.470 (n=90/90) | progress=0.167 net=0.126 yaw_rate_ratio=0.640
  move_turn: err rms=1.205 initial=1.533 final=0.927 max=1.540 closed=0.387 | settle=n/a (n=0/90) | progress=0.073 net=0.074 yaw_rate_ratio=0.416

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
