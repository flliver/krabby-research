```
=== crab-hex gait eval ===
scenario   : holes__omni  (Isaac-Crab-Hex-Omni-Student-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 100  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.6312281304992259  p25=0.5792744220229891  p75=0.6773481537227859
tippy_tap_fraction median=0.4678164704882506
slip_ratio         median=0.3040373045403475
tracking_ratio     median=0.9408055789439694  (achieved/commanded vx, walking holds; n=100)
schedule_completion_rate=0.11
terminations={'fall': 89, 'schedule_complete': 11}
facing_error_rms   median=0.05494381302637086  (rad, whole episode; n=100)

by hold:
     stand: cmd 0.00 -> achieved 0.005 m/s | tripod median=0.7861147716145553 (n=100)
       fwd: cmd 0.25 -> achieved 0.244 m/s | tripod median=0.5820100041163556 (n=100)
     lat_l: cmd 0.22 -> achieved 0.214 m/s | tripod median=0.5361552763737741 (n=72)
      diag: cmd 0.25 -> achieved 0.247 m/s | tripod median=0.46809656032604186 (n=40)
      back: cmd 0.22 -> achieved 0.209 m/s | tripod median=0.6928516633094892 (n=17)
  turn_l90: cmd 0.00 -> achieved -0.007 m/s | tripod median=0.7979861517753009 (n=13)
  turn_r90: cmd 0.00 -> achieved 0.011 m/s | tripod median=0.7992439196169767 (n=12)
  move_turn: cmd 0.22 -> achieved 0.159 m/s | tripod median=0.6390446385560892 (n=11)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
     stand: err rms=0.022 initial=0.009 final=0.024 max=0.047 closed=n/a | settle=0.000 (n=100/100) | progress=n/a net=-0.001 yaw_rate_ratio=n/a
       fwd: err rms=0.059 initial=0.024 final=0.060 max=0.114 closed=n/a | settle=0.000 (n=95/100) | progress=-0.004 net=0.008 yaw_rate_ratio=0.358
     lat_l: err rms=0.056 initial=0.063 final=0.038 max=0.102 closed=0.397 | settle=0.000 (n=74/81) | progress=-0.002 net=0.004 yaw_rate_ratio=0.430
      diag: err rms=0.056 initial=0.035 final=0.063 max=0.105 closed=0.077 | settle=0.000 (n=51/58) | progress=-0.009 net=0.006 yaw_rate_ratio=0.422
      back: err rms=0.056 initial=0.058 final=0.084 max=0.111 closed=-0.066 | settle=0.000 (n=20/22) | progress=0.003 net=0.017 yaw_rate_ratio=0.505
  turn_l90: err rms=0.776 initial=1.478 final=0.029 max=1.490 closed=0.981 | settle=7.960 (n=11/15) | progress=0.170 net=0.123 yaw_rate_ratio=0.622
  turn_r90: err rms=0.803 initial=1.550 final=0.033 max=1.553 closed=0.979 | settle=8.320 (n=11/12) | progress=0.172 net=0.126 yaw_rate_ratio=0.631
  move_turn: err rms=1.218 initial=1.549 final=0.927 max=1.549 closed=0.402 | settle=n/a (n=0/11) | progress=0.076 net=0.078 yaw_rate_ratio=0.397

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
