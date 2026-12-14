```
=== crab-hex gait eval ===
scenario   : hraise__omni  (Isaac-Crab-Hex-Omni-Walk-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 2  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.13712859213398162  p25=0.12319585380240865  p75=0.15106133046555462
tippy_tap_fraction median=0.660526281794577
slip_ratio         median=0.6797053833527266
tracking_ratio     median=0.7224192021260448  (achieved/commanded vx, walking holds; n=2)
schedule_completion_rate=1.0
terminations={'schedule_complete': 2}
facing_error_rms   median=0.07772148807363118  (rad, whole episode; n=2)

by hold:
       fwd: cmd 0.25 -> achieved 0.250 m/s | tripod median=0.6423662921605309 (n=2)
     stand: cmd 0.00 -> achieved -0.001 m/s | tripod median=0.0 (n=2)
     lat_l: cmd 0.20 -> achieved 0.106 m/s | tripod median=0.2612002064257307 (n=2)
      back: cmd 0.20 -> achieved 0.128 m/s | tripod median=0.4475668887902381 (n=2)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
       fwd: err rms=0.046 initial=0.069 final=0.047 max=0.095 closed=n/a | settle=0.000 (n=2/2) | progress=n/a net=0.015 yaw_rate_ratio=n/a
     stand: err rms=0.038 initial=0.038 final=0.038 max=0.039 closed=n/a | settle=0.000 (n=2/2) | progress=n/a net=-0.000 yaw_rate_ratio=n/a
     lat_l: err rms=0.087 initial=0.106 final=0.036 max=0.106 closed=n/a | settle=0.000 (n=2/2) | progress=0.003 net=0.009 yaw_rate_ratio=0.015
      back: err rms=0.039 initial=0.038 final=0.011 max=0.074 closed=n/a | settle=0.000 (n=2/2) | progress=n/a net=0.006 yaw_rate_ratio=n/a

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
