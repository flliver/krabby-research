```
=== crab-hex gait eval ===
scenario   : s81shake__omni  (Isaac-Crab-Hex-Omni-Student-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 16  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.5953841273015861  p25=0.5190215967556715  p75=0.6667085309204174
tippy_tap_fraction median=0.4957627118644068
slip_ratio         median=0.24924667796484992
tracking_ratio     median=0.9926909009067333  (achieved/commanded vx, walking holds; n=16)
schedule_completion_rate=1.0
terminations={'schedule_complete': 16}
facing_error_rms   median=0.037802319946383375  (rad, whole episode; n=16)

by hold:
     stand: cmd 0.00 -> achieved 0.005 m/s | tripod median=0.7727691354183308 (n=16)
       fwd: cmd 0.25 -> achieved 0.255 m/s | tripod median=0.5700478236808308 (n=14)
     lat_l: cmd 0.22 -> achieved 0.220 m/s | tripod median=0.3730500628782631 (n=10)
      back: cmd 0.22 -> achieved 0.216 m/s | tripod median=0.5491386680251931 (n=4)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
     stand: err rms=0.014 initial=0.010 final=0.020 max=0.029 closed=n/a | settle=0.000 (n=16/16) | progress=n/a net=0.002 yaw_rate_ratio=n/a
       fwd: err rms=0.030 initial=0.020 final=0.023 max=0.048 closed=n/a | settle=0.000 (n=16/16) | progress=n/a net=-0.003 yaw_rate_ratio=n/a
     lat_l: err rms=0.038 initial=0.024 final=0.037 max=0.065 closed=n/a | settle=0.000 (n=16/16) | progress=n/a net=0.010 yaw_rate_ratio=n/a
      back: err rms=0.055 initial=0.037 final=0.070 max=0.085 closed=n/a | settle=0.000 (n=16/16) | progress=n/a net=0.005 yaw_rate_ratio=n/a

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
