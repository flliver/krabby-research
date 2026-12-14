```
=== crab-hex gait eval ===
scenario   : hwalkstop__omni  (Isaac-Crab-Hex-Omni-Walk-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 100  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.2789427356574239  p25=0.2549183465580648  p75=0.31476532403744834
tippy_tap_fraction median=0.4973563647470051
slip_ratio         median=0.37040935521777174
tracking_ratio     median=0.9385089373523139  (achieved/commanded vx, walking holds; n=100)
schedule_completion_rate=1.0
terminations={'schedule_complete': 100}
facing_error_rms   median=0.039547709852774546  (rad, whole episode; n=100)

by hold:
       fwd: cmd 0.25 -> achieved 0.191 m/s | tripod median=0.37318049308687073 (n=100)
     stand: cmd 0.00 -> achieved -0.001 m/s | tripod median=0.029077189900385696 (n=79)
     lat_l: cmd 0.20 -> achieved 0.220 m/s | tripod median=0.6903248594530742 (n=100)
      back: cmd 0.20 -> achieved 0.171 m/s | tripod median=0.5498779757785033 (n=100)
     lat_r: cmd 0.20 -> achieved 0.207 m/s | tripod median=0.722502600098748 (n=100)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
       fwd: err rms=0.047 initial=0.034 final=0.026 max=0.093 closed=n/a | settle=0.000 (n=100/100) | progress=-0.000 net=0.004 yaw_rate_ratio=0.406
     stand: err rms=0.033 initial=0.021 final=0.033 max=0.045 closed=n/a | settle=0.000 (n=100/100) | progress=n/a net=-0.000 yaw_rate_ratio=n/a
     lat_l: err rms=0.025 initial=0.037 final=0.016 max=0.051 closed=0.934 | settle=0.000 (n=100/100) | progress=0.057 net=0.004 yaw_rate_ratio=0.272
      back: err rms=0.028 initial=0.018 final=0.020 max=0.066 closed=n/a | settle=0.000 (n=100/100) | progress=n/a net=0.002 yaw_rate_ratio=n/a
     lat_r: err rms=0.036 initial=0.033 final=0.044 max=0.066 closed=n/a | settle=0.000 (n=100/100) | progress=n/a net=-0.000 yaw_rate_ratio=n/a

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
