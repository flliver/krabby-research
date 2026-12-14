```
=== crab-hex gait eval ===
scenario   : hraise__omni  (Isaac-Crab-Hex-Omni-Walk-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 100  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.13785398274383537  p25=0.12714016324759686  p75=0.14658495505623081
tippy_tap_fraction median=0.6952882483370288
slip_ratio         median=0.5986069633354726
tracking_ratio     median=0.7229228000092247  (achieved/commanded vx, walking holds; n=100)
schedule_completion_rate=1.0
terminations={'schedule_complete': 100}
facing_error_rms   median=0.03868081443105648  (rad, whole episode; n=100)

by hold:
       fwd: cmd 0.25 -> achieved 0.250 m/s | tripod median=0.6373556714186746 (n=100)
     stand: cmd 0.00 -> achieved -0.000 m/s | tripod median=0.0 (n=98)
     lat_l: cmd 0.20 -> achieved 0.106 m/s | tripod median=0.3443020447171597 (n=100)
      back: cmd 0.20 -> achieved 0.129 m/s | tripod median=0.3814496128198623 (n=100)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
       fwd: err rms=0.038 initial=0.042 final=0.028 max=0.085 closed=n/a | settle=0.000 (n=99/100) | progress=-0.003 net=0.007 yaw_rate_ratio=0.689
     stand: err rms=0.023 initial=0.023 final=0.023 max=0.024 closed=n/a | settle=0.000 (n=100/100) | progress=n/a net=-0.000 yaw_rate_ratio=n/a
     lat_l: err rms=0.039 initial=0.042 final=0.023 max=0.054 closed=0.892 | settle=0.000 (n=100/100) | progress=0.003 net=0.003 yaw_rate_ratio=0.019
      back: err rms=0.026 initial=0.023 final=0.029 max=0.056 closed=n/a | settle=0.000 (n=100/100) | progress=n/a net=0.005 yaw_rate_ratio=n/a

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
