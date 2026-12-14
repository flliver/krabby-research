```
=== crab-hex gait eval ===
scenario   : s81shake__omni  (Isaac-Crab-Hex-Omni-Student-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 48  unscored: 1
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.5820215660408983  p25=0.46632309020764584  p75=0.6711768804515028
tippy_tap_fraction median=0.47767275097783574
slip_ratio         median=0.24880433123831008
tracking_ratio     median=0.9935986845601137  (achieved/commanded vx, walking holds; n=48)
schedule_completion_rate=1.0
terminations={'schedule_complete': 48}
facing_error_rms   median=0.033221467217760293  (rad, whole episode; n=48)

by hold:
     stand: cmd 0.00 -> achieved 0.004 m/s | tripod median=0.7430421295437954 (n=46)
       fwd: cmd 0.25 -> achieved 0.255 m/s | tripod median=0.5382213436128614 (n=42)
     lat_l: cmd 0.22 -> achieved 0.215 m/s | tripod median=0.5230959379683883 (n=30)
      back: cmd 0.22 -> achieved 0.219 m/s | tripod median=0.5316276503391599 (n=25)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
     stand: err rms=0.015 initial=0.009 final=0.012 max=0.028 closed=n/a | settle=0.000 (n=48/48) | progress=n/a net=0.002 yaw_rate_ratio=n/a
       fwd: err rms=0.026 initial=0.012 final=0.037 max=0.048 closed=n/a | settle=0.000 (n=48/48) | progress=n/a net=-0.001 yaw_rate_ratio=n/a
     lat_l: err rms=0.042 initial=0.037 final=0.020 max=0.068 closed=n/a | settle=0.000 (n=48/48) | progress=n/a net=0.014 yaw_rate_ratio=n/a
      back: err rms=0.042 initial=0.021 final=0.054 max=0.073 closed=n/a | settle=0.000 (n=48/48) | progress=-0.020 net=-0.001 yaw_rate_ratio=0.558

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
