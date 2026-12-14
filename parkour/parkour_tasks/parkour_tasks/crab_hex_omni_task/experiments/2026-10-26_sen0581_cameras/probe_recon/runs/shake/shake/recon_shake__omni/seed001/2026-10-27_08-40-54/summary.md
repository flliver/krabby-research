```
=== crab-hex gait eval ===
scenario   : recon_shake__omni  (Isaac-Crab-Hex-Omni-Student-Play-v0)
checkpoint : /home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
episodes   : 8  unscored: 0
terrain    : raycast_mesh
cmd override max deviation: 0.000e+00

tripod_score      median=0.6096888157286602  p25=0.5217024253135357  p75=0.688629242657792
tippy_tap_fraction median=0.4962686567164179
slip_ratio         median=0.2219440865222499
tracking_ratio     median=0.9791569326648505  (achieved/commanded vx, walking holds; n=8)
schedule_completion_rate=1.0
terminations={'schedule_complete': 8}
facing_error_rms   median=0.025374529493113217  (rad, whole episode; n=8)

by hold:
     stand: cmd 0.00 -> achieved 0.006 m/s | tripod median=0.5310777903975998 (n=6)
       fwd: cmd 0.25 -> achieved 0.249 m/s | tripod median=0.7163576983668618 (n=8)
     lat_l: cmd 0.22 -> achieved 0.219 m/s | tripod median=0.6511469189942772 (n=8)
      back: cmd 0.22 -> achieved 0.207 m/s | tripod median=0.584192986530845 (n=7)

facing by hold (whole hold; err rad, settle s, yaw rad/s: progress = wz*sign(wz_cmd), net = net rotation toward the target; closed = fraction of the initial error closed, n/a when there was none; ratio is wobble-sensitive):
     stand: err rms=0.013 initial=0.007 final=0.023 max=0.031 closed=n/a | settle=0.000 (n=8/8) | progress=n/a net=0.010 yaw_rate_ratio=n/a
       fwd: err rms=0.031 initial=0.023 final=0.022 max=0.060 closed=n/a | settle=0.000 (n=8/8) | progress=n/a net=0.005 yaw_rate_ratio=n/a
     lat_l: err rms=0.031 initial=0.023 final=0.018 max=0.056 closed=n/a | settle=0.000 (n=8/8) | progress=n/a net=0.009 yaw_rate_ratio=n/a
      back: err rms=0.026 initial=0.018 final=0.041 max=0.055 closed=n/a | settle=0.000 (n=8/8) | progress=n/a net=0.006 yaw_rate_ratio=n/a

[WARN] num_prop=75 but observation width is 1149; train and play share this slicing so it is self-consistent, but the 'scan' slice is not the height scan.
```
