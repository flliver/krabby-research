import numpy as np, json, glob, collections
D="/home/nickmagus/krabby/krabby-research/parkour/logs/videos/sh_table/2026-10-23_18-59-15_full/"
for s in (1,2):
    z=np.load(D+f"stats_stand_net_s{s}_traces.npz")
    cells=z['cells']; low=z['all_lowest_z']; bf=z['all_body_force']; hf=z['all_hip_force']; ct=z['all_cos_tilt']; rz=z['all_root_z']
    fr=z['floor_reference_z']; tt=z['table_top_world_z']; sl=z['spawn_lowest_z']
    print(f"seed {s}: steps {low.shape[0]} envs {low.shape[1]}")
    for c in sorted(set(cells)):
        m=cells==c
        L=low[:,m]-fr[m]; B=bf[:,m]; H=hf[:,m]; T=np.degrees(np.arccos(np.clip(ct[:,m],-1,1)))
        rel_spawn=(sl[m]-fr[m])
        print(f"  {c:28s} n={m.sum():3d} spawn_lowest_above_floor p50={np.median(rel_spawn):.3f} min_lowest_above_floor={np.nanmin(L):.3f} "
              f"body_force>1N envs={int((B>1).any(0).sum())} (after 1s: {int((B[50:]>1).any(0).sum())}) hip>500 envs={int((H>500).any(0).sum())} tilt>28.6 envs={int((T>28.6).any(0).sum())} tilt>90 envs={int((T>90).any(0).sum())} table_top_above_floor={np.nanmedian(tt[m]-fr[m]) if np.isfinite(tt[m]).any() else 'n/a'}")
