import json,sys,collections
import numpy as np
R=json.load(open(sys.argv[1]))
for r in R:
    F=r['fall_details']
    if not F: continue
    rs=collections.Counter(f['reason'] for f in F)
    roll=np.array([abs(f['final_roll_deg']) for f in F]); pitch=np.array([abs(f['final_pitch_deg']) for f in F])
    axis=collections.Counter('pitch' if p>=rr else 'roll' for p,rr in zip(pitch,roll))
    hip=np.array([f['max_hip_contact_N_last3s'] for f in F])
    def q(k): 
        a=np.array([f['min_clear_last3s'][k] for f in F]); return f"min {a.min():.3f} p50 {np.median(a):.3f} max {a.max():.3f}"
    re=np.array([f['final_rootz_rel'] for f in F])
    T=np.array([f['T'] for f in F])
    print(f"## {r['group']}: n_fall={len(F)}/{r['episodes']} reasons={dict(rs)} dominant_axis={dict(axis)} maxtilt_end p50={np.median(np.maximum(roll,pitch)):.1f} hipF>500 in last3s={int((hip>500).sum())} hipF>0={int((hip>0).sum())} fall_step p50={int(np.median(T))}")
    print(f"   final root z rel: min {re.min():.3f} p50 {np.median(re):.3f}")
    for k in ['belly_centre_-0.159','belly_lowest_corner','belly_edge_under_mid_hip(y=+-0.55)','end_face_lower_edge_x=+-0.356_y=0','plate_bottom_mid_hip(z=-0.326)','plate_bottom_any_hip(z=-0.326)','femur_pivot_bracket_mid(y=+-0.673,z=-0.271)']:
        print(f"   minclear last3s {k:45s} {q(k)}")
