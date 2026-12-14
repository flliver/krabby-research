import json, math
A=json.load(open('sweep_analytic.json')); C=json.load(open('compose_grid.json'))
side=["F1_top","F1_mid","F1_bot","F2_y500","F2_y550","F3_y550","F3_y590","F4b_drop_inboard","F4a_under_pivot"]
print("=== A1 feet in range (n target feet at H .72/1.09/1.35) at the ORIGINAL best orientation, per config")
cfgs=[k for k in A['F3_y550'] if '|0.15|' in k]
print("cand | "+" | ".join(cfgs))
for c in side:
    out=[]
    for k in cfgs:
        rows=A[c][k]['baseline_orient_rows'] or A[c][k]['rows']
        out.append("/".join(str(r['n_target_feet']) for r in rows))
    print(c,"|"," | ".join(out))
print("\n(near 0.20 identical for feet? check)", all(A[c][k.replace('|0.15|','|0.2|')]['baseline_orient_rows']==A[c][k]['baseline_orient_rows'] for c in side if A[c][next(iter(A[c]))]['baseline_orient_rows'] for k in cfgs))
print("\n=== A2 analytic edge-on 1-in leg width (px) at the toe depth (planar z), min..max over 3 feet; f: 100px 70x60 fx71.4/fy86.6, 66.6sq f76.1; 50x50 = half")
fx={"70x60":(50/math.tan(math.radians(35)),50/math.tan(math.radians(30))),"66.6sq":(50/math.tan(math.radians(33.3)),)*2}
print({k:[round(x,1) for x in v] for k,v in fx.items()})
for c in side[:8]:
    for H_i,H in enumerate((0.72,1.09,1.35)):
        rows=A[c]['70x60|0.15|2.5|planar']['baseline_orient_rows']
        zs=list(rows[H_i]['toe_depth'].values())
        rr=A[c]['70x60|0.15|2.5|radial']['baseline_orient_rows'][H_i]['toe_depth'].values()
        lo,hi=min(zs),max(zs)
        s=f"{c} H{H}: toe radial {min(rr):.2f}-{max(rr):.2f} m, planar {lo:.2f}-{hi:.2f} m;"
        for g in (100,50):
            k=g/100
            s+=f" {g}px: fx {0.0254*fx['70x60'][0]*k/hi:.2f}-{0.0254*fx['70x60'][0]*k/lo:.2f} fy {0.0254*fx['70x60'][1]*k/hi:.2f}-{0.0254*fx['70x60'][1]*k/lo:.2f} f66 {0.0254*fx['66.6sq'][0]*k/hi:.2f}-{0.0254*fx['66.6sq'][0]*k/lo:.2f};"
            s+=f" pad(6cm) lin {0.06*fx['70x60'][0]*k/hi:.1f}-{0.06*fx['70x60'][1]*k/lo:.1f};"
        print(s)
print("\n=== A3 per-foot pad px at 100 (yaw0, 70x60, near .15, far 2.5 radial) for side-face cams")
for key in C:
    cn,o,fv=key.split('|')
    if fv!='70x60' or cn not in side: continue
    for H in (0.72,1.09,1.35):
        pl=C[key][f"{H}|all_yaw0|0.15|2.5|radial|100"]['per_leg']
        print(cn,o,H,{l:(v['pad_px50'],v['pad_px_any'],v['tiblow_px50']) for l,v in pl.items()})
