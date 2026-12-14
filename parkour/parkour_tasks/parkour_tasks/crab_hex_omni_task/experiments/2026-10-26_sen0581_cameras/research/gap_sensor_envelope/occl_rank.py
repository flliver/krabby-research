import json, itertools
C=json.load(open('compose_grid.json'))
BO={"F1_top":"-20,70,POR","F1_mid":"-20,70,POR","F1_bot":"-20,70,POR","F2_y500":"0,60,LAN","F2_y550":"0,60,LAN","F3_y550":"-20,60,LAN","F3_y590":"-20,60,LAN","F4b_drop_inboard":"0,60,LAN"}
scen=[(0.72,'all_yaw0'),(1.09,'all_yaw0'),(1.35,'all_yaw0'),(1.09,'mid_yaw+25'),(1.09,'mid_yaw-25'),(1.09,'rear_yaw+25_mid-25')]
def agg(cn,fv,near,far,md,grid):
    R=C[f"{cn}|{BO[cn]}|{fv}"]
    rs=[R[f"{H}|{s}|{near}|{far}|{md}|{grid}"] for H,s in scen]
    fv_=min(sum(v['pad_px50']>0 for k,v in r['per_leg'].items()) for r in rs)
    pad=min(min(v['pad_px50'] for v in r['per_leg'].values()) for r in rs)
    padvis=[min([v['pad_px50'] for v in r['per_leg'].values() if v['pad_px50']>0] or [0]) for r in rs]
    g=sum(r['ground'] for r in rs)/len(rs); l=sum(r['leg'] for r in rs)/len(rs)
    fw=max(r['far_wasted'] for r in rs); ni=max(r['leg_near_invalid']+r['ground_near_invalid'] for r in rs)
    mx=sum(r['mixed_edge_px_frac'] for r in rs)/len(rs)
    return dict(minFeetVis=fv_,minPad=pad,minPadOfVisible=min(padvis),ground=round(g,3),leg=round(l,3),maxFarW=fw,maxNearInv=round(ni,3),mixed=round(mx,3))
cfgs=[("70x60",0.15,1.5,"radial",100),("70x60",0.15,1.5,"planar",100),("70x60",0.15,2.0,"radial",100),("70x60",0.15,2.5,"radial",100),
      ("70x60",0.2,1.5,"radial",100),("66.6sq",0.15,1.5,"radial",100),("66.6sq",0.2,2.5,"planar",100),
      ("70x60",0.15,1.5,"radial",50),("70x60",0.15,2.5,"radial",50),("66.6sq",0.2,1.5,"radial",50)]
for cf in cfgs:
    rows={cn:agg(cn,*cf) for cn in BO}
    rk=sorted(rows,key=lambda c:(rows[c]['minFeetVis'],rows[c]['ground']),reverse=True)
    print("\n### cfg fov=%s near=%s far=%s %s grid=%s"%cf)
    print("rank: "+" > ".join(rk))
    for c in rk: print("  ",c,rows[c])
