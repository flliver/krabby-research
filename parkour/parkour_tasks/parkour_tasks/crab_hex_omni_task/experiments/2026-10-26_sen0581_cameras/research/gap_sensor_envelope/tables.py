import csv, itertools
R=list(csv.DictReader(open('compose_grid_long.csv')))
for r in R:
    for k in ('H','near','far'): r[k]=float(r[k])
    r['grid']=int(r['grid'])
BO={"F1_top":"-20,70,POR","F1_mid":"-20,70,POR","F1_bot":"-20,70,POR","F2_y500":"0,60,LAN","F2_y550":"0,60,LAN","F3_y550":"-20,60,LAN","F3_y590":"-20,60,LAN","F4b_drop_inboard":"0,60,LAN"}
def q(**kw):
    out=[r for r in R if all(r[k]==v for k,v in kw.items())]
    return out
def get(cand,orient=None,**kw):
    o=q(cand=cand,orient=orient or BO[cand],**kw); assert len(o)==1,(cand,kw,len(o)); return o[0]
def f(x):
    try: v=float(x); return f"{v:.3f}" if v<1.5 and v!=int(v) else f"{v:g}"
    except: return str(x)
def P(title, hdr, lines):
    print("\n=== "+title); print(" | ".join(hdr))
    for l in lines: print(" | ".join(f(x) for x in l))
base=dict(scen='all_yaw0',fov='70x60',near=0.15,model='radial')
# T1 far x grid x H
L=[]
for c in BO:
  for H in (0.72,1.09,1.35):
    row=[c,H]
    for far in (1.5,2.0,2.5):
        r=get(c,H=H,far=far,grid=100,**base); row+= [r['ground'],r['leg'],r['far_wasted']]
    L.append(row)
P("T1 side cands @ baseline orient, 70x60, near .15, radial, 100x100: ground/leg/far_wasted for far 1.5|2.0|2.5",["cand","H"]+[f"{m}@{fa}" for fa in (1.5,2.0,2.5) for m in ("gnd","leg","farW")],L)
L=[]
for c in BO:
  for H in (1.09,1.35):
    row=[c,H]
    for md in ('radial','planar'):
      for far in (1.5,2.0):
        b=dict(base); b['model']=md
        r=get(c,H=H,far=far,grid=100,**b); row.append(r['far_wasted'])
    L.append(row)
P("T2 far_wasted radial vs planar (100, 70x60, near .15)",["cand","H","rad1.5","rad2.0","pla1.5","pla2.0"],L)
L=[]
for c in BO:
    row=[c]
    for near in (0.15,0.2):
        for H in (0.72,1.09,1.35):
            b=dict(base); b['near']=near
            r=get(c,H=H,far=1.5,grid=100,**b); row.append(float(r['leg_near_inv'])+float(r['ground_near_inv']))
    L.append(row)
P("T3 near-invalid px fraction (100, 70x60, far 1.5 rad)",["cand"]+[f"n{n}@H{H}" for n in (0.15,0.2) for H in (0.72,1.09,1.35)],L)
L=[]
for c in BO:
  for H in (0.72,1.09,1.35):
    row=[c,H]
    for g in (100,50):
        r=get(c,H=H,far=2.5,grid=g,**base)
        row+=[r['feet_pad_visible'],r['pad50_min'],r['padeq_min'],r['tib50_min'],r['tibcols_min'],r['leg'],r['mixed']]
    L.append(row)
P("T4 binning (70x60, near .15, far 2.5 radial, yaw0): per target foot min over the 3 side feet",["cand","H"]+[f"{m}@{g}" for g in (100,50) for m in ("feetPadVis","pad50min","padEqMin","tibLow50min","tibColsMin","legFrac","mixed")],L)
L=[]
for c in BO:
    row=[c]
    for fv in ('70x60','66.6sq'):
        b=dict(base); b['fov']=fv
        r=get(c,H=1.09,far=1.5,grid=100,**b); row+=[r['ground'],r['leg'],r['far_wasted'],r['pad50_min'],r['tib50_min']]
    L.append(row)
P("T5 FOV (100, near .15, far 1.5 radial, H1.09)",["cand"]+[f"{m}@{fv}" for fv in ('70x60','66.6sq') for m in ('gnd','leg','farW','pad50min','tib50min')],L)
L=[]
ors=sorted(set((r['cand'],r['orient']) for r in R))
for c,o in ors:
  for H in (0.72,1.09,1.35):
    row=[c,o,H]
    for far in (1.5,2.5):
        r=get(c,orient=o,H=H,far=far,grid=100,**base); row+=[r['ground'],r['leg'],r['body'],r['far_wasted'],r['feet_pad_visible'],r['pad50_min']]
    L.append(row)
P("T6 all orientations (100, 70x60, near .15, radial): far 1.5 | 2.5 (feetPadVis counts target feet with >=1 pad px; end cams count all 6)",["cand","orient","H"]+[f"{m}@{fa}" for fa in (1.5,2.5) for m in ("gnd","leg","body","farW","feetVis","pad50min")],L)
L=[]
for c in BO:
  for g in (100,50):
    row=[c,g]
    for sn in ('all_yaw0','mid_yaw+25','mid_yaw-25','rear_yaw+25_mid-25'):
        r=get(c,H=1.09,far=2.5,grid=g,scen=sn,fov='70x60',near=0.15,model='radial'); row+=[r['leg'],r['feet_pad_visible'],r['pad50_min']]
    L.append(row)
P("T7 yaw scenarios H1.09 (70x60, near .15, far 2.5 rad)",["cand","grid"]+[f"{m}@{s}" for s in ('y0','mid+25','mid-25','rear+25mid-25') for m in ('leg','feetVis','pad50min')],L)
