import json, math, csv
C=json.load(open('compose_grid.json'))
A=json.load(open('sweep_analytic.json'))
FOV={"70x60":(70,60),"66.6sq":(66.6,66.6)}
rows=[]
for key,res in C.items():
    cn,orient,fv=key.split('|')
    for k,o in res.items():
        H,sn,near,far,md,grid=k.split('|')
        pl=o['per_leg']
        side=cn.startswith(('F1','F2','F3','F4'))
        tl=[l for l in pl if 'left' in l] if side else list(pl)
        r=dict(cand=cn,orient=orient,fov=fv,H=float(H),scen=sn,near=float(near),far=float(far),model=md,grid=int(grid),
               ground=o['ground'],leg=o['leg'],leg_near_inv=o['leg_near_invalid'],body=o['body'],far_wasted=o['far_wasted'],
               ground_near_inv=o['ground_near_invalid'],mixed=o['mixed_edge_px_frac'],leg_any=o['leg_any_px_frac'],leg_clean=o['leg_clean_px_frac'],
               pad50_min=min(pl[l]['pad_px50'] for l in tl) if tl else None, pad50_mean=round(sum(pl[l]['pad_px50'] for l in tl)/len(tl),1) if tl else None,
               padeq_min=min(pl[l]['pad_px_eq'] for l in tl) if tl else None,
               tib50_min=min(pl[l]['tiblow_px50'] for l in tl) if tl else None,
               tibcols_min=min(pl[l]['tiblow_cols_max'] for l in tl) if tl else None,
               feet_pad_visible=sum(pl[l]['pad_px50']>0 for l in tl) if tl else None)
        rows.append(r)
with open('compose_grid_long.csv','w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows),'rows')
