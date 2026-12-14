import glob, json, os, sys, collections
import numpy as np
BASE = "/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan"
GROUPS = {
    "T*_suite": "task4/F19/lr/T4F19_sel_tstar/suite__omni/seed*/*",
    "T*_side22": "task4/F19/lr/T4F19_sel_tstar/side22_25lr__omni/seed*/*",
    "T*_field_light": "task4/F19/lr/T4F19_sel_tstar/field_light__omni/seed*/*",
    "T*_ring_obst": "task4/F19/lr/T4F19_sel_tstar/ring_obst__omni/seed*/*",
    "T*_field_hard": "task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed*/*",
    "T*_field_turn": "task4/F19/lr/T4F19_sel_tstar/field_turn__omni/seed*/*",
    "T*_payload180_suite": "task4/F19/lr/T4F19_p3b_L180/suite__omni/seed*/*",
    "T*_payload180_field_light": "task4/F19/lr/T4F19_p3b_L180/field_light__omni/seed*/*",
    "T*_payload135_suite": "task4/F19/lr/T4F19_p3b_L135/suite__omni/seed*/*",
    "T*_payload135_field_light": "task4/F19/lr/T4F19_p3b_L135/field_light__omni/seed*/*",
    "student_c28000_suite": "task4/F19/lr/T4F19_sel_c28000/suite__omni/seed*/*",
    "student_c28000_field_light": "task4/F19/lr/T4F19_sel_c28000/field_light__omni/seed*/*",
    "student_c28000_field_hard": "task4/F19/lr/T4F19_sel_c28000/field_hard__omni/seed*/*",
    "student_c28000_ring_obst": "task4/F19/lr/T4F19_sel_c28000/ring_obst__omni/seed*/*",
    "stand_hwalkstop": "phase2/lr/SH_T4F19_sh_s19/hwalkstop__omni/seed*/*",
    "stand_hraise": "phase2/lr/SH_T4F19_sh_s19/hraise__omni/seed*/*",
    "SHz_field_hard": "phase2/lr/SH_T4F19_sh_s19z/field_hard__omni/seed*/*",
    "SHz_walkstop": "phase2/lr/SH_T4F19_sh_s19z/walkstop__omni/seed*/*",
}
HB=0.3175/2; PB=-25.667/2*0.0254
def rot_row2(q):
    w,x,y,z=q[:,0],q[:,1],q[:,2],q[:,3]
    return np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1)
tot_falls=0
for g,pat in GROUPS.items():
    dirs=sorted(d for d in glob.glob(os.path.join(BASE,pat)) if os.path.isdir(os.path.join(d,"raw")))
    if not dirs: print("NO DIRS",g); continue
    n=0;nf=0;axes=collections.Counter();tilts=[];hipF=[];endz=[]
    bmin=9;bq=[];pmin=9;pq=[]; ntr=0; ntrf=0
    for d in dirs:
        meta=json.load(open(os.path.join(d,"run_meta.json")))
        tr=meta.get("termination_reason")
        if isinstance(tr,str) and tr.startswith("["): tr=eval(tr)
        if isinstance(tr,list): ntr+=len(tr); ntrf+=sum(1 for t in tr if t=="fall")
        names=meta["leg_link_names"]; hip=[i for i,nm in enumerate(names) if nm.endswith("_Hip")]
        for f in glob.glob(os.path.join(d,"raw","episode_*.npz")):
            z=np.load(f); rp=z["root_pos_w"].astype(float); q=z["root_quat_w"].astype(float); tz=z["terrain_z"].astype(float)
            T=rp.shape[0]
            if T==0: continue
            n+=1
            gz=np.median(tz,1); r2=rot_row2(q)
            belly=rp[:,2]+r2[:,2]*(-HB)-gz
            plates=np.min([rp[:,2]+r2@np.array([x,sy*0.70,PB]) for x in(-0.292,0,0.292) for sy in(-1,1)],0)-gz
            bq.append(belly); pq.append(plates)
            if z["crab_failure"].any():
                nf+=1
                # true tilt: angle of body z axis vs world up = acos(r2[:,2])
                tilt=np.degrees(np.arccos(np.clip(r2[-1,2],-1,1))); tilts.append(tilt)
                w,x,y,zz=q[-1]
                roll=abs(np.arctan2(2*(w*x+y*zz),1-2*(x*x+y*y))); pitch=abs(np.arcsin(np.clip(2*(w*y-zz*x),-1,1)))
                axes["pitch" if pitch>=roll else "roll"]+=1
                lcf=z["leg_contact_force"]; hipF.append(float(lcf[max(0,T-150):,hip].max()))
                endz.append(float(rp[-1,2]-gz[-1]))
    tot_falls+=nf
    b=np.concatenate(bq); p=np.concatenate(pq)
    s=f"{g}: eps {n} falls {nf} axes {dict(axes)} tr_list_n={ntr} tr_list_falls={ntrf} | belly min {b.min():.3f} p0.1 {np.quantile(b,.001):.3f} p50 {np.median(b):.3f} | plate min {p.min():.3f} p0.1 {np.quantile(p,.001):.3f} p50 {np.median(p):.3f}"
    if nf: s+=f" | endtilt p50 {np.median(tilts):.1f} range {min(tilts):.1f}-{max(tilts):.1f} hipF_last3s max {max(hipF):.1f} endz min {min(endz):.3f}"
    print(s,flush=True)
print("total falls",tot_falls)
