import numpy as np, glob, sys
B="/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/"
for name,pat in [("T*_suite","task4/F19/lr/T4F19_sel_tstar/suite__omni/seed001/*/raw/*.npz"),("T*_field_hard","task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed*/*/raw/*.npz"),("stand_hwalkstop","phase2/lr/SH_T4F19_sh_s19/hwalkstop__omni/seed001/*/raw/*.npz")]:
    fs=sorted(glob.glob(B+pat))
    W=[];VZ=[];WXY=[]
    for f in fs:
        z=np.load(f); w=z['root_ang_vel_b']; v=z['root_lin_vel_b']; q=z['root_quat_w']
        W.append(np.linalg.norm(w,axis=1)); WXY.append(np.linalg.norm(w[:,:2],axis=1))
        # world vertical velocity via finite diff of root z
        rz=z['root_pos_w'][:,2]; VZ.append(np.diff(rz)/0.02)
    W=np.concatenate(W);WXY=np.concatenate(WXY);VZ=np.concatenate(VZ)
    print(name,len(fs),"|w| deg/s p50 %.1f p99 %.1f max %.1f"%tuple(np.degrees([np.quantile(W,.5),np.quantile(W,.99),W.max()])),
          "| roll/pitch rate deg/s p99 %.1f max %.1f"%tuple(np.degrees([np.quantile(WXY,.99),WXY.max()])),
          "| vz m/s p0.1 %.3f min %.3f p99.9 %.3f"%(np.quantile(VZ,.001),VZ.min(),np.quantile(VZ,.999)))
