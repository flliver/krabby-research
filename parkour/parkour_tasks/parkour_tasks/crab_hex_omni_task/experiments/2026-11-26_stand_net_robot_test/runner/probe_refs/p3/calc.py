import os, sys, math
os.environ["KRABBY_PLANT"]="A15+B_hw1124"
os.environ["KRABBY_LEG_GEOMETRY"]="hw_2026_11_24"
os.environ["KRABBY_HIP_ACTUATOR"]="yh8_500"
D="/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p3/tree/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-13_stand_height/scripts"
sys.path.insert(0,D)
import numpy as np, torch
import sh_core as C
K=C._kin()
dims=K.dims
print("HW_LEG",K.HW_LEG,"H_SETTLED",K.H_SETTLED,"H_MIN,H_MAX",C.H_MIN,C.H_MAX)
print("TH0 deg",math.degrees(K.TH0),"TK0 deg",math.degrees(K.TK0))
print("hip len min/max m",K.HIP_LEN_MIN_M,K.HIP_LEN_MAX_M,"stroke mm",(K.HIP_LEN_MAX_M-K.HIP_LEN_MIN_M)*1e3)
print("knee len min/max m",K.KNEE_LEN_MIN_M,K.KNEE_LEN_MAX_M,"stroke mm",(K.KNEE_LEN_MAX_M-K.KNEE_LEN_MIN_M)*1e3)
HC=1069.0; KC=779.0
def hip_counts_from_angle(th):
    L=float(K.hip_len(th)); return (L-K.HIP_LEN_MIN_M)/(K.HIP_LEN_MAX_M-K.HIP_LEN_MIN_M)*HC
def knee_c_from_angle(tk, th):
    L=float(K.knee_len(th,tk)); v=(L-K.KNEE_LEN_MIN_M)/(K.KNEE_LEN_MAX_M-K.KNEE_LEN_MIN_M); return v
def route(h, a_res=None, S=779.0, db=0.25):
    h=torch.tensor([h],dtype=torch.float64)
    a=torch.zeros(1,18) if a_res is None else a_res
    s,q=C.stand_action(a,h,deadband=db)
    return s[0].double().numpy(), q[0].double().numpy()
def targets(act):
    """action cols 6-17 -> per-leg dict: hip v, hip counts (sim window), knee v"""
    out=[]
    for i,leg in enumerate(K.LEGS):
        a_h=act[6+i]; a_k_pol=act[12+i]
        a_k_left=a_k_pol*K.SIDE[i]
        th,tk=K.angles_from_action(a_h,a_k_left)   # clamps rods to windows
        lh=float(K.hip_len(th)); lk=float(K.knee_len(th,tk))
        vh=(lh-K.HIP_LEN_MIN_M)/(K.HIP_LEN_MAX_M-K.HIP_LEN_MIN_M)
        vk=(lk-K.KNEE_LEN_MIN_M)/(K.KNEE_LEN_MAX_M-K.KNEE_LEN_MIN_M)
        out.append((leg,a_h,a_k_pol,vh,vk,th,tk))
    return out
print()
for h in (1.289,1.0,0.9134,0.85,0.80,0.70,0.602):
    act,q=route(h)
    print(f"h={h}: q_hip={q[6]:.4f} q_knee_left={q[12]:.4f} ; q18 hips {np.round(q[6:12],4)} knees {np.round(q[12:18],4)}")
    rows=targets(act)
    for leg,a_h,a_k,vh,vk,th,tk in rows:
        hc=vh*HC
        # firmware clamp [8,1059]
        hcl=min(max(vh*HC,8.0),1059.0)
        kc={S:(1-vk)*S for S in (765,779,801)}
        # knee target = -S+v*S clamped to x in [-S+8,-25] => c in [25,S-8]
        kcl={S:min(max((1-vk)*S,25.0),S-8.0) for S in (765,779,801)}
        print(f"  {leg}: hip a={a_h:+.4f} v={vh:.4f} cnt={hc:7.1f} (fw-clamped {hcl:7.1f}) ang={math.degrees(th):7.2f}deg | knee a_pol={a_k:+.4f} v={vk:.4f} c(S=765/779/801)=" + "/".join(f"{kc[S]:.0f}" for S in (765,779,801)) + f" tk={math.degrees(tk):.2f}deg interior={90-math.degrees(tk):.1f}")
