exec(open("calc.py").read().split("print()\nfor h in")[0])
import math
print("--- independent chain check: dims.hw_* vs sh_kin")
for c in (0,102.9,258.3,396.9,534.5,628.6,902.5,1069):
    print("hip count",c,"hw_hip_deg",round(dims.hw_hip_deg(c),3))
for c in (0,189,307,342,389,461,740,779):
    print("knee count",c,"hw_knee_interior_deg",round(dims.hw_knee_interior_deg(c),3))
print("sim-derived: hip a=0 ->",math.degrees(K.TH0),"; knee default interior",90-math.degrees(K.TK0))
print("hw_hip_deg(534.5)=",dims.hw_hip_deg(534.5)," hw_hip_deg(534)=",dims.hw_hip_deg(534.0))
# roundtrip: for each h, count from sh_kin hip_len -> hw_hip_deg  vs th
print("--- roundtrip sh_kin count -> dims.hw angle")
for h in (1.289,0.9134,0.80,0.602):
    act,q=route(h)
    for leg,a_h,a_k,vh,vk,th,tk in targets(act)[:2]:
        hc=vh*HC; kc=(1-vk)*KC
        print(h,leg,"hip th",round(math.degrees(th),3),"vs hw",round(dims.hw_hip_deg(hc),3)," | knee interior sim",round(90-math.degrees(tk),3),"vs hw",round(dims.hw_knee_interior_deg(kc),3))
print("--- counts per action unit and deadband width")
for h in (0.9134,0.85,0.80,0.602,1.0,1.289):
    act0,q=route(h)
    base={ (t[0]):t for t in targets(act0)}
    row=[]
    for da in (-1,-0.5,-0.25,+0.25,+0.5,+1):
        act=act0.copy(); act[6:18]=act0[6:18]+da   # same delta on hips & policy knee of left leg only matters for FL
        # FL only
        r=targets(act)[0]; b=base["FL"]
        row.append((da, round((r[3]-b[3])*HC,1), round(-(r[4]-b[4])*KC,1)))
    print(h,"FL hip dcounts, knee dc(S=779) for residual delta(da, dhip_counts, dknee_c):",row)
# FL knee: policy a_k delta also sign: left leg SIDE=+1. for right-knee check
act0,q=route(0.9134)
for i,leg in enumerate(K.LEGS):
    act=act0.copy(); act[12+i]+=0.25
    t=targets(act)[i]; print(leg,"knee policy +0.25 -> v",round(t[4],4),"dc(S=779)",round(-(t[4]-0.5)*779,1),"tk deg",round(math.degrees(t[6]),2))
# hip +-0.25 for all
for sgn in (-0.25,0.25):
    act=act0.copy(); act[6:12]+=sgn
    t=targets(act)[0]; print("hip",sgn,"v",round(t[3],4),"count",round(t[3]*HC,1),"ang deg",round(math.degrees(t[5]),2),"d_rod_mm",round((float(K.hip_len(t[5]))-float(K.hip_len(K.TH0)))*1e3,2))
# deadband width in counts, per-unit slope at neutral
eps=1e-4
a=np.zeros(18); 
def cnt_hip(ah): 
    th,tk=K.angles_from_action(ah,0.0); return (float(K.hip_len(th))-K.HIP_LEN_MIN_M)/(K.HIP_LEN_MAX_M-K.HIP_LEN_MIN_M)*HC
def cnt_knee(ak):
    th,tk=K.angles_from_action(0.0,ak); v=(float(K.knee_len(th,tk))-K.KNEE_LEN_MIN_M)/(K.KNEE_LEN_MAX_M-K.KNEE_LEN_MIN_M); return (1-v)*KC
print("neutral slope hip counts/unit",(cnt_hip(eps)-cnt_hip(-eps))/(2*eps),"knee counts/unit (S=779, + = more fold = fewer c)",(cnt_knee(eps)-cnt_knee(-eps))/(2*eps))
print("hip rod mm per count",1/5.27336,"knee",1/5.33)
# limits
import json
print(json.dumps(K.action_limits(),indent=1))
# height at which hip target = 560 counts
from scipy.optimize import brentq
