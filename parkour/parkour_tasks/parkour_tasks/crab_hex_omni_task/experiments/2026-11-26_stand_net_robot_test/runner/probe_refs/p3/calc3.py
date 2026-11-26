exec(open("calc.py").read().split("print()\nfor h in")[0])
import math
def hip_cnt(h,dres=0.0):
    act,q=route(h); act=act.copy(); act[6]+=dres
    t=targets(act)[0]; return t[3]*HC
# h at posture=560, and at posture+0.25 residual =560
from scipy.optimize import brentq
f=lambda h: hip_cnt(h)-560.0
print("h where posture hip = 560:", brentq(f,0.9134,1.0))
g=lambda h: hip_cnt(h,0.25)-560.0
print("h where posture+0.25resid = 560:", brentq(g,0.7,0.9134))
print("hip count at 0.9134 with +0.25:",hip_cnt(0.9134,0.25), " +0.5:",hip_cnt(0.9134,0.5)," +1:",hip_cnt(0.9134,1.0))
print("hip count at 0.80 with +1:",hip_cnt(0.80,1.0))
# ramp slope
hs=np.linspace(0.80,0.9134,200); cs=np.array([hip_cnt(h) for h in hs])
sl=np.max(np.abs(np.diff(cs)/np.diff(hs)))
print("max |dcount/dh| counts/m",sl,"x0.08 m/s =",sl*0.08,"counts/s ; hip cap 15.5 mm/s *5.27336 =",15.5*5.27336)
print("avg count change 0.9134->0.80:",cs[-1]-cs[0], "time at 0.08 m/s",(0.9134-0.8)/0.08)
# knee
def knee_v(h):
    act,q=route(h); return targets(act)[0][4]
for h in (0.9134,0.80,0.602,1.289):
    v=knee_v(h); csim=(1-v)*779
    print("h",h,"knee v_sim",round(v,4),"c_sim",round(csim,1),"| option A (send v_sim): c_fw(S=765/785/801)=",[round((1-v)*S,1) for S in (765,785,801)],
          "| option B v'=1-c_sim/S:",[round(1-csim/S,4) for S in (765,785,801)])
    hv=hip_cnt(h)/1069
    print("   hip v",round(hv,4),"T target counts (long)(v*1069)=",int(hv*1069))
# toe rise for hip lift
for h in (0.9134,0.80):
    for hl,kl in ((-0.25,0.0),(-0.5,0.0),(-0.5,0.5),(-0.25,0.25)):
        print("toe rise h",h,"hip",hl,"knee_left",kl,"->",round(float(K.relift_toe_rise(h,knee_lift=kl,hip_lift=hl))*1000,1),"mm")
# hip deg / rod per -0.25
print("hip joint angle change for residual 0.25 = 0.25*0.25 rad =",math.degrees(0.0625),"deg")
# knee T with firmware truncation at neutral for S options
for S in (765,785,801):
    print("S",S,"knee target c at v=0.5 trunc:", S-int(0.5*S) )
