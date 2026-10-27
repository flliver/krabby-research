"""Static set-down geometry: robot rigid hull (chassis box + 6 hip plates, legs IGNORED = legs folded/limp),
rotated by (roll, pitch); clearance of each camera point above the hull's lowest point (= first ground contact).
Sim body frame: x = R-row (+x) / F-row (-x), y = right(+)/left(-), z up. Lens points include the 10.5 mm sensor depth."""
import numpy as np, itertools
IN=0.0254
XB,YB,HB=0.7112/2,1.2192/2,0.3175/2
PB=25.667/2*IN  # plate half length 0.326
PW=5*IN         # plate outboard width 0.127
hull=[(sx*XB,sy*YB,sz*HB) for sx in(-1,1) for sy in(-1,1) for sz in(-1,1)]
for xh in(-0.2921,0.0,0.2921):
    for sy in(-1,1):
        for yo in(YB,YB+PW):
            for sz in(-1,1):
                hull.append((xh,sy*yo,sz*PB))
hull=np.array(hull)
T=0.0105
cams={
 "belly_centre_flush(0,0,-0.170)":[(0,0,-HB-T)],
 "belly_under_mid_hip_inboard(0,+-0.55,-0.170)":[(0,s*0.55,-HB-T) for s in(-1,1)],
 "belly_between_mid_and_Rrow_inboard(0.146,+-0.55,-0.170)":[(0.146,s*0.55,-HB-T) for s in(-1,1)],
 "side_face_low(0.146,+-0.62,-0.13)":[(0.146,s*(YB+T),-0.13) for s in(-1,1)],
 "side_face_mid(0.146,+-0.62,0)":[(0.146,s*(YB+T),0.0) for s in(-1,1)],
 "end_face_low(+0.366,0,-0.13)":[(XB+T,0,-0.13)],
 "end_face_mid(+0.366,0,0)":[(XB+T,0,0.0)],
 "hang_below_mid_femur_pivot(0,+-0.673,-0.30)":[(0,s*0.673,-0.30) for s in(-1,1)],
 "top_centre(0,0,+0.170)":[(0,0,HB+T)],
}
def R(r,p):
    cr,sr,cp,sp=np.cos(r),np.sin(r),np.cos(p),np.sin(p)
    Rx=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]]); Ry=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    return Ry@Rx
def clr(r,p,pts):
    M=R(np.radians(r),np.radians(p)); zh=(hull@M.T)[:,2].min()
    P=np.array(pts); return ((P@M.T)[:,2]-zh).min()
print("clearance (m) of the camera point above the first hull contact; legs ignored")
print(f"{'camera':58s} level  pitch10 pitch20 pitch30 roll10 roll20 roll30  worst|tilt|<=30")
for k,v in cams.items():
    row=[clr(0,0,v)]+[clr(0,a,v) for a in(10,20,30)]+[clr(a,0,v) for a in(10,20,30)]
    # worst over a grid incl. both signs
    w=min(clr(r,p,v) for r in range(-30,31,2) for p in range(-30,31,2) if (r*r+p*p)<=900)
    print(f"{k:58s} "+" ".join(f"{x:6.3f}" for x in row)+f"  {w:6.3f}")
# what is the first contact at each attitude?
for (r,p) in [(0,0),(0,10),(0,20),(0,30),(10,0),(30,0)]:
    M=R(np.radians(r),np.radians(p)); z=(hull@M.T)[:,2]; i=np.argsort(z)[:3]
    print("attitude roll",r,"pitch",p,"lowest hull pts",[tuple(np.round(hull[j],3)) for j in i])
print("\nbeyond 30 deg: pure pitch / pure roll 0..90 -> min clearance and first angle where clearance < 0.02 m")
for k,v in cams.items():
    out=[]
    for ax in ("pitch","roll"):
        cs=[(a,min(clr(0,s*a,v) if ax=="pitch" else clr(s*a,0,v) for s in(-1,1))) for a in range(0,91)]
        first=next((a for a,c in cs if c<0.02),None)
        out.append(f"{ax}: min {min(c for _,c in cs):.3f} first<0.02 at {first}")
    print(f"{k:58s} "+" | ".join(out))
