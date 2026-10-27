"""tiltgeom.py re-run plus splay (15 deg outer rows) and hip yaw (+-25 deg) on the plate hull."""
import numpy as np
IN=0.0254; XB,YB,HB=0.7112/2,1.2192/2,0.3175/2; PB=25.667/2*IN; PW=5*IN; T=0.0105
XH=(14-2.5)*IN  # 0.2921
def hull(splay_deg, yaw_deg):
    pts=[(sx*XB,sy*YB,sz*HB) for sx in(-1,1) for sy in(-1,1) for sz in(-1,1)]
    for xh,row in((-XH,'F'),(0,'M'),(XH,'R')):
        for sy in(-1,1):
            # plate: hinge on side face at (xh, sy*YB); extends outboard PW. Splay: F toes -x, R toes +x (plan: rotate about z).
            ang=0.0
            if row=='F': ang=-np.radians(splay_deg)
            if row=='R': ang=+np.radians(splay_deg)
            ang=sy*ang  # mirror for the other side so 'toe' points same x
            ang+=np.radians(yaw_deg)*sy
            for yo in(0,PW):
                dx=-yo*np.sin(ang); dy=yo*np.cos(ang)*sy
                for sz in(-1,1): pts.append((xh+dx, sy*YB+dy, sz*PB))
    return np.array(pts)
def R(r,p):
    cr,sr,cp,sp=np.cos(r),np.sin(r),np.cos(p),np.sin(p)
    return np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])@np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
def clr(H,r,p,pts):
    M=R(np.radians(r),np.radians(p)); return ((np.array(pts)@M.T)[:,2]-(H@M.T)[:,2].min()).min()
cams={"belly_centre":[(0,0,-HB-T)],"side_face_low":[(0.146,s*(YB+T),-0.13) for s in(-1,1)],
      "end_face_low":[(XB+T,0,-0.13)],"hang_z-0.30":[(0,s*0.673,-0.30) for s in(-1,1)],"hang_pivot_z-0.2413":[(0,s*0.673,-0.2413) for s in(-1,1)]}
for splay,yaw in((0,0),(15,0),(15,-25),(15,25)):
    H=hull(splay,yaw); print(f"splay {splay} hipyaw {yaw}: plate x-extent {H[8:,0].min():.3f}..{H[8:,0].max():.3f}")
    for k,v in cams.items():
        lvl=clr(H,0,0,v)
        pm=min(min(clr(H,0,s*a,v) for s in(-1,1)) for a in range(0,91)); rm=min(min(clr(H,s*a,0,v) for s in(-1,1)) for a in range(0,91))
        comb=min(clr(H,r,p,v) for r in range(-90,91,5) for p in range(-90,91,5))
        fp=next((a for a in range(0,91) if min(clr(H,0,s*a,v) for s in(-1,1))<0.02),None)
        print(f"   {k:20s} level {lvl:.3f} pitchmin {pm:.3f} rollmin {rm:.3f} combmin {comb:.3f} first<0.02 pitch {fp}")
print("FEMUR_PIVOT_Z_M", -(12.5/2+3.25)*IN, "plate depth below belly", PB-HB)
