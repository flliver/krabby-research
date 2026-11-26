# Read-only probe: model_1500 residual when the joints lag the posture map during a height ramp.
P1="/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1"
src=open(P1+"/run3.py").read().split("mu,x=forward(neutral(),0.9134)")[0]
exec(src)
def frame_at(h_lim, hip_rad, knee_left_rad, prev_q_h):
    o=neutral(1)
    qp=SH.q18(torch.tensor([prev_q_h],dtype=torch.float64),dtype=torch.float32)[0]
    f=o[0,:89].clone()
    side=torch.tensor([1.,-1.,1.,-1.,1.,-1.])
    f[29:35]=hip_rad; f[35:41]=side*knee_left_rad
    f[65:83]=qp
    o[0,:89]=f; o[0,89:197]=h_lim-0.3   # heights assume body at h_lim (synthesised flat floor)
    o[0,259:1149]=f.clone().repeat(10)
    return o
def q_lr(hv):
    qq=SH.q18(torch.tensor([hv],dtype=torch.float64),dtype=torch.float32)[0]
    return 0.25*qq[6].item(), 0.25*qq[12].item()   # hip rad, knee-left rad
print("q(0.9134)",q_lr(0.9134),"q(0.80)",q_lr(0.80),"q(0.85)",q_lr(0.85))
# Ramp DOWN 0.9134 -> 0.80 : target at h_lim, joints lag a fraction f of the way back toward the start posture
for h_lim in (0.85,0.80):
    th,tk=q_lr(h_lim); sh,sk=q_lr(0.9134)
    for fr in (0.0,0.25,0.5,0.75,1.0):
        hip=th+fr*(sh-th); kn=tk+fr*(sk-tk)
        mu,_=forward(frame_at(h_lim,hip,kn,h_lim),h_lim)
        m=mu[0]; print(f"DOWN h_lim {h_lim} lag frac {fr:.2f} (hip off {hip-th:+.3f} rad, knee off {kn-tk:+.3f}) hip mu {[round(v,3) for v in m[6:12].tolist()]} knee mu max {m[12:18].abs().max().item():.3f}")
# Ramp UP 0.80 -> 0.9134
for h_lim in (0.85,0.9134):
    th,tk=q_lr(h_lim); sh,sk=q_lr(0.80)
    for fr in (0.0,0.25,0.5,0.75,1.0):
        hip=th+fr*(sh-th); kn=tk+fr*(sk-tk)
        mu,_=forward(frame_at(h_lim,hip,kn,h_lim),h_lim)
        m=mu[0]; print(f"UP   h_lim {h_lim} lag frac {fr:.2f} (hip off {hip-th:+.3f} rad, knee off {kn-tk:+.3f}) hip mu {[round(v,3) for v in m[6:12].tolist()]} knee mu max {m[12:18].abs().max().item():.3f}")
# hips only lag (knees track), DOWN at 0.80
th,tk=q_lr(0.80)
for off in (0.05,0.1,0.15,0.2):
    mu,_=forward(frame_at(0.80,th+off,tk,0.80),0.80); m=mu[0]
    print(f"hips only +{off} rad at h_lim 0.80: hip mu {[round(v,3) for v in m[6:12].tolist()]}")
