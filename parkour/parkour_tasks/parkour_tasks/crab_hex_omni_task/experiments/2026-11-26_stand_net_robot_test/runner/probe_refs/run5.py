import os,sys,json
src=open("/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1/run3.py").read().split("mu,x=forward(neutral(),0.9134)")[0]
exec(src)
def with_pose(dh,dk,n=1):
    o=neutral(n)
    f=o[:,:89].clone()
    f[:,29:35]+=dh; f[:,35:41]+=dk
    o[:,:89]=f; o[:,259:1149]=f.repeat(1,10)
    return o
for dh in (-0.1,-0.05,-0.02,0.02,0.05,0.1):
    mu,_=forward(with_pose(dh,0.0),0.9134); report(f"hip pitch all legs offset {dh:+} rad",mu)
for dk in (-0.1,-0.05,-0.02,0.02,0.05,0.1):
    mu,_=forward(with_pose(0.0,dk),0.9134); report(f"knee all legs offset {dk:+} rad",mu)
g=torch.Generator().manual_seed(1)
for sd in (0.02,0.05,0.1):
    n=2000
    dh=torch.randn(n,6,generator=g)*sd; dk=torch.randn(n,6,generator=g)*sd
    o=neutral(n); f=o[:,:89].clone(); f[:,29:35]+=dh; f[:,35:41]+=dk; o[:,:89]=f; o[:,259:1149]=f.repeat(1,10)
    mu,_=forward(o,0.9134); hk=mu[:,6:18].abs()
    print(f"per-leg random hip+knee offset sd {sd} rad (n=2000): rows any>=0.25 {(hk>=0.25).any(1).double().mean().item():.4f} elems {(hk>=0.25).double().mean().item():.5f} p95 {hk.quantile(.95).item():.3f} max {hk.max().item():.3f}")
