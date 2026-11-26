import os,sys,json
src=open("/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1/run1.py").read().split("a100,mu100,x100,ck100=run(")[0]
exec(src)
mu=torch.load(S+"/m1500_out.pt")["mu1500"]
br=SH.rh_label(obs,h,check=False).branch
allhold=eff&~rest&(br==0).all(1)
for tag,mk in (("all-HOLD eff rows",allhold),("all-HOLD & h_lim==0.9134",allhold&(h==0.9134))):
    for nm,sl in (("hips",slice(6,12)),("knees",slice(12,18)),("cams",slice(0,6))):
        v=mu[mk][:,sl].abs().flatten()
        print(tag,nm,"n",mk.sum().item(),"frac>=0.25",round((v>=0.25).double().mean().item(),4),"p50",round(v.quantile(.5).item(),4),"p95",round(v.quantile(.95).item(),4),"max",round(v.max().item(),4))
# how many stand_eff rows by branch composition
print("eff rows by n_hold legs:",torch.bincount((br[eff]==0).sum(1),minlength=7).tolist())
