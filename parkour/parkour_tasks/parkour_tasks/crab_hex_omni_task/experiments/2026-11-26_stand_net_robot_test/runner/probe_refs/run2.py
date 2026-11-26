import os,sys,json
exec(open("/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1/run1.py").read().split("a100,mu100,x100,ck100=run(")[0])
o=torch.load(S+"/m1500_out.pt"); m=torch.load(S+"/m100_out.pt")
mu=o["mu1500"]; a1500=o["a1500"]; a100=m["a100"]
q=lambda v:[round(x,4) for x in torch.quantile(v.flatten().double(),torch.tensor([0,0.05,0.5,0.95,1.0],dtype=torch.float64)).tolist()]
def grp(name,cols,rows=None,scale=1.0):
    v=obs[:,cols] if rows is None else obs[rows][:,cols]
    print(f"{name:42s} min,p5,p50,p95,max =",q(v/scale))
print("n rows",obs.shape[0],"stand_eff",eff.sum().item(),"stand_slot",cap['stand_slot'].sum().item(),"restoring",rest.sum().item())
for tag,rows in (("ALL 1024 rows",torch.ones_like(eff)),("stand_eff rows (570)",eff),("eff&~restoring (512)",eff&~rest)):
    print("=====",tag)
    r=rows
    f=lambda name,cols,sc=1.0: print(f"{name:46s}",q(obs[r][:,cols]/sc))
    f("hip-yaw pos delta (cols 17+2i) rad",[17+2*i for i in range(6)])
    f("hip-yaw vel*0.05 (cols 41+2i)",[41+2*i for i in range(6)])
    f("cam pos delta (cols 18+2i) rad",[18+2*i for i in range(6)])
    f("cam vel*0.05 (cols 42+2i)",[42+2*i for i in range(6)])
    f("hip-pitch pos delta (29..34) rad",list(range(29,35)))
    f("hip-pitch vel*0.05 (53..58)",list(range(53,59)))
    f("knee pos delta (35..40) rad",list(range(35,41)))
    f("knee vel*0.05 (59..64)",list(range(59,65)))
    f("heights 108 cols (89:197)",list(range(89,197)))
    print(f"{'  heights per-row mean +0.3 (=h_meas proxy)':46s}",q(obs[r][:,89:197].mean(1)+0.3))
    print(f"{'  heights per-row std':46s}",q(obs[r][:,89:197].std(1)))
    print(f"{'  h_lim':46s}",q(h[r].float()))
    f("lin vel xy*2 (13:15)",[13,14])
    f("priv_explicit lin vel*2 xyz (197:200)",[197,198,199])
    f("priv_explicit zeros (200:206)",list(range(200,206)))
    f("mass col 206",[206])
    f("com cols 207:210",[207,208,209])
    f("friction col 210",[210])
    f("tile flag env_idx(not flat) col 11",[11])
    f("tile flag invert(on flat) col 12",[12])
    f("roll,pitch cols 3,4 rad",[3,4])
    f("ang vel*0.25 cols 0:3",[0,1,2])
    f("cmd slots 5..10",list(range(5,11)))
    f("clock cols 15,16",[15,16])
    f("last action 65:83 (raw obs)",list(range(65,83)))
    f("proxy 83:89 (raw obs)",list(range(83,89)))
# heights vs h_lim relation
hm=obs[:,89:197].mean(1)+0.3
print("corr(h_lim, heights-mean+0.3) eff rows:",torch.corrcoef(torch.stack([h[eff].float(),hm[eff]]))[0,1].item(), "mean |diff|",(h[eff].float()-hm[eff]).abs().mean().item(), "max",(h[eff].float()-hm[eff]).abs().max().item())
print("lin vel dup check cols 13:15 vs 197:199 max abs diff",(obs[:,13:15]-obs[:,197:199]).abs().max().item())
print("heights clipped at +-1 count",(obs[:,89:197].abs()>=0.9999).sum().item())
# history frames: replicated?
hist=obs[:,259:259+89*10].reshape(-1,10,89)
cur=obs[:,:89]
print("history frame equal to each other (episode start replication) rows:",(hist[:,0:1]==hist).all(dim=(1,2)).sum().item())
print("last history frame == current obs_buf (excl masks) rows:",((hist[:,-1]-cur).abs().max(1).values<1e-6).sum().item())
# are the current obs mask columns raw? 
print("raw last-action cols nonzero rows (eff):",((obs[eff][:,65:83]!=0).any(1)).sum().item(),"/",eff.sum().item())
# h_lim bins
print("h_lim==H_SETTLED rows:",(h[eff]==0.9134).sum().item(),"/",eff.sum().item(),"near(|d|<0.02):",((h[eff]-0.9134).abs()<0.02).sum().item())
bins=[0.6,0.8,0.9,0.93,1.0,1.1,1.3]
for lo,hi in zip(bins[:-1],bins[1:]):
    mk=eff&(h>=lo)&(h<hi)
    if mk.sum()==0: continue
    hk=mu[mk][:,6:18].abs()
    print(f"h_lim [{lo},{hi}) n={mk.sum().item():3d}  frac hip/knee elems >=0.25: {(hk>=0.25).double().mean().item():.3f}  rows any>=0.25: {(hk>=0.25).any(1).double().mean().item():.3f}  p95 {hk.quantile(0.95).item():.3f} max {hk.max().item():.3f}; cam frac>=0.25 {(mu[mk][:,:6].abs()>=0.25).double().mean().item():.3f}")
mk=eff&((h-0.9134).abs()<1e-9)
print("exact atom rows",mk.sum().item(),"hip/knee frac>=0.25",(mu[mk][:,6:18].abs()>=0.25).double().mean().item())
# R_h label comparison
lab=SH.rh_label(obs,h,check=False)
L=lab.label; br=lab.branch
print("branch counts all rows (per leg-row) hold,wait,lift,home,seat:",torch.bincount(br[eff].flatten().long(),minlength=5).tolist())
for b,nm in enumerate(("hold","wait","lift","home","seat")):
    mk=(br==b)&eff[:,None]
    if mk.sum()==0: continue
    hip=mu[:,6:12][mk].abs(); kn=mu[:,12:18][mk].abs(); cam=mu[:,0:6][mk].abs()
    print(f"branch {nm}: n={mk.sum().item()} |mu| hip frac>=0.25 {(hip>=0.25).double().mean().item():.3f} p50 {hip.median().item():.3f}  cam frac>=.25 {(cam>=0.25).double().mean().item():.3f}  label hip |.| mean {L[:,6:12][mk].abs().mean().item():.3f}")
# eff rows where no leg is in lift/home branch
nolift=eff&~((br==2)|(br==3)).any(1)
print("eff rows with no LIFT/HOME leg:",nolift.sum().item(),"hip/knee rows any>=0.25:",(mu[nolift][:,6:18].abs()>=0.25).any(1).double().mean().item(),"elem frac",(mu[nolift][:,6:18].abs()>=0.25).double().mean().item())
# diff analysis of control
d=(a100-cap["actions_trainer"]).abs()
print("control diff per column group max: cam",d[:,:6].max().item(),"hip",d[:,6:12].max().item(),"knee",d[:,12:].max().item())
print("control diff eff rows by column max:",[round(x,7) for x in d[eff].max(0).values.tolist()])
print("control diff eff rows all elems quantiles",q(d[eff]))
print("control diff non-eff (S1) rows quantiles",q(d[~eff]))
print("deadband flips: any element where stored==exact-qzero-residual mismatch? count diff>1e-3:",(d>1e-3).sum().item())
