import os,sys,json
exec(open("/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1/run1.py").read().split("a100,mu100,x100,ck100=run(")[0])
pol,est,ck=load(RUN+"/SH_HW1124_FT_s19/model_1500.pt")
pol100,est100,_=load(RUN+"/SH_HW1124_FT_smoke3/model_100.pt")
med=obs[eff&~rest].median(0).values
def forward(o,hl,pol=pol,est=est):
    n=o.shape[0]
    h=torch.full((n,),float(hl),dtype=torch.float64) if not torch.is_tensor(hl) else hl
    with torch.inference_mode():
        hh=o.clone(); hh[:,p0:p1]=s1est.inference(hh[:,:num_prop])
        x=SH.stand_net_input(hh,est,p0=p0,p1=p1,num_prop=num_prop,mask=1,h_cmd_limited=h,restoring=torch.zeros(n,dtype=torch.bool))
        return pol.act_inference(x,hist_encoding=True), x
def neutral(n=1, heights=0.6134, mass=None, flat=(0.,1.), yaw=0.0, cam=0.0, vel=0.0, rp=(0.,0.), angv=0.0, tilt=None):
    o=torch.zeros(1,1149)
    o[0,206:259]=med[206:259]
    if mass is not None: o[0,206]=mass
    f=torch.zeros(89)
    f[3:5]=torch.tensor(rp); f[0:3]=angv
    f[11]=flat[0]; f[12]=flat[1]
    f[13:15]=vel
    f[17:41:2]=yaw        # hip yaw pos delta (cols 17+2i)
    f[18:30:2]=cam        # cam pos delta
    f[83:89]=0.5
    o[0,:89]=f
    o[0,89:197]=heights
    o[0,197:200]=torch.cat([torch.as_tensor([vel,vel],dtype=torch.float32).flatten()[:2],torch.zeros(1)]) if vel else 0
    hist=f.clone(); hist[6:8]=0
    o[0,259:1149]=hist.repeat(10)
    return o.repeat(n,1)
def report(tag,mu):
    mu=mu[0] if mu.dim()==2 else mu
    hk=mu[6:18]
    print(f"{tag:58s} hip/knee max|mu| {hk.abs().max().item():.4f} (>=0.25? {bool((hk.abs()>=0.25).any())})  hip max {mu[6:12].abs().max().item():.4f} knee max {mu[12:18].abs().max().item():.4f} cam max {mu[:6].abs().max().item():.4f} cams {[round(x,3) for x in mu[:6].tolist()]}")
mu,x=forward(neutral(),0.9134); report("NEUTRAL base (flat flags 0/1, mass 88.47, heights 0.6134)",mu)
print("   hips",[round(v,4) for v in mu[0,6:12].tolist()],"knees",[round(v,4) for v in mu[0,12:18].tolist()])
print("   col15 value",x[0,15].item(), "x clone masked cols 65:89 sample",x[0,65:70].tolist(),x[0,83:89].tolist())
mu100n,_=forward(neutral(),0.9134,pol100,est100); report("  (model_100 same neutral)",mu100n)
for hv in (0.30,0.55,0.6134,0.65,0.70,0.9,1.0):
    mu,_=forward(neutral(heights=hv),0.9134); report(f"heights all = {hv}",mu)
mu,_=forward(neutral(heights=0.0),0.9134); 
for m in (0.0,1.0,60.0,88.47,100.0,159.0):
    mu,_=forward(neutral(mass=m),0.9134); report(f"mass col = {m}",mu)
for fl in ((1.,0.),(0.,0.),(1.,1.)):
    mu,_=forward(neutral(flat=fl),0.9134); report(f"tile flags (11,12) = {fl}",mu)
for v in (0.2,0.9):
    mu,_=forward(neutral(vel=v),0.9134); report(f"lin vel cols 13:15,197:199 = ({v},{v})",mu)
for rp in ((0.05,0.0),(0.0,0.05),(0.1,0.1),(-0.1,0.1)):
    mu,_=forward(neutral(rp=rp),0.9134); report(f"roll,pitch = {rp}",mu)
for y in (-0.3,-0.1,0.1,0.3):
    mu,_=forward(neutral(yaw=y),0.9134); report(f"all hip-yaw pos delta = {y}",mu)
for c in (-0.1,0.1,0.3,-0.3):
    mu,_=forward(neutral(cam=c),0.9134); report(f"all cam pos delta = {c}",mu)
# random: empirical yaw/cam/roll/pitch noise from the stand rows
g=torch.Generator().manual_seed(0)
n=2000
o=neutral(n)
rows=torch.nonzero(eff&~rest).flatten()
pick=rows[torch.randint(len(rows),(n,),generator=g)]
# sample yaw angles per leg from real distribution
for j in range(6):
    o[:,17+2*j]=obs[pick,17+2*j]
for k in range(10):
    o[:,259+89*k+17:259+89*k+30:2]=o[:,17:30:2]
mu,_=forward(o,0.9134)
hk=mu[:,6:18].abs()
print("RANDOM real hip-yaw (n=2000) frac elems>=0.25",(hk>=0.25).double().mean().item(),"rows any",(hk>=0.25).any(1).double().mean().item(),"max",hk.max().item())
# real near-neutral rows subset
br=SH.rh_label(obs,h,check=False).branch
allhold=eff&~rest&(br==0).all(1)
print("real rows all 6 legs HOLD:",allhold.sum().item())
for tag,mk in (("all HOLD",allhold),("all HOLD & h_lim==0.9134",allhold&(h==0.9134)),("all HOLD & cams<0.1 & |roll,pitch|<0.03 & |vel|<0.1",allhold&(obs[:,18:30:2].abs().max(1).values<0.1)&(obs[:,3:5].abs().max(1).values<0.03))):
    if mk.sum()==0: continue
    hk=mu1500=torch.load(S+"/m1500_out.pt")["mu1500"][mk][:,6:18].abs()
    print(f"  {tag}: n={mk.sum().item()} elems>=0.25 {(hk>=0.25).double().mean().item():.4f} rows any {(hk>=0.25).any(1).double().mean().item():.4f} p95 {hk.quantile(.95).item():.3f} max {hk.max().item():.3f}")
mu1500=torch.load(S+"/m1500_out.pt")["mu1500"]
nl=eff&~((br==2)|(br==3)).any(1)
idx=torch.nonzero(nl&(mu1500[:,6:18].abs()>=0.25).any(1)).flatten()
print("rows (no lift/home leg) with an exit:",idx.tolist())
for i in idx.tolist():
    print("  row",i,"h_lim",round(h[i].item(),3),"branches",br[i].tolist(),"mu hips",[round(v,2) for v in mu1500[i,6:12].tolist()],"cams obs",[round(v,2) for v in obs[i,18:30:2].tolist()],"hip-pitch obs",[round(v,2) for v in obs[i,29:35].tolist()],"restoring",bool(rest[i]),"roll,pitch",[round(v,3) for v in obs[i,3:5].tolist()])
