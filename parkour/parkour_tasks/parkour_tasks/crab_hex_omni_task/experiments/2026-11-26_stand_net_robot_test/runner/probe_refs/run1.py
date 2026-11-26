import os, sys, json, importlib.util, types, copy
os.environ["KRABBY_PLANT"]="A15+B_hw1124"
if os.environ.get("P1_FULLENV","1")=="1":
    os.environ["KRABBY_LEG_GEOMETRY"]="hw_2026_11_24"; os.environ["KRABBY_HIP_ACTUATOR"]="yh8_500"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import torch, numpy as np, yaml
torch.set_num_threads(4)
S="/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1"
TREE=S+"/tree"
E=TREE+"/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-13_stand_height/scripts"
RUN="/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_height_stand1/runs"
def _load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m; spec.loader.exec_module(m); return m
sys.path.insert(0,E)
core=_load(E+"/sh_dagger_core.py","sh_dagger_core_p1")
SH=core.SH
print("H_SETTLED",SH.H_SETTLED,"H_MIN",SH.H_MIN,"H_MAX",SH.H_MAX,"HW_LEG",SH.HW_LEG)
# rsl classes
name="_rslmods"
pkg=types.ModuleType(name); pkg.__path__=[TREE+"/parkour/scripts/rsl_rl/modules"]; sys.modules[name]=pkg
import importlib
crab=importlib.import_module(name+".crab_actor_critic_with_encoder")
est_mod=importlib.import_module(name+".feature_extractors.estimator")
policy_cls,est_cls=crab.CrabHexActorCriticRMA,est_mod.DefaultEstimator
cfg=yaml.safe_load(open(RUN+"/SH_HW1124_FT_s19/params/agent.yaml"))
cap=torch.load(RUN+"/SH_HW1124_FT_smoke3/smoke_capture.pt",map_location="cpu",weights_only=False)
obs=cap["obs"].float()
p0,p1,num_prop,num_hist=core.priv_cols(cfg)
print("p0,p1,num_prop,num_hist",p0,p1,num_prop,num_hist)
def load(path):
    pol,est,ck=core.load_strict(path,policy_cls,est_cls,cfg,"cpu"); return pol,est,ck
# S1
ck1=torch.load(cap["s1"],map_location="cpu",weights_only=False)
pc=copy.deepcopy(cfg["policy"]); pc.pop("class_name",None)
s1=policy_cls(core.NUM_OBS,core.NUM_ACT,**pc); s1.load_state_dict(ck1["model_state_dict"],strict=True)
ec=copy.deepcopy(cfg["estimator"]); ec.pop("class_name",None)
s1est=est_cls(**ec); s1est.load_state_dict(ck1["estimator_state_dict"],strict=True); s1.eval(); s1est.eval()
eff=cap["stand_eff"]; rest=cap["restoring"]; h=cap["h_lim"]; db=cap["residual_deadband"]
def run(path, tag):
    pol,est,ck=load(path)
    with torch.inference_mode():
        a=core.launcher_actions(obs,eff,rest,h,s1,s1est,pol,est,p0=p0,p1=p1,num_prop=num_prop,deadband=db)
        hh=obs.clone(); hh[:,p0:p1]=s1est.inference(hh[:,:num_prop])
        x=SH.stand_net_input(hh,est,p0=p0,p1=p1,num_prop=num_prop,mask=1,h_cmd_limited=h,restoring=rest)
        mu=pol.act_inference(x,hist_encoding=True)
    return a,mu,x,ck
a100,mu100,x100,ck100=run(RUN+"/SH_HW1124_FT_smoke3/model_100.pt","m100")
gold=cap["actions_trainer"]
d=(a100-gold).abs()
print("CONTROL model_100 vs stored: bitwise",torch.equal(a100,gold),"max abs diff",d.max().item(),"rows diff>0",(d.max(1).values>0).sum().item())
print("  on stand_eff rows max",d[eff].max().item(),"non-eff rows max",d[~eff].max().item(), "n eff",eff.sum().item(),"n restoring",rest.sum().item(),"n slot",cap["stand_slot"].sum().item())
torch.save({"a100":a100,"mu100":mu100},S+"/m100_out.pt")
a1500,mu1500,x1500,ck1500=run(RUN+"/SH_HW1124_FT_s19/model_1500.pt","m1500")
torch.save({"a1500":a1500,"mu1500":mu1500,"x1500":x1500[:,:]},S+"/m1500_out.pt")
print("ckpt iter",ck1500["iter"],"infos keys",list(ck1500["infos"].keys()))
# stats
def stats(v):
    v=v.flatten().double()
    return dict(frac_ge_0p25=(v.abs()>=0.25).double().mean().item(), p50=v.abs().quantile(0.5).item(), p95=v.abs().quantile(0.95).item(), max=v.abs().max().item(), n=v.numel())
for tag,mu,rows in (("m1500 all rows",mu1500,torch.ones_like(eff)),("m1500 stand_eff rows",mu1500,eff),("m1500 eff & ~restoring",mu1500,eff&~rest),("m100 stand_eff rows",mu100,eff)):
    r=mu[rows]
    print(tag,"n rows",r.shape[0])
    for nm,sl in (("cams",slice(0,6)),("hips",slice(6,12)),("knees",slice(12,18))):
        v=r[:,sl]; 
        print("  ",nm,"raw |mu|",json.dumps({k:round(x,4) for k,x in stats(v).items()}),"| clamp(+-1) frac>=0.25", round(((v.clamp(-1,1)).abs()>=0.25).double().mean().item(),4))
    # any-leg row fractions on hips and knees
    hk=r[:,6:18].abs()
    print("   rows with any hip/knee |mu|>=0.25:",(hk>=0.25).any(1).double().mean().item(), "any hip:",(r[:,6:12].abs()>=0.25).any(1).double().mean().item(),"any knee:",(r[:,12:18].abs()>=0.25).any(1).double().mean().item())
    # per leg
    print("   per-joint frac>=0.25 hip",[round(x,3) for x in (r[:,6:12].abs()>=0.25).double().mean(0).tolist()],"knee",[round(x,3) for x in (r[:,12:18].abs()>=0.25).double().mean(0).tolist()])
    print("   cam p50/p95/max signed", r[:,0:6].median().item(), r[:,0:6].abs().quantile(0.95).item(), r[:,0:6].abs().max().item(), "mean per cam",[round(x,3) for x in r[:,0:6].mean(0).tolist()])
