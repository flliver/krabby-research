import os,sys,json
src=open("/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1/run1.py").read().split("a100,mu100,x100,ck100=run(")[0]
exec(src)
pol,est,ck=load(RUN+"/SH_HW1124_FT_smoke3/model_100.pt")
print("ckpt keys",list(ck.keys()),"iter",ck["iter"])
import hashlib
print("estimator == S1 estimator:", all(torch.equal(ck["estimator_state_dict"][k],ck1["estimator_state_dict"][k]) for k in ck1["estimator_state_dict"]))
with torch.inference_mode():
    # stand-net-only path: NO S1 loaded, raw obs straight in
    x=SH.stand_net_input(obs,est,p0=p0,p1=p1,num_prop=num_prop,mask=1,h_cmd_limited=h,restoring=rest)
    mu=pol.act_inference(x,hist_encoding=True)
    a,_=SH.stand_action(mu.float(),h,deadband=0.25)
gold=cap["actions_trainer"]
d=(a-gold)[eff].abs()
print("S1-free stand-only path vs stored on 570 eff rows: max abs",d.max().item(),"bitwise rows",(d.max(1).values==0).sum().item(),"/570; elems exactly equal",(d==0).double().mean().item())
print("by column max",[f"{v:.1e}" for v in d.max(0).values.tolist()])
dd=(a-gold)[eff]
print("hip/knee cols max",d[:,6:].max().item(),"cam cols max",d[:,:6].max().item(), " cam |stored| max",gold[eff][:,:6].abs().max().item())
# deadband decisions agree?
res_gpu=gold[eff][:,6:18]-SH.q18(h[eff],dtype=torch.float32)[:,6:18]
zero_gpu=(res_gpu.abs()<1e-4); zero_cpu=((a[eff][:,6:18]-SH.q18(h[eff],dtype=torch.float32)[:,6:18]).abs()<1e-4)
print("deadband zero-pattern agreement CPU vs GPU on eff hip/knee elems:",(zero_gpu==zero_cpu).double().mean().item(),"frac elems zeroed by deadband",zero_cpu.double().mean().item())
# distance of |mu| to threshold: closest to 0.25 among elems
m=mu[eff][:,6:18].abs().flatten(); print("elems within 1e-4 of 0.25:",((m-0.25).abs()<1e-4).sum().item(),"closest gap",(m-0.25).abs().min().item())
# non-eff rows: these are S1 rows
print("non-eff rows",(~eff).sum().item())
# episode state heuristics: history replicated rows? all-zero joint vel
print("rows with all joint vel==0:",(obs[:,41:65].abs().max(1).values==0).sum().item())
print("rows with joint pos delta == 0 all:",(obs[:,17:41].abs().max(1).values==0).sum().item())
print("rows where history frames not all same:",1024-(((obs[:,259:259+89*10].reshape(-1,10,89)[:,0:1]==obs[:,259:259+89*10].reshape(-1,10,89)).all(dim=(1,2))).sum().item()))
# check history order: last frame close to current?
hist=obs[:,259:259+89*10].reshape(-1,10,89); cur=obs[:,:89]
print("median |cur - hist[-1]| over joint pos cols:",(cur[:,17:41]-hist[:,-1,17:41]).abs().median().item(),"vs hist[0]:",(cur[:,17:41]-hist[:,0,17:41]).abs().median().item())
print("hist frames hold raw (unmasked) last action? max |hist[:,:,65:83]|",hist[:,:,65:83].abs().max().item())
print("hist obs_buf cols 6:8 zero?",hist[:,:,6:8].abs().max().item(), "cur cols 6:8 max",cur[:,6:8].abs().max().item())
