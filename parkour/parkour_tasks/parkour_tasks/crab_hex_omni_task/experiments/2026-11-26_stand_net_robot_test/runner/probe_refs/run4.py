import os,sys,json
src=open("/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1/run3.py").read().split("mu,x=forward(neutral(),0.9134)")[0]
exec(src)
br=SH.rh_label(obs,h,check=False).branch
allhold=eff&~rest&(br==0).all(1)&(obs[:,18:30:2].abs().max(1).values<0.1)
hm=obs[:,89:197].mean(1)+0.3
q18=SH.q18(h,dtype=torch.float32)
ok=allhold&((hm-h.float()).abs()<0.02)
print("rows hold & h_meas~h_lim",ok.sum().item())
import numpy as np
for nm,sl_o,sl_a in (("hip",slice(29,35),slice(6,12)),("knee",slice(35,41),slice(12,18))):
    y=obs[ok][:,sl_o].numpy().flatten(); xx=(0.25*q18[ok][:,sl_a]).numpy().flatten()
    A=np.polyfit(xx,y,1); print(nm,"obs = %.3f*0.25*q + %.4f"%(A[0],A[1]),"resid std",np.std(y-np.polyval(A,xx)), "corr",np.corrcoef(xx,y)[0,1])
# synthetic neutral at other heights: joint pos = 0.25*q18 (+ fitted slope 1)
def neutral_h(hv, n=1):
    o=neutral(n)
    qq=SH.q18(torch.tensor([hv],dtype=torch.float64),dtype=torch.float32)[0]
    f=o[0,:89].clone()
    f[29:35]=0.25*qq[6:12]; f[35:41]=0.25*qq[12:18]
    f[65:83]=qq   # previous applied action = q(h)
    o[0,:89]=f; o[0,89:197]=hv-0.3
    o[0,259:1149]=f.clone().repeat(10)
    return o
for hv in (0.9134,0.85,0.80,0.75,0.70,0.65,1.0,1.1,1.2):
    o=neutral_h(hv); mu,_=forward(o,hv)
    report(f"synthetic neutral at h_cmd={hv} (joints 0.25*q(h), heights h-0.3)",mu)
