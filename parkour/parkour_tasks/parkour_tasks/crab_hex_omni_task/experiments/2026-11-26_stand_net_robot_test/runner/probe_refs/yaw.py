src=open("/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/robot_test/audit/scratch/p1/run3.py").read().split("mu,x=forward(neutral(),0.9134)")[0]
exec(src)
mu,_=forward(neutral(),0.9134); report("base",mu)
def yawfix(y):
    o=neutral(); f=o[0,:89].clone(); f[17:29:2]=y; o[0,:89]=f
    hist=f.clone(); hist[6:8]=0; o[0,259:1149]=hist.repeat(10); return o
for y in (-0.3,-0.1,0.1,0.3):
    mu,_=forward(yawfix(y),0.9134); report(f"FIXED yaw only {y}",mu)
# reproduce contaminated
mu,_=forward(neutral(yaw=0.3),0.9134); report("contaminated yaw 0.3",mu)
# what neutral(yaw) wrote
o=neutral(yaw=0.3); print("nonzero cols 17-40:",[i for i in range(17,41) if o[0,i]!=0])
# priv latent sensitivity
for c,v in ((210,0.0),(210,2.0),):
    o=neutral(); o[0,c]=v; mu,_=forward(o,0.9134); report(f"col{c}={v}",mu)
o=neutral(); o[0,211:259]=0; mu,_=forward(o,0.9134); report("cols211-258=0",mu)
o=neutral(); o[0,211:259]=1; mu,_=forward(o,0.9134); report("cols211-258=1",mu)
o=neutral(); o[0,206:259]=0; mu,_=forward(o,0.9134); report("cols206-258=0",mu)
for hv in (0.80,0.85,0.9134):
    pass
