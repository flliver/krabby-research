exec(open("calc.py").read().split("print()\nfor h in")[0])
for h in (0.91,0.9134):
    act,q=route(h); t=targets(act)
    print(h,"hip counts per leg",[round(x[3]*HC,2) for x in t],"knee v per leg",[round(x[4],4) for x in t])
print("hw_knee_interior_deg(390)=",dims.hw_knee_interior_deg(390),"hw_hip_deg(534)=",dims.hw_hip_deg(534))
# residual a_net sign check through stand_action with deadband: r=-0.2499, -0.25, +0.25, 0.2499
for r in (-0.2499,-0.25,0.2499,0.25):
    a=torch.zeros(1,18); a[0,6:12]=r
    s,q=C.stand_action(a,torch.tensor([0.9134],dtype=torch.float64),deadband=0.25)
    t=targets(s[0].double().numpy())[0]
    print("resid",r,"-> routed hip a",float(s[0,6]),"count",round(t[3]*1069,1))
# mixed lifting leg: hip -0.5, knee left +0.5 (policy: FL +0.5, FR -0.5)
a=torch.zeros(1,18); a[0,6]=-0.5; a[0,12]=0.5; a[0,7]=-0.5; a[0,13]=-0.5
s,q=C.stand_action(a,torch.tensor([0.9134],dtype=torch.float64),deadband=0.25)
t=targets(s[0].double().numpy())
print("R lift FL: hip",round(t[0][3]*1069,1),"knee c",round((1-t[0][4])*779,1),"| FR(policy knee -0.5):",round(t[1][3]*1069,1),round((1-t[1][4])*779,1))
