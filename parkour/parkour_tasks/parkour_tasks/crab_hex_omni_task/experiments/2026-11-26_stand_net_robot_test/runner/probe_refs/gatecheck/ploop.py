# crude model of the frozen T loop following the B5 ramp (hip retract), unloaded
import math
def sim(rate_mps=0.08, travel=137.6, dh=0.1134, brk=60, v0=55, k=0.86, ploop_kp=1.0):
    T=dh/rate_mps; dt=0.001; t=0; x=0.0; pwm=0.0; moving=False; maxlag=0; lag_end=None; stall_t=0; prog_ref=0; out=[]
    last_ramp=0
    while t<T+8:
        tgt=min(travel, travel*t/T) if T>0 else travel
        err=tgt-x
        des=0 if abs(err)<12 else max(-150,min(150,ploop_kp*err))
        if t-last_ramp>=0.010:
            last_ramp=t
            if pwm<des: pwm=min(des,pwm+5)
            elif pwm>des: pwm=max(des,pwm-5)
        p=abs(pwm) if abs(pwm)>=20 else 0
        if not moving and p>=brk: moving=True
        if moving and p>v0: v=k*(p-v0)
        else: v=0; moving = moving and p>v0
        x+=v*dt*(1 if err>0 else -1)
        if t<=T: maxlag=max(maxlag,err)
        if lag_end is None and t>=T: lag_end=err
        t+=dt
    return maxlag, lag_end, travel-x
for r in (0.08,0.04,0.02,0.01):
    print(f"ramp {r} m/s: max lag during ramp {sim(r)[0]:.0f} edges, lag at ramp end {sim(r)[1]:.0f}, final error after 8 s {sim(r)[2]:.0f}")
