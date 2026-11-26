import glob,collections,sys,pickle
sys.path.insert(0,'.')
from load import *
import numpy as np
allf={}
for f in sorted(glob.glob(T+'*.gz')):
    fr,tx,cal=frames(f)
    allf[os.path.basename(f)]=(fr,tx)
pickle.dump(allf,open('all.pkl','wb'))
# rest: EN=0 & pwm=0
rest=collections.defaultdict(list); drv=collections.defaultdict(list)
for k,(fr,tx) in allf.items():
    for (t,j,pos,pot,cur,eL,eR,pL,pR,ed,cn) in fr:
        if eL==0 and pL==0 and pR==0: rest[j].append(cur)
for j in sorted(rest):
    a=np.array(rest[j]); print('REST',j,len(a),'min',a.min(),'p50',np.median(a),'p99',np.percentile(a,99),'max',a.max(),'frac>=1',np.mean(a>=1).round(3), 'hist',np.bincount(a)[:8].tolist())
