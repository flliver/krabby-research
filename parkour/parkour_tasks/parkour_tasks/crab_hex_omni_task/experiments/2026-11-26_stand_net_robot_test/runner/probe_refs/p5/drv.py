import pickle,collections,numpy as np
allf=pickle.load(open('all.pkl','rb'))
# per joint series per file
res=collections.defaultdict(list)   # (joint,kind,pwmbin,state)-> cur
for k,(fr,tx) in allf.items():
    byj=collections.defaultdict(list)
    for r in fr: byj[r[1]].append(r)
    for j,rows in byj.items():
        if j not in ('FLHL','FLKL','FRHL','FRKL'): continue
        n=len(rows)
        for i in range(4,n-1):
            t,_,pos,pot,cur,eL,eR,pL,pR,ed,cn=rows[i]
            if eL!=1: continue
            pwm=pR-pL
            if abs(pwm)<20: continue
            # sustained: same pwm in previous 4 frames
            if any((rows[i-m][8]-rows[i-m][7])!=pwm for m in range(1,5)): continue
            v=abs(ed-rows[i-4][9])  # edges per 4 frames (~0.2s)
            state='run' if v>=12 else ('slow' if v>=3 else 'stall')
            res[(j,'ext' if pwm>0 else 'ret',abs(pwm),state)].append(cur)
rows=[]
for key in sorted(res):
    a=np.array(res[key])
    if len(a)>=8: rows.append((key,len(a),a.min(),np.percentile(a,25),np.median(a),np.percentile(a,75),a.max()))
for r in rows: print(r[0],'n=%d min=%d q1=%.0f med=%.0f q3=%.0f max=%d'%r[1:])
