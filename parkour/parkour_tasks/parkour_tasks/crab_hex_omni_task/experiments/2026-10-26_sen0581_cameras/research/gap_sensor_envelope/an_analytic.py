import json
R=json.load(open('sweep_analytic.json'))
side=[c for c in R if R[c][next(iter(R[c]))]['score'][0] is not None and c.startswith(('F1','F2','F3','F4'))]
cfgs=list(R['F3_y550'].keys())
base='70x60|0.15|1.5|radial'
print("cfg | side ranking (name:nmin/score/best orient)")
for k in cfgs:
    rk=sorted(side,key=lambda c:tuple(R[c][k]['score']),reverse=True)
    print(k)
    print('   ', ' > '.join(f"{c}:{R[c][k]['score'][0]}/{R[c][k]['score'][1]:.3f}@{R[c][k]['best'][0]},{R[c][k]['best'][1]},{'P' if R[c][k]['best'][2] else 'L'}" for c in rk))
print()
for c in R:
  if c.startswith('F5') or c.startswith('F6'):
    print(c, {k:(R[c][k]['score'],R[c][k]['best']) for k in cfgs if '|0.15|' in k and '70x60' in k})
