"""Looser tibia rule from OCCT: count a failing point as visible when its first hit is the own tibia / footpad at any depth."""
import json, sys
import numpy as np
from pathlib import Path
R = Path(sys.argv[1])
meta = json.load(open(R / 'meta.json')); man = json.load(open(R / 'manifest.json')); cams = json.load(open(R / 'cams.json'))
sh = meta['shapes']; N = sh['N']
OT = np.memmap(R / 'OCCT.i8', dtype=np.int8, mode='r', shape=(N,) + tuple(sh['OCCT']))
walk = np.nonzero(np.array([r['group'] in ('tstar', 'c28000') for r in man]))[0]
idx = {c['name']: i for i, c in enumerate(cams)}
TAGS = ("FL", "FR", "ML", "MR", "RL", "RR")
for t, p in ((10, 60),):
    for fid in ('S1', 'H159', 'H184', 'H209', 'H234', 'B640', 'B610', 'B580', 'S2'):
        strict, loose = [], []
        for side, tags in (('hwright', ('FR', 'MR', 'RR')), ('hwleft', ('FL', 'ML', 'RL'))):
            ci = idx[f"{fid}|{side}|t{t}|p{p}|70x60"]
            A = np.asarray(OT[:, ci, :])[walk]
            s_, l_ = [], []
            for tg in tags:
                l = TAGS.index(tg)
                code = A[:, l * 7:(l + 1) * 7]
                tib, pad = 1 + 4 * l + 2, 1 + 4 * l + 3
                s_.append((code == -2).mean())
                l_.append(((code == -2) | (code == tib) | (code == pad)).mean())
            strict.append(s_); loose.append(l_)
        st = np.mean(strict, 0); lo = np.mean(loose, 0)
        print(fid, 'strict(-2 share) F/M/R', np.round(st * 100, 1), 'mean %.1f' % (st.mean() * 100),
              '| loose F/M/R', np.round(lo * 100, 1), 'mean %.1f' % (lo.mean() * 100))
