#!/usr/bin/env python3
"""Question P(d): normal row minus its _flat (scan-ablated) twin, paired on env_index, per teacher and env seed,
plus the pooled es1+es2 numbers; and the pilot-minus-T* differences pooled over es1+es2.
Reads ../primary_episodes.json; writes ../twin_paired.json and prints a markdown table."""
import json
import math
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1]
J = json.loads((D / "primary_episodes.json").read_text())
R = J["rows"]
KEYS = ["t_end_s", "r_max", "lead_foot_r_max", "t_void_contact0_s", "fall_after_void_contact0_s",
        "speed_last1s_before_lead_rim", "speed_min_after_lead_rim", "root_beyond_far_rim"]


def val(e, k):
    v = e.get(k)
    if isinstance(v, bool):
        return float(v)
    return np.nan if v is None else float(v)


def stat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None
    return {"n": int(len(x)), "mean": float(x.mean()), "se": float(x.std(ddof=1) / math.sqrt(len(x)))}


def diffs(a_key, b_key):
    out = {}
    for k in KEYS:
        xs = []
        for es in (1, 2):
            A = R[a_key.format(es=es)]["episodes"]
            B = R[b_key.format(es=es)]["episodes"]
            xs += [val(ea, k) - val(eb, k) for ea, eb in zip(A, B)]
        out[k] = stat(xs)
    return out


res = {}
for who in ("pilot", "tstar"):
    for kind in ("trench", "ledge_down"):
        res[f"{who} {kind}: normal - flat"] = diffs(f"{who}|site_{kind}__omni|es{{es}}",
                                                     f"{who}|site_{kind}__omni_flat|es{{es}}")
for kind in ("trench", "ledge_down"):
    for suf in ("", "_flat"):
        res[f"{kind}{suf}: pilot - T*"] = diffs(f"pilot|site_{kind}__omni{suf}|es{{es}}",
                                                f"tstar|site_{kind}__omni{suf}|es{{es}}")
# hold at the fall, pooled
holds = {}
for k, v in R.items():
    who, row, es = k.split("|")
    holds.setdefault(f"{who}|{row}", {})
    for h, c in v["summary"]["hold_end"].items():
        holds[f"{who}|{row}"][h] = holds[f"{who}|{row}"].get(h, 0) + c
res["hold_at_fall_pooled"] = holds
(D / "twin_paired.json").write_text(json.dumps(res, indent=1))
print("| comparison (pooled es1+es2, n=200 paired) | " + " | ".join(KEYS) + " |")
print("|" + "---|" * (1 + len(KEYS)))
for k, v in res.items():
    if k == "hold_at_fall_pooled":
        continue
    print(f"| {k} | " + " | ".join("-" if v[m] is None else f"{v[m]['mean']:+.3f} ({v[m]['se']:.3f})" for m in KEYS) + " |")
print(json.dumps(holds, indent=0))
