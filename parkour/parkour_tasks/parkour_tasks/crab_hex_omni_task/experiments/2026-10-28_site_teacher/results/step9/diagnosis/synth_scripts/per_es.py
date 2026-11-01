"""Per-eval-seed split of the low-band and primary c&c / completion (from episode records)."""
import json, sys
E = json.load(open(sys.argv[1]))
rows = sorted({k.split("|")[1] for k in E})
for row in rows:
    line = [row]
    for es in ("es1", "es2"):
        vals = []
        for who in ("new", "tstar"):
            k = f"{who}|{row}|{es}"
            if k not in E:
                vals.append(None); continue
            eps = E[k]["episodes"]
            cc = sum(1 for e in eps if e.get("completed") and e.get("crossed")) / len(eps)
            co = sum(1 for e in eps if e.get("completed")) / len(eps)
            vals.append((round(cc, 3), round(co, 3), len(eps), E[k]["stamp"].rsplit("/", 1)[-1]))
        line.append(f"{es}: new {vals[0]} T* {vals[1]}")
    print(" | ".join(str(x) for x in line))
