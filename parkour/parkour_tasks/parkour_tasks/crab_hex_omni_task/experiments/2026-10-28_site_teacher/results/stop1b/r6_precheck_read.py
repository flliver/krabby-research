"""STOP 1b pre-check read (CPU): pilot-1 on the shallow rows, es2 replicates of the trench pair and the blocker rows."""
import importlib.util
import json
import math
from pathlib import Path

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/"
            "crab_hex_omni_task/experiments/2026-10-28_site_teacher")
spec = importlib.util.spec_from_file_location("readout_r6", CAMP / "scripts" / "readout.py")
RO = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RO)
OUT = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/"
           "r6_precheck_read.json")

th = json.loads((CAMP / "thresholds_site_v1.json").read_text())
th2 = dict(th)
th2["names"] = {"tstar": "SITE9_tstar", "new": "SITE7b_pilot2", "pilot": "SITE7_pilot"}
th2["ckpts"] = {"tstar": "model_25992.pt", "new": "model_27991.pt", "pilot": "model_27991.pt"}
ctx = RO.Ctx(th2, Path(th["rows_root"]))


def mcnemar(fa, fb):
    keys = sorted(set(fa) & set(fb))
    b = sum(1 for k in keys if fa[k] and not fb[k])
    c = sum(1 for k in keys if fb[k] and not fa[k])
    n = b + c
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0
    return {"a_only": b, "b_only": c, "p_exact": p}


def pair(who_a, who_b, sc, ess):
    A = {es: ctx.r(who_a, sc, es) for es in ess}
    B = {es: ctx.r(who_b, sc, es) for es in ess}
    ea, eb, fa, fb = {}, {}, {}, {}
    for es in ess:
        ea.update({(es, k): v for k, v in RO.eps(A[es]).items()})
        eb.update({(es, k): v for k, v in RO.eps(B[es]).items()})
        fa.update({(es, k): v for k, v in RO.falls_of(A[es]).items()})
        fb.update({(es, k): v for k, v in RO.falls_of(B[es]).items()})
    p = RO.paired(ea, eb, f"{sc} {who_a}-{who_b}")
    return {"completion": {k: p[k] for k in ("a", "b", "diff", "se", "ci95", "n")},
            "falls": {"a": sum(fa.values()), "b": sum(fb.values())}, "mcnemar_falls": mcnemar(fa, fb)}


res = {}
lo_t, lo_l = "site_trench_d00_03__omni", "site_ledge_down_d00_03__omni"
res["pilot1_vs_tstar_trench_lo_es1"] = pair("pilot", "tstar", lo_t, (1,))
res["pilot1_vs_tstar_ledge_lo_es1"] = pair("pilot", "tstar", lo_l, (1,))
res["pilot2_vs_pilot1_trench_lo_es1"] = pair("new", "pilot", lo_t, (1,))
res["pilot2_vs_pilot1_ledge_lo_es1"] = pair("new", "pilot", lo_l, (1,))
res["pilot2_vs_tstar_trench_lo_es2"] = pair("new", "tstar", lo_t, (2,))
res["pilot2_vs_tstar_trench_lo_es12"] = pair("new", "tstar", lo_t, (1, 2))
for ess in ((1,), (2,), (1, 2)):
    ge = RO.gate_e(ctx, who="new", ess=ess)
    res[f"gate_e_v1_pilot2_es{''.join(map(str, ess))}"] = {k: ge.get(k) for k in ("status", "crash", "falls", "conditions")}
OUT.write_text(json.dumps(res, indent=1, default=str))
for k, v in res.items():
    print("==", k)
    print("  ", json.dumps(v, default=str)[:700])
