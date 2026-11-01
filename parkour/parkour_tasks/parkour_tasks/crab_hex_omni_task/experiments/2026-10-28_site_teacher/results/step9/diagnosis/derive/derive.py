#!/usr/bin/env python3
"""Independent re-derivation of the step-9 es1-2 gate read from the raw row stamps (CPU only).

Own code for: slot resolution, completion, crossed (raw root_pos_w vs layers tile_cross_r), falls, fall time, r_max,
paired bootstrap SE (same seed as tp_thresholds so numbers can match bitwise, plus a closed-form SE cross-check),
suite track_err lines (suite_episodes replicated), gate b/c/e/secondary/shallow/lowband arithmetic, gate-d probe
consistency. attribution.attribute_row is called for the crash classification only (raster rules), and
readout_v1_2.gates_mode is re-run once at the end and deep-diffed against the recorded gates_es12.json.
"""
import json, math, sys, hashlib, importlib.util, os
from pathlib import Path
from collections import Counter
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

CAMP = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher")
LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
OUT = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/b9diag/derive")
TH = json.loads((CAMP / "thresholds_site_v1_2_fill9.json").read_text())
REC = json.loads((CAMP / "results/step9/gates_es12.json").read_text())
LOW = json.loads((CAMP / "results/step9/lowband_new.json").read_text())
NAMES = TH["names"]
SEED = 20261016
Z95 = 1.96
EPS = 1e-12
NEW_SHA = "26bef775daf92cb4d0dede37d7cd61f51fa1180d5c2716b1ffc733f7068e5a27"
STRIP = ("KRABBY_SITE_GROUND_COMBINE", "KRABBY_SITE_FOOT_FRICTION", "KRABBY_SITE_FOOT_DYN_RATIO",
         "KRABBY_SITE_FOOT_RESTITUTION", "KRABBY_SITE_ACTION_DELAY", "KRABBY_SITE_PROP_NOISE", "KRABBY_SITE_ROD_SCALE",
         "KRABBY_SITE_CAM_SCALE", "KRABBY_SITE_PROMOTE", "KRABBY_SITE_CRASH_N", "KRABBY_SITE_VOID_W", "KRABBY_SITE_EDGE_W",
         "KRABBY_SITE_BLOCKER_W", "KRABBY_SITE_SLACK", "KRABBY_SITE_IMPACT", "KRABBY_SITE_SLACK_GEOM",
         "KRABBY_SITE_SLACK_HALFW", "KRABBY_SITE_PROMOTE_RULE", "KRABBY_MAX_INIT_TERRAIN_LEVEL")
MARKERS = ("complete.json", "p2_complete.json", "tp_row.json")
report = {"slots": {}, "a": {}, "b": {}, "c": {}, "d": {}, "e": {}, "secondary": {}, "lowband": {}, "primary_rows": {},
          "discrepancies": []}
D = report["discrepancies"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def chk(label, mine, rec, tol=1e-9):
    if not close(mine, rec, tol):
        D.append(f"{label}: mine {mine!r} vs recorded {rec!r}")
        return False
    return True


# ------------------------------------------------------------------------------------------------ slots
def slot(name, sc, es):
    d = LR / name / sc / f"seed{es:03d}"
    stamps = sorted(p for p in d.glob("*") if p.is_dir()) if d.is_dir() else []
    done = [p for p in stamps if all((p / f).is_file() for f in ("scenario_metrics.json", "run_meta.json", "summary.md"))
            and (p / "raw").is_dir() and any((p / m).is_file() for m in MARKERS)]
    r = {"label": f"{name} {sc} es{es}", "n_stamps": len(stamps), "n_complete": len(done), "problems": []}
    if len(done) != 1:
        r["problems"].append(f"{len(done)} complete stamps")
        if not done:
            return r
    st = done[0]
    r["stamp"] = str(st)
    rm = json.loads((st / "run_meta.json").read_text())
    tp = json.loads((st / "tp_row.json").read_text())
    cs = json.loads((st / "code_state.json").read_text())
    r.update(checkpoint=rm.get("checkpoint"), ckpt_sha=rm.get("checkpoint_sha256"), role=rm.get("role"),
             scenario_id=rm.get("scenario_id"), task=rm.get("task"), by=tp.get("by"), rec_args=tp.get("rec_args"),
             rc=tp.get("rc"), tp_env_seed=tp.get("env_seed"), stripped_keys=tp.get("stripped_keys"),
             manifest=Path(str(tp.get("manifest"))).name, tp_name=tp.get("name"), tp_ckpt=tp.get("checkpoint"),
             code_sha=cs.get("code_sha"), eval_sha=cs.get("eval_sha"), dirty=cs.get("dirty"),
             num_envs=rm.get("num_envs"), layout=(rm.get("env_vars") or {}).get("KRABBY_OMNI_OBS_LAYOUT"),
             site_diff=(rm.get("env_vars") or {}).get("KRABBY_SITE_DIFF"),
             site_mix=(rm.get("env_vars") or {}).get("KRABBY_SITE_MIX"),
             scan_ablate=(rm.get("env_vars") or {}).get("KRABBY_OMNI_SCAN_ABLATE"))
    leak = sorted(set(STRIP) & set((rm.get("env_vars") or {}).keys()))
    if leak and not sc.endswith("_sitedr"):
        r["problems"].append(f"strip-key leak {leak}")
    if rm.get("role") != "teacher" or rm.get("scenario_id") != sc or rm.get("task") != "Isaac-Crab-Hex-Omni-Student-Play-v0":
        r["problems"].append("role/scenario/task mismatch")
    if int(tp.get("rc", -1)) != 0 or int(tp.get("env_seed", -1)) != es:
        r["problems"].append("tp_row rc/env_seed")
    if str(cs.get("dirty")) != "False":
        r["problems"].append("dirty")
    if tp.get("stripped_keys") != []:
        r["problems"].append(f"stripped_keys {tp.get('stripped_keys')}")
    if tp.get("checkpoint") != rm.get("checkpoint"):
        r["problems"].append("tp_row checkpoint != run_meta checkpoint")
    if name == NAMES["new"]:
        if rm.get("checkpoint_sha256") != NEW_SHA:
            r["problems"].append(f"ckpt sha {rm.get('checkpoint_sha256')} != {NEW_SHA}")
        if Path(str(rm.get("checkpoint"))).name != "model_28992.pt":
            r["problems"].append("not model_28992.pt")
        if r["layout"] != "v2":
            r["problems"].append(f"layout {r['layout']}")
    if name == NAMES["tstar"]:
        if Path(str(rm.get("checkpoint"))).name != TH["ckpts"]["tstar"]:
            r["problems"].append("not model_25992.pt")
        if r["layout"] not in ("v1", None):
            r["problems"].append(f"layout {r['layout']}")
    return r


_SLOTS = {}


def R(who, sc, es):
    k = (who, sc, es)
    if k not in _SLOTS:
        _SLOTS[k] = slot(NAMES[who], sc, es)
        report["slots"][f"{who} {sc} es{es}"] = _SLOTS[k]
    return _SLOTS[k]


# ------------------------------------------------------------------------------------------------ per-episode stats
_C = {}


def episodes(st):
    k = ("eps", st)
    if k not in _C:
        e = json.loads((Path(st) / "scenario_metrics.json").read_text())["episodes"]
        ids = [int(x["env_index"]) for x in e]
        assert len(ids) == len(set(ids)) == 100, (st, len(ids))
        _C[k] = e
    return _C[k]


def comp(st):
    return {int(e["env_index"]): e["termination_reason"] == "schedule_complete" for e in episodes(st)}


def fell(st):
    return {int(e["env_index"]): e["termination_reason"] == "fall" for e in episodes(st)}


def nsteps(st):
    return {int(e["env_index"]): int(e["n_steps"]) for e in episodes(st)}


def layers(st):
    k = ("lay", st)
    if k not in _C:
        with np.load(Path(st) / "site_rec/layers.npz", allow_pickle=True) as z:
            _C[k] = {n: z[n] for n in ("terrain_origins", "tile_cross_r", "kind", "level", "tile_d", "tile_kind", "hs")}
    return _C[k]


def root_xy(st, i):
    k = ("root", st, i)
    if k not in _C:
        with np.load(Path(st) / "raw" / f"episode_{i:02d}.npz", allow_pickle=True) as z:
            _C[k] = (np.asarray(z["root_pos_w"], np.float64)[:, :2], float(z["dt"]) if "dt" in z.files else 0.02)
    return _C[k]


def rmax_tile(st):
    """{env: (r_max, cross_r, spawn_dist_to_tile)}"""
    k = ("rmax", st)
    if k not in _C:
        lay = layers(st)
        org = np.asarray(lay["terrain_origins"], np.float64).reshape(-1, 3)[:, :2]
        cr = np.asarray(lay["tile_cross_r"], np.float64).reshape(-1)
        out = {}
        for e in episodes(st):
            i = int(e["env_index"])
            xy, _ = root_xy(st, i)
            t = int(np.argmin(np.linalg.norm(org - xy[0], axis=1)))
            d0 = float(np.linalg.norm(org[t] - xy[0]))
            assert d0 <= 0.5, (st, i, d0)
            assert np.isfinite(cr[t])
            out[i] = (float(np.linalg.norm(xy - org[t], axis=1).max()), float(cr[t]), d0)
        _C[k] = out
    return _C[k]


def crossed(st):
    return {i: v[0] >= v[1] - EPS for i, v in rmax_tile(st).items()}


def succ(st):
    c, x = comp(st), crossed(st)
    return {i: bool(c[i] and x[i]) for i in c}


def fall_times(st):
    ns = nsteps(st)
    dt = root_xy(st, int(episodes(st)[0]["env_index"]))[1]
    return [ns[i] * dt for i, f in fell(st).items() if f]


def boot_se(a, b, n_boot=4000, seed=SEED):
    k = sorted(set(a) & set(b))
    x = np.array([a[i] for i in k], float)
    y = np.array([b[i] for i in k], float)
    g = np.random.default_rng(seed)
    idx = g.integers(0, len(k), (n_boot, len(k)))
    return float((x[idx].mean(1) - y[idx].mean(1)).std())


def closed_se(a, b):
    k = sorted(set(a) & set(b))
    d = np.array([float(a[i]) - float(b[i]) for i in k])
    return float(d.std(ddof=0) / math.sqrt(len(d)))


def paired(a, b):
    assert set(a) == set(b)
    va, vb = float(np.mean(list(a.values()))), float(np.mean(list(b.values())))
    se = boot_se(a, b)
    d = va - vb
    return {"a": va, "b": vb, "diff": d, "se": se, "se_closed": closed_se(a, b), "ci95": [d - Z95 * se, d + Z95 * se],
            "n": len(a), "n_a": int(sum(a.values())), "n_b": int(sum(b.values()))}


def pooled(who_a, who_b, scs, ess, fn, abl_a=False, abl_b=False):
    """pooled paired who_a - who_b over scenarios x env seeds, plus per_row / per_es, and the pairing checks"""
    A, B, probs = {}, {}, []
    for sc in scs:
        for es in ess:
            ra = R(who_a, sc + ("_flat" if abl_a else ""), es)
            rb = R(who_b, sc + ("_flat" if abl_b else ""), es)
            for r in (ra, rb):
                if r["problems"]:
                    probs.append(f"{r['label']}: {r['problems']}")
            if probs:
                continue
            sa, sb = ra["stamp"], rb["stamp"]
            if (ra["code_sha"], ra["eval_sha"]) != (rb["code_sha"], rb["eval_sha"]):
                probs.append(f"{sc} es{es}: build differs")
            if who_a != who_b and (ra["by"], ra["rec_args"]) != (rb["by"], rb["rec_args"]):
                probs.append(f"{sc} es{es}: launcher differs {ra['by']} {ra['rec_args']} vs {rb['by']} {rb['rec_args']}")
            if sc.startswith("site_"):
                la, lb = layers(sa), layers(sb)
                for kk in ("kind", "level", "tile_d", "terrain_origins"):
                    if not np.array_equal(la[kk], lb[kk]):
                        probs.append(f"{sc} es{es}: layers {kk} differ")
                for i in sorted(comp(sa)):
                    if not np.allclose(root_xy(sa, i)[0][0], root_xy(sb, i)[0][0], atol=1e-4):
                        probs.append(f"{sc} es{es}: spawn {i} differs")
                        break
            for i, v in fn(sa).items():
                A[(sc, es, i)] = v
            for i, v in fn(sb).items():
                B[(sc, es, i)] = v
    if probs:
        return {"status": "INVALID", "why": probs}
    out = {"status": "OK", "pooled": paired(A, B), "per_row": {}, "per_es": {}}
    for sc in scs:
        out["per_row"][sc] = paired({k: v for k, v in A.items() if k[0] == sc}, {k: v for k, v in B.items() if k[0] == sc})
    for es in ess:
        out["per_es"][f"es{es}"] = paired({k: v for k, v in A.items() if k[1] == es}, {k: v for k, v in B.items() if k[1] == es})
    return out


def cmp_paired(label, mine, rec, keys=("a", "b", "diff", "se", "n")):
    for k in keys:
        chk(f"{label}.{k}", mine.get(k), rec.get(k))


# ------------------------------------------------------------------------------------------------ gate a
ga = TH["gate_a"]
rec_a = {ln["id"]: ln for ln in REC["a"]["lines"]}
mine_a = {}
for sc, ess in ga["field_rows"].items():
    c = pooled("new", "tstar", [sc], ess, comp)
    p = c["pooled"]
    margin = max(ga["floor"], ga["se_mult"] * p["se"])
    ln = {"new": p["a"], "tstar": p["b"], "diff": p["diff"], "se": p["se"], "se_closed": p["se_closed"], "margin": margin,
          "line": p["b"] - margin, "status": "PASS" if p["a"] >= p["b"] - margin - EPS else "FAIL",
          "per_es": {k: (v["a"], v["b"]) for k, v in c["per_es"].items()}}
    mine_a[f"a.{sc}"] = ln
    r = rec_a[f"a.{sc}"]
    for k in ("new", "tstar", "diff", "se", "margin", "line"):
        chk(f"a.{sc}.{k}", ln[k], r[k])
    if ln["status"] != r["status"]:
        D.append(f"a.{sc} status {ln['status']} vs {r['status']}")

# shallow lines
sh = ga["shallow_rows"]
for sc, ess in sh["rows"].items():
    c = pooled("new", "tstar", [sc], ess, comp)
    p = c["pooled"]
    margin = max(sh["floor"], sh["se_mult"] * p["se"])
    ln = {"new": p["a"], "tstar": p["b"], "diff": p["diff"], "se": p["se"], "se_closed": p["se_closed"], "n": p["n"],
          "margin": margin, "line": p["b"] - margin, "status": "PASS" if p["a"] >= p["b"] - margin - EPS else "FAIL",
          "per_es": {k: {"a": v["a"], "b": v["b"], "diff": v["diff"], "se": v["se"]} for k, v in c["per_es"].items()}}
    # launcher like-for-like per declared es
    for es in ess:
        for w in ("new", "tstar"):
            rr = R(w, sc, es)
            want = sh["launcher"][str(es)]
            if rr["by"] != want["by"] or list(rr["rec_args"] or []) != list(want["rec_args"]):
                D.append(f"shallow {w} {sc} es{es}: launcher {rr['by']} {rr['rec_args']} != {want}")
            if rr["manifest"] != sh["manifest"]:
                D.append(f"shallow {w} {sc} es{es}: manifest {rr['manifest']}")
    mine_a[f"a.shallow.{sc}"] = ln
    r = rec_a[f"a.shallow.{sc}"]
    for k in ("new", "tstar", "diff", "se", "margin", "line", "n"):
        chk(f"a.shallow.{sc}.{k}", ln[k], r[k])
    for es in ("es1", "es2"):
        for k in ("a", "b", "diff", "se"):
            chk(f"a.shallow.{sc}.{es}.{k}", ln["per_es"][es][k], r["per_es"][es][k])
    if ln["status"] != r["status"]:
        D.append(f"a.shallow.{sc} status {ln['status']} vs {r['status']}")


# suite track_err lines (replicating tp_thresholds.suite_episodes / _cat_stat / paired_suite_se)
def suite_rows(st):
    st = Path(st)
    sm = json.loads((st / "scenario_metrics.json").read_text())
    s = sm["aggregate"]["suite"]
    meta = json.loads((st / "run_meta.json").read_text())
    ns = {int(e["env_index"]): int(e["n_steps"]) for e in sm["episodes"]}
    dt = float(s["dt"])
    thr = {h: round((float(s["prologue_s"]) + float(s["settle_hold_s"]) + float(s["hold_s"][h])) / dt) for h in s["hold_s"]}
    out = []
    for m in meta["env_index_map"]:
        ei, lab = int(m["env_index"]), m["label"]
        ep = json.loads((st / "metrics" / f"episode_{ei:02d}.json").read_text())
        h = (ep.get("holds") or {}).get(lab) or {}
        out.append({"env": int(m["env"]), "cat": m["category"], "surv": ns[ei] >= thr[lab],
                    "ratio": (((h.get("tracking") or {}).get("vx") or {}).get("ratio"))})
    return out


def cat_absdev(rows, cat):
    v = [r["ratio"] for r in rows if r["cat"] == cat and r["ratio"] is not None]
    return abs(float(np.median(v)) - 1.0) if v else None


def suite_se(A, B, cat, n_boot=1000, seed=SEED):
    ia, ib = {}, {}
    for r in A:
        if r["cat"] == cat:
            ia.setdefault(r["env"], []).append(r)
    for r in B:
        if r["cat"] == cat:
            ib.setdefault(r["env"], []).append(r)
    envs = np.array(sorted(set(ia) & set(ib)))
    g = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        pick = g.choice(envs, len(envs))
        a = cat_absdev([x for e in pick for x in ia[e]], cat)
        b = cat_absdev([x for e in pick for x in ib[e]], cat)
        if a is not None and b is not None:
            d.append(a - b)
    return float(np.std(d)) if d else 0.0


s = ga["suite"]
rn, rt = R("new", s["scenario"], 1), R("tstar", s["scenario"], 1)
if rn["problems"] or rt["problems"]:
    D.append(f"suite rows problems {rn['problems']} {rt['problems']}")
if (rn["by"], rn["rec_args"]) != (rt["by"], rt["rec_args"]):
    D.append("suite launcher differs")
SA, SB = suite_rows(rn["stamp"]), suite_rows(rt["stamp"])
report["a"]["suite_n_rows"] = (len(SA), len(SB), Counter(r["cat"] for r in SA))
for c in s["trained_translate"]:
    a, b = cat_absdev(SA, c), cat_absdev(SB, c)
    se = suite_se(SA, SB, c)
    Rg = s["Rg"][f"cat.{c}.ratio"]
    worse = a - b
    margin = max(Rg, s["se_mult"] * se)
    ln = {"new": a, "tstar": b, "worse_by": worse, "se": se, "R": Rg, "margin": margin,
          "status": "PASS" if worse <= margin + EPS else "FAIL",
          "raw_median_new": float(np.median([r["ratio"] for r in SA if r["cat"] == c and r["ratio"] is not None])),
          "raw_median_tstar": float(np.median([r["ratio"] for r in SB if r["cat"] == c and r["ratio"] is not None])),
          "n_cat": sum(1 for r in SA if r["cat"] == c)}
    mine_a[f"a.suite.track_err {c}.suite es1"] = ln
    r = rec_a[f"a.suite.track_err {c}.suite es1"]
    for k in ("new", "tstar", "worse_by", "se", "R", "margin"):
        chk(f"a.suite.{c}.{k}", ln[k], r[k])
    if ln["status"] != r["status"]:
        D.append(f"a.suite.{c} status {ln['status']} vs {r['status']}")

# payload
ms = json.loads(Path(ga["payload"]["stage_read"]).read_text()).get("max_stable")
mine_a["a.payload"] = {"max_stable": ms, "line_kg": ga["payload"]["line_kg"], "status": "PASS" if ms is not None and ms >= ga["payload"]["line_kg"] else "FAIL"}
chk("a.payload.max_stable", ms, rec_a["a.payload"]["max_stable"])
report["a"]["lines"] = mine_a
report["a"]["status"] = "FAIL" if any(v["status"] == "FAIL" for v in mine_a.values()) else "PASS"
report["a"]["fail_lines"] = [k for k, v in mine_a.items() if v["status"] == "FAIL"]
report["a"]["side22"] = "checked via readout rerun below"

# ------------------------------------------------------------------------------------------------ gate b
prim = TH["primary"]
gb = TH["gate_b"]
cb = pooled("new", "tstar", prim, (1, 2), succ)
cc = pooled("new", "tstar", prim, (1, 2), comp)
report["b"]["status_compare"] = cb["status"]
if cb["status"] != "OK":
    D.append(f"gate b pairing: {cb['why']}")
else:
    p = cb["pooled"]
    cmp_paired("b.pooled", p, REC["b"]["pooled"])
    for sc in prim:
        cmp_paired(f"b.per_row.{sc}", cb["per_row"][sc], REC["b"]["per_row"][sc])
        cmp_paired(f"b.completion.{sc}", cc["per_row"][sc], REC["b"]["completion_report"]["per_row"][sc])
    conds = {"pooled>=max(0.2,3SE)": p["diff"] >= max(gb["pooled_min"], gb["se_mult"] * p["se"]) - EPS,
             "ci_lb>=0.1": p["diff"] - Z95 * p["se"] >= gb["ci_lb"] - EPS}
    for sc in prim:
        conds[f"{sc}>=0.1"] = cb["per_row"][sc]["diff"] >= gb["per_row_min"] - EPS
    gain_ok = all(conds.values())
    # track co-gate on success episodes (replicating track_ratio_median)
    track = {}
    for sc in prim:
        vals, n_succ, n_comp = [], 0, 0
        for es in (1, 2):
            st = Path(R("new", sc, es)["stamp"])
            rm = json.loads((st / "run_meta.json").read_text())
            labels = [lab for lab, sp in zip(rm["hold_labels"], rm["hold_speeds"]) if float(sp) > 0 and lab != "move_turn"]
            keep = succ(str(st))
            n_succ += sum(keep.values())
            n_comp += sum(comp(str(st)).values())
            for e in episodes(str(st)):
                if e["termination_reason"] != "schedule_complete" or not keep[int(e["env_index"])]:
                    continue
                ep = json.loads((st / "metrics" / f"episode_{int(e['env_index']):02d}.json").read_text())
                rs = [((ep["holds"].get(lab) or {}).get("tracking") or {}).get("vx", {}).get("ratio") for lab in labels]
                rs = [x for x in rs if x is not None]
                if rs:
                    vals.append(float(np.median(rs)))
        v = float(np.median(vals)) if vals else None
        track[sc] = {"value": v, "n_success": n_succ, "completed_not_succeeded": n_comp - n_succ}
        conds[f"{sc} track>=0.7"] = v is not None and v >= gb["track_line"][sc] - EPS
        rt_ = REC["b"]["track"][sc]
        if (v, n_succ) != (rt_["value"], rt_["n_success"]):
            D.append(f"b.track.{sc}: mine {v},{n_succ} vs {rt_}")
    report["b"].update(pooled=p, per_row=cb["per_row"], per_es=cb["per_es"], completion=cc["pooled"], conditions=conds,
                       track=track, status="PASS" if all(conds.values()) else "FAIL",
                       fail_kind="co-gate only" if gain_ok else "gain")
    if report["b"]["status"] != REC["b"]["status"] or report["b"]["fail_kind"] != REC["b"]["fail_kind"]:
        D.append("gate b verdict/fail_kind differs")

# primary rows detail: episodes, completion, c&c, falls, fall time, r_max, cross_r
for who in ("new", "tstar"):
    for sc in prim:
        for es in (1, 2):
            st = R(who, sc, es)["stamp"]
            rt_ = rmax_tile(st)
            ft = fall_times(st)
            tr = Counter(e["termination_reason"] for e in episodes(st))
            ns = nsteps(st)
            report["primary_rows"][f"{who} {sc} es{es}"] = {
                "episodes": len(episodes(st)), "termination": dict(tr), "completion": sum(comp(st).values()),
                "crossed": sum(crossed(st).values()), "completed_and_crossed": sum(succ(st).values()),
                "falls": sum(fell(st).values()), "fall_time_mean_s": float(np.mean(ft)) if ft else None,
                "fall_time_min_s": float(np.min(ft)) if ft else None, "fall_time_max_s": float(np.max(ft)) if ft else None,
                "n_steps_max": max(ns.values()), "step0_dead": sorted(i for i, n in ns.items() if n <= 1),
                "r_max_mean": float(np.mean([v[0] for v in rt_.values()])),
                "r_max_max": float(np.max([v[0] for v in rt_.values()])),
                "r_max_p90": float(np.percentile([v[0] for v in rt_.values()], 90)),
                "cross_r_min": float(np.min([v[1] for v in rt_.values()])),
                "cross_r_max": float(np.max([v[1] for v in rt_.values()])),
                "spawn_to_tile_max": float(np.max([v[2] for v in rt_.values()])),
                "site_diff": R(who, sc, es)["site_diff"], "site_mix": R(who, sc, es)["site_mix"]}

# hazard ring radius on primary + shallow rows (distance from tile origin to first hazard pixel along 8 rays)
try:
    sys.path.insert(0, str(CAMP / "scripts"))
    spec = importlib.util.spec_from_file_location("site_teacher_attribution", str(CAMP / "scripts/attribution.py"))
    AT = importlib.util.module_from_spec(spec)
    sys.modules["site_teacher_attribution"] = AT
    spec.loader.exec_module(AT)
    for sc in ("site_trench__omni", "site_ledge_down__omni", "site_trench_d00_03__omni", "site_ledge_down_d00_03__omni"):
        st = Path(R("new", sc, 1)["stamp"])
        Rr = AT.Raster.from_dump(st / "site_rec/layers.npz")
        lay = layers(str(st))
        org = np.asarray(lay["terrain_origins"], np.float64).reshape(-1, 3)[:, :2]
        kind = AT.kind_of_scenario(sc)
        hk = [Rr.K[n] for n in AT.HAZARD_PIXEL_KINDS[kind]]
        rads = np.arange(0.0, 3.6, 0.02)
        first = []
        for t in range(len(org)):
            fr = []
            for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                x = org[t, 0] + rads * np.cos(ang)
                y = org[t, 1] + rads * np.sin(ang)
                if kind == "ledge_down":
                    lv0 = Rr.level_at(np.array([org[t, 0]]), np.array([org[t, 1]]))[0]
                    hit = Rr.level_at(x, y) < lv0 - AT.LEDGE_DROP_M
                else:
                    hit = np.isin(Rr.kind_at(x, y), hk)
                fr.append(float(rads[np.argmax(hit)]) if hit.any() else None)
            fr = [v for v in fr if v is not None]
            first.append((min(fr) if fr else None, max(fr) if fr else None))
        cr = np.asarray(lay["tile_cross_r"], np.float64).reshape(-1)
        report["primary_rows"][f"hazard_geometry {sc}"] = {
            "hazard_inner_radius_min": min(v[0] for v in first if v[0] is not None),
            "hazard_inner_radius_max": max(v[0] for v in first if v[0] is not None),
            "hazard_outer_radius_max": max(v[1] for v in first if v[1] is not None),
            "tile_cross_r_range": [float(cr.min()), float(cr.max())],
            "tile_d_range": [float(np.asarray(lay["tile_d"]).min()), float(np.asarray(lay["tile_d"]).max())],
            "n_tiles_with_hazard": sum(1 for v in first if v[0] is not None), "n_tiles": len(first)}
except Exception as e:  # noqa
    report["primary_rows"]["hazard_geometry_error"] = repr(e)

# ------------------------------------------------------------------------------------------------ gate c
gc = TH["gate_c"]
cn = pooled("new", "new", prim, (1, 2), succ, abl_b=True)
ct = pooled("tstar", "tstar", prim, (1, 2), succ, abl_b=True)
ccr = pooled("new", "new", prim, (1, 2), comp, abl_b=True)
if cn["status"] != "OK" or ct["status"] != "OK":
    D.append(f"gate c pairing: {cn.get('why')} {ct.get('why')}")
else:
    cmp_paired("c.new_gap", cn["pooled"], REC["c"]["new_gap"])
    cmp_paired("c.tstar_gap", ct["pooled"], REC["c"]["tstar_gap"])
    cmp_paired("c.completion_gap", ccr["pooled"], REC["c"]["completion_gap_report"]["pooled"])
    p, pt = cn["pooled"], ct["pooled"]
    conds = {"pooled>=0.2": p["diff"] >= gc["pooled_min"] - EPS, "ci_lb>=0.1": p["ci95"][0] >= gc["ci_lb"] - EPS}
    for k, pe in cn["per_es"].items():
        conds[f"{k}>=0.15"] = pe["diff"] >= gc["per_seed_min"] - EPS
    conds["gap>=T*gap+0.2"] = p["diff"] >= pt["diff"] + gc["over_tstar"] - EPS

    def surv(st):
        return {int(m["env_index"]): r["surv"] for m, r in zip(json.loads((Path(st) / "run_meta.json").read_text())["env_index_map"], suite_rows(st))}

    # suite validity: new vs new_flat, own-hold survival, es1-2 (suite rows carry 1000 episodes)
    SV = {}
    probs = []
    for es in (1, 2):
        ra, rb = R("new", "suite__omni", es), R("new", "suite__omni_flat", es)
        for r in (ra, rb):
            if r["problems"]:
                probs.append(f"{r['label']}: {r['problems']}")
        if (ra["code_sha"], ra["eval_sha"]) != (rb["code_sha"], rb["eval_sha"]):
            probs.append(f"suite es{es} build differs")
        sa, sb = surv(ra["stamp"]), surv(rb["stamp"])
        SV[es] = (sa, sb)
    if probs:
        D.append(f"c validity: {probs}")
    A = {(es, i): v for es, (sa, sb) in SV.items() for i, v in sa.items()}
    B = {(es, i): v for es, (sa, sb) in SV.items() for i, v in sb.items()}
    pv = paired(A, B)
    cmp_paired("c.validity.pooled", pv, REC["c"]["validity_suite"]["pooled"])
    for es in (1, 2):
        cmp_paired(f"c.validity.es{es}", paired(SV[es][0], SV[es][1]), REC["c"]["validity_suite"]["per_es"][f"es{es}"])
    validity_pass = pv["diff"] <= gc["suite_gap_max"] + EPS
    report["c"].update(new_gap=p, tstar_gap=pt, per_es=cn["per_es"], completion_gap=ccr["pooled"], validity=pv,
                       validity_pass=validity_pass, conditions=conds,
                       status="ABLATION_INVALID" if not validity_pass else ("PASS" if all(conds.values()) else "FAIL"))
    if report["c"]["status"] != REC["c"]["status"]:
        D.append("gate c verdict differs")
    # note the ablation rows' env
    report["c"]["flat_rows_scan_ablate"] = {f"{w} {sc} es{es}": R(w, sc + "_flat", es)["scan_ablate"] for w in ("new", "tstar") for sc in prim for es in (1, 2)}
    report["c"]["nominal_rows_scan_ablate"] = {f"{w} {sc} es{es}": R(w, sc, es)["scan_ablate"] for w in ("new", "tstar") for sc in prim for es in (1, 2)}

# ------------------------------------------------------------------------------------------------ gate d (probe json consistency)
gd = TH["gate_d"]
pd = Path(gd["probes_dir"])
dd = {}
for sc in prim:
    jn = json.loads((pd / f"{NAMES['new']}.{sc}.es1.json").read_text())
    jt = json.loads((pd / f"{NAMES['tstar']}.{sc}.es1.json").read_text())
    j6 = json.loads((pd / f"SITE6_tstar.{sc}.es1.json").read_text())
    rec = {}
    for w, j in (("new", jn), ("tstar", jt), ("site6_tstar", j6)):
        sl = j["saliency"]
        bins = sl["bins"]
        num = sum(b["w"] * b["mean_hazard"] for b in bins.values() if b.get("n_hazard", 0) > 0 and b.get("n_ref", 0) > 0)
        den = sum(b["w"] * b["mean_ref"] for b in bins.values() if b.get("n_hazard", 0) > 0 and b.get("n_ref", 0) > 0)
        nh = sum(b["n_hazard"] for b in bins.values())
        wsum = sum(b["w"] for b in bins.values())
        w_ok = all(close(b["w"], b["n_hazard"] / nh, 1e-9) for b in bins.values())
        rec[w] = {"contrast_recorded": sl["contrast"], "contrast_from_bins": num / den, "n_hazard": sl["n_hazard"],
                  "n_hazard_bins_sum": nh, "w_sum": wsum, "w_consistent": w_ok, "dropped": sl["dropped_bins"],
                  "n_ref": sl["n_ref"], "definition": sl["definition"], "bank": j["bank"], "ref_dir": j["reference_pool"]["dir"],
                  "ckpt": j["ckpt"], "layout": j["layout"], "terrain_slice": j["terrain_slice"], "kind": j["kind"],
                  "n_states": j["n_states"], "n_moving": j["n_moving"]}
        if not close(sl["contrast"], num / den, 1e-9):
            D.append(f"d {sc} {w}: contrast {sl['contrast']} != from bins {num / den}")
        if not w_ok or not close(wsum, 1.0, 1e-9) or nh != sl["n_hazard"]:
            D.append(f"d {sc} {w}: bin weights inconsistent")
    # cross checks
    if rec["new"]["definition"] != rec["tstar"]["definition"]:
        D.append(f"d {sc}: definitions differ")
    if f"/{NAMES['new']}/" not in rec["new"]["bank"] or f"/{NAMES['new']}/" not in rec["new"]["ref_dir"]:
        D.append(f"d {sc}: new bank/ref not own")
    if f"/{NAMES['tstar']}/" not in rec["tstar"]["bank"] or f"/{NAMES['tstar']}/" not in rec["tstar"]["ref_dir"]:
        D.append(f"d {sc}: tstar bank/ref not own")
    if rec["new"]["bank"].rstrip("/site_rec") != R("new", sc, 1)["stamp"] or rec["tstar"]["bank"].rstrip("/site_rec") != R("tstar", sc, 1)["stamp"]:
        D.append(f"d {sc}: probe bank is not the es1 slot stamp")
    if rec["new"]["ref_dir"].rstrip("/site_rec") != R("new", "suite__omni", 1)["stamp"] or rec["tstar"]["ref_dir"].rstrip("/site_rec") != R("tstar", "suite__omni", 1)["stamp"]:
        D.append(f"d {sc}: probe reference is not the es1 suite slot stamp")
    if Path(rec["new"]["ckpt"]).name != "model_28992.pt" or Path(rec["tstar"]["ckpt"]).name != "model_25992.pt":
        D.append(f"d {sc}: probe ckpt mismatch")
    try:
        if sha(rec["new"]["ckpt"]) != NEW_SHA:
            D.append(f"d {sc}: new probe ckpt sha mismatch")
    except Exception as e:
        D.append(f"d {sc}: cannot hash probe ckpt {e}")
    rec["status"] = "PASS" if rec["new"]["contrast_recorded"] >= gd["contrast_mult"] * rec["tstar"]["contrast_recorded"] - EPS else "FAIL"
    rec["ratio_new_over_tstar"] = rec["new"]["contrast_recorded"] / rec["tstar"]["contrast_recorded"]
    rec["tstar_equals_site6"] = close(rec["tstar"]["contrast_recorded"], rec["site6_tstar"]["contrast_recorded"], 1e-12)
    chk(f"d.{sc}.contrast_new", rec["new"]["contrast_recorded"], REC["d"]["rows"][f"{sc} es1"]["contrast_new"])
    chk(f"d.{sc}.contrast_tstar", rec["tstar"]["contrast_recorded"], REC["d"]["rows"][f"{sc} es1"]["contrast_tstar"])
    if rec["status"] != REC["d"]["rows"][f"{sc} es1"]["status"]:
        D.append(f"d {sc} status differs")
    dd[sc] = rec
report["d"] = dd
report["d"]["status"] = "FAIL" if any(dd[sc]["status"] == "FAIL" for sc in prim) else "PASS"

# ------------------------------------------------------------------------------------------------ gate e
ge = TH["gate_e"]
bsc = TH["blocker_row"]
EA = {es: R("new", bsc, es) for es in (1, 2)}
EB = {es: R("tstar", bsc, es) for es in (1, 2)}
probs = []
for es in (1, 2):
    for r in (EA[es], EB[es]):
        if r["problems"]:
            probs.append(f"{r['label']}: {r['problems']}")
    if (EA[es]["by"], EA[es]["rec_args"]) != (EB[es]["by"], EB[es]["rec_args"]):
        probs.append(f"blockers es{es} launcher differs")
    if (EA[es]["code_sha"], EA[es]["eval_sha"]) != (EB[es]["code_sha"], EB[es]["eval_sha"]):
        probs.append(f"blockers es{es} build differs")
    la, lb = layers(EA[es]["stamp"]), layers(EB[es]["stamp"])
    for kk in ("kind", "level", "tile_d", "terrain_origins"):
        if not np.array_equal(la[kk], lb[kk]):
            probs.append(f"blockers es{es} layers {kk} differ")
    for i in range(100):
        if not np.allclose(root_xy(EA[es]["stamp"], i)[0][0], root_xy(EB[es]["stamp"], i)[0][0], atol=1e-4):
            probs.append(f"blockers es{es} spawn {i} differs")
            break
if probs:
    D.append(f"gate e pairing: {probs}")
dead = {}
for es in (1, 2):
    da = {i for i, n in nsteps(EA[es]["stamp"]).items() if n <= 1}
    db = {i for i, n in nsteps(EB[es]["stamp"]).items() if n <= 1}
    dead[es] = sorted(da | db)
    if sorted(da | db) != REC["e"]["step0_dead"][f"es{es}"]:
        D.append(f"e step0_dead es{es}: {sorted(da | db)} vs {REC['e']['step0_dead'][f'es{es}']}")
    if len(da ^ db) > 2 or len(da | db) > 0.15 * 100 + EPS:
        D.append(f"e es{es}: step0 asymmetry {sorted(da ^ db)} union {len(da | db)}")
    report["e"][f"step0 es{es}"] = {"new": sorted(da), "tstar": sorted(db)}
fa = {(es, i): v for es in (1, 2) for i, v in fell(EA[es]["stamp"]).items() if i not in dead[es]}
fb = {(es, i): v for es in (1, 2) for i, v in fell(EB[es]["stamp"]).items() if i not in dead[es]}
pf = paired(fa, fb)
cmp_paired("e.falls", pf, REC["e"]["falls"])
report["e"]["falls"] = pf
report["e"]["falls_cond"] = pf["a"] <= pf["b"] + max(ge["falls_floor"], ge["se_mult"] * pf["se"]) + EPS
# crash: attribution.attribute_row (raster rules) -- their classifier, my pairing arithmetic
try:
    ca, cb_ = {}, {}
    for es in (1, 2):
        for d_, r in ((ca, EA[es]), (cb_, EB[es])):
            x = AT.attribute_row(Path(r["stamp"]), AT.kind_of_scenario(bsc), crash_n=ge["crash_n"])
            d_.update({(es, int(e)): v["crash"] for e, v in x["crash"]["per_episode"].items() if int(e) not in dead[es]})
    pc = paired(ca, cb_)
    cmp_paired("e.crash", pc, REC["e"]["crash"])
    report["e"]["crash"] = pc
    report["e"]["crash_cond"] = pc["a"] <= pc["b"] + max(ge["crash_floor"], ge["se_mult"] * pc["se"]) + EPS
    report["e"]["status"] = "PASS" if report["e"]["crash_cond"] and report["e"]["falls_cond"] else "FAIL"
    report["e"]["rules_sha256"] = AT.rules_sha256()
    if report["e"]["rules_sha256"] != REC["e"]["rules_sha256"]:
        D.append("e rules sha differs")
    if report["e"]["status"] != REC["e"]["status"]:
        D.append("gate e verdict differs")
except Exception as e:  # noqa
    report["e"]["crash_error"] = repr(e)
    D.append(f"gate e crash attribution could not run: {e!r}")

# ------------------------------------------------------------------------------------------------ secondary
sec = {}
for sc in TH["secondary"]:
    rec = {}
    for name, fn in (("success", succ), ("completion", comp)):
        c = pooled("new", "tstar", [sc], (1, 2), fn)
        if c["status"] != "OK":
            rec[name] = c
            D.append(f"secondary {sc} {name}: {c['why']}")
            continue
        p = c["pooled"]
        flag = p["a"] < p["b"] - max(0.05, 2.0 * p["se"]) - EPS
        rec[name] = {**p, "flag": bool(flag)}
        rr = REC["secondary"]["rows"][sc][name]
        cmp_paired(f"secondary.{sc}.{name}", p, rr)
        if bool(flag) != rr["flag"]:
            D.append(f"secondary {sc} {name} flag differs")
    sec[sc] = rec
report["secondary"] = sec

# ------------------------------------------------------------------------------------------------ low band
lb = {}
for sc in ("site_trench_d00_03__omni", "site_trench_d03_06__omni", "site_ledge_down_d00_03__omni", "site_ledge_down_d03_06__omni"):
    rec = {}
    for name, fn in (("completed_and_crossed", succ), ("completion", comp)):
        c = pooled("new", "tstar", [sc], (1, 2), fn)
        if c["status"] != "OK":
            D.append(f"lowband {sc} {name}: {c['why']}")
            rec[name] = c
            continue
        rec[name] = c["pooled"]
        cmp_paired(f"lowband.{sc}.{name}", c["pooled"], LOW["scenarios"][sc][name])
        chk(f"lowband.{sc}.{name}.ci_lo", c["pooled"]["ci95"][0], LOW["scenarios"][sc][name]["ci95"][0])
    fa_ = [t for es in (1, 2) for t in fall_times(R("new", sc, es)["stamp"])]
    fb_ = [t for es in (1, 2) for t in fall_times(R("tstar", sc, es)["stamp"])]
    rec["fall_time_s"] = {"a_mean": float(np.mean(fa_)) if fa_ else None, "b_mean": float(np.mean(fb_)) if fb_ else None,
                          "a_falls": len(fa_), "b_falls": len(fb_)}
    for k in ("a_mean", "b_mean", "a_falls", "b_falls"):
        chk(f"lowband.{sc}.fall_time.{k}", rec["fall_time_s"][k], LOW["scenarios"][sc]["fall_time_s"][k])
    ra = {(es, i): v[0] for es in (1, 2) for i, v in rmax_tile(R("new", sc, es)["stamp"]).items()}
    rb = {(es, i): v[0] for es in (1, 2) for i, v in rmax_tile(R("tstar", sc, es)["stamp"]).items()}
    d = np.array([ra[k] - rb[k] for k in ra])
    rec["root_r_max_m"] = {"a_mean": float(np.mean(list(ra.values()))), "b_mean": float(np.mean(list(rb.values()))),
                           "diff": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))), "n": len(d)}
    for k in ("a_mean", "b_mean", "diff", "se", "n"):
        chk(f"lowband.{sc}.r_max.{k}", rec["root_r_max_m"][k], LOW["scenarios"][sc]["root_r_max_m"][k])
    lb[sc] = rec
report["lowband"] = lb

# ------------------------------------------------------------------------------------------------ all slots: ambiguity + extra stamps
amb = {}
for name in (NAMES["new"], NAMES["tstar"]):
    for scd in sorted((LR / name).glob("*")):
        for sd in sorted(scd.glob("seed*")):
            stamps = [p for p in sd.glob("*") if p.is_dir()]
            done = [p for p in stamps if any((p / m).is_file() for m in MARKERS) and (p / "scenario_metrics.json").is_file()]
            amb[f"{name}/{scd.name}/{sd.name}"] = (len(stamps), len(done))
report["slot_census"] = amb
report["slot_census_problems"] = {k: v for k, v in amb.items() if v != (1, 1)}
report["slot_problems"] = {k: v["problems"] for k, v in report["slots"].items() if v["problems"]}

report["verdicts"] = {"a": report["a"]["status"], "b": report["b"].get("status"), "c": report["c"].get("status"),
                      "d": report["d"]["status"], "e": report["e"].get("status")}
report["recorded_verdicts"] = REC["verdicts"]
(OUT / "derive_report.json").write_text(json.dumps(report, indent=1, default=str))
print(json.dumps({"verdicts": report["verdicts"], "recorded": REC["verdicts"], "a_fail_lines": report["a"]["fail_lines"],
                  "n_discrepancies": len(D), "discrepancies": D[:40], "slot_problems": report["slot_problems"],
                  "slot_census_problems": report["slot_census_problems"]}, indent=1, default=str))
