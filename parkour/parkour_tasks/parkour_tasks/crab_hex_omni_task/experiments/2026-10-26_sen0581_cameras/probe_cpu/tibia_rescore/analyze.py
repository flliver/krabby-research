"""Reduce cast.py's per-point arrays: strict (step-7) vs own-tibia lower-tibia visibility, per camera / pair / rig,
the anchor check against step 7, and the own-tibia failure decomposition.

Rules (nominal sensor variant: near 0.20 m, far 1.5 m, radial, 70x60, 100 px):
  STRICT    = step 7: in FOV, 0.20 <= r <= 1.5, first hit = own tibia / footpad within 4 cm of the axis point.
  OWN-TIBIA = in FOV, 0.20 <= r <= 1.5, first hit = own tibia / footpad at any depth (shadow ray to L + 2 cm).
  (own <= 8 cm: own-tibia with the hit at most 8 cm before the point; a sensitivity column only.)
Aggregation = step 7's: per frame, the share of a leg's 7 points; frame-weighted mean over the selected frames.
Pair = mean of the two mirror cameras over each camera's 3 same-side legs (F row = FR on hwright, FL on hwleft, ...).
End cameras (E1, E2, C0e) have no same side: their F / M / R = mean over both legs of the row and both cameras.
Rig = a point counts when ANY of the rig's 4 cameras has it (step-7 caster.py rig tibpt); per leg, the mean of 7.

  python -B analyze.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
sys.path.insert(0, str(PROBE))
from data import CATS, STANCE_BINS  # noqa: E402

SCR = Path("/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad")
RAW = SCR / "tibia_rescore" / "raw"
RAW7 = SCR / "probe_cpu" / "raw"
RAW7B = SCR / "probe_cpu" / "raw2"
RES = HERE / "results"
TAGS = ("FL", "FR", "ML", "MR", "RL", "RR")
SS = {"hwright": ("FR", "MR", "RR"), "hwleft": ("FL", "ML", "RL")}
GSETS = {"walk": ("tstar", "c28000"), "stand": ("s19", "s19z"), "tstar": ("tstar",), "c28000": ("c28000",),
         "s19": ("s19",), "s19z": ("s19z",)}
PASS2 = PROBE / "results" / "pass2_rigs.json"
CLASSES = ("visible", "not_in_view", "near_invalid", "beyond_far", "occl_other_leg", "occl_own_upper", "occl_body", "no_hit")


def load():
    meta = json.loads((RAW / "meta.json").read_text())
    man = json.loads((RAW / "manifest.json").read_text())
    cams = json.loads((RAW / "cams.json").read_text())
    sh = meta["shapes"]
    N = sh["N"]
    A = {}
    for fn, dt, key in (("FLAGS.u8", np.uint8, "FLAGS"), ("CODE.i8", np.int8, "CODE"), ("DT.f16", np.float16, "DT"),
                        ("RAD.f32", np.float32, "RAD")):
        A[key] = np.asarray(np.memmap(RAW / fn, dtype=dt, mode="r", shape=(N,) + tuple(sh[key])))
    assert not np.any(A["FLAGS"] == 255), "unwritten frames"
    return meta, man, cams, A


def rules(A):
    fl = A["FLAGS"]
    infov = (fl & 1).astype(bool)
    strict = ((fl >> 1) & 1).astype(bool)
    own = ((fl >> 2) & 1).astype(bool)
    rng = (((fl >> 3) & 1) & ((fl >> 4) & 1)).astype(bool)
    dt = A["DT"].astype(np.float32)
    with np.errstate(invalid="ignore"):
        own8 = own & (dt >= -0.08)
    return dict(infov=infov, strict=strict & rng, own=own & rng, own8=own8 & rng, own_geo=own, strict_geo=strict, rng=rng)


def legmean(V):
    """(N, C, 42) bool -> (N, C, 6) float64 share of the 7 points per leg."""
    return V.reshape(V.shape[0], V.shape[1], 6, 7).mean(-1)


def rig_legmean(V, idx):
    return V[:, idx].any(1).reshape(V.shape[0], 6, 7).mean(-1)          # (N, 6)


# ----------------------------------------------------------------------------------------- anchor (step 7)
def step7_bucket_mean(vals, man, sels):
    """step-7 aggregate.bucketize + reduce, verbatim arithmetic: per (group, row, cat, sbin) bucket, float32 chunk sums
    (chunk 256) accumulated in float64; selection = sum over buckets / n. vals: (N, ...) float32."""
    keys = [(r["group"], r["row"], r["cat"], r["sbin"]) for r in man]
    uk = sorted(set(keys))
    kid = np.array([uk.index(k) for k in keys])
    acc = np.zeros((len(uk),) + vals.shape[1:])
    n = np.zeros(len(uk))
    for k0 in range(0, len(man), 256):
        k1 = min(len(man), k0 + 256)
        m = vals[k0:k1]
        for b in np.unique(kid[k0:k1]):
            s = kid[k0:k1] == b
            n[b] += s.sum()
            acc[b] += m[s].sum(0)
    out = {}
    for name, (groups, cat, sbin) in sels.items():
        sel = np.array([k[0] in groups and (cat is None or k[2] == cat) and (sbin is None or k[3] == sbin) for k in uk])
        nn = n[sel].sum()
        out[name] = None if nn == 0 else (acc[sel].sum(0) / nn, int(nn))
    return out


def anchor(man, cams, R):
    res = {}
    # (a) per frame: the strict per-camera tibia share vs step 7's saved M.f16 (nominal variant)
    m7 = json.loads((RAW7 / "meta.json").read_text())
    c7 = json.loads((RAW7 / "cams.json").read_text())
    i7 = {c["name"]: i for i, c in enumerate(c7)}
    sh = m7["shapes"]
    N = sh["N"]
    M7 = np.memmap(RAW7 / "M.f16", dtype=np.float16, mode="r", shape=(N,) + tuple(sh["M"]))
    V = m7["variants"].index([0.2, 1.5, "radial"])
    tcols = [m7["M_NAMES"].index(f"tibpt_{t}") for t in TAGS]
    cidx = [i7[c["name"]] for c in cams]
    ref = np.empty((N, len(cams), 6), np.float16)
    for k0 in range(0, N, 512):
        blk = np.asarray(M7[k0:k0 + 512])
        ref[k0:k0 + 512] = blk[:, cidx][:, :, V][:, :, tcols]
    mine32 = legmean(R["strict"]).astype(np.float32)
    mine = mine32.astype(np.float16)
    diff = mine != ref
    res["per_frame_cameras"] = dict(cameras=len(cams), frames=N, entries=int(diff.size), differ=int(diff.sum()))
    # (b) per frame: rigs vs step 7's RIG.f16 (pass-1 nominal rigs in raw/, pass-2 R* rigs in raw2/)
    nm = {c["name"]: i for i, c in enumerate(cams)}
    rig_ok = {}
    for raw in (RAW7, RAW7B):
        mt = json.loads((raw / "meta.json").read_text())
        shr = mt["shapes"]
        RIG7 = np.asarray(np.memmap(raw / "RIG.f16", dtype=np.float16, mode="r", shape=(N,) + tuple(shr["RIG"])))
        rcols = [mt["RIG_NAMES"].index(f"tibpt_{t}") for t in TAGS]
        for r7, (rn, names) in enumerate(mt["rigs"].items()):
            if "@" in rn or "_S0_" in rn:
                continue
            idx = [nm[n] for n in names]
            mine_r = rig_legmean(R["strict"], idx).astype(np.float32).astype(np.float16)
            d = mine_r != RIG7[:, r7, V][:, rcols]
            rig_ok[rn] = int(d.sum())
    res["per_frame_rigs"] = dict(rigs=len(rig_ok), entries_per_rig=N * 6, differ=rig_ok)
    # (c) the published CSV: singles_nominal_variant.csv tibpt / ss_tibpt for these cameras, step-7 arithmetic
    sels = {}
    for g in ("walk", "stand", "tstar", "c28000", "s19", "s19z"):
        for cat in [None] + list(range(len(CATS))):
            sels[(g, "all" if cat is None else CATS[cat], "all")] = (GSETS[g], cat, None)
    for g in ("stand", "s19", "walk"):
        for sb in range(3):
            sels[(g, "all", str(STANCE_BINS[sb]))] = (GSETS[g], None, sb)
    agg = step7_bucket_mean(ref.astype(np.float32), man, sels)
    names = {c["name"]: c for c in cams}
    n_cmp = n_bad = 0
    worst = 0.0
    bad = []
    with open(PROBE / "results" / "singles_nominal_variant.csv") as f:
        for row in csv.DictReader(f):
            if row["camera"] not in names:
                continue
            key = (row["gset"], row["category"], row["stance_bin"])
            a = agg.get(key)
            if a is None:
                continue
            vals, n = a
            ci = cams.index(names[row["camera"]])
            per = {t: float(vals[ci, k]) for k, t in enumerate(TAGS)}
            got = {f"{t}_tibpt": round(per[t], 5) for t in TAGS}
            side = names[row["camera"]]["side"]
            if side in SS:
                got["ss_tibpt"] = round(float(np.mean([per[t] for t in SS[side]])), 5)
            got["n"] = n
            for k, v in got.items():
                if row.get(k, "") == "":
                    continue
                n_cmp += 1
                rv = float(row[k])
                worst = max(worst, abs(rv - v))
                if rv != v:
                    n_bad += 1
                    if len(bad) < 10:
                        bad.append((row["camera"], key, k, rv, v))
    res["singles_csv"] = dict(values_compared=n_cmp, mismatches=n_bad, max_abs_diff=worst, examples=bad)
    # (d) rigs.csv tib columns (nominal variant, 70x60, both passes)
    rsel = {}
    for g in ("walk", "stand", "tstar", "c28000", "s19", "s19z"):
        for cat in [None] + list(range(len(CATS))):
            rsel[(g, "all" if cat is None else CATS[cat], "all")] = (GSETS[g], cat, None)
    for sb in range(3):
        rsel[("stand", "all", str(STANCE_BINS[sb]))] = (GSETS["stand"], None, sb)
    rig_defs = rig_set(cams)
    rvals = np.stack([rig_legmean(R["strict"], idx).astype(np.float32).astype(np.float16) for idx in rig_defs.values()], 1)
    ragg = step7_bucket_mean(rvals.astype(np.float32), man, rsel)
    rn_list = list(rig_defs)
    n_cmp = n_bad = 0
    worst = 0.0
    bad = []
    with open(PROBE / "results" / "rigs.csv") as f:
        for row in csv.DictReader(f):
            if row["rig"] not in rig_defs or not (row["near"] == "0.2" and row["far"] == "1.5" and row["depth"] == "radial"):
                continue
            a = ragg.get((row["gset"], row["category"], row["stance_bin"]))
            if a is None:
                continue
            vals, n = a
            ri_ = rn_list.index(row["rig"])
            per = [float(vals[ri_, k]) for k in range(6)]
            got = {f"{t}_tib": round(per[k], 5) for k, t in enumerate(TAGS)}
            got["tib_mean"] = round(float(np.mean(per)), 5)
            for k, v in got.items():
                n_cmp += 1
                rv = float(row[k])
                worst = max(worst, abs(rv - v))
                if rv != v:
                    n_bad += 1
                    if len(bad) < 10:
                        bad.append((row["rig"], row["gset"], row["category"], row["stance_bin"], k, rv, v))
    res["rigs_csv"] = dict(values_compared=n_cmp, mismatches=n_bad, max_abs_diff=worst, examples=bad)
    res["PASS"] = (res["per_frame_cameras"]["differ"] == 0 and all(v == 0 for v in rig_ok.values())
                   and res["singles_csv"]["mismatches"] == 0 and res["rigs_csv"]["mismatches"] == 0)
    return res


# ----------------------------------------------------------------------------------------- definitions
def rig_set(cams):
    """R_<S>_<E> + C0 at nominal angles (cameras.rigs_nominal / probe_lib.build_rigs K order) and the pass-2 R* rigs."""
    nm = {c["name"]: i for i, c in enumerate(cams)}
    nom = {(c["mount"], c["side"]): c["name"] for c in cams if c["nominal"]}
    rigs = {}
    for s in ("S1", "S2", "S3", "S4"):
        for e in ("E1", "E2"):
            rigs[f"R_{s}_{e}"] = [nm[nom[(s, "hwleft")]], nm[nom[(s, "hwright")]], nm[nom[(e, "hwfront")]], nm[nom[(e, "hwrear")]]]
    rigs["C0"] = [nm[nom[("C0s", "hwleft")]], nm[nom[("C0s", "hwright")]], nm[nom[("C0e", "hwfront")]], nm[nom[("C0e", "hwrear")]]]
    for k, names in json.loads(PASS2.read_text()).items():
        if "@" in k or "_S0_" in k:
            continue
        rigs[k] = [nm[n] for n in names]
    return rigs


def selections(man):
    g = np.array([r["group"] for r in man])
    cat = np.array([r["cat"] for r in man])
    sb = np.array([r["sbin"] for r in man])
    out = {}
    for gs in ("walk", "stand", "tstar", "c28000", "s19", "s19z"):
        gm = np.isin(g, GSETS[gs])
        out[(gs, "all", "all")] = gm
        for k, c in enumerate(CATS):
            m = gm & (cat == k)
            if m.any():
                out[(gs, c, "all")] = m
    for gs in ("stand", "s19"):
        gm = np.isin(g, GSETS[gs])
        for k, b in enumerate(STANCE_BINS):
            m = gm & (sb == k)
            if m.any():
                out[(gs, "all", str(b))] = m
    return out


def pair_frm(cams, v6, mount, toe, pitch):
    """(N, C, 6) -> dict F/M/R/mean (N,) for a mirror pair (step-7 pair_metrics + ss_tags)."""
    sides = ("hwright", "hwleft") if mount.startswith("S") or mount == "C0s" else ("hwrear", "hwfront")
    ci = {}
    for i, c in enumerate(cams):
        if c["mount"] == mount and c["toe"] == toe and c["pitch"] == pitch:
            ci[c["side"]] = i
    rows = {}
    for r_, (a, b) in zip("FMR", (("FL", "FR"), ("ML", "MR"), ("RL", "RR"))):
        if sides[0] == "hwright":
            rows[r_] = 0.5 * (v6[:, ci["hwright"], TAGS.index(b)] + v6[:, ci["hwleft"], TAGS.index(a)])
        else:
            rows[r_] = 0.25 * sum(v6[:, ci[s], TAGS.index(t)] for s in sides for t in (a, b))
    rows["mean"] = (rows["F"] + rows["M"] + rows["R"]) / 3
    return rows


def pairs_list(cams):
    seen = []
    for c in cams:
        k = (c["mount"], c["toe"], c["pitch"])
        if k not in seen:
            seen.append(k)
    return seen


def classify(R, A, cams, own_leg):
    """own-tibia rule failure class per (N, C, 42) point; occluder link id for occluded points."""
    code = A["CODE"]
    rad = A["RAD"]
    cls = np.full(code.shape, CLASSES.index("no_hit"), np.int8)
    occl = (code >= 0) & ~R["own_geo"]
    leg_of = np.full(26, -1)
    kind_of = np.full(26, -1)
    for l in range(6):
        for k in range(4):
            leg_of[1 + 4 * l + k] = l
            kind_of[1 + 4 * l + k] = k
    cl = np.clip(code, 0, 25).astype(int)
    same_leg = leg_of[cl] == own_leg[None, None, :]
    cls[occl & (code == 0)] = CLASSES.index("occl_body")
    cls[occl & (code > 0) & same_leg] = CLASSES.index("occl_own_upper")
    cls[occl & (code > 0) & ~same_leg] = CLASSES.index("occl_other_leg")
    cls[R["infov"] & R["own_geo"]] = CLASSES.index("visible")        # geometric pass; range below
    cls[R["infov"] & (rad > 1.5)] = CLASSES.index("beyond_far")
    cls[R["infov"] & (rad < 0.2)] = CLASSES.index("near_invalid")
    cls[~R["infov"]] = CLASSES.index("not_in_view")
    assert np.array_equal(cls == CLASSES.index("visible"), R["own"])
    return cls


def main():
    meta, man, cams, A = load()
    R = rules(A)
    own_leg = np.repeat(np.arange(6), 7)
    links = meta["links"]
    RES.mkdir(parents=True, exist_ok=True)
    # sanity: strict implies own (same first hit, tighter depth)
    assert not np.any(R["strict"] & ~R["own"])
    an = anchor(man, cams, R)
    (RES / "anchor_check.json").write_text(json.dumps(an, indent=1))
    print("ANCHOR", json.dumps({k: v for k, v in an.items()}, default=str)[:1500], flush=True)
    sels = selections(man)
    V6 = {r: legmean(R[r]) for r in ("strict", "own", "own8")}
    # -------- per camera
    rows = []
    for (gs, cat, sb), m in sels.items():
        n = int(m.sum())
        for ci, c in enumerate(cams):
            for rule in ("strict", "own", "own8"):
                v = V6[rule][m, ci].mean(0)
                d = dict(camera=c["name"].rsplit("|", 1)[0], mount=c["mount"], side=c["side"], toe=c["toe"], pitch=c["pitch"],
                         nominal=c["nominal"], gset=gs, category=cat, stance_bin=sb, n=n, rule=rule)
                d.update({t: round(float(v[k]), 5) for k, t in enumerate(TAGS)})
                if c["side"] in SS:
                    for r_, t in zip("FMR", SS[c["side"]]):
                        d[f"ss_{r_}"] = d[t]
                    d["ss_mean"] = round(float(np.mean([v[TAGS.index(t)] for t in SS[c["side"]]])), 5)
                d["all6"] = round(float(v.mean()), 5)
                rows.append(d)
    write_csv(RES / "cameras.csv", rows)
    # -------- pairs
    prow = []
    pl = pairs_list(cams)
    pf = {rule: {k: pair_frm(cams, V6[rule], *k) for k in pl} for rule in V6}
    for (gs, cat, sb), m in sels.items():
        for k in pl:
            c0 = next(c for c in cams if (c["mount"], c["toe"], c["pitch"]) == k)
            for rule in V6:
                d = dict(mount=k[0], toe=k[1], pitch=k[2], nominal=c0["nominal"], gset=gs, category=cat, stance_bin=sb,
                         n=int(m.sum()), rule=rule)
                d.update({r_: round(float(pf[rule][k][r_][m].mean()), 5) for r_ in ("F", "M", "R", "mean")})
                prow.append(d)
    write_csv(RES / "pairs.csv", prow)
    # -------- rigs
    rigs = rig_set(cams)
    rrow = []
    rv = {rule: {rn: rig_legmean(R[rule], idx) for rn, idx in rigs.items()} for rule in V6}
    for (gs, cat, sb), m in sels.items():
        for rn in rigs:
            for rule in V6:
                v = rv[rule][rn][m].mean(0)
                d = dict(rig=rn, cameras="; ".join(cams[i]["name"].rsplit("|", 1)[0] for i in rigs[rn]), gset=gs, category=cat,
                         stance_bin=sb, n=int(m.sum()), rule=rule)
                d.update({t: round(float(v[k]), 5) for k, t in enumerate(TAGS)})
                for r_, (a, b) in zip("FMR", (("FL", "FR"), ("ML", "MR"), ("RL", "RR"))):
                    d[r_] = round(float(0.5 * (v[TAGS.index(a)] + v[TAGS.index(b)])), 5)
                d["mean"] = round(float(v.mean()), 5)
                rrow.append(d)
    write_csv(RES / "rigs.csv", rrow)
    # -------- failure decomposition (own-tibia rule)
    cls = classify(R, A, cams, own_leg)
    frow = []
    occ_links = {}
    code = A["CODE"]
    key_sels = {k: v for k, v in sels.items() if k[0] in ("walk", "stand") and (k[1] == "all" or k[0] == "walk")}
    for (gs, cat, sb), m in key_sels.items():
        for k in pl:
            ci = {c["side"]: i for i, c in enumerate(cams) if (c["mount"], c["toe"], c["pitch"]) == k}
            side_cams = ci.get("hwright") is not None
            for r_, (a, b) in zip("FMR", (("FL", "FR"), ("ML", "MR"), ("RL", "RR"))):
                if side_cams:
                    parts = [(ci["hwright"], TAGS.index(b)), (ci["hwleft"], TAGS.index(a))]
                else:
                    parts = [(ci[s], TAGS.index(t)) for s in ("hwrear", "hwfront") for t in (a, b)]
                cnt = np.zeros(len(CLASSES))
                lc = Counter()
                for c_, l in parts:
                    cc = cls[m, c_, l * 7:(l + 1) * 7]
                    cnt += np.bincount(cc.ravel(), minlength=len(CLASSES))
                    oc = code[m, c_, l * 7:(l + 1) * 7][(cc == CLASSES.index("occl_other_leg")) | (cc == CLASSES.index("occl_own_upper"))
                                                         | (cc == CLASSES.index("occl_body"))]
                    for lid, nn in zip(*np.unique(oc, return_counts=True)):
                        nmn = links[int(lid)]
                        own_tag = TAGS[l]
                        lab = nmn if not nmn.startswith(own_tag) else "own_" + nmn.split("_", 1)[1]
                        lc[lab] += int(nn)
                tot = cnt.sum()
                d = dict(unit=f"{k[0]} t{k[1]:g} p{k[2]:g}", kind="pair", gset=gs, category=cat, stance_bin=sb, row=r_)
                d.update({nm_: round(float(cnt[j] / tot), 5) for j, nm_ in enumerate(CLASSES)})
                d["top_occluders"] = "; ".join(f"{nm_} {100 * v / tot:.1f}%" for nm_, v in lc.most_common(4))
                frow.append(d)
                occ_links[f"{d['unit']}|{gs}|{cat}|{sb}|{r_}"] = {nm_: int(v) for nm_, v in lc.most_common()}
        # rigs: a rig point fails when all 4 cameras fail; reason = first of occluded > no_hit > beyond > near > not_in_view
        prio = [CLASSES.index(x) for x in ("occl_other_leg", "occl_own_upper", "occl_body", "no_hit", "beyond_far",
                                           "near_invalid", "not_in_view")]
        for rn, idx in rigs.items():
            cr = cls[m][:, idx]                                          # (n, 4, 42)
            vis = (cr == 0).any(1)
            reason = np.full(vis.shape, -1)
            occ_id = np.full(vis.shape, -1)
            for p in reversed(prio):
                hasp = (cr == p).any(1)
                reason = np.where(hasp, p, reason)
                first = np.argmax(cr == p, axis=1)
                occ_id = np.where(hasp, np.take_along_axis(code[m][:, idx], first[:, None], 1)[:, 0], occ_id)
            reason[vis] = 0
            for r_, legs in zip("FMR", ((0, 1), (2, 3), (4, 5))):
                cols = np.concatenate([np.arange(l * 7, l * 7 + 7) for l in legs])
                rr = reason[:, cols]
                cnt = np.bincount(rr.ravel(), minlength=len(CLASSES))
                lc = Counter()
                isocc = np.isin(rr, [CLASSES.index("occl_other_leg"), CLASSES.index("occl_own_upper"), CLASSES.index("occl_body")])
                oi = occ_id[:, cols][isocc]
                ol = np.broadcast_to(own_leg[cols], rr.shape)[isocc]
                for lid, l in zip(oi, ol):
                    nmn = links[int(lid)]
                    lab = nmn if not nmn.startswith(TAGS[l]) else "own_" + nmn.split("_", 1)[1]
                    lc[lab] += 1
                tot = cnt.sum()
                d = dict(unit=rn, kind="rig", gset=gs, category=cat, stance_bin=sb, row=r_)
                d.update({nm_: round(float(cnt[j] / tot), 5) for j, nm_ in enumerate(CLASSES)})
                d["top_occluders"] = "; ".join(f"{nm_} {100 * v / tot:.1f}%" for nm_, v in lc.most_common(4))
                frow.append(d)
    write_csv(RES / "failures_own_rule.csv", frow)
    (RES / "occluder_links.json").write_text(json.dumps(occ_links, indent=0))
    # -------- depth of own-tibia hits that the strict rule rejects
    rej = R["own"] & ~R["strict"]
    dts = -A["DT"][rej].astype(np.float32)
    walkm = sels[("walk", "all", "all")]
    dstat = {}
    for k in pl:
        ci = [i for i, c in enumerate(cams) if (c["mount"], c["toe"], c["pitch"]) == k]
        x = -A["DT"][walkm][:, ci][rej[walkm][:, ci]].astype(np.float32)
        if len(x):
            dstat[f"{k[0]} t{k[1]:g} p{k[2]:g}"] = dict(n=int(len(x)), p50_m=float(np.percentile(x, 50)), p90_m=float(np.percentile(x, 90)),
                                                         p99_m=float(np.percentile(x, 99)), max_m=float(x.max()),
                                                         share_le_8cm=float((x <= 0.08).mean()))
    dstat["_all"] = dict(n=int(len(dts)), p50_m=float(np.percentile(dts, 50)), p90_m=float(np.percentile(dts, 90)),
                         p99_m=float(np.percentile(dts, 99)), max_m=float(dts.max()), share_le_8cm=float((dts <= 0.08).mean()))
    (RES / "own_hit_depth.json").write_text(json.dumps(dstat, indent=1))
    print("done", flush=True)


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
