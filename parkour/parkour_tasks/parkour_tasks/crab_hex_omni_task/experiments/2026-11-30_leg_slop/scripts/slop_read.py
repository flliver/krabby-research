#!/usr/bin/env python3
"""Leg slop, PLAN step 5 CPU read: per sweep cell, from the rows' raw episodes and the table tests' cell records.

Per stand hold (the latched stand slot; each episode's first 2 s skipped: the offset reveal, CHARTER review notes),
over the hold's last 2 s (the K1 window):
* h_err = h_meas - h_lim (median per hold) and, per commanded height, the settled offset h_meas - h_cmd (D3's
  posture-map correction is sized from the centre cell's, never from the sag alone: PLAN step 1 (c));
* the executed stand residual on the hip / knee columns (stand action - q18(h_lim)): the share of stand steps where
  any entry is non-zero (the 0.25 deadband passed) and its mean |.|; R_h's label (rh target - q18) the same;
* falls (crab_failure) per episode.
Table tests: stood share, falls, the window height error (per cell record ``aggregate``).

    python -I -B slop_read.py MANIFEST.json   -> results/step5_read.{json,md}
MANIFEST: {"cells": {CELL: {"policy": "sh"|"rh", "rows": [stamp dirs], "table": dir|null, "knobs": {...}}}}
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

CAMP = Path(__file__).resolve().parents[1]
SKIP_S = 2.0
WIN_S = 2.0
HIPKNEE = slice(6, 18)


def holds(mask, dt):
    """(start, end) index pairs of contiguous True runs."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def read_row(stamp: Path) -> dict:
    import numpy as np  # noqa: PLC0415

    rec = {"stamp": str(stamp), "holds": [], "res_share": [], "res_abs": [], "rh_share": [], "rh_abs": [],
           "falls": 0, "falls_stand": 0, "falls_walk": 0, "fall_t_s": [], "episodes": 0}
    for f in sorted((stamp / "raw").glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        dt = float(z["dt"])
        rec["episodes"] += 1
        cf = np.asarray(z["crab_failure"]).astype(bool)
        slot = np.asarray(z["sh_stand_slot"]).astype(bool)
        if cf.any():
            i0 = int(np.argmax(cf))
            rec["falls"] += 1
            rec["fall_t_s"].append(i0 * dt)
            # whose control at the first failure step (or within the 1 s before it): the stand net's or the walker's
            lo = max(0, i0 - int(round(1.0 / dt)))
            if slot[lo:i0 + 1].any():
                rec["falls_stand"] += 1
            else:
                rec["falls_walk"] += 1
        skip = int(round(SKIP_S / dt))
        slot[:skip] = False
        win = int(round(WIN_S / dt))
        hm, hl, hc = (np.asarray(z[k], dtype=np.float64) for k in ("sh_h_meas", "sh_h_lim", "sh_h_cmd"))
        q = np.asarray(z["sh_q18"], dtype=np.float64)[:, HIPKNEE]
        act = np.asarray(z["sh_stand_action"], dtype=np.float64)[:, HIPKNEE] - q
        rh = np.asarray(z["sh_rh_target"], dtype=np.float64)[:, HIPKNEE] - q
        for a, b in holds(slot, dt):
            if b - a < win:
                continue
            w = slice(b - win, b)
            rec["holds"].append({"h_cmd": float(np.median(hc[w])), "h_err_lim": float(np.median(hm[w] - hl[w])),
                                 "h_off_cmd": float(np.median(hm[w] - hc[w]))})
        m = slot
        if m.any():
            rec["res_share"].append(float((np.abs(act[m]) > 1e-6).any(axis=1).mean()))
            rec["res_abs"].append(float(np.abs(act[m]).mean()))
            rec["rh_share"].append(float((np.abs(rh[m]) > 1e-6).any(axis=1).mean()))
            rec["rh_abs"].append(float(np.abs(rh[m]).mean()))
    return rec


def read_table(tdir: Path) -> dict:
    out = {}
    for f in sorted(tdir.glob("stats_*__*.json")):
        d = json.loads(f.read_text())
        a = d["aggregate"]
        out[f.stem] = {"n_envs": a["n_envs"], "n_stood": a["n_stood"], "stood_share": a["stood_share"],
                       "falls": a["falls"], "fell_off_table": a.get("fell_off_table"),
                       "h_err_window_median_m": a["h_err_window_median_m"]["median"],
                       "max_tilt_deg_p90": a["max_tilt_rad"]["p90"] * 57.29578}
    return out


def validity(cell: dict, stamps: list[str], table: str | None) -> list[str]:
    """PLAN step 4 "readers refuse any slop cell without these checks": every row's run_meta and every table cell
    record must carry the cell's knobs exactly (slop_env), D4's record with every stand step built (calls == steps,
    no fallback) when the cell arms SH_RUNNER_OBS, and the realized mass event when the cell names KRABBY_DR_MASS."""
    want = dict(cell.get("knobs") or {})
    if cell.get("note", "").startswith("the bake"):
        return []
    d4 = want.pop("SH_RUNNER_OBS", None)
    mass = want.get("KRABBY_DR_MASS")
    bad = []
    for st_ in stamps:
        m = json.loads((Path(st_) / "run_meta.json").read_text())
        sh = (m.get("p2r_mode") or {}).get("stand_height") or {}
        if (sh.get("slop_env") or {}) != want:
            bad.append(f"{Path(st_).parts[-4]}: slop_env {sh.get('slop_env')} != {want}")
        ro = sh.get("runner_obs")
        if d4 and cell["policy"] == "sh":
            if not ro or ro.get("mode") != d4 or ro.get("calls") != ro.get("steps") or ro.get("h_prev_fallback_steps"):
                bad.append(f"{Path(st_).parts[-4]}: runner_obs {ro and {k: ro.get(k) for k in ('mode', 'steps', 'calls', 'h_prev_fallback_steps')}}")
        if mass:
            me = sh.get("mass_event") or {}
            if [float(x) for x in me.get("mass_distribution_params") or []] != [float(x) for x in mass.split(":")]:
                bad.append(f"{Path(st_).parts[-4]}: mass_event {me.get('mass_distribution_params')} != {mass}")
    if table:
        want_t = {k: v for k, v in want.items() if k != "KRABBY_DR_MASS"}
        for f in sorted(Path(table).glob("stats_*__*.json")):
            mt = json.loads(f.read_text()).get("meta") or {}
            if (mt.get("slop_env") or {}) != want_t:
                bad.append(f"{f.name}: slop_env != {want_t}")
            ro = mt.get("runner_obs")
            if d4 and cell["policy"] == "sh" and (not ro or ro.get("mode") != d4 or ro.get("calls") != ro.get("steps")):
                bad.append(f"{f.name}: runner_obs {ro and ro.get('mode')}")
    return bad


def summarize(rows: list[dict]) -> dict:
    hs = [h for r in rows for h in r["holds"]]
    errs = [abs(h["h_err_lim"]) for h in hs]
    by_h = {}
    for h in hs:
        by_h.setdefault(round(h["h_cmd"], 3), []).append(h["h_off_cmd"])
    return {
        "episodes": sum(r["episodes"] for r in rows), "falls": sum(r["falls"] for r in rows),
        "falls_stand": sum(r["falls_stand"] for r in rows), "falls_walk": sum(r["falls_walk"] for r in rows),
        "fall_t_median_s": st.median([t for r in rows for t in r["fall_t_s"]]) if any(r["fall_t_s"] for r in rows) else None,
        "holds": len(hs),
        "h_err_abs_median_m": st.median(errs) if errs else None,
        "h_err_abs_p90_m": sorted(errs)[int(0.9 * (len(errs) - 1))] if errs else None,
        "within_2cm_share": (sum(e <= 0.02 for e in errs) / len(errs)) if errs else None,
        "h_off_by_cmd_m": {k: st.median(v) for k, v in sorted(by_h.items())},
        "residual_share_mean": st.mean(x for r in rows for x in r["res_share"]) if any(r["res_share"] for r in rows) else None,
        "residual_abs_mean": st.mean(x for r in rows for x in r["res_abs"]) if any(r["res_abs"] for r in rows) else None,
        "rh_label_share_mean": st.mean(x for r in rows for x in r["rh_share"]) if any(r["rh_share"] for r in rows) else None,
        "rh_label_abs_mean": st.mean(x for r in rows for x in r["rh_abs"]) if any(r["rh_abs"] for r in rows) else None,
    }


def main(argv=None) -> int:
    man = json.loads(Path((sys.argv[1:] if argv is None else argv)[0]).read_text())
    res = {"cells": {}}
    for cell, c in man["cells"].items():
        rows = [read_row(Path(s)) for s in c.get("rows", [])]
        bad = validity(c, c.get("rows", []), c.get("table"))
        res["cells"][cell] = {"policy": c["policy"], "knobs": c.get("knobs", {}), "valid": not bad, "invalid_why": bad,
                              "missing_rows": c.get("missing_rows", []),
                              "rows": summarize(rows) if rows else None,
                              "table": read_table(Path(c["table"])) if c.get("table") else None}
    (CAMP / "results" / "step5_read.json").write_text(json.dumps(res, indent=1) + "\n")
    L = ["# Leg slop, step 5: zero-shot sweep read (generated by `scripts/slop_read.py`)", "",
         "| Cell | Policy | Eps | Falls (stand / walk) | Holds | abs h err median / p90 (cm) | within 2 cm | residual share / mean abs | "
         "R_h label share | Table stood (per cell) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for cell, c in res["cells"].items():
        r = c["rows"] or {}
        t = c["table"] or {}
        tab = "; ".join(f"{k.replace('stats_', '')} {v['n_stood']}/{v['n_envs']}" for k, v in t.items()) or "-"
        f = (lambda x, s=100.0, n=1: "-" if x is None else f"{x * s:.{n}f}")
        L.append(f"| {cell}{'' if c['valid'] else ' (INVALID)'} | {c['policy']} | {r.get('episodes', '-')} | "
                 f"{r.get('falls', '-')} ({r.get('falls_stand', '-')} / {r.get('falls_walk', '-')}) | {r.get('holds', '-')} | "
                 f"{f(r.get('h_err_abs_median_m'))} / {f(r.get('h_err_abs_p90_m'))} | {f(r.get('within_2cm_share'), 1, 2)} | "
                 f"{f(r.get('residual_share_mean'), 1, 3)} / {f(r.get('residual_abs_mean'), 1, 3)} | "
                 f"{f(r.get('rh_label_share_mean'), 1, 3)} | {tab} |")
    L += ["", "Settled height offset h_meas - h_cmd by commanded height (cm):", "",
          "| Cell | " + " | ".join(f"{h:.3f}" for h in sorted({h for c in res['cells'].values() if c['rows']
                                                                for h in c['rows']['h_off_by_cmd_m']})) + " |"]
    hs = sorted({h for c in res["cells"].values() if c["rows"] for h in c["rows"]["h_off_by_cmd_m"]})
    L.append("|---|" + "---|" * len(hs))
    for cell, c in res["cells"].items():
        if c["rows"]:
            m = c["rows"]["h_off_by_cmd_m"]
            L.append(f"| {cell} | " + " | ".join("-" if h not in m else f"{m[h] * 100:+.1f}" for h in hs) + " |")
    (CAMP / "results" / "step5_read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
