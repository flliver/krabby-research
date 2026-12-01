#!/usr/bin/env python3
"""Leg slop, PLAN step 3: read the three ``slop_kit_check.py`` records against the pre-registered lines (CHARTER
"Step 3 pre-registration" + its 21:20 revision). CPU, stdlib only.

    python -I -B slop_kit_read.py <step3 dir with rigid/ spring/ offsets/>  -> results/step3_check.{json,md}
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

CAMP = Path(__file__).resolve().parents[1]
IN = 0.0254
LOAD_MIN_N = 20.0


def load(d: Path) -> dict:
    return json.loads((d / "slop_kit_check.json").read_text())


def flat(x):
    return [v for row in x for v in row]


def hang_lines(r: dict, offsets: bool) -> dict:
    h = r["hang"]
    out = {"live_vs_target": h["live_minus_target_deg"],
           "pass_live": h["live_minus_target_deg"]["hip_absmax"] <= 0.15 and h["live_minus_target_deg"]["knee_absmax"] <= 0.3}
    if h.get("pred_phys_err_deg") is not None:
        out["pred_phys_err_deg"] = h["pred_phys_err_deg"]
        out["pass_offsets"] = max(h["pred_phys_err_deg"].values()) <= 0.01
    if h.get("enc_minus_cmd_deg") is not None:
        out["enc_minus_cmd_deg"] = h["enc_minus_cmd_deg"]
        out["pass_encoder"] = max(h["enc_minus_cmd_deg"].values()) <= 0.5
    return out


def yaw_lines(r: dict) -> dict:
    y = r["yaw"]
    draws = (r["hang"].get("slop_draws") or {})
    band = draws.get("band_yaw")
    sw, tk = flat(y["swing_deg"]), flat(y["two_T_over_kp_deg"])
    if band is None:
        free = [s - t for s, t in zip(sw, tk)]
        return {"rigid_swing_minus_2T_over_kp_deg_absmax": max(abs(x) for x in free),
                "pass": max(abs(x) for x in free) <= 0.1}
    full = [2.0 * math.degrees(b) for b in flat(band)]
    ok = [abs((s - t) - f) <= max(0.15 * f, 0.1) for s, t, f in zip(sw, tk, full)]
    errs = [(s - t) - f for s, t, f in zip(sw, tk, full)]
    return {"n": len(ok), "share_ok": sum(ok) / len(ok), "err_deg_median": st.median(errs),
            "err_deg_min": min(errs), "err_deg_max": max(errs), "pass": sum(ok) / len(ok) >= 0.9}


def lower_lines(r: dict, bracket: bool) -> dict:
    L = r["lower"]
    comp, lo, hi, f = (flat(L[k]) for k in ("compression_in", "pred_pinned_in", "pred_free_in", "foot_load_n"))
    idx = [i for i, (c, ff) in enumerate(zip(comp, f)) if c == c and ff == ff and ff > LOAD_MIN_N]
    ok = [lo[i] - 0.25 <= comp[i] <= hi[i] + 0.25 for i in idx]
    out = {"n_touching": len(idx), "share_ok": (sum(ok) / len(ok)) if ok else None,
           "misses": [{"leg": i, "comp_in": comp[i], "pinned_in": lo[i], "free_in": hi[i], "load_n": f[i]}
                      for i, o in zip(idx, ok) if not o][:12],
           "pass": bool(ok) and sum(ok) / len(ok) >= 0.9,
           "run8_delta_in_median": st.median([d for d in flat(L["delta_in"]) if d == d]) if any(
               d == d for d in flat(L["delta_in"])) else None}
    kv = (r["hang"].get("slop_draws") or {}).get("kv")
    if bracket and kv is not None:
        kvf = flat(kv)
        pairs = sorted((kvf[i], comp[i]) for i in idx)
        n3 = max(1, len(pairs) // 3)
        soft = st.mean(c for _, c in pairs[:n3])
        stiff = st.mean(c for _, c in pairs[-n3:])
        out["bracket"] = {"soft_third_kv": [pairs[0][0], pairs[n3 - 1][0]], "soft_mean_comp_in": soft,
                          "stiff_third_kv": [pairs[-n3][0], pairs[-1][0]], "stiff_mean_comp_in": stiff,
                          "pass": soft >= 2.5 and stiff <= 1.6}
    return out


def stand_lines(r: dict) -> dict:
    s = r["stand"]
    worst = max(max(s["roll_max_deg"]), max(s["pitch_max_deg"]))
    return {"worst_tilt_deg": worst, "belly_min_m": min(s["belly_min_m"]),
            "pass": worst <= 10.0 and min(s["belly_min_m"]) >= 0.05}


def main(argv=None) -> int:
    root = Path((sys.argv[1:] if argv is None else argv)[0])
    rig, spr, off = (load(root / n) for n in ("rigid", "spring", "offsets"))
    res = {
        "rigid": {"hang": hang_lines(rig, False), "yaw": yaw_lines(rig), "lower": lower_lines(rig, False),
                  "stand": stand_lines(rig)},
        "spring": {"knobs": spr["knobs"], "hang": hang_lines(spr, False), "yaw": yaw_lines(spr),
                   "lower": lower_lines(spr, True), "stand": stand_lines(spr)},
        "offsets": {"knobs": off["knobs"], "hang": hang_lines(off, True), "yaw": yaw_lines(off),
                    "lower": lower_lines(off, False), "stand": stand_lines(off)},
    }
    verdicts = {f"{p}.{k}.{kk}": v for p, d in res.items() for k, sub in d.items() if isinstance(sub, dict)
                for kk, v in ([("pass", sub["pass"])] if "pass" in sub else []) +
                [(x, sub[x]) for x in sub if x.startswith("pass_")] + (
                    [("bracket", sub["bracket"]["pass"])] if "bracket" in sub else [])}
    res["verdicts"] = verdicts
    res["all_pass"] = all(verdicts.values())
    (CAMP / "results" / "step3_check.json").write_text(json.dumps(res, indent=1) + "\n")
    lines = ["# Leg slop, step 3: Kit implementation check (generated by `scripts/slop_kit_read.py`)", "",
             f"**All pre-registered lines pass: {res['all_pass']}**", "", "| Line | Pass |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in verdicts.items()]
    lines += ["", "```json", json.dumps({k: v for k, v in res.items() if k != "verdicts"}, indent=1), "```", ""]
    (CAMP / "results" / "step3_check.md").write_text("\n".join(lines))
    print(json.dumps(verdicts, indent=1))
    print("ALL_PASS", res["all_pass"])
    return 0 if res["all_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
