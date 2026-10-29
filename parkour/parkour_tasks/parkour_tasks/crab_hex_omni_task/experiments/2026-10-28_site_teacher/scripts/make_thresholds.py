#!/usr/bin/env python3
"""Build ``thresholds_site_v1.json`` (PLAN step 6, STOP 0) from its recorded sources -- never hand-typed (CPU).

    make_thresholds.py --draft  --out J                       every line except the primary rows (no gap read)
    make_thresholds.py --freeze --stop0 STOP0.json --out J    + primary rows / history-rule rows, frozen_at

Every value is either a PLAN default (``readout.thresholds_template()``), read from a recorded source, or computed
by one of the rules below; the inputs of each rule are written into the file's ``decisions`` block (readout.py
ignores that block). The rules were fixed before any T* flat-twin number was read (CHARTER 2026-10-29 STOP 0):

* ``stop0.ladders[kind].top_m`` = the kind's KINEMATIC ladder parameter (``site_terrains.LADDERS``; the one
  ``readout.KIND_CAP`` holds to its ``fk_reach.json`` cap) at the row's upper site difficulty (the manifest row's
  ``KRABBY_SITE_DIFF`` hi; eval rows draw ``d_site ~ U(lo, hi)``, DESIGN 3.2).
* ``gate_a.suite``: ``trained_translate`` = F19 p3b's trained categories that are translate categories
  (``gate_read.TRANSLATE``); ``R`` / ``Rg`` = ``thresholds.resolution_R`` / ``resolution_R_guard`` over the v1.2
  ``resolution_files`` (the inputs ``zero_kg_check`` reads).
* ``gate_e.crash_n`` = ``max(CRASH_FLOOR_N, CRASH_P99_MULT x p99)`` of the non-foot |F_xy| samples (body x step)
  outside fall windows on T*'s field_light rows, env seeds 1-2 POOLED (DESIGN 11.3 item 1, literally).
* ``gate_b.track_line[row]`` = ``max(TRACK_ANCHOR, m - TRACK_MARGIN)``, ``m`` = T*'s completed-episode median
  translate tracking ratio on the row (``readout.track_ratio_median``, es1-2) when T* completes at least
  ``TRACK_MIN_COMPLETED`` episodes there, else ``TRACK_ANCHOR``. The v1.2 0.70 tracking floor is the anchor (PLAN
  item 6): T*'s STUCK rows read 0.34-0.59 on this statistic (straddle 0.53, snags 0.59, ledge_up 0.34: full ratio on
  the holds away from the hazard, ~0.0-0.2 on the holds into it) and its free-walking field_hard rows 0.95 (p10
  0.87), so a row where T* completes by being stuck must never pull the line below the floor.
* ``stop1.slope_threshold`` = ``SLOPE_THRESHOLD`` levels per iteration (still gaining >= half a level per 1000 its).
* PRIMARY ROWS (``--freeze``): one per hazard family, in ``FAMILIES`` order; within a family the qualifying row
  (``readout --stop0`` ``qualifies``) with the lowest T* pooled completion (ties: the family's listed order). A
  family with no qualifying row contributes none (<= 3 primaries; none at all = HALT).
* HISTORY-RULE ROWS (settled 6): primary rows whose hazard the old 0.3 m scan resolves at the row's upper difficulty:
  max vertical extent <= ``HIST_DEPTH_MAX`` AND min lateral extent >= ``HIST_SIDE_MIN`` (``hazard_extent``).
* SECONDARY ROWS (``--freeze``): every candidate that is not primary -- REPORT ONLY (``readout.secondary_report``).

Read-out definitions fixed with these lines (CHARTER 2026-10-29 STOP 0, after the independent review; no new-teacher
number exists): gate b's gain is on ``gate_b.statistic`` = completed AND crossed (``readout.success_of``: root
reaches the tile's ``tile_cross_r``), the co-gate runs on the confirmation path too; gate e drops reset-frame deaths
(n_steps <= 1; equal sets per env seed or INVALID); gate c's validity is its own verdict (ABLATION_INVALID) and a
missing validity row is INCOMPLETE; paired site rows must share terrain and spawns, cross-teacher pairs the launcher
and recorder; gate d's classes use the v1 window for every network, moving-command states, the suite bank's moving
states as the one reference, and the drop (not the pad) on ledge_down (``probes.py``).

``--freeze`` REFUSES (exit 1) unless the STOP-0 read has every candidate OK, both validity rows OK and passing (a
failing T* validity is a HALT: the PLAN has no rule for it), the frozen attribution rules, and >= 1 primary row.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
OUT_DEFAULT = CAMP / "thresholds_site_v1.json"
ROWS_ROOT = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
SITEMAN = CAMP / "manifests" / "scenarios_site.yaml"
SITE_TERRAINS = CAMP.parents[4] / "parkour_isaaclab" / "terrains" / "omni" / "site_terrains.py"
V12_INPUTS = CAMP.parent / "2026-10-16_task4_pipeline" / "threshold_inputs_v1_2.yaml"
F19_PLAN = CAMP.parent / "2026-10-16_task4_pipeline" / "F19" / "plan.json"

NAMES = {"tstar": "SITE6_tstar", "pilot": "SITE7_pilot", "new": "SITE9_new", "new_b": "SITE9_newB"}
CKPTS = {"tstar": "model_25992.pt"}
CANDIDATE_KINDS = ("pits", "trench", "ledge_down", "ledge_up", "terraces", "snags", "rubble")   # T* pooled <= 0.60
#: the kinematic ladder parameter per kind (the one readout.KIND_CAP holds to a cap; pits: none)
KIN_PARAM = {"trench": "width_m", "ledge_down": "height_m", "ledge_up": "height_m", "terraces": "riser_m",
             "snags": "height_m", "straddle": "height_m", "rubble": "height_max_m", "pits": None}
CRASH_FLOOR_N, CRASH_P99_MULT = 50.0, 3.0
TRACK_ANCHOR, TRACK_MARGIN, TRACK_MIN_COMPLETED = 0.70, 0.10, 20
SLOPE_THRESHOLD = 5e-4
FAMILIES = (("void", ("trench", "pits")), ("step", ("ledge_down", "terraces", "ledge_up")),
            ("clutter", ("snags", "rubble")))
HIST_DEPTH_MAX, HIST_SIDE_MIN = 0.21, 0.30
#: the attribution rules frozen before T*'s site rows were read (CHARTER 2026-10-28, attribution.rules_sha256)
RULES_SHA256_PREFIX = "a7a00911"
#: T*'s rows pair with the new teacher's only at T*'s step-6 code_sha / eval_sha (readout.build_problems). If either
#: moves before step 9, every T* row step 9 needs is re-run under this name and ``names.tstar`` is set to it (the
#: one pre-registered edit of the frozen file; recorded in CHARTER when used)
TSTAR_RERUN = {"name": "SITE9_tstar", "when": "code_sha or eval_sha differs from T*'s step-6 rows at step 9"}


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RO = _load(HERE / "readout.py", "site_teacher_readout")
AT = RO.AT


def ladders_module():
    """``site_terrains`` pulls Isaac Lab in at import; read its pure LADDERS literal from the source instead."""
    import ast  # noqa: PLC0415
    tree = ast.parse(SITE_TERRAINS.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LADDERS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError(f"no LADDERS literal in {SITE_TERRAINS}")


def manifest_rows() -> dict:
    return {r["id"]: r for r in yaml.safe_load(SITEMAN.read_text())["scenarios"]}


def site_diff(rowdef: dict) -> tuple[float, float]:
    env = rowdef.get("env") or rowdef.get("env_vars") or {}
    lo, hi = (float(x) for x in str(env["KRABBY_SITE_DIFF"]).split(":"))
    return lo, hi


def at_d(rng, d: float) -> float:
    lo, hi = rng
    return float(lo + (hi - lo) * d)


def hazard_extent(kind: str, lad: dict, d: float) -> dict:
    """(max vertical extent, min lateral extent) of a kind's hazard at site difficulty ``d`` (DESIGN 3.3 layouts)."""
    if kind == "pits":
        return {"vertical_m": at_d(lad["depth_m"], d), "lateral_m": 0.9 * at_d(lad["side_m"], d)}
    if kind == "trench":
        return {"vertical_m": at_d(lad["depth_m"], d), "lateral_m": at_d(lad["width_m"], d)}
    if kind in ("ledge_down", "ledge_up"):
        return {"vertical_m": at_d(lad["height_m"], d), "lateral_m": 1.7}           # the pad disc
    if kind == "terraces":
        return {"vertical_m": 2 * at_d(lad["riser_m"], d), "lateral_m": 0.6}        # 0 -> a -> 2a; ring width 0.6
    if kind == "snags":
        return {"vertical_m": at_d(lad["height_m"], d), "lateral_m": 0.16}          # rail width
    if kind == "rubble":
        return {"vertical_m": at_d(lad["height_max_m"], d), "lateral_m": 0.32}      # 4 px cells
    if kind == "straddle":
        return {"vertical_m": at_d(lad["height_m"], d), "lateral_m": 0.25}
    raise KeyError(kind)


def crash_rule(lr: Path) -> dict:
    import numpy as np  # noqa: PLC0415
    vals, stamps = [], []
    for es in (1, 2):
        r = RO.row(lr, NAMES["tstar"], "field_light__omni", es, ckpt=CKPTS["tstar"])
        if r["status"] != "OK":
            raise RuntimeError(f"crash rule input not OK: {r['label']} {r['problems']}")
        st = Path(r["stamp"])
        stamps.append(str(st))
        eps = AT.load_episodes(st)
        AT.attach_crash(eps, AT.load_crash(st / "site_rec"))
        for ep in eps:
            stop = AT.fall_window(ep)[0] if AT.is_fall(ep) else ep["n_steps"]
            vals.append(ep["crash"]["f_xy"][:stop].astype(np.float64).reshape(-1))
    v = np.concatenate(vals)
    q = {f"p{x * 100:g}": float(np.quantile(v, x)) for x in (0.5, 0.9, 0.99, 0.999, 0.9999)}
    nz = v[v > 0]
    return {"crash_n": max(CRASH_FLOOR_N, CRASH_P99_MULT * q["p99"]), "n_samples": int(v.size),
            "nonzero_share": float(nz.size / v.size), "quantiles": q,
            "nonzero_quantiles": {f"p{x * 100:g}": float(np.quantile(nz, x)) for x in (0.5, 0.9, 0.99)},
            "rule": f"max({CRASH_FLOOR_N} N, {CRASH_P99_MULT} x p99 of non-foot |F_xy| (body x step) outside fall "
                    "windows, T* field_light es1-2 pooled)", "stamps": stamps}


def track_rule(lr: Path, scenario: str) -> dict:
    st, ncomp = [], 0
    for es in (1, 2):
        r = RO.row(lr, NAMES["tstar"], scenario, es, ckpt=CKPTS["tstar"])
        if r["status"] != "OK":
            raise RuntimeError(f"track rule input not OK: {r['label']} {r['problems']}")
        st.append(r["stamp"])
        ncomp += sum(e["termination_reason"] == "schedule_complete" for e in RO.episode_list(Path(r["stamp"])))
    m = RO.track_ratio_median(st)
    use_m = m is not None and ncomp >= TRACK_MIN_COMPLETED
    line = max(TRACK_ANCHOR, m - TRACK_MARGIN) if use_m else TRACK_ANCHOR
    return {"line": round(line, 6), "tstar_median": m, "tstar_completed": ncomp, "median_used": use_m,
            "rule": f"max({TRACK_ANCHOR}, m - {TRACK_MARGIN}) if T* completes >= {TRACK_MIN_COMPLETED} else "
                    f"{TRACK_ANCHOR}"}


def suite_lines() -> dict:
    TH, GR, L = RO.TH, RO.GR, RO.L
    inputs = yaml.safe_load(V12_INPUTS.read_text())
    files = [str(L.absp(p)) for p in inputs["resolution_files"]]
    plan = json.loads(F19_PLAN.read_text())
    tt = [c for c in plan["stages"]["p3b"]["trained"] if c in GR.TRANSLATE]
    return {"trained_translate": tt, "R": TH.resolution_R(files), "Rg": TH.resolution_R_guard(files),
            "resolution_files": files}


def draft(lr: Path) -> dict:
    th = RO.thresholds_template()
    th["rows_root"] = str(lr)
    th["names"] = dict(NAMES)
    th["ckpts"] = dict(CKPTS)
    th["candidates"] = [f"site_{k}__omni" for k in CANDIDATE_KINDS]
    man = manifest_rows()
    lads = ladders_module()
    dec = {"rules": __doc__, "ladders": {}, "track": {}}
    for k in CANDIDATE_KINDS:
        sc = f"site_{k}__omni"
        lo, hi = site_diff(man[sc])
        p = KIN_PARAM[k]
        th["stop0"]["ladders"][k] = {"param": p, "d_hi": hi, "top_m": (at_d(lads[k][p], hi) if p else None)}
        dec["ladders"][k] = {"site_diff": [lo, hi], "ladder": lads[k], "extent_at_d_hi": hazard_extent(k, lads[k], hi)}
        dec["track"][sc] = track_rule(lr, sc)
        th["gate_b"]["track_line"][sc] = dec["track"][sc]["line"]
    s = suite_lines()
    th["gate_a"]["suite"].update(trained_translate=s["trained_translate"], R=s["R"], Rg=s["Rg"])
    dec["suite"] = {"resolution_files": s["resolution_files"], "trained_from": str(F19_PLAN) + " stages.p3b.trained"}
    cr = crash_rule(lr)
    th["gate_e"]["crash_n"] = cr["crash_n"]
    dec["crash"] = cr
    th["stop1"]["slope_threshold"] = SLOPE_THRESHOLD
    dec["payload_stage_read"] = "filled at step 8 with the new chain's p3b stage read (a path, not a line)"
    th["decisions"] = dec
    return th


class FreezeRefused(SystemExit):
    """STOP 0 cannot freeze: stage B not read, the validity control failed (HALT: the PLAN has no rule for a T*
    validity failure), no primary row (HALT), or the attribution rules are not the frozen ones."""


VALIDITY_ROWS = ("suite__omni", "field_light__omni")
VALIDITY_GAP_MAX = 0.05


def freeze_problems(stop0: dict, draft: dict, draft_sha256: str) -> list:
    """Every reason the STOP-0 read cannot be frozen into ``draft`` (empty = freeze). The read must be a ``--stop0``
    read OF THIS DRAFT (its thresholds sha), cover exactly the draft's candidates, carry both validity rows with the
    T* gap re-checked here (not the read's own flag), the frozen attribution rules, and a numeric T* success on every
    qualifying candidate."""
    out = []
    if stop0.get("mode") != "stop0":
        out.append(f"not a --stop0 read (mode {stop0.get('mode')!r})")
    rsha = (stop0.get("roots") or {}).get("thresholds_sha256")
    if rsha != draft_sha256:
        out.append(f"the STOP-0 read used thresholds {str(rsha)[:12]}, not this draft ({draft_sha256[:12]}): re-read")
    if not str(stop0.get("rules_sha256", "")).startswith(RULES_SHA256_PREFIX):
        out.append(f"attribution rules_sha256 {str(stop0.get('rules_sha256'))[:12]} != frozen {RULES_SHA256_PREFIX}")
    if set(stop0.get("candidates") or {}) != set(draft.get("candidates") or []):
        out.append("the read's candidates differ from the draft's")
    vc = stop0.get("validity_control") or {}
    if set(vc) != set(VALIDITY_ROWS):
        out.append(f"validity control rows {sorted(vc)} != {list(VALIDITY_ROWS)}")
    for sc, v in vc.items():
        if v.get("status") != "OK":
            out.append(f"validity control {sc}: {v.get('status')} ({v.get('why')}) -- wait for stage B, re-read")
            continue
        d = (v.get("gap") or {}).get("diff")
        if not isinstance(d, (int, float)) or d > VALIDITY_GAP_MAX + 1e-12:
            out.append(f"validity control {sc}: T* flat gap {d} > {VALIDITY_GAP_MAX} -- HALT, the user decides")
    for sc, v in (stop0.get("candidates") or {}).items():
        if v.get("status") != "OK":
            out.append(f"candidate {sc}: {v.get('status')} ({v.get('why')})")
        elif v.get("qualifies") and not isinstance(v.get("tstar_success_completed_and_crossed"), (int, float)):
            out.append(f"candidate {sc}: T* success not numeric ({v.get('tstar_success_completed_and_crossed')})")
    return out


def freeze(th: dict, stop0: dict, draft_sha256: str) -> dict:
    bad = freeze_problems(stop0, th, draft_sha256)
    if bad:
        raise FreezeRefused("FREEZE REFUSED:\n  " + "\n  ".join(bad))
    cand = stop0["candidates"]
    qual = {sc for sc, v in cand.items() if v.get("qualifies")}
    prim, fam_rec = [], {}
    for fam, kinds in FAMILIES:
        rows = [f"site_{k}__omni" for k in kinds]
        ok_rows = [sc for sc in rows if sc in qual]
        ok_rows.sort(key=lambda sc: (cand[sc]["completion"], rows.index(sc)))
        fam_rec[fam] = {"rows": rows, "qualifying": ok_rows, "picked": ok_rows[0] if ok_rows else None}
        if ok_rows:
            prim.append(ok_rows[0])
    if not prim:
        raise FreezeRefused("FREEZE REFUSED: no candidate row qualifies -- HALT (PLAN step 6), the user decides")
    th["primary"] = prim
    th["secondary"] = [sc for sc in th["candidates"] if sc not in prim]      # REPORT ONLY (readout.secondary_report)
    lads = ladders_module()
    hist, hrec = [], {}
    for sc in prim:
        k = AT.kind_of_scenario(sc)
        e = hazard_extent(k, lads[k], th["stop0"]["ladders"][k]["d_hi"])
        res = e["vertical_m"] <= HIST_DEPTH_MAX + 1e-9 and e["lateral_m"] >= HIST_SIDE_MIN - 1e-9
        hrec[sc] = {**e, "resolved_by_old_scan": res}
        if res:
            hist.append(sc)
    th["history_rule_rows"] = hist
    th["frozen_at"] = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    th["decisions"].update(
        families=fam_rec, history_rule=hrec, qualifying=sorted(qual),
        stop0_rules_sha256=stop0.get("rules_sha256"),
        validity_control={k: {"pass": v.get("pass"), "gap": (v.get("gap") or {}).get("diff"),
                              "se": (v.get("gap") or {}).get("se"), "n": (v.get("gap") or {}).get("n")}
                          for k, v in (stop0.get("validity_control") or {}).items()},
        candidates={sc: {k: v.get(k) for k in ("completion", "falls", "fall_window_rate", "base_rate", "base_source",
                                               "tstar_success_completed_and_crossed", "step0_dead", "conditions")}
                    | {"tstar_flat_gap": (v.get("tstar_flat_gap") or {}).get("diff"),
                       "scan_visible_share": (v.get("scan_visibility") or {}).get("share")}
                    for sc, v in cand.items()},
        tstar_rerun=TSTAR_RERUN)
    return th


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--draft", action="store_true")
    m.add_argument("--freeze", action="store_true")
    ap.add_argument("--stop0", type=Path, help="readout.py --stop0 --out JSON (with --freeze)")
    ap.add_argument("--draft-in", type=Path, help="the draft to freeze (default --out)")
    ap.add_argument("--rows-root", type=Path, default=ROWS_ROOT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args(argv)
    if a.draft:
        th = draft(a.rows_root)
    else:
        if a.stop0 is None:
            ap.error("--freeze needs --stop0")
        src = a.draft_in or a.out
        th = freeze(json.loads(src.read_text()), json.loads(a.stop0.read_text()), RO.L.sha256_file(src))
    a.out.write_text(json.dumps(th, indent=1, default=str) + "\n")
    print(json.dumps({k: th[k] for k in ("primary", "candidates", "history_rule_rows", "frozen_at")}, indent=1))
    print("track_line", th["gate_b"]["track_line"], "crash_n", th["gate_e"]["crash_n"],
          "slope", th["stop1"]["slope_threshold"], "suite translate", th["gate_a"]["suite"]["trained_translate"])
    print("ladders", {k: v["top_m"] for k, v in th["stop0"]["ladders"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
