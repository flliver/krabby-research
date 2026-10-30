#!/usr/bin/env python3
"""Gate e on pilot-2 vs T* under thresholds v1 and v1.1 (CPU; CHARTER 2026-10-30 "STOP 1b decisions", decision 1).

    gate_e_v1_1_read.py [--ess 1 [2]] [--out results/stop1b/r6/gate_e_v1_1.json]

Arms as in MEMO_CRITIQUE.md §1 ("gate e as frozen, run on pilot-2 es1"): ``new`` = pilot2_lines.json
``names.pilot2`` (SITE7b_pilot2, ``model_27991.pt``), ``tstar`` = ``names.tstar`` (SITE9_tstar, ``model_25992.pt``,
T*'s rows at the new code), rows root = pilot2_lines.json ``rows_root``. Each thresholds file is loaded as is and only
``names`` / ``ckpts`` are overridden. ``--ess`` default: every env seed (1, 2) at which BOTH arms' blocker rows
resolve OK (es2 is queued in ``queue_r6_checks.sh``; a seed with only one arm is listed as missing, never half-read).
The two reads must carry identical crash / falls numbers (the change is one condition); the es1 v1 read is compared
with the critique's recorded one (``MEMO_CRITIQUE_rederive.json`` -> ``gate_e_pilot2_es1``) to 1e-12.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import copy  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
LINES = CAMP / "pilot2_lines.json"
CRIT = CAMP / "results" / "stop1b" / "diag" / "MEMO_CRITIQUE_rederive.json"
OUT = CAMP / "results" / "stop1b" / "r6" / "gate_e_v1_1.json"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RO = _load(HERE / "readout.py", "site_teacher_readout")
MK = _load(HERE / "make_thresholds_v1_1.py", "site_teacher_make_thresholds_v1_1")


def ctx_for(th_path: Path, ln: dict):
    th = copy.deepcopy(json.loads(Path(th_path).read_text()))
    th["names"] = {**th["names"], "new": ln["names"]["pilot2"], "tstar": ln["names"]["tstar"]}
    th["ckpts"] = {**(th.get("ckpts") or {}), "new": ln["ckpts"]["pilot2"], "tstar": ln["ckpts"]["tstar"]}
    return RO.Ctx(th, Path(ln["rows_root"]))


def both_ok(ctx, es: int) -> bool:
    sc = ctx.th["blocker_row"]
    return RO.ok(ctx.r("new", sc, es), ctx.r("tstar", sc, es))


def near(a, b, tol=1e-12) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ess", type=int, nargs="+", default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    ln = json.loads(LINES.read_text())
    probe = ctx_for(RO.THRESHOLDS, ln)
    avail = [es for es in (1, 2) if both_ok(probe, es)]
    ess = tuple(a.ess) if a.ess else tuple(avail)
    res = {"arms": {"new": ln["names"]["pilot2"], "tstar": ln["names"]["tstar"], "ckpts": probe.th["ckpts"]},
           "rows_root": ln["rows_root"], "ess": list(ess), "ess_available_both_arms": avail,
           "ess_missing": [es for es in (1, 2) if es not in avail],
           "proof_v1_1": MK.check(), "reads": {}}
    for tag, path in (("v1", RO.THRESHOLDS_V1), ("v1_1", RO.THRESHOLDS)):
        ctx = ctx_for(path, ln)
        e = RO.gate_e(ctx, "new", ess)
        res["reads"][tag] = {"thresholds": str(path), "thresholds_sha256": MK.sha256_file(path),
                             "gate_e": e, "rows": ctx.rows()}
    r1, r11 = res["reads"]["v1"]["gate_e"], res["reads"]["v1_1"]["gate_e"]
    same = all(r1.get(k) == r11.get(k) for k in ("crash", "falls", "step0_dead", "step0_asymmetric",
                                                  "crash_rate_at_report_only"))
    res["numbers_identical_v1_vs_v1_1"] = same
    res["conditions_dropped"] = sorted(set(r1.get("conditions", {})) - set(r11.get("conditions", {})))
    res["conditions_added"] = sorted(set(r11.get("conditions", {})) - set(r1.get("conditions", {})))
    if ess == (1,) and CRIT.is_file():
        rec = json.loads(CRIT.read_text()).get("gate_e_pilot2_es1") or {}
        res["matches_critique_es1"] = bool(rec) and all(
            near(r1[s][k], rec[s][k]) for s in ("crash", "falls") for k in ("a", "b", "diff", "se")) \
            and r1["conditions"] == rec["conditions"] and r1["status"] == rec["status"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=str) + "\n")
    for tag in ("v1", "v1_1"):
        e = res["reads"][tag]["gate_e"]
        if "crash" not in e:
            print(f"GATE_E {tag} {e.get('status')} {e.get('why')}")
            continue
        print(f"GATE_E {tag} ess {list(ess)} {e['status']}: crash {e['crash']['a']:.4f} vs {e['crash']['b']:.4f} "
              f"({e['crash']['diff']:+.4f} SE {e['crash']['se']:.4f}); falls {e['falls']['a']:.4f} vs "
              f"{e['falls']['b']:.4f} ({e['falls']['diff']:+.4f} SE {e['falls']['se']:.4f}); n {e['crash']['n']}; "
              + "; ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in e["conditions"].items()))
    print(f"identical numbers {same}; dropped {res['conditions_dropped']}; added {res['conditions_added']}; "
          f"critique match {res.get('matches_critique_es1')}; proof {res['proof_v1_1']['ok']}; "
          f"missing es {res['ess_missing']}")
    return 0 if same and res["proof_v1_1"]["ok"] and not res["conditions_added"] else 1


if __name__ == "__main__":
    sys.exit(main())
