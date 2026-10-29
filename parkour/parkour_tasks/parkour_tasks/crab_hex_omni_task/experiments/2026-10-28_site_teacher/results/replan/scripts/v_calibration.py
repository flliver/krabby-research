#!/usr/bin/env python3
"""V calibration on T* (CPU, T* data only; no pilot-2 number exists): CHARTER 2026-10-29 "R2 done; review; four
decisions", decision 1.

V is computed through ``readout.episode_probe`` itself (the code that will read pilot-2's es1 blocker row) on T*'s
SITE6_tstar ``site_blockers__omni`` rows es1 and es2:

  value                          share of the crash episodes whose first crash step t lies in a GB TRUE run [on, t]
                                 with v1's rectangle trigger TRUE at some step s, on <= s <= t - round(lead_s / dt)
  report_onset_as_written        the trigger in the rectangle at the run's onset (PLAN_rev1 as written)
  report_any_step_of_run_in_rect the trigger in the rectangle at any step of [on, t]
  report_lead_s_quantiles        p10 / p50 / p90 s from the run's first in-rect step to the crash

The V block (line / rect / lead_s) is the lines file's when it carries ``lead_s`` (asserted equal to
``readout.stop1b_lines_template``'s), else the template's (the calibration runs before the re-freeze).

    v_calibration.py [--out results/replan/v_calibration.json]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent                     # results/replan/scripts
CAMP = HERE.parents[2]                                     # 2026-10-28_site_teacher
OUT = HERE.parent / "v_calibration.json"
TSTAR = "SITE6_tstar"
ROW = "site_blockers__omni"
ESS = (1, 2)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    ro_path = CAMP / "scripts" / "readout.py"
    ro = _load(ro_path, "site_readout")
    LN = json.loads(ro.LINES.read_text())
    tv = ro.stop1b_lines_template(None)["v"]
    if "lead_s" in (LN.get("v") or {}):
        if LN["v"] != tv:
            raise SystemExit(f"lines v block {LN['v']} != readout template {tv}")
        src = f"lines file ({ro.LINES.name})"
    else:
        LN["v"] = tv
        src = "readout.stop1b_lines_template (the lines file predates lead_s)"
    ctx = ro.stop1b_ctx(LN, None, extra_names={"t6": TSTAR})
    out = {"what": "V calibration on T* (CHARTER 2026-10-29 R2 entry, decision 1); T* data only",
           "tstar": TSTAR, "row": ROW, "v_block": LN["v"], "v_block_source": src,
           "readout_sha256": _sha(ro_path), "lines_file": str(ro.LINES), "lines_sha256": _sha(ro.LINES),
           "rows": {}}
    for es in ESS:
        r = ctx.r("t6", ROW, es)
        if not ro.ok(r):
            raise SystemExit(f"{TSTAR} {ROW} es{es}: {ro.not_ok(r)}")
        res = ro.episode_probe(Path(r["stamp"]), LN)
        v = res["v"]
        out["rows"][f"es{es}"] = {"stamp": str(r["stamp"]), "n_live": res["n_live"],
                                  "crash_episodes": res["crash_episodes"], "v": v}
        lq = v["report_lead_s_quantiles"] or {}
        print(f"V_CAL es{es} value {v['value']:.3f} n {v['n_first_crash_gb_true']} in {v['trigger_in_rect']} "
              f"lead p10/p50/p90 {lq.get('p10')}/{lq.get('p50')}/{lq.get('p90')} s "
              f"onset_as_written {v['report_onset_as_written']:.3f} any_step {v['report_any_step_of_run_in_rect']:.3f}",
              flush=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"WROTE {a.out} sha256 {_sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
