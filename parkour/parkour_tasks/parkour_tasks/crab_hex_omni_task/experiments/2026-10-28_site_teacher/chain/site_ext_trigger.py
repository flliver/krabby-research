#!/usr/bin/env python3
"""PLAN step 8 / settled 10: the site stage's one +3000-iteration extension TRIGGER, read on the CPU (reads only).

    site_ext_trigger.py --spec chain/pipeline_site.yaml --run A [--field-hard] [--out J]
    site_ext_trigger.py --spec chain/pipeline_site.yaml --run-dir DIR [--out J]     any site-terrain run dir (the
                                                                                    offline validation: the pilot)

The rule is the spec's ``site_extension`` block (pre-registered before the pin; ``reader_sha256`` there is this
file's sha256):

slope    ``readout.tf_scalars`` + ``readout.stall_and_slope`` (the STOP-1 code path, unchanged) on the site stage's run
         dir, with ``thresholds_site_v1.json`` stop1 (``slope_window`` 1000 its, ``slope_threshold`` 5e-4 levels / it),
         over the spec's TRIGGER kinds only (``trigger_any.slope.kinds``: the 9 hazard columns, i.e. the kinds whose
         ``site_raster.SITE_KIND_POLICY`` is cross or void -- asserted here). ``readout.stall_and_slope`` sets
         ``rising`` on EVERY logged kind (it nulls only ``stalled`` on chests / walls): ``rising`` on an ignored kind
         (chests / walls: blockers; flat / field_sparse / field_dense: legacy promotion) is printed under ``ignored``
         and never triggers.
field    (``--field-hard``) ``gate_read.field_hard_line`` -- the function the site stage's gate reads -- on the
         recorded ``field_hard@1-4`` stamps (``<run>/stage_reads/p2a.rows.json``) against thresholds v1.2
         ``p2a.capability.field_hard`` (0.635). Fires on that value alone (settled 10).

Exit 0 = no trigger, 3 = the extension is triggered, 2 = cannot read (missing record / tag / window): never a guess.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent                      # CAMP/chain
CAMP = HERE.parent
OMNI = CAMP.parent.parent                                   # crab_hex_omni_task
SITE_STAGE = "p2a"
PRE = "Metrics/base_parkour/site_level/"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


RO = _load(CAMP / "scripts" / "readout.py", "site_teacher_readout")       # loads tp_gate_read / tp_lib as pipeline.py
GR, L = RO.GR, RO.L
SR = _load(OMNI / "mdp" / "site_raster.py", "site_teacher_site_raster")


def hazard_kinds() -> list[str]:
    """The kinds with their own hazard curriculum column: SITE_KIND_POLICY cross or void (DESIGN 7.2)."""
    return [k for k, p in zip(SR.SITE_KINDS, SR.SITE_KIND_POLICY) if p in (SR.POLICY_CROSS, SR.POLICY_VOID)]


def slope_read(run_dir: Path, ext: dict, s1: dict, *, head_iter: int | None) -> dict:
    sl = ext["trigger_any"]["slope"]
    kinds = list(sl["kinds"])
    problems = []
    if kinds != hazard_kinds():
        problems.append(f"spec trigger kinds {kinds} != the hazard columns {hazard_kinds()}")
    if (sl["slope_threshold"], sl["slope_window"]) != (s1["slope_threshold"], s1["slope_window"]):
        problems.append(f"spec slope rule {sl['slope_threshold']}/{sl['slope_window']} != thresholds_site_v1.json "
                        f"stop1 {s1['slope_threshold']}/{s1['slope_window']}")
    sc = RO.tf_scalars(run_dir)
    per = RO.stall_and_slope(sc, s1)
    out = {"run_dir": str(run_dir), "kinds": {}, "ignored": {}, "problems": problems}
    for k in kinds:
        tag = PRE + k
        if tag not in sc or "slope_per_it" not in per.get(k, {}):
            problems.append(f"{tag}: not logged (or < 2 points in the window)")
            continue
        st = sc[tag][0]
        lo, hi = int(st.min()), int(st.max())
        if hi - sl["slope_window"] + 1 < lo:
            problems.append(f"{tag}: the {sl['slope_window']}-it window is longer than the logged run ({lo}..{hi})")
        if head_iter is not None and abs(hi - head_iter) > 1:
            problems.append(f"{tag}: last logged it {hi} is not the recorded head's {head_iter}")
        out["kinds"][k] = {"slope_per_it": per[k]["slope_per_it"], "rising": bool(per[k]["rising"]),
                           "level_last_mean": per[k]["level_last_mean"], "window": [hi - sl["slope_window"] + 1, hi]}
    for k, rec in sorted(per.items()):
        if k not in kinds:
            out["ignored"][k] = {"slope_per_it": rec.get("slope_per_it"), "rising_by_readout": rec.get("rising"),
                                 "why": (ext["trigger_any"]["slope"].get("ignored_kinds") or {}).get(k, "not a "
                                                                                                         "trigger kind")}
    out["rising"] = sorted(k for k, v in out["kinds"].items() if v["rising"])
    out["trigger"] = bool(out["rising"]) if not problems else None
    return out


def field_hard_read(run_dir_A: Path, th_path: Path) -> dict:
    rows = json.loads((run_dir_A / "stage_reads" / f"{SITE_STAGE}.rows.json").read_text())
    keys = [f"field_hard@{es}" for es in (1, 2, 3, 4)]
    miss = [k for k in keys if k not in rows]
    if miss:
        return {"problems": [f"no recorded {miss}"], "trigger": None}
    stamps = [Path(rows[k]["stamp"]) for k in keys]
    ln = GR.field_hard_line(SITE_STAGE, stamps, GR.Thresholds.load(th_path))
    if ln.get("missing"):
        return {"problems": [ln.get("why")], "trigger": None, "line": ln}
    return {"value": ln.get("value"), "line": ln.get("line"), "pass": bool(ln.get("pass")),
            "per_env_seed": ln.get("per_env_seed"), "n": ln.get("n"), "stamps": [str(s) for s in stamps],
            "trigger": not bool(ln.get("pass")), "problems": []}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", default=None, help="the pipeline run (its site stage's recorded head and rows)")
    g.add_argument("--run-dir", type=Path, default=None, help="a site-terrain run dir (validation; slope only)")
    ap.add_argument("--field-hard", action="store_true", help="also read the field_hard trigger (--run only)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    spec_path = a.spec.resolve()
    d = L.load_yaml(spec_path)
    ext = d["site_extension"]
    site_th = (spec_path.parent / ext["trigger_any"]["slope"]["thresholds_file"]).resolve()
    s1 = json.loads(site_th.read_text())["stop1"]
    # readout.py (campaign scripts/, outside the chain lock by design) carries the slope code: its sha is recorded so
    # the read can be checked against the readout of the pin (CHARTER)
    res = {"spec": str(spec_path), "spec_sha256": sha256(spec_path), "reader_sha256": sha256(Path(__file__)),
           "readout_sha256": sha256(CAMP / "scripts" / "readout.py"),
           "thresholds_site": str(site_th), "thresholds_site_sha256": sha256(site_th), "problems": []}
    if ext.get("reader_sha256") != res["reader_sha256"]:
        res["problems"].append(f"site_extension.reader_sha256 {str(ext.get('reader_sha256'))[:12]} != this file's "
                               f"{res['reader_sha256'][:12]}: the pre-registered reader changed")
    head_iter, rd_A = None, None
    if a.run is not None:
        rd_A = (spec_path.parent / d["runs"][a.run]["dir"]).resolve()
        sr = rd_A / "stage_reads" / f"{SITE_STAGE}.json"
        if not sr.is_file():
            res["problems"].append(f"no recorded site-stage head ({sr})")
            run_dir = None
        else:
            head = json.loads(sr.read_text())
            run_dir, head_iter = Path(head["run_dir"]), int(head["iteration"])
            res["head"] = {k: head.get(k) for k in ("ckpt", "iteration", "sha256", "code_sha")}
    else:
        run_dir = a.run_dir.resolve()
        if a.field_hard:
            ap.error("--field-hard needs --run")
    if run_dir is not None:
        res["slope"] = slope_read(run_dir, ext, s1, head_iter=head_iter)
        res["problems"] += res["slope"]["problems"]
    if a.field_hard and rd_A is not None:
        th = (spec_path.parent / d["thresholds"]["file"]).resolve()
        res["field_hard"] = field_hard_read(rd_A, th)
        res["problems"] += res["field_hard"]["problems"]
    trig = [k for k in ("slope", "field_hard") if (res.get(k) or {}).get("trigger")]
    res["triggered_by"] = trig
    res["extend"] = None if res["problems"] else bool(trig)
    txt = json.dumps(res, indent=1, default=str)
    if a.out is not None:
        a.out.write_text(txt + "\n")
    print(txt)
    print(f"SITE_EXT_TRIGGER extend={res['extend']} triggered_by={trig} problems={len(res['problems'])}")
    if res["problems"]:
        return 2
    return 3 if trig else 0


if __name__ == "__main__":
    sys.exit(main())
