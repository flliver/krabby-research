#!/usr/bin/env python3
"""Build the step-9 FILL COPY of ``thresholds_site_v1_2.json`` -- the frozen file is never edited (CPU).

    make_step9_fill.py [--out J]              write the fill copy (default CAMP/thresholds_site_v1_2_fill9.json);
                                              refuses unless v1 / v1.1 / v1.2 are the pinned files and
                                              ``make_thresholds_v1_2.check()`` is OK; refuses an existing --out
    make_step9_fill.py --check [J] [--json P] re-derive and prove: J == dumps(v1.2 + exactly the two pre-registered
                                              changes) byte for byte, the key-by-key diff v1.2 -> J is exactly those
                                              two leaves, the TSTAR_RERUN condition holds on disk, and the payload
                                              stage read is seed A's p3b gate file of the SITE9_new head
Both modes print the frozen v1.2 sha256 and the fill copy's sha256 on their last line.

THE TWO DIFFERENCES (and nothing else; ``provenance`` stays v1.2's verbatim, so the proof lives in --check's JSON and
the CHARTER entry, never in the file):

1. ``names.tstar``: ``SITE6_tstar`` -> ``SITE9_tstar``. The pre-registered TSTAR_RERUN switch, recorded in the
   frozen file itself at ``decisions.tstar_rerun`` (make_thresholds.TSTAR_RERUN; CHARTER 2026-10-29 STOP 0 "T* rows
   pair only at their step-6 code_sha / eval_sha; if either moves before step 9, the T* rows step 9 needs are re-run
   as SITE9_tstar (the one pre-registered edit of the frozen file)"). Its condition is checked on disk: no SITE6_tstar
   stamp is at the p3b head's (code_sha, eval_sha); every SITE9_tstar stamp is.
2. ``gate_a.payload.stage_read``: null -> ``CAMP/chain/A/gates/p3b.json`` (CHARTER 2026-10-29 "Step-9 fill and
   identities"; ``chain/pipeline_site.yaml`` step9_handoff.payload_stage_read is the same absolute path). Its top-level
   ``max_stable`` is what ``readout.gate_a_payload`` reads (``stage_reads/p3b.json`` has none).

Every other null stays null: ``stop0.ladders.pits.param`` / ``top_m`` (STOP 0 only) and ``gate_e.abs_line`` (dropped
on purpose by v1.1). ``names.new`` is already ``SITE9_new``; ``ckpts`` keeps only ``tstar`` (adding ``ckpts.new`` would
be a third, non-pre-registered difference -- the new teacher's identity is checked per stamp by the step-9 queue).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
V1_2 = CAMP / "thresholds_site_v1_2.json"
OUT = CAMP / "thresholds_site_v1_2_fill9.json"
#: CHARTER 2026-10-30 "R7 spec delta locked, shallow gate built (thresholds v1.2)": 5ff06a2a...
V1_2_SHA256 = "5ff06a2aad8fb2de1468b2430c0057f15d515cee261e32745c16044ccfb5cb3d"
STAGE_READ = CAMP / "chain" / "A" / "gates" / "p3b.json"
SPEC = CAMP / "chain" / "pipeline_site.yaml"
ROWS_LR = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
#: the SITE9_new identity (CHARTER 2026-10-31 decision 3: seed A p3b model_28992.pt, 26bef775...)
NEW_CKPT = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
                "crab_hex_omni_teacher/2026-10-31_09-56-26_seed19_X08_p3b_A15pB/model_28992.pt")
NEW_SHA256 = "26bef775daf92cb4d0dede37d7cd61f51fa1180d5c2716b1ffc733f7068e5a27"
TSTAR_RERUN_NAME = "SITE9_tstar"
OLD_TSTAR_NAME = "SITE6_tstar"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M12 = _load(HERE / "make_thresholds_v1_2.py", "site_teacher_make_thresholds_v1_2")
M11 = M12.M11
leaf_diff, dumps = M11.leaf_diff, M11.dumps


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def allowed_diff() -> list:
    """v1.2 -> fill in ``leaf_diff``'s format (its ``v1`` / ``v1_1`` fields = v1.2 / fill), in file key order."""
    return [{"path": ["names", "tstar"], "op": "changed", "v1": OLD_TSTAR_NAME, "v1_1": TSTAR_RERUN_NAME},
            {"path": ["gate_a", "payload", "stage_read"], "op": "changed", "v1": None, "v1_1": str(STAGE_READ)}]


def build(v12: dict) -> dict:
    """v1.2 plus exactly the two pre-registered changes (refuses when v1.2 is not in the state they apply to)."""
    tr = (v12.get("decisions") or {}).get("tstar_rerun") or {}
    if tr.get("name") != TSTAR_RERUN_NAME:
        raise ValueError(f"v1.2 decisions.tstar_rerun.name is {tr.get('name')!r}, not {TSTAR_RERUN_NAME!r}")
    if v12["names"].get("tstar") != OLD_TSTAR_NAME:
        raise ValueError(f"v1.2 names.tstar is {v12['names'].get('tstar')!r}, not {OLD_TSTAR_NAME!r}")
    if v12["gate_a"]["payload"].get("stage_read") is not None:
        raise ValueError("v1.2 gate_a.payload.stage_read is not null")
    f = copy.deepcopy(v12)
    f["names"]["tstar"] = tr["name"]
    f["gate_a"]["payload"]["stage_read"] = str(STAGE_READ)
    return f


def _builds(name: str) -> dict:
    """{(code_sha, eval_sha): [stamp, ...]} over every complete stamp (tp_row.json) of a rows NAME."""
    out = {}
    for tp in sorted((ROWS_LR / name).glob("*/seed*/*/tp_row.json")):
        cs = tp.parent / "code_state.json"
        c = json.loads(cs.read_text()) if cs.is_file() else {}
        out.setdefault((c.get("code_sha"), c.get("eval_sha")), []).append(str(tp.parent.relative_to(ROWS_LR)))
    return out


def facts() -> dict:
    """The on-disk facts the two changes rest on (TSTAR_RERUN condition; the stage read and its head)."""
    probs = []
    sr = json.loads(STAGE_READ.read_text())
    head = sr.get("head") or {}
    hb = (head.get("code_sha"), head.get("eval_sha"))
    if sr.get("stage") != "p3b" or sr.get("max_stable") is None:
        probs.append(f"{STAGE_READ}: stage {sr.get('stage')!r} max_stable {sr.get('max_stable')!r} (want p3b, non-null)")
    if head.get("ckpt") != str(NEW_CKPT) or head.get("sha256") != NEW_SHA256:
        probs.append(f"{STAGE_READ}: head {head.get('ckpt')} / {head.get('sha256')} is not SITE9_new {NEW_CKPT} / "
                     f"{NEW_SHA256}")
    ck_sha = sha256_file(NEW_CKPT) if NEW_CKPT.is_file() else None
    if ck_sha != NEW_SHA256:
        probs.append(f"{NEW_CKPT}: sha256 {ck_sha} != {NEW_SHA256}")
    hand = (yaml.safe_load(SPEC.read_text()).get("step9_handoff") or {}).get("payload_stage_read")
    if hand != str(STAGE_READ):
        probs.append(f"{SPEC.name} step9_handoff.payload_stage_read {hand!r} != {STAGE_READ}")
    old, new = _builds(OLD_TSTAR_NAME), _builds(TSTAR_RERUN_NAME)
    if not old:
        probs.append(f"no {OLD_TSTAR_NAME} stamps")
    if hb in old:
        probs.append(f"TSTAR_RERUN condition does not hold: {len(old[hb])} {OLD_TSTAR_NAME} stamps are at the p3b "
                     f"head's build {str(hb[0])[:12]} / {str(hb[1])[:12]}")
    if set(new) - {hb}:
        probs.append(f"{TSTAR_RERUN_NAME} stamps at other builds: "
                     f"{ {f'{str(c)[:12]}/{str(e)[:12]}': v for (c, e), v in new.items() if (c, e) != hb} }")
    return {"problems": probs, "stage_read": str(STAGE_READ), "max_stable": sr.get("max_stable"),
            "stage_verdict": sr.get("verdict"), "head_ckpt": head.get("ckpt"), "head_sha256": head.get("sha256"),
            "ckpt_file_sha256": ck_sha, "head_build": {"code_sha": hb[0], "eval_sha": hb[1]},
            "site6_tstar_builds": {f"{c} / {e}": len(v) for (c, e), v in old.items()},
            "site9_tstar_builds": {f"{c} / {e}": len(v) for (c, e), v in new.items()},
            "spec_step9_handoff_payload_stage_read": hand}


def check(path: Path = OUT) -> dict:
    probs = []
    v12_sha = sha256_file(V1_2)
    if v12_sha != V1_2_SHA256:
        probs.append(f"v1.2 sha256 {v12_sha} != pinned {V1_2_SHA256}")
    c12 = M12.check()
    if not c12["ok"]:
        probs.append(f"make_thresholds_v1_2.check(): {c12['problems']}")
    v12 = json.loads(V1_2.read_text())
    raw = Path(path).read_text()
    fill = json.loads(raw)
    try:
        want = dumps(build(v12))
    except ValueError as e:
        want = None
        probs.append(f"build(v1.2) refused: {e}")
    if want is not None and raw != want:
        probs.append("the fill copy is not dumps(v1.2 + the two pre-registered changes) byte for byte")
    diff = leaf_diff(v12, fill)
    if diff != allowed_diff():
        probs.append(f"key-by-key diff v1.2 -> fill is not exactly the two pre-registered leaves: {diff}")
    if fill.get("provenance") != v12.get("provenance"):
        probs.append("provenance differs from v1.2's")
    if (fill.get("names") or {}).get("new") != "SITE9_new" or set(fill.get("ckpts") or {}) != {"tstar"}:
        probs.append(f"names.new / ckpts not v1.2's: {fill.get('names')} {fill.get('ckpts')}")
    if (fill.get("gate_a") or {}).get("shallow_rows") is None:
        probs.append("no gate_a.shallow_rows (readout_v1_2 --gates es12 would refuse)")
    fx = facts()
    probs += fx["problems"]
    return {"ok": not probs, "problems": probs, "v1_2": str(V1_2), "v1_2_sha256": v12_sha,
            "v1_2_sha256_pinned": V1_2_SHA256, "v1_2_check_ok": c12["ok"], "fill": str(path),
            "fill_sha256": sha256_file(path), "diff_v1_2_to_fill": diff, "allowed": allowed_diff(),
            "remaining_nulls_unchanged": ["stop0.ladders.pits.param", "stop0.ladders.pits.top_m", "gate_e.abs_line"],
            "facts": fx}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", nargs="?", const=OUT, type=Path, default=None, metavar="J")
    ap.add_argument("--json", type=Path, default=None, help="--check: also write the proof here")
    a = ap.parse_args(argv)
    if a.check is not None:
        res = check(a.check)
        if a.json:
            a.json.parent.mkdir(parents=True, exist_ok=True)
            a.json.write_text(json.dumps(res, indent=1, default=str) + "\n")
        for p in res["problems"]:
            print(f"STEP9_FILL problem: {p}")
        print(f"STEP9_FILL {'OK' if res['ok'] else 'BAD'} v1.2 sha256 {res['v1_2_sha256']} fill sha256 "
              f"{res['fill_sha256']} diff {json.dumps([('.'.join(d['path']), d['v1'], d['v1_1']) for d in res['diff_v1_2_to_fill']])}"
              f" max_stable {res['facts']['max_stable']}")
        return 0 if res["ok"] else 1
    v12_sha = sha256_file(V1_2)
    if v12_sha != V1_2_SHA256:
        print(f"REFUSED: {V1_2} sha256 {v12_sha} != pinned {V1_2_SHA256}")
        return 1
    c12 = M12.check()
    if not c12["ok"]:
        print(f"REFUSED: make_thresholds_v1_2.check() failed: {c12['problems']}")
        return 1
    fx = facts()
    if fx["problems"]:
        print("REFUSED: " + "; ".join(fx["problems"]))
        return 1
    if a.out.exists():
        print(f"REFUSED: {a.out} exists (--check proves the file on disk; rebuild only by deleting it deliberately)")
        return 1
    a.out.write_text(dumps(build(json.loads(V1_2.read_text()))))
    print(f"STEP9_FILL wrote {a.out}: v1.2 sha256 {v12_sha} fill sha256 {sha256_file(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
