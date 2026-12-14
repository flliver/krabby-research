#!/usr/bin/env python3
"""hw1124 full retrain, BAKE_PLAN step 3: the deploy ONNX pair of the H19 student pick (PICK c35000, 8327babd).

CPU only. The rough-terrain campaign's ``p2/p2_onnx.py`` ``export_and_check`` (rsd_onnx.py's export + onnx_parity.py,
unchanged: actions and latents within 1e-4 on the recorded G0 rollout, a network-equivalence check) with its
references re-pointed by attribute (nothing in that campaign is edited):

* the checkpoint = ``results/H19/p2/main/sel.json``'s pick (verdict SELECTED), read from the MAIN checkout's logs
  (hardlinked there by BAKE_PLAN step 2) and re-hashed;
* the io reference = the record's bundled ``policy/rt_12_student/omni_student_io.json`` (itself byte-equal to the RT
  campaign's PICK_6b48ef33 export, checked); the ONNX graphs are compared with that bundle (report only);
* the export goes to ``<MAIN>/parkour/outputs/omni_plan/hw1124_H19/onnx/PICK_<sha8>`` (never ``policy/``, never a
  non-empty dir), the record to ``results/H19/p2/main/onnx_PICK.json``.

    python -I -B hw_onnx.py [--dry]        exit 0 ok; 3 parity / io miss; 2 refused
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
EXPS = CAMP.parent
OMNI = EXPS.parent
MAIN = Path("/home/nickmagus/krabby/krabby-research")
P2_ONNX = EXPS / "2026-11-10_rough_terrain" / "p2" / "p2_onnx.py"
SEL = CAMP / "results" / "H19" / "p2" / "main" / "sel.json"
OUT_ROOT = MAIN / "parkour" / "outputs" / "omni_plan" / "hw1124_H19" / "onnx"
RECORD_OUT = CAMP / "results" / "H19" / "p2" / "main" / "onnx_PICK.json"
REF_BUNDLE = OMNI / "policy" / "rt_12_student"
REF_EXPORT = MAIN / "parkour" / "outputs" / "omni_plan" / "rough_terrain_p2" / "onnx" / "PICK_6b48ef33"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sel = json.loads(SEL.read_text())
    pk = sel.get("pick") or {}
    if sel.get("verdict") != "SELECTED" or not pk.get("sha256"):
        print(f"HW_ONNX refused: {SEL} verdict {sel.get('verdict')!r}, pick {pk.get('sha256')!r}")
        return 2
    wt = Path(pk["ckpt"])
    ck = MAIN / "parkour" / "logs" / wt.relative_to(wt.parents[3])      # .../logs/rsl_rl/<exp>/<run>/model_*.pt
    out_dir = OUT_ROOT / f"PICK_{pk['sha256'][:8]}"
    spec = importlib.util.spec_from_file_location("_hw_p2_onnx", str(P2_ONNX))
    P = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = P
    spec.loader.exec_module(P)
    P.C31000_IO = REF_BUNDLE / "omni_student_io.json"
    P.C31000_BUNDLE = REF_BUNDLE
    P.RSD_PICK_DIR = REF_EXPORT
    print(f"HW_ONNX plan: ck {ck} (sha {pk['sha256'][:8]}) -> {out_dir}; io reference {P.C31000_IO}; "
          f"record {RECORD_OUT}; parity record {P.RECORD}")
    if "--dry" in argv:
        return 0
    label = {"campaign": "hw1124 full retrain H19", "pick": {k: pk.get(k) for k in ("ckpt", "sha256")},
             "io_reference": "policy/rt_12_student (the record's C1S export; byte-equal to c31000's)"}
    return P.export_and_check(ck, pk["sha256"], out_dir, RECORD_OUT, label)


if __name__ == "__main__":
    sys.exit(main())
