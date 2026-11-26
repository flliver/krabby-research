#!/usr/bin/env python3
"""hw1124 full retrain (2026-11-26): bring the NON-FROZEN fields of ``2026-10-13_stand_height/facts_hw1124.json`` up to
date with what the code derives on A15+B_hw1124 -- CPU only, no Kit, no settle re-run.

The file's ``frozen`` block (h_settled / h_min / h_max / the frozen K3 tops ...: what sh_core reads) stays BYTE-IDENTICAL:
this tool never rewrites it (it splices the new top-level keys after it and asserts the frozen bytes are unchanged).
Three of the frozen block's TEXTS went stale when the stand port landed (step 3) and CHARTER D17 was decided:
``top_max_train_m`` 0.805 (the code derives the restore bound 0.65465: sh_dagger_spec.top_max_for /
sh_table_core.TOP_MAX_TRAIN_M), ``top_rule`` (table starts ARE drawn on this plant now; the walk-only override is gone)
and ``k3_eval_rule`` ("not run on this plant": the table tests accept hw1124 and K3 gates the 0.635 m top, D17). The
frozen numbers are kept as frozen (sh_core reads them, and the code takes min(0.805, ...) itself); this tool writes the
code's values beside them:

  ``derived_hw1124``           the derived top range, K3 gated / reported / n/a cells, the D17 rule, the margins
  ``frozen_texts_superseded``  for each stale frozen text: the frozen value, what supersedes it, and where the code does it
  ``_provenance``              this tool, its sha256, the sh_core / sh_table_core / sh_dagger_spec sha256s, the frozen
                               block's sha256, the file's sha256 before the update

``sh_facts.py`` cannot do this: it writes the LEGACY ``facts.json`` from the legacy walkstop stamps (SN_Amask_s17 /
P2R_RSTg_s18) and carries no hw1124 path.

    hw_facts_derived.py [--write | --check]      (default --check: exit 0 iff the file's derived blocks are current)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
SH_CAMP = EXP / "2026-10-13_stand_height"
SH_SCRIPTS = SH_CAMP / "scripts"
FACTS = SH_CAMP / "facts_hw1124.json"
#: the plant's own expansion (crab_hex_phases.PLANT_ENV['A15+B_hw1124']), set ONLY in the child that derives
HW_ENV = {"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500",
          "KRABBY_HEX_SPAWN_Z": "0.940"}
NEW_KEYS = ("derived_hw1124", "frozen_texts_superseded", "_provenance")

_CHILD = r"""
import importlib.util, json, sys
sys.dont_write_bytecode = True
def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); sys.modules[n] = m
    s.loader.exec_module(m); return m
T = load(sys.argv[1] + "/sh_table_core.py", "_hwf_tc")
D = load(sys.argv[1] + "/sh_dagger_spec.py", "_hwf_ds")
SH = T.SH
assert SH.HW_LEG and SH.FACTS_JSON.name == "facts_hw1124.json", "the child did not take the measured leg"
print(json.dumps({
    "h_settled_m": SH.H_SETTLED, "h_min_m": SH.H_MIN, "h_max_m": SH.H_MAX,
    "top_min_m": T.TOP_MIN_M, "top_max_train_m": round(T.TOP_MAX_TRAIN_M, 6),
    "trainer_top_range_m": [D.TOP_MIN_M, round(D.TOP_MAX_M, 6)],
    "terms_m": {"frozen_top_max_train_m": float(SH.FROZEN["top_max_train_m"]),
                "h_max_minus_table_cmd_margin_m": round(SH.H_MAX - SH.table_cmd_margin_m(), 6),
                "restore_top_max_m": round(SH.restore_top_max_m(), 6), "table_cmd_margin_train_m": SH.table_cmd_margin_m(),
                "k3_cmd_margin_eval_m": T.CMD_MARGIN_EVAL_M},
    "k3_eval_tops_m": list(T.K3_EVAL_TOPS_M), "k3_gated_tops_m": list(T.K3_TOPS_M),
    "k3_ungated_eval_tops_m": list(T.K3_UNGATED_EVAL_TOPS_M), "k3_reported_tops_m": list(T.K3_REPORTED_TOPS_M),
    "k3_tops_above_train_max_m": list(T.K3_TOPS_ABOVE_TRAIN_MAX_M), "k3_gated_poses": list(T.K3_GATED_POSES),
    "k3_gated_cells": list(T.K3_GATED_CELLS), "k3_reported_cells": list(T.K3_REPORTED_CELLS),
    "k3_na_cells": list(T.K3_NA_CELLS), "k3_run_cells": list(T.K3_RUN_CELLS),
    "k3_eval_rule": T.k3_gating_rule_hw(),
    "sn_table": {"table_top_m": T.STC.TABLE_TOP_M, "stood_gap_m": T.STC.STOOD_GAP_M,
                 "standing_belly_gap_m": round(SH.H_SETTLED - T.BODY_HALF_Z_M - T.STC.TABLE_TOP_M, 6)}}))
"""


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def derive(py: str | None = None) -> dict:
    """The code's values on A15+B_hw1124, read in a clean child under the plant's env (never this process's env)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KRABBY_", "SN_", "SH_"))}
    env.update(HW_ENV, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([py or sys.executable, "-I", "-B", "-c", _CHILD, str(SH_SCRIPTS)], env=env, capture_output=True,
                       text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"derive: rc {r.returncode}: {r.stderr[-1500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def frozen_span(text: str) -> tuple[int, int]:
    """(start, end) of the ``"frozen": {...}`` value's bytes in the file text (the file is json.dumps(indent=1))."""
    i = text.index('\n "frozen": {')
    j = text.index("\n }", i) + len("\n }")
    return i, j


def blocks(d: dict, frozen: dict, before_sha: str) -> dict:
    """The three non-frozen top-level blocks (pure)."""
    derived = {
        "status": "DERIVED 2026-11-26 (hw1124 full retrain; NOT frozen): the code's own values on A15+B_hw1124 -- "
                  "where a frozen text below disagrees, these are what the trainer, the table tests and sh_read use",
        "top_min_m": d["top_min_m"], "top_max_train_m": d["top_max_train_m"],
        "trainer_top_range_m": d["trainer_top_range_m"],
        "top_rule": (f"the trainer's own rule (sh_dagger_spec.top_max_for = sh_table_core.TOP_MAX_TRAIN_M): "
                     f"min(frozen {d['terms_m']['frozen_top_max_train_m']:g}, h_max {d['h_max_m']:g} - the table "
                     f"command margin {d['terms_m']['table_cmd_margin_train_m']:g} = "
                     f"{d['terms_m']['h_max_minus_table_cmd_margin_m']:g}, the restore bound h_settled "
                     f"{d['h_settled_m']:g} - belly 0.15875 - 0.10 = {d['terms_m']['restore_top_max_m']:g}) = "
                     f"{d['top_max_train_m']:g} m (restore-bound, CHARTER D17). Table starts ARE drawn on this plant "
                     "(the recipe's start shares; the walk-only override was removed when the start placement was "
                     "ported to the measured leg's raised hip plate, PLAN step 3); ground starts are not (D12)"),
        "k3_eval_tops_m": d["k3_eval_tops_m"], "k3_gated_tops_m": d["k3_gated_tops_m"],
        "k3_ungated_eval_tops_m": d["k3_ungated_eval_tops_m"], "k3_reported_tops_m": d["k3_reported_tops_m"],
        "k3_tops_above_train_max_m": d["k3_tops_above_train_max_m"], "k3_gated_poses": d["k3_gated_poses"],
        "k3_gated_cells": d["k3_gated_cells"], "k3_reported_cells": d["k3_reported_cells"],
        "k3_na_cells": d["k3_na_cells"], "k3_run_cells": d["k3_run_cells"],
        "k3_cmd_margin_eval_m": d["terms_m"]["k3_cmd_margin_eval_m"],
        "k3_eval_rule": d["k3_eval_rule"] + " (sh_table_core.K3_GATED_CELLS / K3_GATED_SURFACES on the measured leg; "
                        "the table tests run here: sn_table_test / sh_table_test accept the run plant, PLAN step 3)",
        "sn_table_stood_gap": {
            **d["sn_table"], "margin_m": round(d["sn_table"]["standing_belly_gap_m"] - d["sn_table"]["stood_gap_m"], 6),
            "disclosure": (f"the predecessor table test (2026-10-11_stand_network sn_table_core, one {d['sn_table']['table_top_m']:g} "
                           f"m table) keeps STOOD_GAP_M {d['sn_table']['stood_gap_m']:g} m: at the measured leg's settled "
                           f"height the belly stands {d['sn_table']['standing_belly_gap_m']:g} m above that top, so only "
                           f"~{1000 * (d['sn_table']['standing_belly_gap_m'] - d['sn_table']['stood_gap_m']):.0f} mm of "
                           "standing margin (legacy, settled 1.064 m: gap 0.270 m, margin 0.170 m). Not scaled: that tool feeds no gate of this run (K3 is "
                           "sh_table_core's STOOD rule); its STOOD reads on hw1124 are reported with this caveat")},
    }
    sup = {
        "top_max_train_m": {"frozen": frozen.get("top_max_train_m"), "superseded_by": d["top_max_train_m"],
                            "where": "sh_table_core.TOP_MAX_TRAIN_M / sh_dagger_spec.TOP_MAX_M = min(frozen, ...): the "
                                     "frozen 0.805 is read and bound by the restore term (PLAN step 3)"},
        "top_rule": {"frozen": frozen.get("top_rule"), "superseded_by": "derived_hw1124.top_rule",
                     "where": "sh_dagger_spec START_SHARES (the walk-only override removed, PLAN step 3)"},
        "k3_eval_rule": {"frozen": frozen.get("k3_eval_rule"), "superseded_by": "derived_hw1124.k3_eval_rule",
                         "where": "sh_table_core (K3_GATED_TOPS_M, CHARTER D17) + the table tests' plant check "
                                  "(PLAN step 3)"},
        "k3_tops_above_train_max_m": {"frozen": None, "superseded_by": d["k3_tops_above_train_max_m"],
                                      "where": "sh_table_core.K3_TOPS_ABOVE_TRAIN_MAX_M: evaluated, never trained on; "
                                               "reported, never gated (D17)"},
    }
    prov = {"derived_by": str(Path(__file__).resolve().relative_to(EXP.parents[4])),
            "script_sha256": sha256_file(__file__),
            "sources_sha256": {n: sha256_file(SH_SCRIPTS / n) for n in ("sh_core.py", "sh_table_core.py",
                                                                         "sh_dagger_spec.py")},
            "frozen_block_sha256": hashlib.sha256(json.dumps(frozen, separators=(",", ":")).encode()).hexdigest(),
            "file_sha256_before_first_update": before_sha,
            "how": "CPU child under the plant's env (KRABBY_PLANT=A15+B_hw1124 + its expansion) importing sh_table_core "
                   "/ sh_dagger_spec; the frozen block is spliced through byte-identical (no settle re-run; sh_facts.py "
                   "writes the legacy facts.json only)",
            "date": "2026-11-26"}
    return {"derived_hw1124": derived, "frozen_texts_superseded": sup, "_provenance": prov}


def render(text: str, new: dict) -> str:
    """The file text with the three blocks after ``frozen`` -- the ``_what`` and ``frozen`` bytes untouched."""
    doc = json.loads(text)
    base = {k: v for k, v in doc.items() if k not in NEW_KEYS}
    if list(base) != ["_what", "frozen"]:
        raise RuntimeError(f"{FACTS.name}: unexpected top-level keys {list(doc)}")
    i, j = frozen_span(text)
    head = text[:j]                                        # '{\n "_what": ...,\n "frozen": {...\n }'
    tail = "".join(f",\n {json.dumps(k)}: " + json.dumps(new[k], indent=1).replace("\n", "\n ") for k in NEW_KEYS)
    out = head + tail + "\n}"
    if frozen_span(out) != (i, j) or out[i:j] != text[i:j] or json.loads(out)["frozen"] != doc["frozen"]:
        raise RuntimeError("render: the frozen block is not byte-identical")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    text = FACTS.read_text()
    doc = json.loads(text)
    before = (doc.get("_provenance") or {}).get("file_sha256_before_first_update") or sha256_file(FACTS)
    new = blocks(derive(), doc["frozen"], before)
    out = render(text, new)
    if a.write:
        if out != text:
            FACTS.write_text(out)
        print(f"HWFACTS wrote {FACTS} (sha256 {sha256_file(FACTS)[:12]}; frozen block byte-identical)")
        return 0
    # current = the derived values and the superseded texts equal the code's now, over the SAME frozen block (the
    # provenance's tool / source sha256s move with any later edit and are records, not part of the check)
    same = {k: doc.get(k) == json.loads(json.dumps(new[k])) for k in ("derived_hw1124", "frozen_texts_superseded")}
    same["frozen_block_sha256"] = ((doc.get("_provenance") or {}).get("frozen_block_sha256")
                                   == new["_provenance"]["frozen_block_sha256"])
    print(f"HWFACTS check {FACTS.name}: {same}")
    return 0 if all(same.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
