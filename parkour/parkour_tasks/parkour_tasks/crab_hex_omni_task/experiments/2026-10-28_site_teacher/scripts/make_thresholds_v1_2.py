#!/usr/bin/env python3
"""Build ``thresholds_site_v1_2.json`` from ``thresholds_site_v1_1.json`` -- one line added, never hand-typed.

    make_thresholds_v1_2.py [--out J]      write v1.2 (refuses unless v1.1's and v1's sha256 are the pinned ones)
    make_thresholds_v1_2.py --check [J]    re-derive and prove: v1 / v1.1 sha unchanged, v1.2 == build(v1.1) byte for
                                           byte, and the key-by-key diff v1.1 -> v1.2 is exactly the one added line
                                           (``gate_a.shallow_rows``); also v1 -> v1.2 = v1.1's one change + this line

THE ONE ADDITION (CHARTER 2026-10-30 "Trench-rung decision; CPU deliverables done", user decision "Gate the shallow
rows at step 9"): a gate-a NO-REGRESSION line on the two shallow site rows of ``manifests/scenarios_site_lowband.yaml``,
``site_trench_d00_03__omni`` and ``site_ledge_down_d00_03__omni``. For EACH row, pooled over env seeds 1-2 and paired
on (env seed, env_index) (``readout.paired`` / ``thresholds.paired_completion_se``):

    new completion >= T* completion - max(floor 0.05, se_mult 2 x SE_diff)

read under the campaign's like-for-like launcher rule for site rows (CHARTER 2026-10-29): es1 ``site_row.sh --banks``,
es2 ``site_row.sh`` (no recorder flags), the same for both teachers. It is a gate-a line, so PLAN's step-9 decision
row "b and c, but a fails -> HALT, the user decides" includes it. It does NOT join seed B's replication (PLAN Gates
"replication": "b, c, e and a's field_hard / suite lines" -- the shallow line is neither), recorded as
``replication: false``. Every other key, ``version`` and ``frozen_at`` included, is v1.1's value (= v1's, except
``gate_e.abs_line``). The top-level ``provenance`` block is replaced by v1.2's; v1.1's block is kept verbatim under
``provenance.previous`` (readout.py ignores both).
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

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
V1 = CAMP / "thresholds_site_v1.json"
V1_1 = CAMP / "thresholds_site_v1_1.json"
V1_2 = CAMP / "thresholds_site_v1_2.json"
#: v1 as frozen at STOP 0 and v1.1 as built on 2026-10-30 (CHARTER "Trench-rung decision": ``dcb068d558f5f4f2...``)
V1_SHA256 = "98f2ea0ac0cd42e53e3ead95becef71dc3715216ae0b29f4f3e1478a3007f612"
V1_1_SHA256 = "dcb068d558f5f4f22fcd17841fa86b662e96b15a96cbb6f60b3edd228e2dd95b"
ADDED = ("gate_a", "shallow_rows")
PROVENANCE_KEY = "provenance"
CHARTER_ENTRY = "CHARTER.md 2026-10-30 \"Trench-rung decision; CPU deliverables done (gate e v1.1, early line frozen, R7 M1)\""
DECISION_TEXT = ("Gate the shallow rows at step 9. trench and ledge_down d 0-0.3, es1-2: new >= T* - max(0.05, 2 SE) "
                 "per row, as a gate-a line, approx. 0.3 GPU-h of rows.")
#: the line, as decided (the only new content of v1.2)
SHALLOW_ROWS = {
    "rows": {"site_trench_d00_03__omni": [1, 2], "site_ledge_down_d00_03__omni": [1, 2]},
    "statistic": "completion",
    "floor": 0.05,
    "se_mult": 2.0,
    "pooling": "per row, pooled over its env seeds, paired on (env seed, env_index)",
    "teachers": ["new", "tstar"],
    "manifest": "scenarios_site_lowband.yaml",
    "launcher": {"1": {"by": "site_row.sh", "rec_args": ["--banks"]},
                 "2": {"by": "site_row.sh", "rec_args": []}},
    "replication": False,
    "replication_note": "PLAN Gates 'replication': seed B replicates b, c, e and a's field_hard / suite lines only; "
                        "the shallow line is gate a's but neither of those, so seed B does not read it",
    "source": "CHARTER.md 2026-10-30 'Trench-rung decision', user decision 2 ('Gate the shallow rows at step 9')",
}


def _v11():
    """make_thresholds_v1_1 (leaf_diff, dumps, its own v1 -> v1.1 diff), loaded under its own module name."""
    name = "site_teacher_make_thresholds_v1_1"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(HERE / "make_thresholds_v1_1.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M11 = _v11()
leaf_diff, dumps = M11.leaf_diff, M11.dumps


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _body(th: dict) -> dict:
    return {k: v for k, v in th.items() if k != PROVENANCE_KEY}


def expected_diff() -> list:
    """v1.1 -> v1.2 (provenance set aside), in ``leaf_diff``'s format with v1.1 / v1.2 for its v1 / v1_1 fields."""
    return [{"path": list(ADDED), "op": "added", "v1": None, "v1_1": copy.deepcopy(SHALLOW_ROWS)}]


def build(v11: dict, v11_sha: str) -> dict:
    th = copy.deepcopy(_body(v11))
    if ADDED[1] in th[ADDED[0]]:
        raise ValueError(f"v1.1 already has {'.'.join(ADDED)}")
    th[ADDED[0]][ADDED[1]] = copy.deepcopy(SHALLOW_ROWS)
    th[PROVENANCE_KEY] = {
        "version": "site_v1.2",
        "derived_from": {"file": str(V1_1), "sha256": v11_sha, "version": (v11.get(PROVENANCE_KEY) or {}).get(
            "version"), "frozen_at": v11.get("frozen_at")},
        "charter_entry": CHARTER_ENTRY,
        "decision": DECISION_TEXT,
        "change": "gate_a.shallow_rows added: for EACH of site_trench_d00_03__omni and site_ledge_down_d00_03__omni "
                  "(manifests/scenarios_site_lowband.yaml), pooled over env seeds 1-2, new completion >= T* completion "
                  "- max(0.05, 2 SE_diff) (paired), es1 site_row.sh --banks / es2 site_row.sh for both teachers; "
                  "readout.gate_a reads it as gate-a lines a.shallow.<row>; not replicated by seed B",
        "diff_v1_1_to_v1_2": [{"path": d["path"], "op": d["op"], "v1_1": d["v1"], "v1_2": d["v1_1"]}
                              for d in expected_diff()],
        "diff_scope": "every key except this provenance block; version and frozen_at are v1.1's (= v1's)",
        "built_by": "scripts/make_thresholds_v1_2.py (deterministic from v1.1; --check re-derives it)",
        "previous": copy.deepcopy(v11.get(PROVENANCE_KEY)),
    }
    return th


def check(v12_path: Path = V1_2, v11_path: Path = V1_1, v1_path: Path = V1) -> dict:
    """Prove v1.2: v1 and v1.1 are the pinned files, v1.2 is build(v1.1) byte for byte, the diff v1.1 -> v1.2 is the
    one added block, v1.1's provenance is kept verbatim, and v1 -> v1.2 is v1.1's change plus this block."""
    probs = []
    v1_sha, v11_sha = sha256_file(v1_path), sha256_file(v11_path)
    if v1_sha != V1_SHA256:
        probs.append(f"v1 sha256 {v1_sha} != pinned {V1_SHA256}")
    if v11_sha != V1_1_SHA256:
        probs.append(f"v1.1 sha256 {v11_sha} != pinned {V1_1_SHA256}")
    v1 = json.loads(Path(v1_path).read_text())
    v11 = json.loads(Path(v11_path).read_text())
    raw = Path(v12_path).read_text()
    v12 = json.loads(raw)
    if raw != dumps(build(v11, v11_sha)):
        probs.append("v1.2 is not build(v1.1) byte for byte")
    prov = v12.get(PROVENANCE_KEY) or {}
    diff = leaf_diff(_body(v11), _body(v12))
    if diff != expected_diff():
        probs.append(f"key-by-key diff v1.1 -> v1.2 is not exactly the added gate_a.shallow_rows: {diff}")
    if prov.get("diff_v1_1_to_v1_2") != [{"path": d["path"], "op": d["op"], "v1_1": d["v1"], "v1_2": d["v1_1"]}
                                         for d in diff]:
        probs.append("provenance.diff_v1_1_to_v1_2 != the computed diff")
    if (prov.get("derived_from") or {}).get("sha256") != v11_sha:
        probs.append("provenance.derived_from.sha256 != v1.1's sha256")
    if prov.get("previous") != v11.get(PROVENANCE_KEY):
        probs.append("provenance.previous is not v1.1's provenance verbatim")
    d1 = leaf_diff(v1, _body(v12))
    want1 = expected_diff() + M11.expected_diff(v1)            # leaf_diff walks keys in order: gate_a before gate_e
    if d1 != want1:
        probs.append(f"v1 -> v1.2 is not v1.1's one change + the added block: {d1}")
    if [k for k in v12 if k != PROVENANCE_KEY] != [k for k in v11 if k != PROVENANCE_KEY]:
        probs.append("top-level key order differs from v1.1's")
    if list(v12["gate_a"])[:-1] != list(v11["gate_a"]) or list(v12["gate_a"])[-1] != ADDED[1]:
        probs.append("gate_a keys are not v1.1's plus shallow_rows last")
    return {"ok": not probs, "problems": probs, "v1": str(v1_path), "v1_sha256": v1_sha, "v1_1": str(v11_path),
            "v1_1_sha256": v11_sha, "v1_1_sha256_pinned": V1_1_SHA256, "v1_2": str(v12_path),
            "v1_2_sha256": sha256_file(v12_path), "diff_v1_1_to_v1_2": diff, "diff_v1_to_v1_2": d1,
            "n_v1_1_leaves_compared": M11._n_leaves(_body(v11)), "shallow_rows": v12["gate_a"].get(ADDED[1])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=V1_2)
    ap.add_argument("--check", nargs="?", const=V1_2, type=Path, default=None, metavar="J")
    ap.add_argument("--json", type=Path, default=None, help="--check: also write the proof here")
    a = ap.parse_args(argv)
    if a.check is not None:
        res = check(a.check)
        if a.json:
            a.json.write_text(json.dumps(res, indent=1, default=str) + "\n")
        for p in res["problems"]:
            print(f"V1_2 problem: {p}")
        print(f"V1_2 {'OK' if res['ok'] else 'BAD'} v1 {res['v1_sha256'][:12]} v1.1 {res['v1_1_sha256'][:12]} v1.2 "
              f"{res['v1_2_sha256'][:12]} diff {json.dumps([(d['op'], d['path']) for d in res['diff_v1_1_to_v1_2']])}"
              f" ({res['n_v1_1_leaves_compared']} v1.1 leaves compared)")
        return 0 if res["ok"] else 1
    for p, want in ((V1, V1_SHA256), (V1_1, V1_1_SHA256)):
        got = sha256_file(p)
        if got != want:
            print(f"REFUSED: {p} sha256 {got} != pinned {want}")
            return 1
    if a.out.exists():
        print(f"REFUSED: {a.out} exists (rebuild only by deleting it deliberately; --check proves the file on disk)")
        return 1
    th = build(json.loads(V1_1.read_text()), V1_1_SHA256)
    a.out.write_text(dumps(th))
    print(f"wrote {a.out} sha256 {sha256_file(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
