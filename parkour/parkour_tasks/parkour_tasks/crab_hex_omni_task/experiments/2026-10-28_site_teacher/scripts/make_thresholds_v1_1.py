#!/usr/bin/env python3
"""Build ``thresholds_site_v1_1.json`` from the frozen ``thresholds_site_v1.json`` -- one line changed, never hand-typed.

    make_thresholds_v1_1.py [--out J]      write v1.1 (refuses unless v1's sha256 is the pinned one)
    make_thresholds_v1_1.py --check [J]    re-derive and prove: v1 sha unchanged, v1.1 == build(v1) byte for byte,
                                           and the key-by-key diff v1 -> v1.1 is exactly the one line (exit 1 if not)

THE ONE CHANGE (CHARTER 2026-10-30 "STOP 1b decisions (user, all four recommended options)", decision 1, "Blockers:
relative lines only"; it reopens PLAN settled 9): gate e's ABSOLUTE crash line (crash in <= 10 % of blocker-row
episodes, ``gate_e.abs_line`` 0.10) is DROPPED -- set to ``null``, which ``readout.gate_e`` reads as "no absolute
condition". Its relative lines stay as frozen: crash <= T* + max(``crash_floor`` 0.04, ``se_mult`` 2 x SE) and falls
<= T* + max(``falls_floor`` 0.05, 2 x SE); ``crash_n`` (50 N) is unchanged. Every other key, ``version`` and
``frozen_at`` included, is v1's value (the lines were frozen at STOP 0; only this one was re-decided). A top-level
``provenance`` block records the CHARTER entry, v1's path and sha256, and the diff; readout.py ignores it.

``null`` and not a deleted key: ``readout.gate_e`` reads ``g["abs_line"]`` strictly, so a file that merely lost the key
fails loudly (INCOMPLETE) instead of silently passing the absolute line.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
V1 = CAMP / "thresholds_site_v1.json"
V1_1 = CAMP / "thresholds_site_v1_1.json"
#: v1 as frozen at STOP 0 (2026-10-29T03:07:06-04:00); v1.1 is built from exactly this file
V1_SHA256 = "98f2ea0ac0cd42e53e3ead95becef71dc3715216ae0b29f4f3e1478a3007f612"
CHANGED = ("gate_e", "abs_line")
PROVENANCE_KEY = "provenance"
CHARTER_ENTRY = "CHARTER.md 2026-10-30 \"STOP 1b decisions (user, all four recommended options)\", decision 1"
DECISION_TEXT = ("Blockers: relative lines only. Gate e drops its absolute line (crash <= 10 % of blocker-row episodes; "
                 "reopens settled 9) and keeps its relative lines: crash <= T* + max(0.04, 2 SE) and falls <= T* + "
                 "max(0.05, 2 SE). The step-9 decision row \"e fails\" now reads the relative lines only.")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dumps(th: dict) -> str:
    """v1's own serialisation (``make_thresholds.py``: indent 1, trailing newline)."""
    return json.dumps(th, indent=1, default=str) + "\n"


def leaf_diff(a, b, path: tuple = ()) -> list:
    """Key-by-key diff of two JSON values: ``[{"path": [...], "v1": x, "v1_1": y, "op": ...}]`` (ops: changed /
    removed / added; lists compared element-wise, a length change is one ``changed`` entry; ``True`` != ``1``)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in list(a) + [k for k in b if k not in a]:
            if k not in b:
                out.append({"path": list(path + (k,)), "op": "removed", "v1": a[k], "v1_1": None})
            elif k not in a:
                out.append({"path": list(path + (k,)), "op": "added", "v1": None, "v1_1": b[k]})
            else:
                out += leaf_diff(a[k], b[k], path + (k,))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += leaf_diff(x, y, path + (i,))
        return out
    if type(a) is type(b) and a == b:
        return []
    return [{"path": list(path), "op": "changed", "v1": a, "v1_1": b}]


def expected_diff(v1: dict) -> list:
    return [{"path": list(CHANGED), "op": "changed", "v1": v1[CHANGED[0]][CHANGED[1]], "v1_1": None}]


def build(v1: dict, v1_sha: str) -> dict:
    th = copy.deepcopy(v1)
    th[CHANGED[0]][CHANGED[1]] = None
    th[PROVENANCE_KEY] = {
        "version": "site_v1.1",
        "derived_from": {"file": str(V1), "sha256": v1_sha, "version": v1.get("version"),
                         "frozen_at": v1.get("frozen_at")},
        "charter_entry": CHARTER_ENTRY,
        "decision": DECISION_TEXT,
        "reopens": "PLAN.md Settled 9 (\"Gate e's absolute crash line: a crash in <= 10 % of blocker-row episodes\")",
        "change": "gate_e.abs_line 0.1 -> null (dropped). readout.gate_e drops the absolute condition when it is null; "
                  "the relative crash and falls lines (crash_floor, se_mult, falls_floor) and crash_n are unchanged",
        "diff_v1_to_v1_1": expected_diff(v1),
        "diff_scope": "every key except this provenance block; version and frozen_at are v1's (the other lines "
                      "were frozen at STOP 0 and are not re-decided)",
        "built_by": "scripts/make_thresholds_v1_1.py (deterministic from v1; --check re-derives it)",
    }
    return th


def check(v11_path: Path = V1_1, v1_path: Path = V1) -> dict:
    """Prove v1.1: v1 is still the pinned file, v1.1 is build(v1) byte for byte, and the diff is the one line."""
    probs = []
    v1_sha = sha256_file(v1_path)
    if v1_sha != V1_SHA256:
        probs.append(f"v1 sha256 {v1_sha} != pinned {V1_SHA256}")
    v1 = json.loads(Path(v1_path).read_text())
    raw = Path(v11_path).read_text()
    v11 = json.loads(raw)
    if raw != dumps(build(v1, v1_sha)):
        probs.append("v1.1 is not build(v1) byte for byte")
    prov = v11.get(PROVENANCE_KEY) or {}
    body = {k: v for k, v in v11.items() if k != PROVENANCE_KEY}
    diff = leaf_diff(v1, body)
    if diff != expected_diff(v1):
        probs.append(f"key-by-key diff v1 -> v1.1 is not exactly gate_e.abs_line: {diff}")
    if prov.get("diff_v1_to_v1_1") != diff:
        probs.append("provenance.diff_v1_to_v1_1 != the computed diff")
    if (prov.get("derived_from") or {}).get("sha256") != v1_sha:
        probs.append("provenance.derived_from.sha256 != v1's sha256")
    g1, g11 = v1["gate_e"], body["gate_e"]
    kept = {k: (g1[k], g11.get(k)) for k in g1 if k != "abs_line"}
    if any(a != b for a, b in kept.values()):
        probs.append(f"a gate_e relative line moved: {kept}")
    return {"ok": not probs, "problems": probs, "v1": str(v1_path), "v1_sha256": v1_sha, "v1_sha256_pinned": V1_SHA256,
            "v1_1": str(v11_path), "v1_1_sha256": sha256_file(v11_path), "diff_v1_to_v1_1": diff,
            "n_keys_compared": _n_leaves(v1), "gate_e_v1": g1, "gate_e_v1_1": g11}


def _n_leaves(x) -> int:
    if isinstance(x, dict):
        return sum(_n_leaves(v) for v in x.values())
    if isinstance(x, list):
        return sum(_n_leaves(v) for v in x) if x else 1
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=V1_1)
    ap.add_argument("--check", nargs="?", const=V1_1, type=Path, default=None, metavar="J")
    ap.add_argument("--json", type=Path, default=None, help="--check: also write the proof here")
    a = ap.parse_args(argv)
    if a.check is not None:
        res = check(a.check)
        if a.json:
            a.json.write_text(json.dumps(res, indent=1, default=str) + "\n")
        for p in res["problems"]:
            print(f"V1_1 problem: {p}")
        print(f"V1_1 {'OK' if res['ok'] else 'BAD'} v1 {res['v1_sha256'][:12]} v1.1 {res['v1_1_sha256'][:12]} "
              f"diff {json.dumps(res['diff_v1_to_v1_1'])} ({res['n_keys_compared']} v1 leaves compared)")
        return 0 if res["ok"] else 1
    v1_sha = sha256_file(V1)
    if v1_sha != V1_SHA256:
        print(f"REFUSED: {V1} sha256 {v1_sha} != pinned {V1_SHA256}")
        return 1
    th = build(json.loads(V1.read_text()), v1_sha)
    a.out.write_text(dumps(th))
    print(f"wrote {a.out} sha256 {sha256_file(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
