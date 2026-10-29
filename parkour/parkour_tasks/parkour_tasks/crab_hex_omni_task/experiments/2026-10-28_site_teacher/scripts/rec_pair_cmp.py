#!/usr/bin/env python3
"""DESIGN §10.4 / site_rec.py's NEUTRALITY PAIR (CPU): is a row launched through the site recorder (site_row.sh, the
heaviest hooks: --banks) bitwise the same row launched unwrapped (gate_row.sh)?

    rec_pair_cmp.py --wrapped STAMP --unwrapped STAMP [--unwrapped STAMP ...] --out JSON

Per site_rec.py's docstring: every ``raw/episode_XX.npz`` array must be equal (here: BITWISE -- same key set,
dtype, shape and bytes, which is ``np.array_equal`` made NaN-safe) and every ``scenario_metrics.json`` episode record
must be equal (``episodes`` list, exact JSON equality); the ``aggregate`` block is compared too and reported. Each
``--unwrapped`` stamp is a launch of the same row at the same code (the queue passes the two new-code neutrality
launches): the eval is known to land in one of a few bitwise-repeatable process-state classes, so PASS = the
wrapped row equals at least one unwrapped launch, and the wrapped stamp's recorder output is complete
(``site_rec/meta.json`` complete: true). Prints one line per comparison and ``SITE_REC_PAIR PASS|FAIL ...`` last.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402


def raw_diff(a: Path, b: Path) -> list[str]:
    fa = sorted(p.name for p in (a / "raw").glob("episode_*.npz"))
    fb = sorted(p.name for p in (b / "raw").glob("episode_*.npz"))
    out = []
    if not fa:
        out.append(f"{a}: no raw/episode_*.npz")
    if fa != fb:
        out.append(f"episode files differ ({len(fa)} vs {len(fb)})")
    for name in sorted(set(fa) & set(fb)):
        with np.load(a / "raw" / name, allow_pickle=True) as za, np.load(b / "raw" / name, allow_pickle=True) as zb:
            ka, kb = set(za.files), set(zb.files)
            if ka != kb:
                out.append(f"{name}: key sets differ {sorted(ka ^ kb)}")
            for k in sorted(ka & kb):
                x, y = za[k], zb[k]
                if x.dtype != y.dtype or x.shape != y.shape:
                    out.append(f"{name}:{k} dtype/shape {x.dtype}{x.shape} vs {y.dtype}{y.shape}")
                elif x.dtype == object:
                    if repr(x.tolist()) != repr(y.tolist()):
                        out.append(f"{name}:{k} object arrays differ")
                elif np.ascontiguousarray(x).tobytes() != np.ascontiguousarray(y).tobytes():
                    out.append(f"{name}:{k} bytes differ")
    return out


def metrics_diff(a: Path, b: Path) -> tuple[list[str], bool]:
    ma = json.loads((a / "scenario_metrics.json").read_text())
    mb = json.loads((b / "scenario_metrics.json").read_text())
    out = []
    ea, eb = ma.get("episodes") or [], mb.get("episodes") or []
    if len(ea) != len(eb):
        out.append(f"episode records {len(ea)} vs {len(eb)}")
    for i, (x, y) in enumerate(zip(ea, eb)):
        if x != y:
            out.append(f"episode record {i} (env_index {x.get('env_index')}) differs")
            if len(out) > 5:
                break
    return out, ma.get("aggregate") == mb.get("aggregate")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wrapped", type=Path, required=True)
    ap.add_argument("--unwrapped", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = {"wrapped": str(a.wrapped), "comparisons": {}, "problems": []}
    meta = a.wrapped / "site_rec" / "meta.json"
    rec_ok = meta.is_file() and json.loads(meta.read_text()).get("complete") is True
    if not rec_ok:
        res["problems"].append(f"recorder output missing or incomplete: {meta}")
    banks = sorted(p.name for p in (a.wrapped / "site_rec").glob("bank_w*.npz")) if rec_ok else []
    res["banks"] = banks
    equal_any = False
    for u in a.unwrapped:
        try:
            rd = raw_diff(a.wrapped, u)
            md, agg = metrics_diff(a.wrapped, u)
        except Exception as e:  # noqa: BLE001 -- a missing / broken stamp is a FAIL, reported
            rd, md, agg = [f"{e!r}"], [f"{e!r}"], False
        eq = not rd and not md
        equal_any |= eq
        res["comparisons"][str(u)] = {"raw_bitwise_equal": not rd, "episode_records_equal": not md,
                                      "aggregate_equal": agg, "diffs": (rd + md)[:20]}
        print(f"wrapped vs {u}: raw {'BITWISE_EQUAL' if not rd else 'DIFFERS'} | episode records "
              f"{'EQUAL' if not md else 'DIFFER'} | aggregate {'equal' if agg else 'differs'}"
              + (f" | first: {(rd + md)[0]}" if rd or md else ""))
    ok = equal_any and rec_ok and bool(banks)
    if rec_ok and not banks:
        res["problems"].append("the wrapped stamp has no bank_w*.npz (the pair must run with TP_REC_ARGS=--banks)")
    res["pass"] = ok
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"SITE_REC_PAIR {'PASS' if ok else 'FAIL'} equal_to_an_unwrapped_launch={equal_any} recorder_complete={rec_ok} "
          f"banks={len(banks)} problems={res['problems']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
