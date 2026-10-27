"""PLAN step 3a: is the edited code v0-neutral? Bitwise classes of v0 F19 student replay rows.

The depth student's eval lands in one of (at least) two bitwise-repeatable outcome classes from launch to launch
(memory: eval-process-state-sensitivity; campaign LOG.md 2026-10-27), so one baseline cannot decide it. Rows are
grouped into classes by bitwise equality of every array of every ``raw/episode_*.npz`` (dtype, shape, bytes). The
saved 2026-10-23 row is a known class. PASS = every edited-code row is bitwise equal to a baseline row or the saved
row; FAIL = an edited-code row matches neither (or a row is missing / incomplete).

    v0_classes.py --saved STAMP --base STAMP [--base STAMP ...] --edit STAMP [--edit STAMP ...] --out JSON
Prints one line per row and the verdict line ``V0REPLAY PASS|FAIL ...`` last.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def row_digest(stamp: Path) -> tuple[str, int]:
    """sha256 over every raw episode file's arrays (sorted names and keys; dtype, shape and bytes of each)."""
    files = sorted((stamp / "raw").glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"{stamp}: no raw/episode_*.npz")
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        with np.load(f, allow_pickle=True) as z:
            for k in sorted(z.files):
                a = z[k]
                h.update(f"{k}|{a.dtype.str}|{a.shape}".encode())
                h.update(np.ascontiguousarray(a).tobytes() if a.dtype != object else repr(a.tolist()).encode())
    return h.hexdigest(), len(files)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saved", required=True)
    ap.add_argument("--base", action="append", default=[])
    ap.add_argument("--edit", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [("saved", a.saved)] + [(f"base{i + 1}", s) for i, s in enumerate(a.base)] + \
           [(f"edit{i + 1}", s) for i, s in enumerate(a.edit)]
    digests, problems = {}, []
    for name, stamp in rows:
        try:
            digests[name] = row_digest(Path(stamp))
        except Exception as e:  # noqa: BLE001 -- a missing / broken row is a FAIL, reported
            problems.append(f"{name}: {e}")
    classes: dict[str, list[str]] = {}
    for name, (d, _n) in digests.items():
        classes.setdefault(d, []).append(name)
    label = {d: chr(ord("A") + i) for i, d in enumerate(classes)}
    for name, stamp in rows:
        d, n = digests.get(name, (None, None))
        print(f"{name:6s} class {label[d] if d else '-'} episodes {n} {stamp}")
    reference = {digests[n][0] for n in digests if not n.startswith("edit")}
    orphans = [n for n in digests if n.startswith("edit") and digests[n][0] not in reference]
    ok = not problems and not orphans and len(a.edit) >= 2 and len(a.base) >= 2 and all(
        n in digests for n, _ in rows)
    out = {"rows": {n: {"stamp": s, "class": label.get(digests[n][0]) if n in digests else None,
                        "digest": digests[n][0] if n in digests else None} for n, s in rows},
           "classes": {label[d]: names for d, names in classes.items()},
           "edit_rows_matching_no_reference": orphans, "problems": problems, "pass": ok}
    Path(a.out).write_text(json.dumps(out, indent=1))
    verdict = "PASS" if ok else "FAIL"
    print(f"V0REPLAY {verdict} classes={ {label[d]: v for d, v in classes.items()} } orphans={orphans} "
          f"problems={problems}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
