#!/usr/bin/env python3
"""PLAN step 9 (CPU): the LIVE worktree build is the p3b head's -- code_sha / eval_sha as the row launchers stamp them
(``run_candidates.code_sha()`` / ``eval_sha()``, the same dirty rule as site_row.sh / gate_row.sh), and clean.

    build_check.py            exit 0 and "BUILD_CHECK OK ..." when the build matches; exit 1 and "BUILD_CHECK BAD ..."

Why: every SITE9_tstar / SITE9_new row pairs only at one (code_sha, eval_sha) (readout.build_problems); a moved build
would make every mixed pair INVALID, so queue_step9.sh runs this before launching anything.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent.parent / "tools"
#: the p3b head's build (chain/A/gates/p3b.json head.code_sha / head.eval_sha; CHARTER 2026-10-29 code_sha lock)
CODE_SHA = "525161a72c9b749f603873bd74a978ec240f13b977d3a30c5f5245a5f650b7cf"
EVAL_SHA = "4f04a278f439078dbf6a6fe8abe67dbbecce1e841d552ff5300f588dfad220c5"


def main() -> int:
    sys.path.insert(0, str(TOOLS))
    import run_candidates as r

    st = subprocess.run(["git", "-C", str(r.REPO), "status", "--porcelain", "--", *r.CODE_PATHSPECS,
                         *r.EVAL_PATHSPECS], capture_output=True, text=True).stdout.split("\n")
    dirty = [l[3:] for l in st if l.strip() and not r.code_drop(l[3:])]
    cs, es = r.code_sha(), r.eval_sha()
    probs = []
    if cs != CODE_SHA:
        probs.append(f"code_sha {cs[:12]} != {CODE_SHA[:12]}")
    if es != EVAL_SHA:
        probs.append(f"eval_sha {es[:12]} != {EVAL_SHA[:12]}")
    if dirty:
        probs.append(f"dirty {dirty}")
    print(f"BUILD_CHECK {'OK' if not probs else 'BAD'} code_sha {cs[:12]} eval_sha {es[:12]} dirty {bool(dirty)}"
          + (f" -- {'; '.join(probs)}" if probs else ""))
    return 0 if not probs else 1


if __name__ == "__main__":
    sys.exit(main())
