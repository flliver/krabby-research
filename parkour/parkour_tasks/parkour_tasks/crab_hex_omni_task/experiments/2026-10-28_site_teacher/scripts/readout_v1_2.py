#!/usr/bin/env python3
"""Step-9 gates read under thresholds v1.2: readout.py's gates + gate a's shallow-row no-regression line.

    readout_v1_2.py --gates es12|es34 [--rows-root DIR] [--thresholds J] [--out JSON]   PLAN step 9 gates (seed A)
    readout_v1_2.py --replication     [--rows-root DIR] [--thresholds J] [--out JSON]   seed B

WHY A SEPARATE MODULE (results/r7/CHECK.md B1, fix round 2026-10-30). ``readout.py`` is a sha256-pinned dependency
of the frozen step-8 early line (``step8_early_lines.json``, ``early_read.dep_files()``); editing it makes
``early_read.py --check-frozen`` fail, the binding site-it-3000 read INCOMPLETE and ``early_watch.py`` refuse. So
readout.py stays at its frozen bytes (sha256 ``d9d1ee7e...``, default thresholds v1.1) and the step-9 shallow-row
gate (CHARTER 2026-10-30 "Trench-rung decision") lives here, built ON readout's functions without changing them:
:func:`gate_a` is readout's gate a plus the ``a.shallow.<row>`` lines, :func:`gates_mode` / :func:`replication_mode`
are readout's with that gate a, and the CLI defaults to ``thresholds_site_v1_2.json``.

USE THIS ENTRY POINT FOR THE STEP-9 GATES. ``readout.py --gates es12 --thresholds thresholds_site_v1_2.json`` reads
the other lines identically but has no shallow line (readout's gate a ignores ``gate_a.shallow_rows``); this CLI
refuses a thresholds file without ``gate_a.shallow_rows`` for ``--gates es12`` unless ``--allow-no-shallow`` is given.

THE LINE (thresholds v1.2 ``gate_a.shallow_rows``). For each row (trench / ledge_down d00_03, es 1-2), pooled over
its env seeds and paired on (scenario, es, env_index) through ``readout.compare`` / ``readout.paired`` (SE =
``thresholds.paired_completion_se``): ``new >= T* - max(floor, se_mult x SE)``. INCOMPLETE when a row is missing / not
OK; INVALID when the pairing checks fail or a row did not run under the declared launcher (es1 ``site_row.sh
--banks``, es2 ``site_row.sh``) / manifest (``scenarios_site_lowband.yaml``). Seed B does not replicate it (PLAN Gates
"replication": "b, c, e and a's field_hard / suite lines"; v1.2 ``replication: false``).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CAMP = HERE.parent


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


#: readout.py at its frozen bytes, under the module name early_read.py and the unit tests use (one shared instance)
RO = _load(HERE / "readout.py", "site_teacher_readout")
L = RO.L
THRESHOLDS_V1 = RO.THRESHOLDS_V1
#: readout.py's default (v1 with gate e's absolute line dropped; ``make_thresholds_v1_1.py --check``)
THRESHOLDS_V1_1 = CAMP / "thresholds_site_v1_1.json"
#: v1.1 + ``gate_a.shallow_rows`` (``make_thresholds_v1_2.py --check``). This module's default
THRESHOLDS = CAMP / "thresholds_site_v1_2.json"
SHALLOW_FNS = {"completion": RO.eps}


def shallow_row_slots(th: dict, who: str = "new") -> list:
    """The row slots gate a's shallow-row line needs (thresholds ``gate_a.shallow_rows``; [] when absent): per row and
    env seed, ``who`` and each other teacher in ``teachers`` (T*), with the launcher the like-for-like rule wants --
    the step-9 row list for these rows (CHARTER 2026-10-30 "Trench-rung decision")."""
    s = (th.get("gate_a") or {}).get("shallow_rows")
    if s is None:
        return []
    arms = [who] + [t for t in s.get("teachers", ["new", "tstar"]) if t not in ("new", who)]
    out = []
    for sc, ess in s["rows"].items():
        for es in ess:
            ln = s["launcher"][str(es)]
            for w in arms:
                out.append({"who": w, "name": (th.get("names") or {}).get(w), "scenario": sc, "es": int(es),
                            "by": ln["by"], "rec_args": list(ln["rec_args"]), "manifest": s["manifest"]})
    return out


def shallow_launcher_problems(ctx, rows: list, s: dict) -> list:
    """Every row of the shallow line ran through the declared launcher with the declared recorder arguments for its env
    seed (es1 ``site_row.sh --banks``, es2 ``site_row.sh``) on the declared manifest -- the like-for-like rule pinned,
    not only "both arms alike" (``readout.pairing_problems`` checks that part)."""
    out = []
    for r in rows:
        t = RO._tp(Path(r["stamp"]))
        want = s["launcher"].get(str(r["es"]))
        if want is None:
            out.append(f"{r['label']}: no launcher declared for es{r['es']}")
            continue
        if t.get("by") != want["by"] or list(t.get("rec_args") or []) != list(want["rec_args"]):
            out.append(f"{r['label']}: launcher {t.get('by')} {t.get('rec_args')} != declared {want['by']} "
                       f"{want['rec_args']}")
        if Path(str(t.get("manifest"))).name != s["manifest"]:
            out.append(f"{r['label']}: manifest {t.get('manifest')} is not {s['manifest']}")
    return out


def gate_a_shallow(ctx, who: str) -> list:
    """Gate a's shallow-row no-regression lines (thresholds v1.2 ``gate_a.shallow_rows``), one per row."""
    s = ctx.th["gate_a"]["shallow_rows"]
    fn = SHALLOW_FNS[s.get("statistic", "completion")]
    out = []
    for sc, ess in s["rows"].items():
        ess = [int(e) for e in ess]
        ln = {"id": f"a.shallow.{sc}", "rows": sc, "env_seeds": ess, "statistic": s.get("statistic", "completion"),
              "slots": [f"{x['who']} {x['scenario']} es{x['es']} ({x['by']} {' '.join(x['rec_args'])})".rstrip()
                        for x in shallow_row_slots(ctx.th, who) if x["scenario"] == sc]}
        c = RO.guarded(f"a.shallow.{sc}", RO.compare, ctx, who, "tstar", [sc], ess, fn=fn)
        if c["status"] != "OK":
            ln.update(status=c["status"], why=c["why"])                 # INCOMPLETE or INVALID
            out.append(ln)
            continue
        lp = shallow_launcher_problems(ctx, [ctx.r(w, sc, es) for w in (who, "tstar") for es in ess], s)
        if lp:
            ln.update(status="INVALID", why=lp)
            out.append(ln)
            continue
        p = c["pooled"]
        margin = max(s["floor"], s["se_mult"] * p["se"])
        ln.update(new=p["a"], tstar=p["b"], diff=p["diff"], se=p["se"], n=p["n"], margin=margin, line=p["b"] - margin,
                  per_es={k: {f: v[f] for f in ("a", "b", "diff", "se", "n")} for k, v in c["per_es"].items()},
                  status="PASS" if p["a"] >= p["b"] - margin - RO.EPS else "FAIL")
        out.append(ln)
    return out


def gate_a(ctx, who: str = "new", *, only=None, ess_override=None) -> dict:
    """readout's gate a (field rows / suite / side22 / payload, unchanged) + the shallow-row lines when the thresholds
    carry ``gate_a.shallow_rows`` and ``only`` is None or names ``"shallow"``. The shallow lines sit after the suite
    lines (before side22 / payload); ``ess_override`` applies to the FIELD rows only (the shallow rows keep their own
    seeds). ``status`` covers every line; ``fail_lines`` names each FAIL line, so the step-9 decision row "a fails"
    says which (the shallow lines included)."""
    out = RO.gate_a(ctx, who, only=only, ess_override=ess_override)
    if ctx.th["gate_a"].get("shallow_rows") is not None and (only is None or "shallow" in only):
        sh = gate_a_shallow(ctx, who)
        at = len(out["lines"]) - 2 if only is None else len(out["lines"])     # readout appends side22, payload last
        out["lines"][at:at] = sh
    out["status"] = RO.status_of(*[x["status"] for x in out["lines"]])
    out["fail_lines"] = [x["id"] for x in out["lines"] if x["status"] == "FAIL"]
    return out


def a_decision_inputs(ctx, a: dict, who: str) -> dict:
    """What the step-9 decision row "a fails" reads: gate a's status (every line, the shallow-row lines included) and
    the FAIL lines by id; plus the shallow-row slots this read needs and the ones not OK (the completeness check)."""
    slots = shallow_row_slots(ctx.th, who)
    st = [(x, ctx.r(x["who"], x["scenario"], x["es"])) for x in slots]
    return {"a_status": a.get("status"), "a_fail_lines": a.get("fail_lines"),
            "a_fails_includes_shallow": any(str(i).startswith("a.shallow.") for i in a.get("fail_lines") or []),
            "shallow_rows_required": [f"{x['who']} {x['scenario']} es{x['es']}" for x in slots],
            "shallow_rows_not_ok": [f"{r['label']}: {r['status']}" for _x, r in st if r["status"] != "OK"]}


def replication_lines(th: dict) -> tuple:
    """Gate a's lines seed B replicates (PLAN Gates "replication": "b, c, e and a's field_hard / suite lines"). The
    shallow-row line joins only if its thresholds block says ``replication: true`` (v1.2: false)."""
    sh = (th.get("gate_a") or {}).get("shallow_rows")
    return ("field_hard__omni", "suite") + (("shallow",) if sh is not None and sh.get("replication") is True else ())


def gates_mode(ctx, which: str) -> dict:
    """readout.gates_mode with this module's gate a (es12) + ``decision_inputs``; es34 is readout's unchanged."""
    if which != "es12":
        return RO.gates_mode(ctx, which)
    G = RO.guarded
    res = {"mode": "gates es12", "a": G("a", gate_a, ctx), "b": G("b", RO.gate_b, ctx), "c": G("c", RO.gate_c, ctx),
           "d": G("d", RO.gate_d, ctx), "e": G("e", RO.gate_e, ctx),
           "secondary": G("secondary", RO.secondary_report, ctx)}
    res["verdicts"] = {k: v.get("status") for k, v in res.items() if isinstance(v, dict) and "status" in v}
    res["decision_inputs"] = a_decision_inputs(ctx, res["a"], "new")
    return res


def replication_mode(ctx) -> dict:
    """readout.replication_mode with this module's gate a and :func:`replication_lines`."""
    G = RO.guarded
    res = {"mode": "replication (seed B)", "b": G("b", RO.gate_b, ctx, "new_b"), "c": G("c", RO.gate_c, ctx, "new_b"),
           "e": G("e", RO.gate_e, ctx, "new_b"),
           "a": G("a", gate_a, ctx, "new_b", only=replication_lines(ctx.th), ess_override=(1, 2))}
    res["verdicts"] = {k: v.get("status") for k, v in res.items() if isinstance(v, dict) and "status" in v}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--gates", choices=("es12", "es34"))
    m.add_argument("--replication", action="store_true")
    ap.add_argument("--rows-root", type=Path, default=None)
    ap.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    ap.add_argument("--allow-no-shallow", action="store_true",
                    help="--gates es12 on a thresholds file without gate_a.shallow_rows (v1 / v1.1): no shallow line")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        th = json.loads(a.thresholds.read_text())
        if a.gates == "es12" and (th.get("gate_a") or {}).get("shallow_rows") is None and not a.allow_no_shallow:
            raise SystemExit(f"{a.thresholds} has no gate_a.shallow_rows (the step-9 shallow line); pass "
                             "--allow-no-shallow to read gate a without it")
        lr = a.rows_root or (Path(th["rows_root"]) if th.get("rows_root") else None)
        if lr is None:
            raise SystemExit("--rows-root (or the thresholds file's rows_root) is required")
        ctx = RO.Ctx(th, lr)
        res = gates_mode(ctx, a.gates) if a.gates else replication_mode(ctx)
        res["roots"] = {"rows_root": str(lr), "thresholds": str(a.thresholds),
                        "thresholds_sha256": L.sha256_file(a.thresholds),
                        "readout_py_sha256": L.sha256_file(HERE / "readout.py"),
                        "readout_v1_2_py_sha256": L.sha256_file(Path(__file__).resolve())}
        res["rows"] = ctx.rows()
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 -- never die silently: write what failed
        res = {"error": traceback.format_exc()}
        print(res["error"], file=sys.stderr)
        if a.out:
            a.out.write_text(json.dumps(res, indent=1, default=str))
        return 3
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k in ("mode", "verdicts", "decision_inputs", "roots")},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
