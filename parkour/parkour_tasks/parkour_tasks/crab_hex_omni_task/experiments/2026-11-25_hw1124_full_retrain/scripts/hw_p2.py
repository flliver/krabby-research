#!/usr/bin/env python3
"""hw1124 full retrain, PLAN step 4: the student and stand stages of the chain (PLAN Shape rows 4-5) on the reused
launchers and readers. Needs ``$HWC_CONFIG`` with ``heads.teacher`` recorded (the RT pick, or TDR on the D11 / D14
fallback); ``--line main|tdr`` picks the namespace (``tdr`` = the dry pass's forced fallback line beside the main
one, or the fallback itself).

    hw_p2.py distill [--line L] [--wait-idle]     Task 4's distill.sh: the teacher on its generated distill env (RT
                                                  mix: RT_distill.env; TDR fallback: TDR_distill.env, field terrain,
                                                  D15), 5000 its (dry 50), 192 envs, seed 19, the chain's output root
    hw_p2.py selection [--line L]                 rsd_gate.py sel (Task 4's selection rule, the record's RSD / P2 fork)
                                                  on the student run, the chain's teacher; -> sel.json
    hw_p2.py n-rows [--line L]                    the student N rows (P2's rows: field_hard es9-12, field_light L000 and
                                                  x0.7 L090 es9-10) for the student AND the teacher (Student-Play,
                                                  --policy-role teacher, the same manifest shape); the terrain WATCH
                                                  rows are hw_rt.py's ``run --block watch`` / ``watch-read``
    hw_p2.py n-read [--line L]                    the N read: completion student >= teacher - max(0.05, 2 SE) per row
    hw_p2.py stand STEP [--line L]                one p2_stand step re-pointed at the chain's teacher / roots
                                                  (preflight refs controls sn_train sn_rows sn_read sh_train sh_table
                                                  sh_rows rh_rows rh_table sh_read)

Rows run through rsd_gate's Runner (gate_row.sh, skip-on-valid, one retry, the pin + disk guards before each row) in
the chain's RSD namespace (the shared stamp root, so TDR's G1 rows are reused by sha) with a per-line results dir.

SHORT DRY (CHARTER D16): rsd_gate's Runner keeps one row per row family (the N rows and the selection rows alike); a
selection that one row per family cannot complete is INJECTED as SELECTED on the student run's newest checkpoint
(registered as policy PICK, as the real selection registers its pick; sel.json carries ``injected``, the reader's own
output is kept as sel.real.json) and recorded (``hw_chain.record_injected``).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_chain as H  # noqa: E402

RSD_SCRIPTS = H.RSD_CAMP / "scripts"
P2_DIR = H.RT_CAMP / "p2"
DISTILL_SH = H.EXP / "tools" / "pipeline" / "distill.sh"
N_ROWS = {"field_hard": ("sel", (9, 10, 11, 12)), "field_light_L000": ("T00_nominal_L000_A", (9, 10)),
          "field_light_x07_L090": ("T01_rod_speed_0p7_L090", (9, 10))}
WATCH_ES = (1, 2)
TEACHER_POLICY = "TEACHER"
CLEAN_PREFIXES = ("TP_", "DRS_", "RSD_", "RTQ_", "RT_", "KIT_", "P2_", "SN_", "SH_", "KRABBY_")


def cfg_line(line: str) -> tuple[dict, dict, Path]:
    """(config, the line's teacher head, the line's results dir)."""
    cfg = H.load_config(required=True)
    heads = cfg.get("heads") or {}
    key = "teacher" if line == "main" else "tdr"
    t = heads.get(key)
    if not t:
        raise H.ChainError(f"no heads.{key} in the chain config (line {line})")
    res = Path(cfg["results"]["p2"]) / line
    return cfg, t, res


def student_name(cfg: dict, line: str) -> str:
    return cfg["names"]["st" if line == "main" else "st_tdr"]


def distill_env(cfg: dict, teacher: dict) -> Path:
    """RT_distill.env when the teacher is an RT checkpoint, TDR_distill.env on the TDR fallback (D15)."""
    tdr = (cfg.get("heads") or {}).get("tdr") or {}
    name = "TDR_distill.env" if teacher.get("sha256") == tdr.get("sha256") else "RT_distill.env"
    return Path(cfg["envs"]["p2"]) / name


def rsd_env(cfg: dict, res: Path, line: str = "main") -> dict:
    """The environment rsd_lib / rsd_gate read at import: the chain's RSD stamp root, the line's results dir and the
    line (rsd_gate's sel guard takes the line's teacher head)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RSD_", "TP_"))}
    env.update({"RSD_TP_OUT": cfg["out"]["rsd"], "RSD_RESULTS": str(res), "PYTHONDONTWRITEBYTECODE": "1",
                "HWC_LINE": line})
    return env


def gate_cli(cfg: dict, res: Path, *args, line: str = "main") -> int:
    return subprocess.run([H.PY, "-B", "-I", str(RSD_SCRIPTS / "rsd_gate.py"), *map(str, args)],
                          env=rsd_env(cfg, res, line)).returncode


def register(cfg: dict, res: Path, t: dict, line: str = "main") -> int:
    rc = gate_cli(cfg, res, "pin", line=line)
    if rc != 0:
        return rc
    return gate_cli(cfg, res, "policy", "add", TEACHER_POLICY, "--checkpoint", t["ckpt"], "--role", "teacher",
                    line=line)


# ============================================================================== distill
def cmd_distill(line: str, wait: bool) -> int:
    cfg, t, _res = cfg_line(line)
    envf = distill_env(cfg, t)
    if not envf.is_file():
        print(f"HWP2 DISTILL refused: no generated env {envf} (hw_envs.py)")
        return 5
    if H.sha256_file(t["ckpt"]) != t["sha256"]:
        print(f"HWP2 DISTILL refused: {t['ckpt']} no longer hashes {t['sha256'][:12]}")
        return 5
    out = Path(cfg["out"]["p2"]) / "distill"
    name = student_name(cfg, line)
    env = {k: v for k, v in os.environ.items() if not k.startswith(CLEAN_PREFIXES)}
    env["TP_DISTILL_OUT"] = str(out)
    argv = ["bash", str(DISTILL_SH), "--name", name, "--checkpoint", t["ckpt"], "--env-file", str(envf), "--seed",
            str(cfg["seed"]), "--iterations", str(cfg["iters"]["distill"]), "--num-envs", str(cfg["distill_envs"]),
            "--task", "Isaac-Crab-Hex-Omni-Student-v0", "--experiment", "crab_hex_omni_student"]
    if wait:
        argv.append("--wait-idle")
    out.mkdir(parents=True, exist_ok=True)
    H.write_json_atomic(Path(cfg["results"]["p2"]) / f"{name}.distill.json",
                        {"name": name, "teacher": t, "env_file": str(envf), "env_sha256": H.sha256_file(envf),
                         "argv": argv, "launched_at": H.now()})
    print(f"HWP2 DISTILL START {name} teacher {t['sha256'][:8]} env {envf.name} its {cfg['iters']['distill']}")
    return subprocess.run(argv, env=env).returncode


def student_run_dir(cfg: dict, line: str) -> Path | None:
    name = student_name(cfg, line)
    base = H.W / "parkour" / "logs" / "rsl_rl" / "crab_hex_omni_student"
    hits = sorted(d for d in base.glob(f"*_{name}") if d.is_dir() and H.TAG_RE.match(d.name))
    return hits[-1] if len(hits) == 1 else None


# ============================================================================== selection
def cmd_selection(line: str) -> int:
    cfg, t, res = cfg_line(line)
    rd = student_run_dir(cfg, line)
    if rd is None:
        print(f"HWP2 SEL refused: not exactly one student run dir *_{student_name(cfg, line)}")
        return 5
    rc = register(cfg, res, t, line)
    if rc != 0:
        return rc
    rc = gate_cli(cfg, res, "sel", "--student-run", rd, "--teacher", TEACHER_POLICY, "--pick-name", "PICK", line=line)
    if H.short_dry(cfg):
        return short_selection(cfg, res, rd, line, rc)
    return rc


def newest_checkpoint(run_dir: Path) -> Path | None:
    its = sorted((int(p.stem.split("_")[1]), p) for p in Path(run_dir).glob("model_*.pt")
                 if p.stem.split("_")[1].isdigit())
    return its[-1][1] if its else None


def short_selection(cfg: dict, res: Path, rd: Path, line: str, rc: int) -> int:
    """D16 short dry: a selection with no verdict (one row per family) -> SELECTED on the newest checkpoint of the
    student run, registered as PICK, recorded. A real SELECTED / HALT read stands as read."""
    sp = res / "sel.json"
    real = H.read_json(sp)
    v = (real or {}).get("verdict")
    if v in ("SELECTED", "HALT", "NEXT", "BUDGET-ASK") and not (real or {}).get("injected"):
        return rc
    if (real or {}).get("injected"):
        return 0                                              # injected earlier (recorded then)
    ck = newest_checkpoint(rd)
    if ck is None:
        print(f"HWP2 SEL short dry: no checkpoint in {rd} to inject")
        return rc or 5
    prc = gate_cli(cfg, res, "policy", "add", "PICK", "--checkpoint", ck, "--role", "student", line=line)
    if prc != 0:
        print(f"HWP2 SEL short dry: policy add PICK rc={prc}")
        return prc
    if real is not None:
        H.write_json_atomic(res / "sel.real.json", real)
    sha = H.sha256_file(ck)
    it = int(ck.stem.split("_")[1])
    doc = {"stage": "sel", "verdict": "SELECTED", "student_run": str(rd),
           "pick": {"cand": f"c{it}", "ckpt": str(ck), "sha256": sha, "iter": it, "teacher": TEACHER_POLICY,
                    "policy": "PICK"},
           "injected": {"by": "short post-T* dry (CHARTER D16)", "real_verdict": v or "missing", "reader_rc": rc,
                        "what": "SELECTED = the student run's newest checkpoint"}}
    H.write_json_atomic(sp, doc)
    H.record_injected(cfg, f"selection {line}", real=v or "missing", injected=H.SHORT_INJECT["selection"], file=sp,
                      why=f"one row per family: rsd_gate sel has no complete block (rc {rc}); pick = {ck.name}")
    print(f"HWP2 SEL short dry: INJECTED SELECTED {ck.name} ({sha[:8]}) on the {line} line (read {v or 'missing'})")
    return 0


# ============================================================================== student N rows + read
def _lib(cfg: dict, res: Path):
    """rsd_lib + rsd_gate in THIS process, in the chain's RSD stamp root and the line's results dir."""
    os.environ["RSD_TP_OUT"], os.environ["RSD_RESULTS"] = cfg["out"]["rsd"], str(res)
    if str(RSD_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(RSD_SCRIPTS))
    import rsd_gate as G  # noqa: PLC0415
    import rsd_lib as L  # noqa: PLC0415

    return L, G


#: P2.md "Class handling": the x0.7 L090 N rows are double-launched (both sides) and decided pooled; field_hard and
#: L000 relaunch once on both sides when they miss their line by less than the window, and are then decided pooled
DOUBLE_LAUNCH = ("field_light_x07_L090",)
RELAUNCH_WINDOW = {"field_hard": 0.04, "field_light_L000": 0.04}
RL = "_RL"


def n_rows(L, P: dict, suffix: str = "") -> dict:
    """{key: row} of one policy's N rows (role from the policy: student = the pick, teacher = the comparator);
    ``suffix`` ``_RL`` = the second launch (rsd_lib's relaunch naming: the first launch stays the reference)."""
    out = {}
    for key, (src, ess) in N_ROWS.items():
        for es in ess:
            if src == "sel":
                r = L.sel_row(P, f"field_hard@{es}", name=L.sel_name(P, None) + suffix)
            else:
                r = next(x for x in L.cell_rows(P, src, es, suffix) if x["family"] == "field_light")
            out[f"{key}@{es}"] = r
    return out


def _policies(cfg: dict, line: str, L):
    sel = H.read_json(Path(L.RESULTS) / "sel.json") or {}
    if sel.get("verdict") != "SELECTED":
        raise H.ChainError(f"no SELECTED student in {L.RESULTS}/sel.json ({sel.get('verdict')})")
    S = L.policy("PICK")
    T = L.policy(TEACHER_POLICY)
    return S, T


def cmd_n_rows(line: str, dry: bool, relaunch: bool = False) -> int:
    """The first launch of every N row + the second launch of the double-launch rows; ``relaunch``: the one-sided
    relaunch rows student_n.json names (both sides)."""
    cfg, _t, res = cfg_line(line)
    L, G = _lib(cfg, res)
    S, T = _policies(cfg, line, L)
    R = G.Runner(dry, "hw_n_rows")
    keys = set(N_ROWS)
    if relaunch:
        keys = set((H.read_json(res / "student_n.json") or {}).get("relaunch_due") or [])
        rows = [r for P in (S, T) for k, r in n_rows(L, P, RL).items() if k.split("@")[0] in keys]
    else:
        rows = [r for P in (S, T) for r in n_rows(L, P).values()]
        rows += [r for P in (S, T) for k, r in n_rows(L, P, RL).items() if k.split("@")[0] in DOUBLE_LAUNCH]
    try:
        R.run_all(rows)
    except L.Stop as s:
        print(f"HWP2 NROWS STOP {s.why}")
        return s.code
    print(f"HWP2 NROWS done {R.n} rows")
    return 0


def _launch(L, TH, rows_s: dict, rows_t: dict, key: str, pin, probs: list) -> tuple[dict, dict] | None:
    """{(es, env_index): completed} of both sides for one launch of a row family, or None when a stamp is missing."""
    a, b = {}, {}
    for k in sorted(x for x in rows_s if x.startswith(key + "@")):
        ss, st = L.row_stamp(rows_s[k]), L.row_stamp(rows_t[k])
        if ss is None or st is None:
            return None
        pr = L.row_problems(ss, rows_s[k], pin) + L.row_problems(st, rows_t[k], pin)
        if pr:
            probs += pr[:3]
            return None
        es = rows_s[k]["es"]
        a.update({(es, e): float(v) for e, v in TH.field_episodes(ss).items()})
        b.update({(es, e): float(v) for e, v in TH.field_episodes(st).items()})
    return a, b


def _pool(launches: list) -> tuple[dict, dict]:
    """P2.md pooled: each (es, env_index) key's outcome = the mean over its launches; n unchanged."""
    a = {k: sum(x[0][k] for x in launches) / len(launches) for k in launches[0][0]}
    b = {k: sum(x[1][k] for x in launches) / len(launches) for k in launches[0][1]}
    return a, b


def cmd_n_read(line: str) -> int:
    """N (P2's rule, the teacher as comparator; PLAN Shape row 4): completion per row family, the student >= the
    teacher - max(0.05, 2 SE) (select_student.completion_pairs with the sel stage's completion_margin), with P2's
    class handling: x0.7 L090 double-launched and pooled; field_hard / L000 one relaunch inside a 0.04 window."""
    cfg, _t, res = cfg_line(line)
    L, _G = _lib(cfg, res)
    S, T = _policies(cfg, line, L)
    TH = L.thm()
    out = {"line": line, "student": S, "teacher": T, "rows": {}, "problems": [], "relaunch_due": [],
           "class_rule": "P2.md Class handling (double launch x0.7 L090; one-sided relaunch window 0.04)"}
    pin = L.launch_pin()
    first = (n_rows(L, S), n_rows(L, T))
    second = (n_rows(L, S, RL), n_rows(L, T, RL))
    for key in N_ROWS:
        l1 = _launch(L, TH, *first, key, pin, out["problems"])
        l2 = _launch(L, TH, *second, key, pin, [])
        if l1 is None or (key in DOUBLE_LAUNCH and l2 is None):
            out["problems"].append(f"{key}: a launch is missing or invalid")
            continue
        launches = [l1] + ([l2] if l2 is not None else [])
        a, b = _pool(launches)
        fam = "field_hard" if key == "field_hard" else "field_light"
        pair = next(x for x in L.ss().completion_pairs({fam: a}, {fam: b}, L.completion_cfg()) if x["row"] == fam)
        ent = {**pair, "n": len(a), "launches": len(launches), "teacher": pair.pop("tstar", None)}
        if (not ent.get("missing") and not ent["pass"] and len(launches) == 1 and key in RELAUNCH_WINDOW
                and ent["line"] - ent["student"] < RELAUNCH_WINDOW[key]):
            ent["relaunch_due"] = True
            out["relaunch_due"].append(key)
        out["rows"][key] = ent
    if out["problems"] or any(v.get("missing") for v in out["rows"].values()):
        out["verdict"] = "INCOMPLETE"
    elif out["relaunch_due"]:
        out["verdict"] = "RELAUNCH-DUE"
    else:
        fails = [k for k, v in out["rows"].items() if not v.get("pass")]
        out.update(verdict="FAIL" if fails else "PASS", fails=fails)
    H.write_json_atomic(res / "student_n.json", out)
    dec = H.decide_student_n(out)
    print(f"HWP2 NREAD {out['verdict']} -> {dec['action']}: {dec['why']}")
    return 0


# ============================================================================== stands (p2_stand re-pointed)
STAND_STEPS = ("preflight", "refs", "controls", "sn_train", "sn_rows", "sn_read", "sh_train", "sh_table", "sh_rows",
               "rh_rows", "rh_table", "sh_read")


def cmd_stand(step: str, line: str) -> int:
    """One stand step: ``hw_p2_stand.py`` (the re-pointing shim) in a fresh process, so p2_stand's import-time roots
    never mix between lines."""
    cfg, _t, _res = cfg_line(line)
    env = dict(os.environ)
    env["HWC_LINE"] = line
    return subprocess.run([H.PY, "-I", "-B", str(HERE / "hw_p2_stand.py"), step], env=env).returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("distill", "selection", "n-rows", "n-read"):
        q = sub.add_parser(c)
        q.add_argument("--line", choices=("main", "tdr"), default="main")
        if c == "distill":
            q.add_argument("--wait-idle", action="store_true")
        if c == "n-rows":
            q.add_argument("--print-dry", action="store_true")
            q.add_argument("--relaunch", action="store_true")
    s = sub.add_parser("stand")
    s.add_argument("step", choices=STAND_STEPS)
    s.add_argument("--line", choices=("main", "tdr"), default="main")
    a = ap.parse_args(argv)
    if a.cmd == "distill":
        return cmd_distill(a.line, a.wait_idle)
    if a.cmd == "selection":
        return cmd_selection(a.line)
    if a.cmd == "n-rows":
        return cmd_n_rows(a.line, a.print_dry, a.relaunch)
    if a.cmd == "n-read":
        return cmd_n_read(a.line)
    return cmd_stand(a.step, a.line)


if __name__ == "__main__":
    sys.exit(main())
