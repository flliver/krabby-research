#!/usr/bin/env python3
"""hw1124 full retrain, PLAN step 5: the post-T* chain's DRY-PASS ASSERTS (CPU, read-only), run by the parent after
the dry queue (``hw_queue.py run`` on a dry chain config) ends. Exit 0 iff every check passes.

    HWC_CONFIG=<dry chain config> python -I -B hw_dry_check.py [--out JSON]

CHECKS
  A  every stamp the chain wrote (eval run_meta.realized_plant, train params/realized_plant.json) names plant
     A15+B_hw1124, leg geometry hw_2026_11_24, and import roots under THIS worktree (realized_plant.py's schema)
  B  the realized knob values in each run's params/env.yaml match its generated env: TDR rod_speed_dr 0.6 / 1.35 /
     12000, TCTL none, RT 0.6 / 1.35 / 0 + the multiply friction contract + the site terrain, payload kg_range /
     zero_frac / com of T*'s stage env (every teacher run), the student's DR / payload / terrain of its distill env
  C  the RSD G1 / prescreen readers apply the 0.733 h_meas line (rsd_lib under this config: the thresholds file, and
     a re-read of one G1 cell-seed and one prescreen level stamp through payload_read.level_reads)
  D  every reader returned a verdict that is not INCOMPLETE / INVALID / missing (G1, the RT freeze / pick / confirm,
     the selections, the student N, the WATCH, the stand gates) and no decision is a held stop
  E  every forced branch ran once with its stamps: TCTL (head + rows), the injected not-PASS G1 path, the RT pick and
     its confirm rows, the TDR fallback line (its distill, selection, SN head), the stand HALT -> re-anchor reads and
     the lazy R_h read; the generated env files equal what the launchers recorded

SHORT DRY (CHARTER D16; the config's ``dry_mode: short``): A, B, C and E are asserted as above (E on the stamps the one
row per family leaves: TCTL's rows by its checkpoint sha, the pick's and TDR's confirm stamps at es >= 5); D accepts an
INJECTED verdict where one row cannot give a real one, but only one the chain recorded
(``results/<run>/injected_verdicts.json``, hw_chain.record_injected): a non-verdict (INCOMPLETE / INVALID / missing ...)
with no record -- or a file marked ``injected`` with no matching record -- fails ("never silently INCOMPLETE"), and
every record must name its reader, both verdicts and a reason. The full dry mode keeps the strict D.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw_chain as H  # noqa: E402

BAD_VERDICTS = ("INCOMPLETE", "INVALID", None)
CHECKS: list = []
#: the readers whose verdict a short dry may inject (hw_chain.record_injected's reader names)
INJECT_READERS = ("G1", "RT freeze", "RT pick", "RT confirm", "selection main", "selection tdr", "student N",
                  "SN gate main", "SH gate main", "SN gate tdr")


def check(cid: str, ok: bool, detail: str) -> None:
    CHECKS.append({"id": cid, "ok": bool(ok), "detail": detail})
    print(f"HWDRY {cid} {'PASS' if ok else 'FAIL'} {detail}", flush=True)


def under_w(p) -> bool:
    try:
        Path(p).resolve().relative_to(H.W.resolve())
        return True
    except (ValueError, TypeError, OSError):
        return False


def rp_ok(rp: dict | None, cfg: dict) -> list:
    if not isinstance(rp, dict):
        return ["no realized_plant"]
    bad = []
    if rp.get("plant") != cfg["plant"]:
        bad.append(f"plant {rp.get('plant')!r}")
    if rp.get("leg_geometry") != H.LEG_GEOMETRY:
        bad.append(f"leg_geometry {rp.get('leg_geometry')!r}")
    roots = rp.get("import_roots") or {}
    if not roots or any(not under_w(v) for v in roots.values()):
        bad.append(f"import roots {roots}")
    return bad


# ============================================================================== A
def check_a(cfg: dict) -> None:
    roots = [Path(cfg["out"]["root"])]
    metas = [p for r in roots if r.is_dir() for p in r.rglob("run_meta.json")]
    bad = {}
    for m in metas:
        b = rp_ok((H.read_json(m) or {}).get("realized_plant"), cfg)
        if b:
            bad[str(m.parent)] = b
    check("A.eval", bool(metas) and not bad, f"{len(metas)} eval stamps; bad {list(bad.items())[:3]}")
    runs = []
    for exp in ("crab_hex_omni_teacher", "crab_hex_omni_student"):
        base = H.W / "parkour" / "logs" / "rsl_rl" / exp
        for nm in cfg["names"].values():
            runs += sorted(base.glob(f"*_{nm}"))
    stand = Path(cfg["out"]["stand"])
    runs += [p.parent.parent for p in stand.rglob("params/realized_plant.json")] if stand.is_dir() else []
    bad = {}
    for rd in runs:
        b = rp_ok((H.read_json(Path(rd) / "params" / "realized_plant.json") or {}).get("realized_plant"), cfg)
        if b:
            bad[str(rd)] = b
    check("A.train", bool(runs) and not bad, f"{len(runs)} training / DAgger runs; bad {list(bad.items())[:3]}")


# ============================================================================== B
def flat_env(run_dir: Path) -> dict:
    sys.path.insert(0, str(H.RT_CAMP / "scripts"))
    import rt_machinery as M  # noqa: PLC0415

    return M.flatten_params(M.load_params_yaml(Path(run_dir) / "params" / "env.yaml"))


def pick(flat: dict, suffix: str):
    hits = [v for k, v in flat.items() if k.endswith(suffix)]
    return hits[0] if len(hits) == 1 else (None if not hits else hits)


def env_kv(path: Path) -> dict:
    out = {}
    for ln in Path(path).read_text().splitlines():
        if ln.startswith("KRABBY_") and "=" in ln:
            k, v = ln.split("=", 1)
            out[k] = v
    return out


def dr_of(env: dict):
    v = env.get("KRABBY_DR_ROD_SPEED")
    if v is None:
        return None
    p = v.split(":")
    return (float(p[0]), float(p[1]), int(p[2]) if len(p) > 2 else 0)


def payload_of(env: dict) -> dict:
    lo, hi = (float(x) for x in env["KRABBY_PAYLOAD_KG"].split(":"))
    return {"kg_range": [lo, hi], "zero_frac": float(env["KRABBY_PAYLOAD_ZERO_FRAC"]),
            "com_xy": float(env["KRABBY_PAYLOAD_COM_XY"]), "com_z": float(env["KRABBY_PAYLOAD_COM_Z"])}


def knob_problems(flat: dict, env: dict) -> list:
    bad = []
    want_dr = dr_of(env)
    lo, hi, ramp = (pick(flat, f"rod_speed_dr.{k}") for k in ("lo", "hi", "ramp_steps"))
    if want_dr is None:
        if lo is not None:
            bad.append(f"rod_speed_dr armed ({lo}, {hi}, {ramp}) on a no-knob env")
    elif (lo, hi, ramp) != want_dr:
        bad.append(f"rod_speed_dr ({lo}, {hi}, {ramp}) != {want_dr}")
    if "KRABBY_PAYLOAD_KG" in env:
        want = payload_of(env)
        got = {k: pick(flat, f"payload_reset.params.{k}") for k in want}
        if got != want:
            bad.append(f"payload {got} != {want}")
    if env.get("KRABBY_RT_FRICTION"):
        fc = [v for k, v in flat.items() if k.endswith("friction_combine_mode")]
        if not fc or any(v != "multiply" for v in fc):
            bad.append(f"friction_combine_mode {fc} (want multiply: the friction contract)")
    geom = env.get("KRABBY_FLAT_TERRAIN_GEOM")
    has_site = any("site_terrains" in str(v) for v in flat.values())
    if geom == "site" and not has_site:
        bad.append("KRABBY_FLAT_TERRAIN_GEOM=site but no site terrain in env.yaml")
    if geom == "field" and has_site:
        bad.append("a site terrain on a field env")
    return bad


def check_b(cfg: dict) -> None:
    heads = cfg.get("heads") or {}
    envs = Path(cfg["envs"]["root"])
    pairs = [("tdr", heads.get("tdr"), Path(cfg["envs"]["rsd"]) / f"{cfg['names']['tdr']}.train.env"),
             ("tctl", heads.get("tctl"), Path(cfg["envs"]["rsd"]) / f"{cfg['names']['tctl']}.train.env"),
             ("rt", {"run_dir": str((H.read_json(Path(cfg["results"]["rt"]) / "pool.json") or {}).get("run_dir"))},
              envs / "rt" / "RT_train.env")]
    for line, key in (("main", "st"), ("tdr", "st_tdr")):
        rec = H.read_json(Path(cfg["results"]["p2"]) / f"{cfg['names'][key]}.distill.json")
        if rec:
            base = H.W / "parkour" / "logs" / "rsl_rl" / "crab_hex_omni_student"
            rd = sorted(base.glob(f"*_{cfg['names'][key]}"))
            pairs.append((f"student_{line}", {"run_dir": str(rd[-1]) if rd else None}, Path(rec["env_file"])))
    for lab, head, envf in pairs:
        if not head or not head.get("run_dir") or not Path(str(head["run_dir"])).is_dir():
            check(f"B.{lab}", lab == "tctl" and not head, f"no run dir ({'TCTL not run' if lab == 'tctl' else head})")
            continue
        try:
            bad = knob_problems(flat_env(Path(head["run_dir"])), env_kv(envf))
        except Exception as e:  # noqa: BLE001
            bad = [f"{type(e).__name__}: {e}"]
        check(f"B.{lab}", not bad, f"{head['run_dir']} vs {envf.name}: {bad or 'realized knobs = the env'}")


# ============================================================================== C
def check_c(cfg: dict) -> None:
    th = H.read_json(cfg["thresholds"]) or {}
    hm = [x for x in th.get("lines") or [] if "stable90" in str(x.get("id")) and "h_meas" in str(x.get("id"))]
    check("C.file", bool(hm) and all(abs(float(x["line"]) - H.H_MEAS_LINE) < 1e-12 for x in hm),
          f"{len(hm)} p3a.stable90 h_meas lines in {Path(cfg['thresholds']).name}: {sorted({x['line'] for x in hm})}")
    os.environ["RSD_TP_OUT"], os.environ["RSD_RESULTS"] = cfg["out"]["rsd"], cfg["results"]["rsd"]
    sys.path.insert(0, str(H.RSD_CAMP / "scripts"))
    import rsd_lib as L  # noqa: PLC0415

    check("C.rsd_lib", Path(L.TH_PATH) == Path(cfg["thresholds"]) and L.HWC is not None,
          f"rsd_lib.TH_PATH {L.TH_PATH}; stress_read.TH_PATH {L.sweep().SR.TH_PATH}")
    try:
        T = L.policy("TDR")
        rows = L.cell_rows(T, L.NOM["L090"], 1)
        rec = L.read_cellseed(rows, pin=L.launch_pin())
        lines = {k: v["line"] for k, v in (rec or {}).get("lines", {}).items() if k.startswith("h_meas")}
        check("C.g1_read", bool(lines) and all(abs(v - H.H_MEAS_LINE) < 1e-12 for v in lines.values()),
              f"TDR L090 es1 h_meas lines {lines}")
    except Exception as e:  # noqa: BLE001
        check("C.g1_read", False, f"{type(e).__name__}: {e}")
    try:
        sel = H.read_json(Path(cfg["results"]["p2"]) / "main" / "sel.rows.json") or {}
        lv = {k: v["stamp"] for k, v in sel.items() if "@L" in k and k.split(":", 1)[1].startswith(("suite@1",
                                                                                                   "field_light@1"))}
        cid, st = [], {}
        for c in sorted({k.split(":", 1)[0] for k in lv}):  # the first candidate whose two level rows both ran
            st = {k.split(":", 1)[1].split("@L")[0]: v for k, v in lv.items() if k.startswith(c + ":")}
            if len(st) == 2 and all(st.values()):
                cid = [c]
                break
        else:
            st = {}
        rd = L.pr().level_reads(st, L.th_doc(), trained_translate=[c for c in L.trained() if c in L.gr().TRANSLATE])
        hl = sorted({x["line"] for x in rd["lines"] if "h_meas" in x["id"]})
        check("C.prescreen", bool(hl) and all(abs(v - H.H_MEAS_LINE) < 1e-12 for v in hl),
              f"prescreen level read {cid}: h_meas lines {hl}")
    except Exception as e:  # noqa: BLE001
        check("C.prescreen", False, f"{type(e).__name__}: {e}")


# ============================================================================== D
def verdict_of(p: Path, key="verdict"):
    d = H.read_json(p)
    if d is None:
        return "missing"
    v = d.get(key)
    return v.get("verdict") if isinstance(v, dict) else v


def injected_mark(p: Path) -> bool:
    """The reader-output file carries the injection marker (the data injections: freeze, pick, selections)."""
    return bool((H.read_json(p) or {}).get("injected"))


def record_problems(ents: list) -> list:
    """Every injection record names its reader, the real and the injected verdict and a reason."""
    out = []
    for e in ents:
        miss = [k for k in ("reader", "real_verdict", "injected_verdict", "why", "at") if e.get(k) in (None, "")
                and not (k == "real_verdict" and "real_verdict" in e)]
        if miss:
            out.append(f"record {e.get('n')} lacks {miss}")
    return out


def short_verdict_ok(cfg: dict, reader: str, v, path: Path) -> tuple[bool, str]:
    """D16: a reader's outcome passes D when it is a real verdict, or an injection the chain RECORDED (a non-verdict
    needs a record whose real verdict is that outcome; a file marked injected needs a record of its reader)."""
    ents = H.injected_entries(cfg, reader)
    marked = injected_mark(path)
    if marked and not ents:
        return False, f"{reader}: {path.name} is marked injected but no injection is recorded"
    if H.not_a_verdict(v) or v in BAD_VERDICTS or v == "missing":
        hit = [e for e in ents if e.get("real_verdict") == v or marked]
        return (bool(hit), f"{reader}: {v} injected -> {hit[-1]['injected_verdict']!r} (record {hit[-1]['n']})"
                if hit else f"{reader}: {v} and NOT injected / recorded (silently not a verdict)")
    if ents:
        return True, f"{reader}: {v} (injected, record {ents[-1]['n']}: {ents[-1]['real_verdict']!r} -> " \
                     f"{ents[-1]['injected_verdict']!r})"
    return True, f"{reader}: {v}"


def check_d(cfg: dict, state: dict) -> None:
    rs, rt, p2, sd = (Path(cfg["results"][k]) for k in ("rsd", "rt", "p2", "stand"))
    files = {"G1": (rs / "g1.json", "verdict"), "RT freeze": (rt / "freeze_decision.json", "action"),
             "RT confirm": (rt / "gates_fresh.json", "verdict"), "selection main": (p2 / "main" / "sel.json", "verdict"),
             "student N": (p2 / "main" / "student_n.json", "verdict")}
    short = H.short_dry(cfg)
    if short and not state.get("skip_confirm"):
        files["RT pick"] = (rt / "selection.json", "pick")
    if state.get("fallback_line"):
        files["selection tdr"] = (p2 / "tdr" / "sel.json", "verdict")
    for line in ("main",) + (("tdr",) if state.get("fallback_line") else ()):
        files[f"SN gate {line}"] = (sd / line / "gates" / "sn.json", "verdict")
        if line == "main":
            files["SH gate main"] = (sd / line / "gates" / "sh.json", "verdict")
    reads = {}
    for k, (path, key) in files.items():
        v = verdict_of(path, key)
        if k == "RT pick":                                  # the pick's "verdict" = a winner (or the D14 refusal)
            pk = (H.read_json(path) or {}).get("pick") or {}
            v = "missing" if not path.is_file() else ("PICKED" if pk.get("winner") else "INCOMPLETE")
        reads[k] = v
    if not short:
        bad = {k: v for k, v in reads.items() if v in BAD_VERDICTS or v == "missing"}
        check("D.verdicts", not bad, f"{reads}")
    else:
        res = {k: short_verdict_ok(cfg, k, v, files[k][0]) for k, v in reads.items()}
        bad = {k: why for k, (ok, why) in res.items() if not ok}
        ents = H.injected_entries(cfg)
        rp = record_problems(ents)
        unknown = sorted({e.get("reader") for e in ents if e.get("reader") not in INJECT_READERS
                          and not str(e.get("reader")).startswith("WATCH ")})
        check("D.verdicts", not bad and not rp and not unknown,
              f"{[why for _ok, why in res.values()]}; {len(ents)} injections recorded; bad {bad}; record problems "
              f"{rp}; unknown readers {unknown}")
    w = H.read_json(p2 / "main" / "student_watch.json")
    if (state.get("teacher") or {}).get("kind") == "pick":
        if not short:
            check("D.watch", bool(w) and all(v.get("status") == "OK" for v in (w.get("lines") or {}).values()),
                  f"{(w or {}).get('lines')}")
        else:
            lines = (w or {}).get("lines") or {}
            unrec = [k for k, v in lines.items() if v.get("status") != "OK" and not H.injected_entries(cfg, f"WATCH {k}")]
            check("D.watch", bool(lines) and not unrec,
                  f"{ {k: (v.get('status'), bool(v.get('injected'))) for k, v in lines.items()} }; unrecorded {unrec}")
    dec = (H.read_json(Path(cfg["results"]["root"]) / "decisions.json") or {}).get("decisions") or []
    stops = [d for d in dec if d.get("action") == "stop" and not d.get("overridden")]
    res, held = resolved_stops(stops, state)
    check("D.no_stop", not held and not state.get("stop"),
          f"{len(dec)} decisions; held {[d['stage'] for d in held]}; queue stop {state.get('stop')}; resolved "
          f"(acked by the parent, the stage then done) {res}")


def resolved_stops(stops: list, state: dict) -> tuple:
    """A stop is resolved, not held, when a later parent ack names a stop on its stage (each ack pairs with one stop)
    and the stage is done: the fix-and-retry path (PLAN Rules: INFRA / DRIVER / CRASH -> fix the cause, retry)."""
    acks = [e for e in state.get("events") or [] if e.get("ack")]
    used: set = set()
    res, held = [], []
    for d in sorted(stops, key=lambda x: str(x.get("at"))):
        i = next((i for i, e in enumerate(acks) if i not in used
                  and (e.get("stop") or {}).get("stage") == d.get("stage") and str(e.get("at")) >= str(d.get("at"))),
                 None)
        if i is not None and d.get("stage") in (state.get("done") or []):
            used.add(i)
            res.append(f"{d.get('stage')} <- {acks[i]['ack']}")
        else:
            held.append(d)
    return res, held


# ============================================================================== E
_STAMPS: dict = {}


def stamps_by_sha(cfg: dict) -> dict:
    """{checkpoint sha256: [(stamp dir, env seed)]} over every complete eval stamp under the chain's output root."""
    if "s" not in _STAMPS:
        out: dict = {}
        root = Path(cfg["out"]["root"])
        for m in (root.rglob("run_meta.json") if root.is_dir() else []):
            sha = (H.read_json(m) or {}).get("checkpoint_sha256")
            seed = m.parent.parent.name
            es = int(seed[4:]) if seed.startswith("seed") and seed[4:].isdigit() else None
            if sha:
                out.setdefault(sha, []).append((str(m.parent), es))
        _STAMPS["s"] = out
    return _STAMPS["s"]


def check_e(cfg: dict, state: dict) -> None:
    inj = set(state.get("injected") or [])
    heads = cfg.get("heads") or {}
    rs, p2, sd = Path(cfg["results"]["rsd"]), Path(cfg["results"]["p2"]), Path(cfg["results"]["stand"])
    g1 = H.read_json(rs / "g1.json") or {}
    short = H.short_dry(cfg)
    if not short:
        check("E.tctl", "g1:TCTL_DUE" in inj and bool(heads.get("tctl")) and bool(g1.get("A")),
              f"injected {'g1:TCTL_DUE' in inj}; TCTL head {bool(heads.get('tctl'))}; G1 A read {bool(g1.get('A'))}")
    else:
        tsha = (heads.get("tctl") or {}).get("sha256")
        n = len(stamps_by_sha(cfg).get(tsha, [])) if tsha else 0
        check("E.tctl", "g1:TCTL_DUE" in inj and bool(tsha) and n > 0,
              f"injected {'g1:TCTL_DUE' in inj}; TCTL head {bool(tsha)}; TCTL row stamps {n} (one per family)")
    dec = (H.read_json(Path(cfg["results"]["root"]) / "decisions.json") or {}).get("decisions") or []
    check("E.g1_not_pass", any(d["stage"] == "g1" and d.get("disclose") for d in dec),
          "a G1 feed_rt decision with disclose (the not-PASS path)")
    rt = Path(cfg["results"]["rt"])
    sel = H.read_json(rt / "selection.json") or {}
    g = H.read_json(rt / "gates_fresh.json") or {}
    sc = (g.get("served_checks") or {})
    if not short:
        check("E.rt_pick_confirm", bool((sel.get("pick") or {}).get("winner")) and sc.get("ok")
              and sorted(set(sc.get("real_es_served") or [])) and min(sc.get("real_es_served") or [0]) >= 5,
              f"pick {((sel.get('pick') or {}).get('winner') or {}).get('id')}; confirm served es "
              f"{sc.get('real_es_served')}")
    else:
        w = (sel.get("pick") or {}).get("winner") or {}
        tdr = (heads.get("tdr") or {}).get("sha256")
        es_p = sorted({e for _d, e in stamps_by_sha(cfg).get(w.get("sha256"), []) if e and e >= 5})
        es_t = sorted({e for _d, e in stamps_by_sha(cfg).get(tdr, []) if e and e >= 5})
        check("E.rt_pick_confirm", bool(w) and bool(es_p) and bool(es_t),
              f"pick {w.get('id')} ({'injected' if (sel.get('pick') or {}).get('injected') else 'read'}); confirm "
              f"stamps es>=5: pick {es_p}, TDR {es_t}")
    fb = state.get("fallback_line")
    sn_tdr = H.read_json(sd / "tdr" / "sn_head.json")
    check("E.fallback_line", "rt_confirm:G_FAIL_ALSO" in inj and bool(fb) and verdict_of(p2 / "tdr" / "sel.json")
          == "SELECTED" and bool(sn_tdr),
          f"injected {'rt_confirm:G_FAIL_ALSO' in inj}; tdr sel {verdict_of(p2 / 'tdr' / 'sel.json')}; tdr SN head "
          f"{bool(sn_tdr)}")
    re_sn, re_sh = (H.read_json(sd / "main" / "gates" / f"{x}_reanchor.json") for x in ("sn", "sh"))
    lazy = (sd / "main" / "sh_lazy_rh_read.json").is_file()
    check("E.reanchor", bool(re_sn) and bool(re_sh), f"sn_reanchor {bool(re_sn)}; sh_reanchor {bool(re_sh)}")
    check("E.lazy_rh", lazy and bool(H.read_json(sd / "main" / "rh_table.json")),
          f"sh_lazy_rh_read.json {lazy}; R_h table {bool(H.read_json(sd / 'main' / 'rh_table.json'))}")
    sys.path.insert(0, str(HERE))
    import hw_envs as E  # noqa: PLC0415

    files = E.generate(cfg, write=False)
    same = {k: p.is_file() and p.read_text() == t for k, (p, t) in files.items()}
    rec = {n: (Path(cfg["envs"]["rsd"]) / f"{cfg['names'][n]}.train.env") for n in ("tdr", "tctl")}
    for n, p in rec.items():
        same[f"{n}_recorded"] = p.is_file() and p.read_text() == files[f"{n}_train"][1]
    check("E.envs", all(same.values()), f"{same}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    cfg = H.load_config(required=True)
    if not cfg.get("dry"):
        print("HWDRY refused: not a dry chain config")
        return 2
    state = H.read_json(Path(cfg["results"]["root"]) / "queue_state.json") or {}
    for fn in (check_a, check_b, check_c):
        try:
            fn(cfg)
        except Exception as e:  # noqa: BLE001
            check(fn.__name__, False, f"{type(e).__name__}: {e}")
    for fn in (check_d, check_e):
        try:
            fn(cfg, state)
        except Exception as e:  # noqa: BLE001
            check(fn.__name__, False, f"{type(e).__name__}: {e}")
    ok = all(c["ok"] for c in CHECKS)
    out = a.out or Path(cfg["results"]["root"]) / "dry_check.json"
    H.write_json_atomic(out, {"ok": ok, "checked_at": H.now(), "checks": CHECKS})
    print(f"HWDRY {'PASS' if ok else 'FAIL'} {sum(c['ok'] for c in CHECKS)}/{len(CHECKS)} -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
