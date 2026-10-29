#!/usr/bin/env python3
"""PLAN step 6 (CPU): the step-6 queue's env files, written deterministically, and the audits the queue runs before
any launch. Pure: no Isaac, no torch; every knob module is path-loaded from THIS checkout.

    step6_envs.py write                       (re)write CAMP/envs/{smoke_pilot.train,pilot.train,pilot2.train,
                                              smoke_chain.train,tstar.site_eval}.env
    step6_envs.py check                       exit 1 unless the env files on disk are what `write` writes AND every
                                              audit below passes (prints one line per audit, "STEP6_CHECK PASS|FAIL")
    step6_envs.py compose --env-file F --manifest M --scenario S [--level-file L] [--strip K ...]
                                              the env a row's harness configures from (file - strip + level +
                                              the scenario's manifest env block, which the harness writes over the
                                              file); exit 1 when it carries a site_keys.eval_strip_keys() key (the
                                              scenario's own _sitedr report rows excepted), when a *_flat scenario
                                              lacks KRABBY_OMNI_SCAN_ABLATE=flat, or when any other row carries it
    step6_envs.py strip-keys                  site_keys.eval_strip_keys(), space-separated (the queue's TP_STRIP_KEYS)

THE ENV FILES (sources: F19's generated env files, ``2026-10-16_task4_pipeline/F19/envs``):

* ``smoke_pilot.train.env`` -- the PILOT path (PLAN step 7, settled 1). ``p3b.distill.env`` is T*'s training-process
  env exactly as ``run_phases.train`` launched X08 (``KRABBY_OMNI_PHASE=2a``, ``KRABBY_PLANT``, the p3b overlay; the
  F19 orchestrator.log ``env {...}`` line of seed19_X08_p3b has this key set; ``p3b.train.env`` is its preset-expanded
  RECORD, which `check` re-derives), with ``KRABBY_FLAT_TERRAIN_GEOM`` field -> site (``KRABBY_SITE_MIX`` /
  ``KRABBY_SITE_DIFF`` unset = the DEFAULT mix incl. flat + legacy field, d 0:1) and :data:`SITE_TASK` added. Obs layout
  v1 (unset), F19's DR, no site DR, no impact termination (CHARTER: dropped).
* ``smoke_chain.train.env`` -- the CHAIN path (PLAN step 8's site stage). ``p2a.distill.env`` (the 2a base preset of
  F19's p2a stage, its overlay) with GEOM -> site, ``KRABBY_OMNI_OBS_LAYOUT=v2``, :data:`SITE_TASK`, :data:`SITE_DR`
  (DESIGN 6.1 PLAN doses) and ``KRABBY_EDGE_W=0`` (CHARTER 2026-10-28: site stages use ``KRABBY_SITE_EDGE_W``
  INSTEAD of the legacy term; DESIGN 11.2 keeps the legacy term only on the pilot). Trained from scratch.
* ``pilot2.train.env`` -- PILOT-2 (PLAN_rev1 R5, STOP 1b): ``pilot.train.env`` (step 7's pilot, every one of its
  keys) plus exactly :data:`PILOT2_DELTA` -- the B1 corridor geometry, the B2 / B3loc promotion rule and the B4 bottom
  rung -- and nothing else: half-width blank (GB, 1.4 m), no M1 carry-over, no critic group (rec 7: blank in pilot-2),
  no site DR (Q4 a). `check` proves the three keys are the whole difference.
* ``tstar.site_eval.env`` -- the eval env of every T* SITE row: ``p3b.field_hard.env`` minus the keys of the
  field_hard__omni manifest env block (which is how the pipeline composed it from ``p3b.env``); the site rows' own
  manifest block supplies GEOM / MODE / FLAT_FRAC / DIFF / SITE_MIX / SITE_DIFF. It carries no site knob of any kind.

:data:`SITE_TASK` doses. DESIGN documents only ``KRABBY_SITE_EDGE_W=-0.3`` (11.2: the legacy term's per-foot count);
``KRABBY_SITE_CRASH_N`` is frozen at STOP 0 (11.3 item 1; 50 N is the floor of its proposed rule) and the void /
blocker weights have no documented dose: the values below are SMOKE placeholders (plumbing only), to be replaced in
the pilot's env before step 7.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
EXPS = CAMP.parent                                          # crab_hex_omni_task/experiments
OMNI = EXPS.parent                                          # crab_hex_omni_task
TASKS = OMNI.parent                                         # parkour/parkour_tasks/parkour_tasks
REPO = TASKS.parents[2]                                     # this checkout's root
F19E = EXPS / "2026-10-16_task4_pipeline" / "F19" / "envs"
P2MAN = EXPS / "2026-10-07_omni_phase2" / "scenarios_p2.yaml"
SUITEMAN = EXPS / "eval" / "scenarios_omni.yaml"
SITEMAN = CAMP / "manifests" / "scenarios_site.yaml"
SPEC = CAMP / "manifests" / "site_step6.spec.yaml"
ENVD = CAMP / "envs"
GATE_EVAL = OMNI / "config" / "crab_hex"
GEOM = "KRABBY_FLAT_TERRAIN_GEOM"
ABLATE = "KRABBY_OMNI_SCAN_ABLATE"
LAYOUT = "KRABBY_OMNI_OBS_LAYOUT"
LEGACY_EDGE = "KRABBY_EDGE_W"

#: site curriculum / reward knobs of both training smokes (DESIGN 7.1; impact termination OFF, CHARTER)
SITE_TASK = {
    "KRABBY_SITE_PROMOTE": "1",
    "KRABBY_SITE_CRASH_N": "50",        # placeholder: frozen at STOP 0 (DESIGN 11.3 item 1 floor)
    "KRABBY_SITE_VOID_W": "-1.0",       # placeholder: no DESIGN dose
    "KRABBY_SITE_EDGE_W": "-0.3",       # DESIGN 11.2 (the legacy KRABBY_EDGE_W per-foot count)
    "KRABBY_SITE_BLOCKER_W": "-0.5",    # placeholder: no DESIGN dose
    "KRABBY_SITE_SLACK": "1",
}
#: site physics DR at the PLAN doses (DESIGN 6.1); cross-checked against make_site_manifest's _sitedr block
SITE_DR = {
    "KRABBY_SITE_GROUND_COMBINE": "multiply",
    "KRABBY_SITE_FOOT_FRICTION": "0.25:1.25",
    "KRABBY_SITE_FOOT_DYN_RATIO": "0.7:1.0",
    "KRABBY_SITE_FOOT_RESTITUTION": "0:0.5",
    "KRABBY_SITE_ACTION_DELAY": "0:2",
    "KRABBY_SITE_PROP_NOISE": "1.0",
    "KRABBY_SITE_ROD_SCALE": "0.8:1.2",
    "KRABBY_SITE_CAM_SCALE": "0.8:1.2",
}
#: the PILOT's task terms (PLAN step 7; CHARTER 2026-10-29 STOP 0, from the offline replay): void -1.0 (replay PASS),
#: blocker -0.5 with CRASH_N = gate e's frozen 50 N (armed by PLAN step 7 / item 14), the 5 cm edge term NOT armed
#: (replay FAIL 0.10x; T*'s legacy KRABBY_EDGE_W -0.3 stays from the phase preset), impact OFF
PILOT_TASK = {k: v for k, v in SITE_TASK.items() if k != "KRABBY_SITE_EDGE_W"}
#: PILOT-2's declared changes over the pilot (PLAN_rev1 R5): exactly these three keys (`check` proves it)
PILOT2_DELTA = {
    "KRABBY_SITE_SLACK_GEOM": "corridor",     # B1 (GB; the half-width stays blank = 1.4 m)
    "KRABBY_SITE_PROMOTE_RULE": "loc",        # B2 + B3loc
    "KRABBY_SITE_LADDER": "b4",               # B4 bottom rung (terrain geometry, never stripped)
}
#: PLAN_rev1's other new knobs, which pilot-2 must NOT carry (the GA fallback, M1, the critic group: rec 7, Q4 a)
PILOT2_ABSENT = ("KRABBY_SITE_SLACK_HALFW", "KRABBY_MAX_INIT_TERRAIN_LEVEL", "KRABBY_SITE_CRITIC_OBS")
#: PLAN_rev1's four training-only additions to the eval-strip list, after DESIGN §9's 15 (``site_keys``)
STRIP_REV1 = ("KRABBY_SITE_SLACK_GEOM", "KRABBY_SITE_SLACK_HALFW", "KRABBY_SITE_PROMOTE_RULE",
              "KRABBY_MAX_INIT_TERRAIN_LEVEL")
HEADER = "# GENERATED by step6_envs.py write ({what}) -- do not edit by hand; regenerate. Launchers read ^KRABBY_ only.\n"


# ------------------------------------------------------------------------------------------- loading
def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def site_keys():
    return _load(GATE_EVAL / "site_keys.py", "site_teacher_step6_site_keys")


def read_env(path: Path) -> dict:
    """The ^KRABBY_ KEY=VALUE lines of an env file, in file order (what the launchers grep)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("KRABBY_") and "=" in line:
            k, v = line.split("=", 1)
            if k in out:
                raise ValueError(f"{path}: {k} set twice")
            out[k] = v
    return out


def env_text(env: dict, what: str) -> str:
    return HEADER.format(what=what) + "".join(f"{k}={env[k]}\n" for k in sorted(env))


def scenarios(path: Path) -> dict:
    return {s["id"]: s for s in (yaml.safe_load(Path(path).read_text()).get("scenarios") or [])}


# ------------------------------------------------------------------------------------------- the env files
def build_envs() -> dict:
    """{file name: (env dict, text)} of the three env files."""
    out = {}
    pilot = read_env(F19E / "p3b.distill.env")
    assert pilot.get(GEOM) == "field", pilot.get(GEOM)
    pilot[GEOM] = "site"
    clash = sorted(set(pilot) & set(SITE_TASK))
    assert not clash, clash
    pilot.update(SITE_TASK)
    out["smoke_pilot.train.env"] = (pilot, env_text(pilot, "PILOT smoke: F19 p3b.distill.env (T*'s training-process "
                                                           "env) + GEOM site + site task knobs; v1; no site DR"))
    real = read_env(F19E / "p3b.distill.env")
    real[GEOM] = "site"
    real.update(PILOT_TASK)
    out["pilot.train.env"] = (real, env_text(real, "PILOT (PLAN step 7): F19 p3b.distill.env (T*'s training-process env) "
                                                   "+ GEOM site (default mix) + the STOP-0 task doses (void -1.0, "
                                                   "blocker -0.5, crash 50 N, no 5 cm edge term); v1; no site DR"))
    clash = sorted(set(real) & set(PILOT2_DELTA))
    assert not clash, clash
    real2 = {**real, **PILOT2_DELTA}
    out["pilot2.train.env"] = (real2, env_text(real2, "PILOT-2 (PLAN_rev1 R5): pilot.train.env + exactly "
                                                      "KRABBY_SITE_SLACK_GEOM=corridor, KRABBY_SITE_PROMOTE_RULE=loc, "
                                                      "KRABBY_SITE_LADDER=b4; v1; no site DR; no critic group"))
    chain = read_env(F19E / "p2a.distill.env")
    assert chain.get(GEOM) == "field", chain.get(GEOM)
    chain[GEOM] = "site"
    add = {LAYOUT: "v2", **SITE_TASK, **SITE_DR, LEGACY_EDGE: "0"}
    clash = sorted(set(chain) & set(add))
    assert not clash, clash
    chain.update(add)
    out["smoke_chain.train.env"] = (chain, env_text(chain, "CHAIN smoke: F19 p2a.distill.env + GEOM site + layout v2 + "
                                                           "site task knobs + site DR (PLAN doses) + KRABBY_EDGE_W=0"))
    fh = read_env(F19E / "p3b.field_hard.env")
    block = {k: str(v) for k, v in (scenarios(P2MAN)["field_hard__omni"].get("env") or {}).items()}
    ev = {k: v for k, v in fh.items() if k not in block}
    out["tstar.site_eval.env"] = (ev, env_text(ev, "T* site-row eval env: F19 p3b.field_hard.env minus the "
                                                   "field_hard__omni manifest block; the site block supplies terrain"))
    return out


def write() -> int:
    ENVD.mkdir(parents=True, exist_ok=True)
    for name, (_env, text) in build_envs().items():
        p = ENVD / name
        if not p.is_file() or p.read_text() != text:
            p.write_text(text)
        print(f"STEP6_ENVS wrote {p}")
    return 0


# ------------------------------------------------------------------------------------------- compose (one row)
def compose(env_file: Path, manifest: Path, scenario: str, level_file: Path | None, strip) -> tuple[dict, dict]:
    env = read_env(env_file)
    for k in strip or ():
        env.pop(k, None)
    if level_file:
        lv = {k: v for k, v in read_env(level_file).items() if k.startswith("KRABBY_PAYLOAD_")}
        clash = sorted(set(lv) & set(env))
        if clash:
            raise ValueError(f"level keys {clash} already set by {env_file}")
        env.update(lv)
    sc = scenarios(manifest).get(scenario)
    if sc is None:
        raise ValueError(f"scenario {scenario} not in {manifest}")
    block = {k: str(v) for k, v in (sc.get("env") or {}).items()}
    return {**env, **block}, block


def compose_problems(scenario: str, env: dict, block: dict) -> list[str]:
    bad = []
    strip = set(site_keys().eval_strip_keys())
    leaked = sorted(strip & set(env))
    if leaked and not scenario.endswith("_sitedr"):
        bad.append(f"training-only site keys reach the row: {leaked}")
    if scenario.endswith("_flat"):
        if env.get(ABLATE) != "flat":
            bad.append(f"{scenario} is a flat twin but {ABLATE}={env.get(ABLATE)!r}")
    elif ABLATE in env:
        bad.append(f"{scenario} is not a flat twin but carries {ABLATE}={env[ABLATE]!r}")
    if ABLATE in env and ABLATE not in block:
        bad.append(f"{ABLATE} comes from the env file, not the scenario's manifest block")
    return bad


def compose_main(a) -> int:
    env, block = compose(a.env_file, a.manifest, a.scenario, a.level_file, a.strip)
    print(f"# composed env of {a.scenario} ({len(env)} KRABBY keys = env file - strip + level + manifest block "
          f"{sorted(block)})")
    for k in sorted(env):
        print(f"{k}={env[k]}{'   # manifest block' if k in block else ''}")
    bad = compose_problems(a.scenario, env, block)
    site = {k: env[k] for k in sorted(env) if k.startswith("KRABBY_SITE_") or k in (GEOM, ABLATE, LAYOUT)}
    print(f"COMPOSE {'REFUSED' if bad else 'ok'} {a.scenario}: site/terrain/ablate keys {site}"
          + (f" -- {'; '.join(bad)}" if bad else ""))
    return 1 if bad else 0


# ------------------------------------------------------------------------------------------- check
def _knob_modules():
    cc = GATE_EVAL
    ol = _load(cc / "obs_layout.py", "site_teacher_step6_obs_layout")
    sdk = _load(cc / "site_dr_knobs.py", "site_teacher_step6_site_dr_knobs")
    stk = _load(cc / "site_task_knobs.py", "site_teacher_step6_site_task_knobs")
    otk = stk._terrain_knobs()                                   # the module object site_task_knobs itself uses
    ph = _load(cc / "crab_hex_omni_phases.py", "site_teacher_step6_omni_phases")
    return ol, sdk, stk, otk, ph


def _portable(env: dict) -> dict:
    root = str(REPO)
    return {k: (v.replace(root, "$REPO") if isinstance(v, str) else v) for k, v in env.items()}


def expand(env: dict) -> dict:
    """The preset expansion run_phases' child performs at config import (activate_phase: setdefault)."""
    _ol, _sdk, _stk, _otk, ph = _knob_modules()
    e = dict(env)
    ph.activate_phase(e)
    return e


def check() -> int:
    lines, fails = [], 0

    def rep(ok: bool, what: str, info="") -> None:
        nonlocal fails
        fails += 0 if ok else 1
        lines.append(f"  {'PASS' if ok else 'FAIL'} {what}{(': ' + str(info)) if info != '' else ''}")

    built = build_envs()
    for name, (_env, text) in built.items():
        p = ENVD / name
        rep(p.is_file() and p.read_text() == text, f"envs/{name} is what `write` writes")
    ol, sdk, stk, otk, ph = _knob_modules()
    strip = tuple(site_keys().eval_strip_keys())
    rep(len(strip) == 19 and strip[15:] == STRIP_REV1 and (set(SITE_TASK) | set(SITE_DR)) <= set(strip),
        "eval_strip_keys() = DESIGN's 15 site training knobs + PLAN_rev1's 4 and covers every smoke task / DR key",
        len(strip))
    rep("KRABBY_SITE_LADDER" not in strip, "KRABBY_SITE_LADDER (terrain geometry; the U2 rows set it) is not stripped")
    mm = _load(HERE / "make_site_manifest.py", "site_teacher_step6_make_site_manifest")
    rep(mm.DEFAULT_SPEC["sitedr"]["env"] == SITE_DR, "SITE_DR == make_site_manifest's _sitedr block (PLAN doses)")
    # --- the two training smokes: preset expansion vs F19's own records, and the pure parsers
    for name, record, want in (("smoke_pilot.train.env", "p3b.train.env",
                                {GEOM: ("field", "site"), **{k: (None, v) for k, v in SITE_TASK.items()}}),
                               ("pilot.train.env", "p3b.train.env",
                                {GEOM: ("field", "site"), **{k: (None, v) for k, v in PILOT_TASK.items()}}),
                               ("pilot2.train.env", "p3b.train.env",
                                {GEOM: ("field", "site"),
                                 **{k: (None, v) for k, v in {**PILOT_TASK, **PILOT2_DELTA}.items()}}),
                               ("smoke_chain.train.env", "p2a.train.env",
                                {GEOM: ("field", "site"), LAYOUT: (None, "v2"), LEGACY_EDGE: ("-0.3", "0"),
                                 **{k: (None, v) for k, v in {**SITE_TASK, **SITE_DR}.items()}})):
        env = built[name][0]
        ex = _portable(expand(env))
        rec = read_env(F19E / record)
        ex.pop("KRABBY_PLANT", None)                             # the record (gen's train env) carries no plant
        keys = sorted(set(ex) | set(rec))
        diff = {k: (rec.get(k), ex.get(k)) for k in keys if rec.get(k) != ex.get(k)}
        rep(diff == want, f"{name}: preset-expanded env = F19 {record} except exactly the intended keys",
            {k: f"{a} -> {b}" for k, (a, b) in diff.items()} if diff != want else f"{len(diff)} intended changes")
        full = expand(env)
        try:
            task = stk.parse_site_task_knobs(full)
            dr = sdk.parse_site_dr_knobs(full)
            lay = ol.parse_layout(full.get(ol.OBS_LAYOUT_VAR))
            hist = ol.parse_hist_frames(full.get(ol.OBS_HIST_FRAMES_VAR), layout=lay)
            abl = ol.parse_scan_ablate(full.get(ol.SCAN_ABLATE_VAR))
            geom = otk.require_omni_geom(full)
            mix = otk.parse_site_mix(full.get(otk.SITE_MIX_VAR)) or otk.parse_site_mix(otk.DEFAULT_SITE_MIX)
            sdiff = otk.parse_site_diff(full.get(otk.SITE_DIFF_VAR)) or otk.DEFAULT_SITE_DIFF
            ok_parse = True
        except Exception as e:  # noqa: BLE001 -- a refusal is the finding
            ok_parse, task, dr, lay, hist, abl, geom, mix, sdiff = False, repr(e), None, None, None, None, None, None, None
        rep(ok_parse, f"{name}: the pure parsers accept the expanded env (composition refusals included)",
            "" if ok_parse else task)
        if not ok_parse:
            continue
        armed_task = {k: v for k, v in (task or {}).items() if v is not None}
        armed_dr = {k: v for k, v in (dr or {}).items() if v is not None}
        pilot = name.startswith("smoke_pilot") or name.startswith("pilot")
        task_want = PILOT_TASK if name.startswith("pilot") else SITE_TASK
        if name == "pilot2.train.env":                  # KRABBY_SITE_LADDER is a terrain knob, the other two task knobs
            task_want = {**PILOT_TASK, **{k: v for k, v in PILOT2_DELTA.items() if k in stk.SITE_TASK_VARS}}
        rep(geom == "site" and sdiff == (0.0, 1.0) and mix.get("flat", 0) > 0
            and mix.get("field_sparse", 0) + mix.get("field_dense", 0) > 0,
            f"{name}: geometry site, default mix (flat + legacy field) and d 0:1", {"mix": mix, "site_diff": sdiff})
        rep(set(armed_task) == set(task_want) and "KRABBY_SITE_IMPACT" not in armed_task,
            f"{name}: site task knobs armed = {sorted(task_want)}, impact OFF", armed_task)
        rep((not armed_dr) if pilot else set(armed_dr) == set(SITE_DR),
            f"{name}: site DR {'OFF' if pilot else 'armed at the PLAN doses'}", armed_dr or "none")
        rep((lay is None and hist is None) if pilot else (lay == "v2" and hist is None),
            f"{name}: obs layout {'v1 (unset)' if pilot else 'v2'}, history default", {"layout": lay, "hist": hist})
        rep(abl is None, f"{name}: no scan ablation (eval-only knob)")
        rep(str(full.get("KRABBY_RSI_FRAC", "0")).strip() in ("0", "0.0") and not any(k.startswith("KRABBY_RING_")
                                                                                       for k in full),
            f"{name}: RSI off and no KRABBY_RING_* (site applier refusals)")
        rep(not (set(stk.SLACK_REFUSED_WITH) & {k for k, v in full.items() if str(v).strip()}),
            f"{name}: none of the knobs refused with KRABBY_SITE_SLACK is set")
        rep(("KRABBY_PAYLOAD_KG" in full) == pilot, f"{name}: payload DR {'on (T*: 0:180)' if pilot else 'off (p2a)'}",
            full.get("KRABBY_PAYLOAD_KG"))
        ladder = otk.parse_site_ladder(full.get(otk.SITE_LADDER_VAR))
        rep(ladder == ("b4" if name == "pilot2.train.env" else None),
            f"{name}: site ladder {'b4 (B4)' if name == 'pilot2.train.env' else 'blank (today)'}", ladder)
        if name == "pilot2.train.env":
            absent = sorted(k for k in PILOT2_ABSENT if str(full.get(k, "")).strip())
            rep(not absent, f"{name}: no half-width, M1 or critic-group key (all blank in pilot-2)", absent or "none")
            got = {k: task.get(k) for k in (stk.SITE_SLACK_GEOM_VAR, stk.SITE_SLACK_HALFW_VAR,
                                             stk.SITE_PROMOTE_RULE_VAR)}
            rep(got == {stk.SITE_SLACK_GEOM_VAR: "corridor", stk.SITE_SLACK_HALFW_VAR: None,
                        stk.SITE_PROMOTE_RULE_VAR: "loc"},
                f"{name}: corridor geometry (half-width blank = GB 1.4 m) and promotion rule loc parse", got)
    # --- pilot-2 = the pilot + exactly the three declared keys (PLAN_rev1 R5): as built and as on disk
    p1, p2 = built["pilot.train.env"][0], built["pilot2.train.env"][0]
    delta = {k: (p1.get(k), p2.get(k)) for k in sorted(set(p1) | set(p2)) if p1.get(k) != p2.get(k)}
    rep(delta == {k: (None, v) for k, v in PILOT2_DELTA.items()},
        "pilot2.train.env = pilot.train.env + exactly KRABBY_SITE_SLACK_GEOM=corridor, KRABBY_SITE_PROMOTE_RULE=loc, "
        "KRABBY_SITE_LADDER=b4 (no key removed or changed)", {k: f"{a} -> {b}" for k, (a, b) in delta.items()})
    disk = {n: read_env(ENVD / n) for n in ("pilot.train.env", "pilot2.train.env") if (ENVD / n).is_file()}
    if len(disk) == 2:
        d1, d2 = disk["pilot.train.env"], disk["pilot2.train.env"]
        dd = {k: (d1.get(k), d2.get(k)) for k in sorted(set(d1) | set(d2)) if d1.get(k) != d2.get(k)}
        rep(dd == {k: (None, v) for k, v in PILOT2_DELTA.items()},
            "envs/pilot2.train.env vs envs/pilot.train.env on disk: exactly the three keys differ",
            {k: f"{a} -> {b}" for k, (a, b) in dd.items()})
    else:
        rep(False, "envs/pilot.train.env and envs/pilot2.train.env both on disk", sorted(disk))
    # --- the eval env of the site rows
    ev = built["tstar.site_eval.env"][0]
    p3b = read_env(F19E / "p3b.env")
    fh = read_env(F19E / "p3b.field_hard.env")
    block = {k: str(v) for k, v in (scenarios(P2MAN)["field_hard__omni"].get("env") or {}).items()}
    rep({**p3b, **block} == fh, "F19 p3b.field_hard.env == p3b.env + the field_hard__omni manifest block")
    rep(ev == {k: v for k, v in p3b.items() if k != GEOM}, "tstar.site_eval.env == F19 p3b.env minus its GEOM line")
    bad = sorted(k for k in ev if k.startswith("KRABBY_SITE_") or k in strip or k in (ABLATE, LAYOUT))
    rep(not bad, "tstar.site_eval.env carries no site / ablation / layout key", bad or "none")
    for f in ("p3b.field_hard.env", "p3b.field_light.env", "p3b.env"):
        e = read_env(F19E / f)
        bad = sorted(k for k in e if k in strip or k == ABLATE)
        rep(not bad, f"F19 {f} carries no eval-strip / ablation key", bad or "none")
    # --- the manifest
    try:
        spec = yaml.safe_load(SPEC.read_text())
        text = mm.render(spec, SPEC.name)
        rep(SITEMAN.is_file() and SITEMAN.read_text() == text, f"{SITEMAN.name} == make_site_manifest.py --spec "
            f"{SPEC.name} output (byte equal)")
        manifest_audit(rep, spec, strip)
    except Exception as e:  # noqa: BLE001
        rep(False, "manifest audit", repr(e))
    print("\n".join(lines))
    print(f"STEP6_CHECK {'PASS' if fails == 0 else 'FAIL'} ({fails} failing)")
    return 0 if fails == 0 else 1


def expected_ids(spec: dict) -> tuple[list[str], list[str]]:
    mm = sys.modules["site_teacher_step6_make_site_manifest"]
    site = [f"site_{k}__omni" for k in mm.HAZARD_KINDS if k in spec["kinds"]] + [spec["blockers"]["id"]]
    legacy = [lt["id"] for lt in spec["legacy_twins"]]
    return site, legacy


def manifest_audit(rep, spec: dict, strip) -> None:
    mm = sys.modules["site_teacher_step6_make_site_manifest"]
    site, legacy = expected_ids(spec)
    sys.path.insert(0, str(TASKS / "crab_hex_forward_task" / "scripts"))
    from gait_eval import schedule as S  # noqa: PLC0415  (pure: the harness's own manifest loader / validator)

    parsed, _hdr = S.load_manifest(SITEMAN)
    ids = [s.id for s in parsed]
    want = site + [f"{i}_flat" for i in site + legacy]
    rep(ids == want, f"{SITEMAN.name} parses through gait_eval.schedule.load_manifest with exactly the expected "
        f"{len(want)} scenario ids", ids if ids != want else f"{len(site)} site rows + {len(site) + len(legacy)} "
        f"flat twins")
    rep(set(spec["kinds"]) == set(mm.HAZARD_KINDS), "one site row per hazard kind of DESIGN 3.3",
        sorted(set(mm.HAZARD_KINDS) - set(spec["kinds"])) or sorted(spec["kinds"]))
    raw = scenarios(SITEMAN)
    base = scenarios(P2MAN)["field_hard__omni"]
    for sid in site:
        sc = raw[sid]
        kind = sid[len("site_"):-len("__omni")]
        mix = spec["blockers"]["mix"] if sid == spec["blockers"]["id"] else f"{kind}=20"
        env = {k: str(v) for k, v in sc["env"].items()}
        want_env = {"KRABBY_FLAT_TERRAIN_MODE": "light", "KRABBY_FLAT_TERRAIN_FLAT_FRAC": "0.0", GEOM: "site",
                    "KRABBY_SITE_MIX": mix, "KRABBY_SITE_DIFF": "0.6:1", "KRABBY_FLAT_TERRAIN_DIFF": "0.20:1.0"}
        rep(env == want_env and sc["schedule"] == base["schedule"] and sc["episodes"] == 100
            and float(sc["episode_length_s"]) == 80.0 and sc["role"] == "teacher",
            f"{sid}: env block {env['KRABBY_SITE_MIX']} d {env['KRABBY_SITE_DIFF']}, field_hard's schedule, 100 x 80 s")
    for sid in site + legacy:
        t = raw[f"{sid}_flat"]
        src = raw[sid] if sid in raw else scenarios(EXPS.parent / next(lt["manifest"] for lt in spec["legacy_twins"]
                                                                       if lt["id"] == sid))[sid]
        same = {k: v for k, v in t.items() if k not in ("id", "env", "notes")} == \
               {k: v for k, v in src.items() if k not in ("id", "env", "notes")}
        rep(same and {k: str(v) for k, v in t["env"].items()} == {**{k: str(v) for k, v in (src.get("env") or {})
                                                                      .items()}, ABLATE: "flat"},
            f"{sid}_flat = {sid} + {ABLATE}=flat (nothing else differs)")
    leaks = {s.id: sorted(set(strip) & set(s.env_vars)) for s in parsed if set(strip) & set(s.env_vars)}
    rep(not leaks, "no scenario env block carries a training-only site key (no _sitedr rows in the step-6 manifest)",
        leaks or "none")
    rep(all((s.env_vars.get(ABLATE) == "flat") == s.id.endswith("_flat") for s in parsed),
        f"{ABLATE}=flat on exactly the _flat twins")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("write")
    sub.add_parser("check")
    sub.add_parser("strip-keys")
    c = sub.add_parser("compose")
    c.add_argument("--env-file", type=Path, required=True)
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--scenario", required=True)
    c.add_argument("--level-file", type=Path, default=None)
    c.add_argument("--strip", nargs="*", default=[])
    a = ap.parse_args(argv)
    if a.cmd == "write":
        return write()
    if a.cmd == "check":
        return check()
    if a.cmd == "strip-keys":
        print(" ".join(site_keys().eval_strip_keys()))
        return 0
    return compose_main(a)


if __name__ == "__main__":
    sys.exit(main())
