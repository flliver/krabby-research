#!/usr/bin/env python3
"""hw1124 full retrain, PLAN step 4 (the post-T* chain): the CHAIN CONFIG, the run's namespace and the decision rules
(PLAN "Rules", CHARTER D4 / D7 / D9-D11 / D13-D15). CPU only, standard library only (torch only in
:func:`checkpoint_facts`, numpy never): nothing here boots Kit, trains or evaluates.

THE CHAIN CONFIG (``results/<run>/chain_config.json``, written by ``hw_queue.py config``; never hand-edited). Every
reused RSD / RT / P2 script reads it ONLY when the environment variable :data:`CONFIG_VAR` (``HWC_CONFIG``) names it;
unset, they keep their recorded legacy values byte for byte. It holds:

* ``tstar``  -- H19 T* as Task 4's ``pipeline_state.json`` ``tstar`` records it (stage, checkpoint, sha256, iteration,
  max_stable), the ladder tag of its training window, the orchestrator launch line, the train log, the params dir and
  its stage's generated env files (``plan.json``: env, row envs, distill env, trained list);
* ``levels`` -- the payload level files of the run (``plan.json`` levels); ``top_kg`` = T*'s max_stable (D13);
* ``plant``  -- ``A15+B_hw1124`` with its expansion (``crab_hex_phases.PLANT_ENV``), the spawn z and the rated rod
  speeds of its pitch actuators (``crab_hex_dimensions``, read in a subprocess under the plant's env);
* ``pin``    -- the stage-1 build (``pipeline_state.json`` pin: code_sha / eval_sha / lock): the chain stays on it;
* the namespace -- every output root, results dir and env dir of the chain (``omni_plan/hw1124_<run>/...`` in the
  main checkout's outputs, ``results/<run>/...`` and ``envs/<run>/...`` here): no slot, run name or record of a legacy
  campaign is ever written or read as this run's;
* ``names`` / ``iters`` -- the run names (``<run>_TDR_s19`` ...) and iteration counts (20 / 50 in a dry config);
* ``dry`` / ``dry_mode`` -- a dry config (the spec run's ``dry: true``: the FULL post-T* dry, every row set whole) or,
  CHARTER D16, the SHORT post-T* dry (``hw_queue.py config --dry-mode short``): its own chain id ``<run>_sd`` (its own
  namespace, so the real run's slots are never written), the 20-iteration stand-ins (distill 50), ONE row per row
  family in every row launcher (:func:`one_per_family`; rsd_gate, hw_rt, the stand rows), every conditional branch
  forced through INJECT.json, and each reader verdict one row cannot give injected AND recorded
  (:func:`record_injected`: ``results/<chain id>/injected_verdicts.json`` + notify.jsonl);
* ``heads`` -- filled by the queue as the chain produces them (TDR, TCTL, the RT pick / teacher, the student, SN, SH).

THE DECISION RULES (:func:`decide_tstar`, :func:`decide_g1`, :func:`decide_rt_freeze`, :func:`decide_pick`,
:func:`decide_rt_confirm`, :func:`decide_selection`, :func:`decide_student_n`, :func:`decide_stand`,
:func:`decide_budget`): pure functions of the readers' own JSON, each returning ``{"action", "why", ...}``. The queue
writes every decision to ``decisions.json`` plus one ``notify.jsonl`` line (decide-record-notify; the parent copies them
to the CHARTER) and holds on a ``stop``.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
C = HERE.parent                                            # 2026-11-25_hw1124_full_retrain
EXP = C.parent                                             # crab_hex_omni_task/experiments
OMNI = EXP.parent                                          # crab_hex_omni_task
PKG = OMNI.parent                                          # parkour_tasks/parkour_tasks
W = Path(__file__).resolve().parents[7]                    # this worktree's root
MAIN = Path("/home/nickmagus/krabby/krabby-research")      # the main checkout (outputs, logs: data only)
PY = "/home/nickmagus/krabby/isaac_venv/bin/python"
T4 = EXP / "2026-10-16_task4_pipeline"
RSD_CAMP = EXP / "2026-11-07_rod_speed_dr"
RT_CAMP = EXP / "2026-11-10_rough_terrain"
PHASES_PY = PKG / "crab_hex_forward_task" / "config" / "crab_hex" / "crab_hex_phases.py"
DIMS_PY = PKG / "crab_hex_forward_task" / "mdp" / "crab_hex_dimensions.py"

CONFIG_VAR = "HWC_CONFIG"
SCHEMA = "hwc_chain_v1"
PLANT = "A15+B_hw1124"
LEG_GEOMETRY = "hw_2026_11_24"
THRESHOLDS = C / "thresholds_v1_2_hw1124.json"            # the parent creates it (PLAN step 1); never written here
H_MEAS_LINE = 0.733                                        # D6 / D9: the p3a stable-at-L median h_meas line on hw1124

#: the recipe of record's iteration counts (PLAN Shape rows 2-5) and the dry pass's stand-ins (PLAN step 5)
OFFICIAL_ITERS = {"tdr": 3000, "tctl": 3000, "rt": 1010, "distill": 5000, "sn": 4000, "sh": 5000}
DRY_ITERS = {"tdr": 20, "tctl": 20, "rt": 20, "distill": 50, "sn": 20, "sh": 20}
TDR_DR = "0.6:1.35:12000"                                  # KRABBY_DR_ROD_SPEED on TDR (RSD CHARTER 3.1)
SEED, NUM_ENVS, DISTILL_ENVS = 19, 256, 192
#: the RT candidates: +~500 / +~1000 its after TDR on the runner's absolute save grid (ARM.md: c1 / c2 = +509 / +1009)
RT_SAVE_INTERVAL = 100
RT_CAND_OFFSETS = (500, 1000)
#: PLAN Rules: a projected total past this stops (wall-clock hours, stage 1 included)
BUDGET_STOP_H = 90.0
#: wall-clock hours of each queue stage (PLAN Shape rows 2-5 + AUDIT item 14's realistic row costs; the lazy TCTL arm
#: is added only when G1 calls it due): the budget projection = elapsed + every stage from this one to the end
STAGE_H = {
    "tstar_check": 0.0, "envs": 0.0, "rsd_pin": 0.0, "refarm": 2.2, "train_tdr": 1.3, "g1_rows": 3.3, "g1": 0.2,
    "rt_prep": 0.0, "rt_baseline": 1.5, "rt_freeze": 0.0, "rt_train": 0.7, "rt_pool": 0.0, "rt_screen": 1.5,
    "rt_pick": 0.0, "rt_confirm": 4.0, "distill": 15.0, "selection": 4.0, "student_rows": 2.5, "student_read": 0.0,
    "student_watch": 0.4, "stand_preflight": 0.2, "stand_refs": 0.8, "stand_controls": 1.5, "stand_rh_rows": 0.4,
    "stand_rh_table": 0.3, "stand_sn_train": 1.7, "stand_sn_rows": 0.8, "stand_sn_read": 0.1, "stand_sh_train": 2.4,
    "stand_sh_table": 0.3, "stand_sh_rows": 0.8, "stand_sh_read": 0.1, "done": 0.0,
}
TCTL_H = 3.5
#: PLAN step 8's zero-shot control: the omni policy of record (policy/manifest.yaml, baked 2026-11-14), run on this
#: plant beside the new lineage. C1S's .pt is cited, not bundled (the manifest's ``source``, the main checkout's logs).
RECORD = {
    "c1": (OMNI / "policy" / "rt_11_p3b_rough" / "model_29500.pt",
           "6d1f29be8bf4504fd53fd20018dbab38ff60c6ccb32d7bd885f3ab15eaaed3c1"),
    "C1S": (MAIN / "parkour/logs/rsl_rl/crab_hex_omni_student/2026-11-12_15-08-00_RT_ST_s19/model_34499.pt",
            "6b48ef33d26b9523c764f48c664897d756838bb1ca70424492f8f7bdf54236a1"),
    "SH_RT": (OMNI / "policy" / "rt_stand_net" / "model_5000.pt",
              "6f8b558e1eda9d9e795104ff79101ebfd0a1e133ac05ad7868d994bfbd3b4e4c"),
}


def record_net(key: str) -> tuple[Path, str]:
    """(checkpoint, sha256) of one policy-of-record net, its bytes checked against the manifest's sha256."""
    ck, sha = RECORD[key]
    if not ck.is_file() or sha256_file(ck) != sha:
        raise ChainError(f"record net {key}: {ck} missing or not sha {sha[:8]}")
    return ck, sha


#: RT HALT_R: the R tracking lines the record overruled (track_err, yaw; CHARTER post-audit edit) -- accepted
RT_HALT_R_ACCEPT = (re.compile(r"^track_err (fwd|side|back|diag) suite es\d+$"),
                    re.compile(r"^yaw_progress turn suite es\d+$"))


class ChainError(Exception):
    pass


# ============================================================================== small io
def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def read_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else default


def write_json_atomic(p, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=False, default=str) + "\n")
    os.replace(tmp, p)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml(p):
    import yaml  # noqa: PLC0415  (the venv's; CPU)

    return yaml.safe_load(Path(p).read_text())


# ============================================================================== the config (read side)
_CACHE: dict = {}


def config_path() -> Path | None:
    v = os.environ.get(CONFIG_VAR, "").strip()
    return Path(v) if v else None


def load_config(path=None, *, required: bool = False) -> dict | None:
    """The chain config named by ``path`` or ``$HWC_CONFIG`` (None when neither is given: the legacy path)."""
    p = Path(path) if path else config_path()
    if p is None:
        if required:
            raise ChainError(f"${CONFIG_VAR} is not set")
        return None
    if not p.is_absolute():
        raise ChainError(f"${CONFIG_VAR}={p}: must be absolute")
    doc = read_json(p)
    if doc is None:
        raise ChainError(f"${CONFIG_VAR}={p}: no such file")
    if doc.get("schema") != SCHEMA:
        raise ChainError(f"{p}: schema {doc.get('schema')!r} (want {SCHEMA})")
    for k in ("run", "plant", "tstar", "levels", "top_kg", "rod_rated", "thresholds", "out", "results", "envs",
              "names", "iters", "pin"):
        if k not in doc:
            raise ChainError(f"{p}: no {k!r}")
    if doc["plant"] != PLANT:
        raise ChainError(f"{p}: plant {doc['plant']!r} (this chain runs {PLANT})")
    return doc


#: the RT stage's 0-kg suite row prefix per teacher kind (RT6 = TDR's own rows, RTA = an RT candidate's)
SUITE_PREFIX = {"tdr": "RT6", "rt": "RTA"}


def suite_slots(cfg: dict, sha: str, prefix: str) -> dict:
    """A teacher's 0-kg suite rows of the RT stage (es1, es2): the walker spec / body-height inputs of the stands."""
    lr = Path(cfg["out"]["rt"]) / "lr"
    return {str(es): str(lr / f"{prefix}_{sha[:8]}_R_suite" / "suite__omni" / f"seed{es:03d}") for es in (1, 2)}


def set_head(cfg_path, role: str, head: dict) -> dict:
    """Record a head the chain produced (``heads[role]``) -- atomic; a head is never rebound to another sha."""
    p = Path(cfg_path)
    doc = read_json(p)
    have = (doc.get("heads") or {}).get(role)
    if have and have.get("sha256") != head.get("sha256"):
        raise ChainError(f"head {role} is bound to {str(have.get('sha256'))[:12]}; refusing {str(head.get('sha256'))[:12]}")
    doc.setdefault("heads", {})[role] = dict(head, recorded_at=now())
    write_json_atomic(p, doc)
    return doc


# ============================================================================== plant facts
def phases_module():
    import importlib.util  # noqa: PLC0415

    name = "_hwc_crab_hex_phases"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(PHASES_PY))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def plant_env(plant: str) -> dict:
    """``KRABBY_PLANT`` + its expansion (USD path, ``PLANT_ENV``), as ``activate_phase`` writes it."""
    ph = phases_module()
    env = {"KRABBY_PLANT": plant}
    usd = ph.plant_usd_path(plant)
    if usd:
        env["KRABBY_HEX_USD_PATH"] = usd
    env.update(ph.PLANT_ENV.get(plant, {}))
    return env


_RATED_SNIPPET = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("_hwc_dims", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print(json.dumps({"hip": m.HIP_ACTUATOR["speed_loaded_m_s"], "knee": m.KNEE_ACTUATOR["speed_loaded_m_s"],
                  "leg": m.LEG_GEOMETRY_NAME, "hip_actuator": m.HIP_ACTUATOR_NAME}))
"""


def rod_rated(plant: str | None, py: str | None = None) -> tuple[float, float]:
    """(hip, knee) loaded rod speed of a plant's pitch actuators: ``crab_hex_dimensions`` imported in a clean
    subprocess under the plant's env (``None`` = the default plant: no KRABBY_* at all)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("KRABBY_")}
    if plant:
        env.update(plant_env(plant))
    r = subprocess.run([py or sys.executable, "-I", "-B", "-c", _RATED_SNIPPET, str(DIMS_PY)], env=env,
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise ChainError(f"crab_hex_dimensions under plant {plant!r}: rc {r.returncode} {r.stderr[-400:]}")
    d = json.loads(r.stdout.strip().splitlines()[-1])
    return float(d["hip"]), float(d["knee"])


def spawn_z(plant: str) -> float:
    return float(phases_module().PLANT_ENV.get(plant, {}).get("KRABBY_HEX_SPAWN_Z", "1.085"))


def checkpoint_facts(path) -> dict:
    """iter / alg_state counter + learning_rate of a checkpoint (CPU torch.load), as rsd_launch.checkpoint_facts."""
    import torch  # noqa: PLC0415

    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    st = ck.get("alg_state") if isinstance(ck, dict) else None
    return {"iter": ck.get("iter") if isinstance(ck, dict) else None,
            "counter": (st or {}).get("counter") if isinstance(st, dict) else None,
            "learning_rate": (st or {}).get("learning_rate") if isinstance(st, dict) else None}


# ============================================================================== the config (build side)
TAG_RE = re.compile(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_(.+)$")


def tag_of(run_dir) -> str:
    m = TAG_RE.match(Path(run_dir).name)
    if not m:
        raise ChainError(f"T* run dir {run_dir} is not <timestamp>_<tag>")
    return m.group(1)


def orchestrator_line(log: Path, tag: str) -> int:
    """1-based line number of the LAST launch line of ``tag`` in a ladder's orchestrator.log (rsd_train PF4's line)."""
    hit = None
    for i, ln in enumerate(Path(log).read_text(errors="replace").split("\n"), 1):
        if f"] {tag}: " in ln and " | env " in ln:
            hit = i
    if hit is None:
        raise ChainError(f"{log}: no launch line of {tag}")
    return hit


def namespace(run: str) -> dict:
    """Every root of the chain (outputs in the main checkout, results / envs in this campaign dir)."""
    out = MAIN / "parkour" / "outputs" / "omni_plan" / f"hw1124_{run}"
    res = C / "results" / run
    env = C / "envs" / run
    return {"out": {"root": str(out), "rsd": str(out / "rsd"), "rt": str(out / "rt"), "p2": str(out / "p2"),
                    "stand": str(out / "stand"), "queue": str(out / "queue")},
            "results": {"root": str(res), "rsd": str(res / "rsd"), "rt": str(res / "rt"), "p2": str(res / "p2"),
                        "stand": str(res / "stand")},
            "envs": {"root": str(env), "rsd": str(env / "rsd"), "rt": str(env / "rt"), "p2": str(env / "p2")}}


def run_names(run: str) -> dict:
    """Run names of the chain (distinct from every legacy name: rsd_train / rt_train / distill.sh refuse a taken one)."""
    return {"tdr": f"{run}_TDR_s19", "tctl": f"{run}_TCTL_s19", "rt": f"{run}_RT_s19", "st": f"{run}_ST_s19",
            "st_tdr": f"{run}_STT_s19"}


def build_config(spec_path, run: str, *, pipeline_dir=None, gait_eval_root=None, facts: dict | None = None,
                 rated: tuple | None = None, dry_mode: str | None = None) -> dict:
    """The chain config of ``run`` from its Task 4 run dir (``pipeline_state.json`` tstar + pin, ``plan.json``).
    ``pipeline_dir`` overrides the run dir (the legacy fixture: F19's logs live in the main checkout); ``facts`` /
    ``rated`` skip the torch load / the dimensions subprocess (CPU tests). ``dry_mode`` ``short`` (CHARTER D16): the
    short post-T* dry on ``run``'s own T* under the chain id ``<run>_sd`` (``full`` = the spec run's own dry flag)."""
    if dry_mode not in (None, "full", "short"):
        raise ChainError(f"dry_mode {dry_mode!r}: want full or short")
    spec_path = Path(spec_path).resolve()
    spec = load_yaml(spec_path)
    r = (spec.get("runs") or {}).get(run)
    if r is None:
        raise ChainError(f"{spec_path}: no run {run!r}")
    rd = Path(pipeline_dir) if pipeline_dir else spec_path.parent / r["dir"]
    st = read_json(rd / "pipeline_state.json")
    plan = read_json(rd / "plan.json")
    if st is None or plan is None:
        raise ChainError(f"{rd}: no pipeline_state.json / plan.json (stage 1 has not run)")
    ts = st.get("tstar") or {}
    for k in ("stage", "ckpt", "sha256", "iteration", "max_stable", "run_dir"):
        if ts.get(k) is None:
            raise ChainError(f"{rd}/pipeline_state.json tstar has no {k!r} (T* not chosen yet)")
    sid = ts["stage"]
    pe = plan["stages"][sid]
    tag = tag_of(ts["run_dir"])
    orch = rd / "orchestrator.log"
    facts = facts if facts is not None else checkpoint_facts(ts["ckpt"])
    plant = spec.get("plant")
    if gait_eval_root:
        ge = Path(gait_eval_root)
    else:                                    # the driver's eval stamps: this worktree's logs (a worktree run), else main's
        cands = [root / "parkour/logs/rsl_rl/gait_eval/omni_phases" / run for root in (W, MAIN)]
        ge = next((c for c in cands if c.is_dir()), cands[0])
    dry = bool(r.get("dry"))
    if dry_mode == "full" and not dry:
        raise ChainError(f"{run}: the full post-T* dry is the spec's dry run (dry: true); {run} is not one -- "
                         "use --dry-mode short for a dry pass on an official run's T*")
    short = dry_mode == "short"
    cid = f"{run}{SHORT_SUFFIX}" if short else run
    cfg = {
        "schema": SCHEMA, "run": cid, "dry": dry or short, "built_at": now(), "spec": str(spec_path),
        "spec_sha256": sha256_file(spec_path), "pipeline_dir": str(rd), "plant": plant,
        "plant_env": plant_env(plant) if plant else {}, "leg_geometry": LEG_GEOMETRY, "spawn_z": spawn_z(plant),
        "rod_rated": list(rated if rated is not None else rod_rated(plant, PY if Path(PY).exists() else None)),
        "thresholds": str(THRESHOLDS), "h_meas_line": H_MEAS_LINE,
        "pin": {k: (st.get("pin") or {}).get(k) for k in ("code_sha", "eval_sha", "lock_sha256")},
        "tstar": {"stage": sid, "ckpt": ts["ckpt"], "sha256": ts["sha256"], "iteration": int(ts["iteration"]),
                  "max_stable": int(ts["max_stable"]), "run_dir": ts["run_dir"], "tag": tag,
                  "counter": facts.get("counter"), "learning_rate": facts.get("learning_rate"),
                  "orch_log": str(orch), "orch_line": orchestrator_line(orch, tag) if orch.is_file() else None,
                  "train_log": str(rd / "logs" / f"{tag}_train.log"), "params": str(Path(ts["run_dir"]) / "params"),
                  "env": str(rd / pe["env"]), "distill_env": str(rd / pe["distill_env"]),
                  "train_env": str(rd / pe["train_env"]),
                  "row_env": {k: str(rd / v) for k, v in sorted(pe["row_env"].items())},
                  "trained": list(pe["trained"]), "trained_csv": pe["trained_csv"],
                  "driver_suite_root": str(ge / tag / "suite__omni" / "seed001")},
        "levels": {str(k): str(rd / v) for k, v in sorted(plan["levels"].items(), key=lambda kv: int(kv[0]))},
        "top_kg": int(ts["max_stable"]),
        **namespace(cid),
        "names": run_names(cid),
        "iters": dict(DRY_ITERS if (dry or short) else OFFICIAL_ITERS),
        "seed": SEED, "num_envs": NUM_ENVS, "distill_envs": DISTILL_ENVS, "tdr_dr": TDR_DR,
        "heads": {},
        **({"dry_mode": "short", "source_run": run, "short_dry_rule": SHORT_DRY_RULE} if short else {}),
    }
    if str(cfg["top_kg"]) not in cfg["levels"] and cfg["top_kg"] != 0:
        raise ChainError(f"T* max_stable {cfg['top_kg']} kg has no level file in {rd}/plan.json")
    return cfg


def write_config(cfg: dict, path=None) -> Path:
    p = Path(path or Path(cfg["results"]["root"]) / "chain_config.json")
    have = read_json(p)
    if have is not None:
        keep = {"heads"}
        a = {k: v for k, v in have.items() if k not in keep | {"built_at"}}
        b = {k: v for k, v in cfg.items() if k not in keep | {"built_at"}}
        if a != b:
            raise ChainError(f"{p} exists and differs (a chain config is written once; a new run id is a new chain)")
        return p
    write_json_atomic(p, cfg)
    return p


# ============================================================================== the short post-T* dry (CHARTER D16)
SHORT_SUFFIX = "_sd"
SHORT_DRY_RULE = (
    "CHARTER D16 (Nick 2026-11-26): the short post-T* dry -- 20-iteration stand-ins (distill 50); ONE row per row "
    "family in every row launcher (the first of each family in launch order; rsd_gate: per (role, kind, family) with "
    "a selection level row its own family, the nominal L090 es1 cell-seed kept first; hw_rt: per (policy, family); "
    "the stand rows: per row family); every conditional branch forced through INJECT.json; a reader verdict one row "
    "cannot give is INJECTED and RECORDED (injected_verdicts.json + notify.jsonl), never read as a real verdict")
#: a reader outcome that is not a verdict (one row per family cannot give one; the short dry injects these)
NOT_A_VERDICT = (None, "missing", "INCOMPLETE", "INVALID", "PENDING", "PENDING-ES3", "NO_GATE_READ")
#: what the short dry injects per reader when the real read gives no verdict (the branches stay INJECT.json's)
SHORT_INJECT = {"G1": "PASS", "RT freeze": "proceed", "RT pick": "first candidate", "RT confirm": "ACCEPT",
                "selection": "SELECTED", "student N": "PASS"}
INJECTED_FILE = "injected_verdicts.json"


def dry_mode(cfg: dict | None) -> str | None:
    """``short`` (CHARTER D16), ``full`` (the spec's dry run: every row set whole) or None (an official config)."""
    if not cfg or cfg.get("dry") is not True:
        return None
    return "short" if cfg.get("dry_mode") == "short" else "full"


def short_dry(cfg: dict | None) -> bool:
    return dry_mode(cfg) == "short"


def not_a_verdict(v) -> bool:
    return v in NOT_A_VERDICT


def one_per_family(items, key, prefer=None) -> list:
    """D16: the first item of each family (``key(item)``), in their original order; ``prefer(item)`` true = taken
    before every other item of its family (the kept set is chosen preferred-first, the order kept as given)."""
    items = list(items)
    order = ([i for i, x in enumerate(items) if prefer(x)] + [i for i, x in enumerate(items) if not prefer(x)]
             if prefer is not None else list(range(len(items))))
    seen, keep = set(), set()
    for i in order:
        k = key(items[i])
        if k not in seen:
            seen.add(k)
            keep.add(i)
    return [x for i, x in enumerate(items) if i in keep]


def record_injected(cfg: dict, reader: str, *, real, injected, why: str, file=None, extra: dict | None = None) -> dict:
    """Record one injected reader verdict (short dry only; an official or full-dry config refuses): appended to
    ``results/<run>/injected_verdicts.json`` and one ``notify.jsonl`` line. hw_dry_check's check D accepts an
    injected verdict only through this record."""
    if not short_dry(cfg):
        raise ChainError(f"record_injected({reader}): only the short post-T* dry injects reader verdicts")
    res = Path(cfg["results"]["root"])
    p = res / INJECTED_FILE
    doc = read_json(p, {"run": cfg["run"], "rule": SHORT_DRY_RULE, "entries": []})
    ent = {"n": len(doc["entries"]) + 1, "at": now(), "reader": reader, "file": None if file is None else str(file),
           "real_verdict": real, "injected_verdict": injected, "why": why, "by": "short post-T* dry (CHARTER D16)",
           **(extra or {})}
    doc["entries"].append(ent)
    write_json_atomic(p, doc)
    line = {"at": ent["at"], "run": cfg["run"], "stage": f"inject:{reader}", "action": "injected",
            "text": f"HWC {cfg['run']} INJECTED {reader}: {real!r} -> {injected!r} ({why})"}
    with open(res / "notify.jsonl", "a") as fh:
        fh.write(json.dumps(line) + "\n")
    return ent


def injected_entries(cfg: dict, reader: str | None = None) -> list:
    ents = (read_json(Path(cfg["results"]["root"]) / INJECTED_FILE, {}) or {}).get("entries") or []
    return [e for e in ents if reader is None or e.get("reader") == reader]


# ============================================================================== derived facts
def nominal_cells(cfg: dict | None) -> dict:
    """The G1 nominal cells (D13): L000, L090 and the TOP cell = T*'s own max_stable level, which carries the shared
    capability-limit rule (legacy: L135 = F19 T*'s ceiling). ``top`` 90 makes L090 the top cell."""
    top = 135 if cfg is None else int(cfg["top_kg"])
    bases = ["L000", "L090"] + ([f"L{top:03d}"] if top != 90 else [])
    return {"bases": bases, "top_base": f"L{top:03d}", "top_kg": top}


def final_iteration(it0: int, iters: int) -> int:
    """The runner's last saved iteration of a resume of ``it0`` for ``iters`` (rt_machinery.final_iteration)."""
    return int(it0) + int(iters) - 1


def rt_candidates(tdr_iter: int, iters: int, saved=None, interval: int = RT_SAVE_INTERVAL,
                  offsets=RT_CAND_OFFSETS) -> list[dict]:
    """The RT pool (the seed-19 half of the record's short-arm pool): the first save point at or after TDR +
    offset on the runner's absolute grid (TDR model_28991 -> 29500 / 30000 = +509 / +1009; a TDR ending on another
    offset gives +508 / +1008 ...), capped at the run's final save. ``saved`` (the run's real model_*.pt iterations):
    a target with no file maps to the nearest saved one after TDR (the dry pass: 20 its -> one or two saves)."""
    final = final_iteration(tdr_iter, iters)
    out, seen = [], set()
    for k, off in enumerate(offsets, 1):
        t = int(tdr_iter) + int(off)
        it = min(((t + interval - 1) // interval) * interval, final)
        if saved is not None:
            after = sorted(i for i in saved if i > tdr_iter)
            if not after:
                continue
            if it not in after:
                it = min(after, key=lambda x: (abs(x - it), x))
        if it in seen:
            continue
        seen.add(it)
        out.append({"id": f"c{k}", "iter": it, "its_after_tdr": it - int(tdr_iter), "seed": SEED,
                    "updates": it - int(tdr_iter) + 1})
    return out


# ============================================================================== decisions (PLAN Rules)
def _d(action: str, why: str, **kw) -> dict:
    return {"action": action, "why": why, **kw}


def decide_tstar(cfg: dict) -> dict:
    """D13: T* stable below 90 kg (or none) stops before TDR is trained."""
    ms = cfg["tstar"].get("max_stable")
    if ms is None:
        return _d("stop", "T* has no eligible head (PLAN Rules: stop and ask)")
    if int(ms) < 90:
        return _d("stop", f"T* max_stable {ms} kg < 90 kg (D13: stop and ask before training TDR)")
    return _d("proceed", f"T* {cfg['tstar']['stage']} max_stable {ms} kg: G1's top nominal cell is L{int(ms):03d} (D13)")


def g1_parts(g1: dict) -> dict:
    """The N and R parts of an RSD G1 read (rsd_lib.g1_read)."""
    n_cells = {k: v.get("status") for k, v in (g1.get("N") or {}).items()}
    n_pool = {k: bool((v or {}).get("pass")) for k, v in (g1.get("N_pooled") or {}).items()}
    r = (g1.get("R") or {}).get("verdict")
    return {"n_cells": n_cells, "n_pooled": n_pool, "r": r,
            "n_ok": bool(n_cells) and all(s == "pass" for s in n_cells.values()) and bool(n_pool)
            and all(n_pool.values()),
            "r_ok": r == "PASS"}


def decide_g1(g1: dict, *, tctl_ran: bool, es3_left: int | None = None) -> dict:
    """PLAN Rules on rsd_lib.g1_read's verdict. ``feed_rt`` (TDR feeds RT; ``disclose`` when G1 is not PASS),
    ``tctl_due`` (D7: the lazy TCTL arm), ``es3_due`` (run the pending near-line es3 cell-seeds), ``rows`` (re-run
    the missing rows once), ``stop`` (N or R fails, EXTEND, an unresolved read)."""
    v = g1.get("verdict")
    p = g1_parts(g1)
    if v == "PASS":
        return _d("feed_rt", "G1 PASS", disclose=False, verdict=v, parts=p)
    if v == "TCTL-DUE" or (g1.get("tctl_due") and not tctl_ran):
        return _d("tctl_due", "G1 calls the lazy TCTL control due (D7)", verdict=v, parts=p)
    if v == "PENDING-ES3":
        return _d("es3_due", f"near-line cells need es3: {g1.get('es3_due')}", cells=list(g1.get("es3_due") or []),
                  verdict=v, parts=p)
    if v == "INCOMPLETE":
        return _d("rows", f"G1 INCOMPLETE: {(g1.get('missing') or [])[:6]}", verdict=v, parts=p)
    if v == "EXTEND":
        return _d("stop", "G1 EXTEND (outside the budget: PLAN Rules stop and ask)", verdict=v, parts=p)
    if v == "FAIL-REGRESSION" or not p["n_ok"] or not p["r_ok"]:
        return _d("stop", f"G1 {v}: N ok {p['n_ok']}, R {p['r']} (a G1 N or R failure: stop and ask)", verdict=v,
                  parts=p)
    return _d("feed_rt", f"G1 {v} with N and R passing: TDR still feeds RT, verdict disclosed (PLAN Rules)",
              disclose=True, verdict=v, parts=p)


def decide_rt_freeze(thr: dict) -> dict:
    """make_thresholds.py's decision (STOP-0) + D10 (slopes and ledge_down gated, at whatever band)."""
    dec = thr.get("decision")
    if dec != "proceed":
        return _d("stop", f"RT STOP-0: thresholds decision {dec!r} ({thr.get('n_gated')} gated kinds: "
                          f"{thr.get('gated')}) -- stop and ask", decision=dec)
    kinds = thr.get("kinds") or {}
    bad = [k for k in ("slopes", "ledge_down") if (kinds.get(k) or {}).get("status") != "gated"]
    if bad:
        return _d("stop", f"D10: {bad} not gated by the re-freeze (status "
                          f"{[(k, (kinds.get(k) or {}).get('status')) for k in bad]}) -- stop and ask", decision=dec)
    bands = {k: kinds[k]["gate_band"] for k in ("slopes", "ledge_down")}
    return _d("proceed", f"RT re-freeze: gated {thr.get('gated')}, screening bands {bands} (D10)", bands=bands,
              gated=list(thr.get("gated") or []), solved=list(thr.get("solved") or []))


def decide_pick(sel: dict) -> dict:
    """short_arm/select.py's pick on this run's pool: Q empty -> the TDR fallback (D14), never a refusal."""
    pk = sel.get("pick") or {}
    if pk.get("refuse") or not pk.get("winner"):
        return _d("fallback_tdr", f"D14: empty pick pool ({pk.get('refuse') or 'no winner'}) -> TDR is the teacher "
                                  "for the student and stands (disclosed)")
    w = pk["winner"]
    return _d("confirm", f"pick {w['id']} ({w.get('its_after_tdr')} its after TDR) tier {pk.get('tier')}"
                         + (f"; {pk['flag']}" if pk.get("flag") else ""), winner=w, tier=pk.get("tier"),
              flag=pk.get("flag"))


def rt_r_fail_lines(gates: dict) -> dict:
    """Every failing R line of a readout.gates() result, by part."""
    R = gates.get("R") or {}
    comp = [k for k, v in (R.get("completion") or {}).items() if v.get("status") != "OK" or not v.get("pass")]
    solved = [k for k, v in (R.get("solved") or {}).items() if v.get("status") != "OK" or not v.get("pass")]
    trk = R.get("tracking") or {}
    tfails = list(trk.get("fails") or []) if trk.get("status") in ("PASS", "FAIL") else [f"tracking {trk.get('status')}"]
    return {"completion": comp, "solved": solved, "tracking": tfails}


def decide_rt_confirm(gates: dict) -> dict:
    """readout.gates() on the fresh confirm rows (es5-8): ACCEPT -> the pick teaches; NOT_ACCEPTED (G FAIL) -> the
    TDR fallback (D11); HALT_R -> accepted only when every failing R line is a track_err / yaw_progress tracking
    line (the record's overrule), else stop; INVALID / INCOMPLETE -> re-run the rows once."""
    v = (gates.get("verdict") or {}).get("verdict")
    if v == "ACCEPT":
        return _d("pick", "RT G and R pass on the fresh rows: the pick is the teacher")
    if v == "NOT_ACCEPTED":
        return _d("fallback_tdr", f"RT G FAIL on the fresh rows (G {(gates.get('G') or {}).get('status')}): D11 -> TDR "
                                  "is the teacher for the student and stands (disclosed)")
    if v == "HALT_R":
        f = rt_r_fail_lines(gates)
        other = f["completion"] + f["solved"] + [x for x in f["tracking"]
                                                  if not any(rx.match(x) for rx in RT_HALT_R_ACCEPT)]
        if other:
            return _d("stop", f"RT HALT_R on lines beyond track_err / yaw: {other[:8]} (stop and ask)", fails=f)
        return _d("pick", f"RT HALT_R on the record's overruled tracking lines only {f['tracking']}: accepted, "
                          "disclosed (PLAN Rules)", disclose=True, fails=f)
    if v in ("INVALID", "INCOMPLETE"):
        return _d("rows", f"RT confirm read {v}: {(gates.get('verdict') or {}).get('action')}")
    return _d("stop", f"RT confirm verdict {v!r} (unknown: stop and ask)")


def decide_selection(sel: dict) -> dict:
    """p2_select's decide verdict: SELECTED -> continue; NEXT -> run the next block; INCOMPLETE -> rows; HALT / STOP
    -> stop and ask (PLAN Rules: a student selection HALT)."""
    v = sel.get("verdict")
    if v == "SELECTED":
        return _d("continue", f"student pick {(sel.get('pick') or {}).get('cand')}", pick=sel.get("pick"))
    if v == "NEXT":
        return _d("next_block", f"next full block {(sel.get('next') or {}).get('cand')}")
    if v == "INCOMPLETE":
        return _d("rows", f"selection rows missing ({sel.get('stage_due')})")
    return _d("stop", f"student selection {v}: {sel.get('why')} (stop and ask)")


def decide_student_n(n: dict) -> dict:
    """The student N read (P2's rows vs the teacher): PASS continues; FAIL is a capability HALT on a training stage,
    resolved by accept-chance (recorded, cause undetermined; PLAN Rules); INCOMPLETE / INVALID re-runs the rows."""
    v = n.get("verdict")
    if v == "PASS":
        return _d("continue", "student N PASS")
    if v == "FAIL":
        return _d("accept_chance", f"student N FAIL {n.get('fails')}: accept-chance, cause undetermined (chance, "
                                   "plant or recipe; one seed)", disclose=True)
    if v == "RELAUNCH-DUE":
        return _d("relaunch", f"student N inside P2's one-sided relaunch window on {n.get('relaunch_due')}: relaunch "
                              "both sides once and decide pooled")
    return _d("rows", f"student N {v}")


def decide_stand(step_rc: int, note: str) -> dict:
    """A p2_stand step's outcome: rc 0 -> continue; rc 4 on a gate HALT the re-anchor rules did not cover -> a
    capability HALT on SN / SH, accept-chance (PLAN Rules), recorded; rc 4 on a guard / premise -> stop; else infra."""
    if step_rc == 0:
        return _d("continue", note)
    if step_rc == 4 and "gate HALT" in note:
        return _d("accept_chance", f"{note} -> accept-chance after the re-anchor rules (PLAN Rules; cause undetermined)",
                  disclose=True)
    if step_rc == 4:
        return _d("stop", f"stand step stopped: {note}")
    return _d("stop", f"stand step infrastructure failure rc {step_rc}: {note} (fix, then retry)")


def remaining_h(stage: str, order: list | None = None) -> float:
    """The stage-hour table from ``stage`` (included) to the end of ``order`` (default: the table's own order)."""
    order = list(order or STAGE_H)
    if stage not in order:
        return sum(STAGE_H.values())
    return sum(STAGE_H.get(s, 0.0) for s in order[order.index(stage):])


def decide_budget(elapsed_h: float, stage: str, extra_h: float = 0.0, order: list | None = None) -> dict:
    """PLAN Rules: a projected total (elapsed wall-clock since stage 1 started + every stage from ``stage`` to the end)
    past 90 h stops."""
    proj = float(elapsed_h) + remaining_h(stage, order) + float(extra_h)
    if proj > BUDGET_STOP_H:
        return _d("stop", f"projected total {proj:.1f} h > {BUDGET_STOP_H:g} h (PLAN Rules: stop and ask)",
                  projected_h=proj)
    return _d("proceed", f"projected total {proj:.1f} h", projected_h=proj)


# ============================================================================== decide-record-notify
def record(cfg: dict, stage: str, decision: dict, *, inputs: dict | None = None) -> dict:
    """Append a decision to ``results/<run>/decisions.json`` and one line to ``notify.jsonl`` (the parent copies both
    into the CHARTER: D4 decide-record-notify)."""
    res = Path(cfg["results"]["root"])
    p = res / "decisions.json"
    doc = read_json(p, {"run": cfg["run"], "decisions": []})
    ent = {"n": len(doc["decisions"]) + 1, "at": now(), "stage": stage, "by": "queue (decide-record-notify, CHARTER D4)",
           **decision, "inputs": inputs or {}}
    doc["decisions"].append(ent)
    write_json_atomic(p, doc)
    line = {"at": ent["at"], "run": cfg["run"], "stage": stage, "action": decision.get("action"),
            "text": f"HWC {cfg['run']} {stage}: {decision.get('action')} -- {decision.get('why')}"}
    with open(res / "notify.jsonl", "a") as fh:
        fh.write(json.dumps(line) + "\n")
    return ent
