#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""The REALIZED-PLANT stamp (hw1124 retrain, PLAN step 2): what plant a process actually ran on, read AFTER plant
activation, and the readers' check of it against the plant a spec asks for. Isaac-free, standard library only (loadable by
path from ``train.py``, the eval harness, the DAgger trainers and every TP reader; no ``tp_lib``, no numpy).

THE STAMP (one schema, written by every launched process into the run metadata it already writes)::

    {"plant": KRABBY_PLANT, "usd_path": KRABBY_HEX_USD_PATH, "leg_geometry": KRABBY_LEG_GEOMETRY,
     "hip_actuator": KRABBY_HIP_ACTUATOR, "spawn_z": KRABBY_HEX_SPAWN_Z,
     "import_roots": {"parkour_tasks": <dir>, "parkour_isaaclab": <dir>, "scripts": <dir>}}

Values are the process environment's own strings (``None`` when unset); ``import_roots`` are the resolved package
directories the process imported (for a namespace package such as ``scripts``, the portion its loaded submodules
came from: :func:`namespace_portion`). A process with any ``KRABBY_DR_SLOP*`` knob armed (leg-slop campaign, 2026-11-30)
also carries ``"slop": {variable: value}`` (those knobs plus ``KRABBY_DR_MASS``; :func:`slop_record`); a rigid
process's stamp has no ``slop`` key, so it is unchanged. Likewise a process with the hip pin draws armed (P6a2,
``KRABBY_DR_HIP_PINS``) carries ``"hip_pins": {variable: value, "<variable>:half_widths": {...}}``
(:func:`hip_pins_record`; the draws themselves follow from the half-widths and the env seed); without it the stamp has no ``hip_pins`` key. Written as
``run_meta["realized_plant"]`` (the eval harness) or ``params/realized_plant.json`` = ``{"realized_plant": <stamp>}``
(``train.py``; :func:`write_json`).

THE CHECK (:func:`plant_problems`): a stamp's recorded plant -- ``run_meta.realized_plant`` when present, else the older
stamp's ``env_vars`` + spawned ``usd_path`` -- against a spec plant name. A missing plant reads as the DEFAULT plant
(``A15+B``), so a launch that dropped the plant variable is a mismatch against ``A15+B_hw1124``, while every recorded
legacy stamp (no leg geometry, no hip actuator, ``crab.usda`` or a variant of the main body) still matches ``A15+B``.

PLANT FACTS (:func:`robot_kg`, :func:`actuator_rating`) -- the mass and the rated rod loads / speeds a payload reader
needs, taken from the plant: the legacy plant keeps the recorded numbers (230.06 kg; hip SLA08 2000 N / 0.028 m/s, knee
YH8-523D 500 N / 0.033 m/s); a plant with its own USD is re-summed from that USD's ``physics:mass``; the measured leg's
actuators are ``crab_hex_dimensions.HW_HIP_ACTUATOR`` / ``HW_KNEE_ACTUATOR`` (500 N, 0.0266 / 0.0335 m/s); the measured
leg with the SLA08 hip (``A15+B_hw1124_sla08``, P6a2) pairs the LABELLED SLA08-24-100-200-450
(``HIP_ACTUATOR_SLA08_24_100_200``: 200 N, 0.100 m/s, self-lock unknown -> ``None``) with that knee.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
OMNI = HERE.parents[1]                                  # crab_hex_omni_task   (HERE = OMNI/experiments/tools)
FWD = OMNI.parent / "crab_hex_forward_task"
PHASES_PATH = FWD / "config/crab_hex/crab_hex_phases.py"
DIMS_PATH = FWD / "mdp/crab_hex_dimensions.py"

#: stamp key -> the environment variable it records
ENV_KEYS = {"plant": "KRABBY_PLANT", "usd_path": "KRABBY_HEX_USD_PATH", "leg_geometry": "KRABBY_LEG_GEOMETRY",
            "hip_actuator": "KRABBY_HIP_ACTUATOR", "spawn_z": "KRABBY_HEX_SPAWN_Z"}
ROOT_NAMES = ("parkour_tasks", "parkour_isaaclab", "scripts")
DEFAULT_PLANT = "A15+B"
#: the recorded payload numbers of the legacy plant (``payload_read`` / ``report`` as of Task 4)
LEGACY_ROBOT_KG = 230.06
#: motor-sourcing-summary.md:133 (YH8-523D B-code: 4500 N self-lock) / :161 (SLA08: ~2800 N)
SELF_LOCK_N = {"sla08": 2800.0, "yh8": 4500.0}


# ============================================================================================== loaders
def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                              # a dataclass module needs itself registered
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = old
    return mod


def phases():
    """``crab_hex_phases`` (PLANTS / PLANT_ENV / plant_usd_path; pure Python, no Isaac), loaded by path."""
    return _load("_rp_crab_hex_phases", PHASES_PATH)


_DIMS = None


def dims():
    """``crab_hex_dimensions`` loaded by path under a SCRUBBED leg / hip environment (the module raises on an
    inconsistent KRABBY_LEG_GEOMETRY / KRABBY_HIP_ACTUATOR pair; only its env-free dicts are read here)."""
    global _DIMS
    if _DIMS is None:
        saved = {k: os.environ.pop(k) for k in ("KRABBY_LEG_GEOMETRY", "KRABBY_HIP_ACTUATOR") if k in os.environ}
        try:
            spec = importlib.util.spec_from_file_location("_rp_crab_hex_dimensions", str(DIMS_PATH))
            mod = importlib.util.module_from_spec(spec)
            old = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.dont_write_bytecode = old
        finally:
            os.environ.update(saved)
        _DIMS = mod
    return _DIMS


# ============================================================================================== the stamp
def _env_val(environ, key):
    v = environ.get(key)
    v = None if v is None else str(v).strip()
    return v or None


def _site_dir(p: Path) -> bool:
    return "site-packages" in p.parts or "dist-packages" in p.parts


def namespace_portion(name: str, locs) -> str | None:
    """The portion of namespace package ``name`` (``__path__`` entries ``locs``) the process's code came from: the
    portion holding ``name``'s LOADED submodules (first loaded wins), else the first portion outside site-packages /
    dist-packages, else the first portion. Kit puts extension dirs such as ``extscache/omni.usd.libs-*/scripts``
    first on ``sys.path``, so the first portion of ``scripts`` is Isaac's, not the checkout's ``parkour/scripts``
    that ``scripts.rsl_rl`` actually resolves from (CHARTER 2026-11-26 12:19 follow-up)."""
    res = [Path(p).resolve() for p in locs or []]
    if not res:
        return None
    for key, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None) if key.startswith(name + ".") else None
        if not f:
            continue
        fp = Path(f).resolve()
        for r in res:
            if fp.is_relative_to(r):
                return str(r)
    for r in res:
        if not _site_dir(r):
            return str(r)
    return str(res[0])


def import_root(name: str):
    """The resolved directory ``name`` was (or would be) imported from: ``__file__``'s directory for a regular
    package, :func:`namespace_portion` for a namespace package; ``None`` when it cannot be found. Never imports
    anything."""
    mod = sys.modules.get(name)
    if mod is not None:
        f = getattr(mod, "__file__", None)
        if f:
            return str(Path(f).resolve().parent)
        return namespace_portion(name, list(getattr(mod, "__path__", None) or []))
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    locs = list(spec.submodule_search_locations or [])
    if locs:
        return namespace_portion(name, locs)
    return str(Path(spec.origin).resolve().parent) if spec.origin else None


def build(environ=None, roots=None) -> dict:
    """The realized-plant stamp of THIS process. Call it AFTER plant activation (``import parkour_tasks`` runs
    ``crab_hex_phases.activate_phase``; the stamp must read the expanded environment, not the launch environment)."""
    environ = os.environ if environ is None else environ
    out = {k: _env_val(environ, v) for k, v in ENV_KEYS.items()}
    out["import_roots"] = {n: (roots[n] if roots is not None and n in roots else import_root(n)) for n in ROOT_NAMES}
    slop = slop_record(environ)
    if slop is not None:
        out["slop"] = slop
    pins = hip_pins_record(environ)
    if pins is not None:
        out["hip_pins"] = pins
    return out


#: The hip pin-draw knob's prefix (P6a2, ``crab_hex_omni_task/config/crab_hex/pin_knobs.py``).
HIP_PINS_PREFIX = "KRABBY_DR_HIP_PIN"


def hip_pins_record(environ) -> dict | None:
    """The armed hip pin draws (P6a2): ``{variable: value}`` of every non-blank ``KRABBY_DR_HIP_PIN*`` (sorted); None
    when none is set -- the stamp then has no ``hip_pins`` key (an unarmed stamp is unchanged)."""
    rec = {k: _env_val(environ, k) for k in sorted(environ) if str(k).startswith(HIP_PINS_PREFIX)}
    rec = {k: v for k, v in rec.items() if v is not None}
    if not rec:
        return None
    # the half-widths actually used (the knob's "1" means pin_knobs' PROVISIONAL defaults, which may change)
    armed = _load("_rp_pin_knobs", OMNI / "config/crab_hex/pin_knobs.py").parse_pin_knobs(rec)
    rec.update({f"{k}:half_widths": v for k, v in armed.items()})
    return rec


#: The leg-slop knobs' prefix (``crab_hex_omni_task/config/crab_hex/slop_knobs.py``) and the body-mass DR that slop
#: cells pair with (PLAN #7).
SLOP_PREFIX = "KRABBY_DR_SLOP"
SLOP_MASS_VAR = "KRABBY_DR_MASS"


def slop_record(environ) -> dict | None:
    """The armed leg-slop plant (leg-slop campaign, 2026-11-30): ``{variable: value}`` of every non-blank
    ``KRABBY_DR_SLOP*`` (sorted) plus ``KRABBY_DR_MASS`` when set; None when no slop knob is armed -- the stamp then has
    no ``slop`` key at all (a rigid stamp is unchanged)."""
    rec = {k: _env_val(environ, k) for k in sorted(environ) if str(k).startswith(SLOP_PREFIX)}
    rec = {k: v for k, v in rec.items() if v is not None}
    if not rec:
        return None
    mass = _env_val(environ, SLOP_MASS_VAR)
    if mass is not None:
        rec[SLOP_MASS_VAR] = mass
    return rec


def write_json(path, environ=None, roots=None) -> dict:
    """Write ``{"realized_plant": build()}`` to ``path`` (a trainer's ``params/realized_plant.json``)."""
    st = build(environ, roots)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"realized_plant": st}, indent=1) + "\n")
    return st


# ============================================================================================== plant env
def plant_env(plant) -> dict:
    """The environment a named plant expands to (what ``activate_phase`` adds): ``KRABBY_PLANT`` + the USD path + the
    plant's non-USD knobs. EMPTY for the main plant ``A15+B`` (``None`` too): nothing is added to a legacy launch."""
    if not plant:
        return {}
    ph = phases()
    usd = ph.plant_usd_path(plant)                       # KeyError on an unknown plant name
    extra = dict(ph.PLANT_ENV.get(plant, {}))
    if usd is None and not extra:
        return {}
    out = {"KRABBY_PLANT": plant}
    if usd:
        out["KRABBY_HEX_USD_PATH"] = usd
    out.update(extra)
    return out


def plant_extra_env(plant) -> dict:
    """The plant's non-USD knobs (``crab_hex_phases.PLANT_ENV``): empty for every legacy plant."""
    return dict(phases().PLANT_ENV.get(plant, {})) if plant else {}


def lock_extra_files(plant) -> list:
    """The files a spec on ``plant`` must pin beside ``assets/crab.usda`` (hash lock): the plant's own USD and the
    leg-geometry / hip-actuator modules (its facts file: :func:`facts_name`, joined to the stand-height dir by the
    pipeline), and this module. EMPTY for the main plant (a legacy spec's lock content is unchanged)."""
    if not plant:
        return []
    ph = phases()
    usd = ph.plant_usd_path(plant)
    extra = ph.PLANT_ENV.get(plant, {})
    if usd is None and not extra:
        return []
    out = [Path(__file__).resolve()]                  # this module (it sits outside tools/pipeline/, which the lock globs)
    if usd:
        out.append(Path(usd))
    geometry = extra.get("KRABBY_LEG_GEOMETRY")
    if geometry or extra.get("KRABBY_HIP_ACTUATOR"):
        out += [DIMS_PATH, FWD / "mdp/crab_hex_linkage.py", PHASES_PATH]   # the hip actuators live in the dimensions
    return out


#: leg geometry -> the stand-height facts file of that plant (it sits beside ``facts.json`` in the stand-height campaign
#: dir, which the spec's ``stand.sh_scripts`` names -- TP's source carries no dated path, so the pipeline joins them)
FACTS_NAMES = {"hw_2026_11_24": "facts_hw1124.json"}


def facts_name(plant):
    """The plant's own stand-height facts file name (``facts_hw1124.json`` on A15+B_hw1124), None for a legacy plant."""
    return FACTS_NAMES.get(phases().PLANT_ENV.get(plant, {}).get("KRABBY_LEG_GEOMETRY")) if plant else None


# ============================================================================================== the check
def _canon_plant(p):
    return DEFAULT_PLANT if p in (None, "", "main") else str(p)


def _norm_leg(v):
    return None if v in (None, "", "legacy") else str(v)


def _norm_hip(v):
    return None if v in (None, "", "sla08") else str(v)


def _same_z(a, b) -> bool:
    if a is None or b is None:
        return a is b
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return str(a) == str(b)


def expected_identity(plant) -> dict:
    ph = phases()
    p = _canon_plant(plant)
    usd = ph.plant_usd_path(p)
    extra = ph.PLANT_ENV.get(p, {})
    return {"plant": p, "usd_name": Path(usd).name if usd else None,
            "leg_geometry": _norm_leg(extra.get("KRABBY_LEG_GEOMETRY")),
            "hip_actuator": _norm_hip(extra.get("KRABBY_HIP_ACTUATOR")), "spawn_z": extra.get("KRABBY_HEX_SPAWN_Z")}


def _usd_names(meta: dict, rp: dict | None, env: dict) -> list:
    out = []
    for src, key in ((rp, "usd_path"), (meta, "usd_path"), (env, "KRABBY_HEX_USD_PATH")):
        v = (src or {}).get(key)
        if isinstance(v, str) and v and not v.startswith("<"):
            n = Path(v).name
            if n not in out:
                out.append(n)
    return out


def recorded_identity(meta: dict) -> dict:
    """The plant a stamp's ``run_meta`` records: ``realized_plant`` when present, else the older stamp's ``env_vars``;
    the SPAWNED usd (``run_meta.usd_path``) is read either way."""
    rp = meta.get("realized_plant")
    rp = rp if isinstance(rp, dict) else None
    env = {str(k): str(v) for k, v in (meta.get("env_vars") or {}).items()}
    if rp is not None:
        src = {"plant": rp.get("plant"), "leg": rp.get("leg_geometry"), "hip": rp.get("hip_actuator"),
               "spawn_z": rp.get("spawn_z")}
    else:
        src = {"plant": env.get("KRABBY_PLANT"), "leg": env.get("KRABBY_LEG_GEOMETRY"),
               "hip": env.get("KRABBY_HIP_ACTUATOR"), "spawn_z": env.get("KRABBY_HEX_SPAWN_Z")}
    return {"source": "realized_plant" if rp is not None else "env_vars", "plant": _canon_plant(src["plant"]),
            "leg_geometry": _norm_leg(src["leg"]), "hip_actuator": _norm_hip(src["hip"]), "spawn_z": src["spawn_z"],
            "usd_names": _usd_names(meta, rp, env)}


def _legacy_usd_names() -> set:
    ph = phases()
    return set(ph.MAIN_ASSET_NAMES) | {Path(ph.PLANTS["A15+B_350lb"]).name}


def plant_problems(meta: dict, plant, label: str = "") -> list:
    """Every mismatch between a stamp's recorded plant (``run_meta`` dict) and the plant NAME a spec asks for; ``[]``
    = the stamp ran on that plant. The caller marks a non-empty result INVALID."""
    want, got = expected_identity(plant), recorded_identity(meta)
    pre = f"{label}: " if label else ""
    out = []
    if got["plant"] != want["plant"]:
        out.append(f"{pre}plant mismatch: the stamp ran on plant {got['plant']!r} ({got['source']}), the spec asks for "
                   f"{want['plant']!r}")
    if got["leg_geometry"] != want["leg_geometry"]:
        out.append(f"{pre}plant mismatch: leg geometry {got['leg_geometry']!r} recorded, {want['leg_geometry']!r} wanted "
                   f"for {want['plant']!r}")
    if got["hip_actuator"] != want["hip_actuator"]:
        out.append(f"{pre}plant mismatch: hip actuator {got['hip_actuator']!r} recorded, {want['hip_actuator']!r} wanted "
                   f"for {want['plant']!r}")
    if want["spawn_z"] is not None and not _same_z(got["spawn_z"], want["spawn_z"]):
        out.append(f"{pre}plant mismatch: spawn z {got['spawn_z']!r} recorded, {want['spawn_z']!r} wanted for "
                   f"{want['plant']!r}")
    for n in got["usd_names"]:
        if want["usd_name"] is not None:
            if n != want["usd_name"]:
                out.append(f"{pre}plant mismatch: usd {n!r} recorded, {want['usd_name']!r} wanted for {want['plant']!r}")
        elif n not in _legacy_usd_names():
            out.append(f"{pre}plant mismatch: usd {n!r} recorded, the main plant's asset wanted for {want['plant']!r}")
    return out


def stamp_plant_problems(stamp, plant, label: str = "") -> list:
    """:func:`plant_problems` on a stamp DIRECTORY (its ``run_meta.json``); ``[]`` for a directory without one (a
    driver run dir carries no run_meta -- the caller's completeness check owns that)."""
    f = Path(stamp) / "run_meta.json"
    if not f.is_file():
        return []
    return plant_problems(json.loads(f.read_text()), plant, label or Path(stamp).name)


# ============================================================================================== plant facts
def usd_mass_kg(usd) -> float:
    """Sum of every ``physics:mass`` in a USDA (CPU, text)."""
    txt = Path(usd).read_text()
    vals = [float(x) for x in re.findall(r"physics:mass\s*=\s*([-+0-9.eE]+)", txt)]
    if not vals:
        raise ValueError(f"{usd}: no physics:mass")
    return float(sum(vals))


def robot_kg(plant) -> float:
    """Robot mass (kg) of a plant: 230.06 for the legacy plant (as recorded); a plant with its own USD is re-summed
    from that USD (A15+B_hw1124: 159.30)."""
    usd = phases().plant_usd_path(_canon_plant(plant))
    return LEGACY_ROBOT_KG if usd is None else round(usd_mass_kg(usd), 2)


def actuator_rating(plant) -> dict:
    """``{"hip": {...}, "knee": {...}}``: rated rod ``force_n``, loaded ``speed_m_s`` and ``self_lock_n`` of the plant's
    pitch actuators (``crab_hex_dimensions``: the legacy SLA08 hip / YH8-523D knee, or the measured leg's pair)."""
    d = dims()
    extra = phases().PLANT_ENV.get(_canon_plant(plant), {})
    if extra.get("KRABBY_LEG_GEOMETRY") == d.LEG_GEOMETRY_HW_2026_11_24:
        hip, knee, hk = d.HW_HIP_ACTUATOR, d.HW_KNEE_ACTUATOR, "yh8"
    elif extra.get("KRABBY_LEG_GEOMETRY") == d.LEG_GEOMETRY_HW_2026_11_24_SLA08:
        # the labelled hip (Nick 12-18); its label gives no holding force and the 2800 N figure was the nonexistent
        # 2000 N variant's, so its self-lock is unknown (None), not SELF_LOCK_N["sla08"]
        hip, knee, hk = d.HIP_ACTUATOR_SLA08_24_100_200, d.HW_KNEE_ACTUATOR, None
    else:
        name = extra.get("KRABBY_HIP_ACTUATOR") or "sla08"
        hip, knee, hk = d.HIP_ACTUATORS[name], d.LEGACY_KNEE_ACTUATOR, ("yh8" if name == "yh8_500" else "sla08")
    return {"hip": {"force_n": float(hip["force_n"]), "speed_m_s": float(hip["speed_loaded_m_s"]),
                    "self_lock_n": None if hk is None else SELF_LOCK_N[hk]},
            "knee": {"force_n": float(knee["force_n"]), "speed_m_s": float(knee["speed_loaded_m_s"]),
                     "self_lock_n": SELF_LOCK_N["yh8"]}}


def effort_caps_nm() -> dict:
    """The holding-level joint effort caps (N m) of the scene config (``_HIP_FEMUR_EFFORT`` / ``_FEMUR_TIBIA_EFFORT``):
    plant-independent constants today (the same on every plant), parsed from the source so a change is followed."""
    txt = (FWD / "config/crab_hex/crab_hex_scene_cfg.py").read_text()
    out = {}
    for key, name in (("hip", "_HIP_FEMUR_EFFORT"), ("knee", "_FEMUR_TIBIA_EFFORT")):
        m = re.search(rf"^{name}\s*=\s*\{{name: ([0-9.]+) for name in", txt, re.M)
        if m is None:
            raise ValueError(f"crab_hex_scene_cfg.py: no {name} = {{name: <cap> for name in ...}} line")
        out[key] = float(m.group(1))
    return out


@contextlib.contextmanager
def applied(plant):
    """Temporarily put a plant's expanded environment into ``os.environ`` (keys already set are left alone), for a
    by-path import of a module that reads the plant at import (``sh_kin``, ``crab_hex_dimensions``). Restored on exit."""
    add = {k: v for k, v in plant_env(plant).items() if k not in os.environ}
    os.environ.update(add)
    try:
        yield add
    finally:
        for k in add:
            os.environ.pop(k, None)
