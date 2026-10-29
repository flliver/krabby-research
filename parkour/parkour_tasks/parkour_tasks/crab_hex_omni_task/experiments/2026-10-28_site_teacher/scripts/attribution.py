#!/usr/bin/env python3
"""Fall and crash attribution of one eval row (DESIGN §8.5; pure numpy / torch on CPU, no Isaac).

THE RULES ARE FROZEN HERE, AS CODE, BEFORE T*'S SITE ROWS ARE READ (PLAN step 6, "the per-kind rule is frozen
before T*'s site rows are read"). Every constant below is a rule input; changing one after STOP 0 changes the
measurement, so it moves this file's sha256, which the read-out records.

    attribution.py --stamp STAMP --kind KIND [--layers layers.npz] [--crash-dir site_rec] [--crash-n F] --out J

``STAMP`` is a harness stamp (``raw/episode_XX.npz`` + ``scenario_metrics.json``); ``KIND`` one of the site
column kinds (``pits``, ``trench``, ``ledge_down``, ``ledge_up``, ``terraces``, ``snags``, ``straddle``,
``rubble``, ``ramps``, ``chests``, ``walls``, ``blockers``) or ``field`` (a legacy field row: foot over void =
``terrain_z < -0.05`` from the raw npz, the established holes statistic). ``--layers`` / ``--crash-dir`` default to
``STAMP/site_rec/layers.npz`` / ``STAMP/site_rec`` (``site_rec.py``'s output).

FALL WINDOW: the last 1.0 s (50 policy steps of 0.02 s) before a non-timeout termination. The HAZARD EVENT per step:

==========================  =========================================================================================
kind                        event (any one of the six feet / the named bodies, at that step)
==========================  =========================================================================================
pits, trench                a foot's xy on a ``VOID_KINDS`` cell (kind raster)
ledge_down                  a foot's xy on a cell whose level < level(root xy) - 0.05
ledge_up                    riser contact OR pitch. Riser contact: a foot or a leg link with contact force > 50 N
                            within 0.15 m of a riser cell (a 4-neighbour level step >= 0.05 m) with its z < the
                            upper level there + 0.10. Pitch: |pitch| > 0.25 rad while the root is within 1.5 m of a
                            riser cell
terraces                    the ledge_down rule OR the ledge_up rule
snags, straddle             a non-foot body (the chassis from the crash recorder, the leg links) with force > 50 N
                            within 0.15 m of a cell of that kind
rubble                      a foot on a ``RUBBLE`` cell with a 4-neighbour ``surface0`` step >= 0.10 m
ramps                       none (blind-traversable; never primary)
field (legacy rows)         a foot with ``terrain_z < -0.05`` (raw npz)
==========================  =========================================================================================

BASE RATE: the share of COMPLETED episodes' non-overlapping 1.0 s windows after the prologue (``segment_id > 0``)
that contain an event. Fallback (PLAN item 4) when there are fewer than 20 such windows: the FALLING episodes'
windows (after the prologue) ending >= 2.0 s before their fall. Fewer than 20 again: undefined, the row is
INELIGIBLE. HAZARD-CAUSED: fall-window event rate - base >= 0.70 and base <= 0.10.

GATE-E CRASH EPISODE: any step OUTSIDE the fall window with a blocker contact (``site_task_math.blocker_contact``
on ``|F_xy|`` of the non-foot bodies near a dilated blocker cell, chassis through its 9 ``chassis_points``),
threshold ``--crash-n`` (the thresholds file's frozen value). Vertical ground contact never counts (|F_xy| only).

SCAN VISIBILITY: at the state 0.5 s before each falling episode's FIRST event inside its fall window (the causal
one; an earlier event the episode survived is not the one that felled it), at least one of T*'s v1 rays
(``obs_layout.scan_grid_points("v1")`` about the root, body yaw) lies on a cell of the row's hazard kind. The
share is reported (falls with no event in their window are not counted).

The raster lookups use ``site_raster.world_pixel`` on the row's own layers dump (W1); everything else is numpy.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
OMNI = CAMP.parents[1]                               # .../crab_hex_omni_task
SITE_RASTER_PY = OMNI / "mdp" / "site_raster.py"
SITE_TASK_MATH_PY = OMNI / "mdp" / "site_task_math.py"
OBS_LAYOUT_PY = OMNI / "config" / "crab_hex" / "obs_layout.py"

# ------------------------------------------------------------------------------------------- the frozen rules
FALL_WINDOW_S = 1.0
BASE_WINDOW_S = 1.0
FALLBACK_GAP_S = 2.0
MIN_WINDOWS = 20
LEDGE_DROP_M = 0.05
RISER_STEP_M = 0.05
RISER_NEAR_M = 0.15
RISER_Z_MARGIN_M = 0.10
CONTACT_N = 50.0
PITCH_RAD = 0.25
PITCH_NEAR_RISER_M = 1.5
BODY_NEAR_M = 0.15
RUBBLE_STEP_M = 0.10
FIELD_VOID_Z = -0.05
HAZARD_RATE_MIN = 0.70
BASE_MAX = 0.10
VISIBILITY_LEAD_S = 0.5
BLOCKER_DILATE_PX = 2
FEET = ("FL", "FR", "ML", "MR", "RL", "RR")

#: kind (scenario) -> the rule family, and the pixel kinds a "hazard cell" of the row is (scan visibility).
RULES = {"pits": "void", "trench": "void", "ledge_down": "ledge_down", "ledge_up": "ledge_up",
         "terraces": "terraces", "snags": "body", "straddle": "body", "rubble": "rubble", "ramps": "none",
         "chests": "none", "walls": "none", "blockers": "none", "field": "field_void"}
HAZARD_PIXEL_KINDS = {"pits": ("KIND_PIT",), "trench": ("KIND_TRENCH",), "ledge_down": ("KIND_LEDGE",),
                      "ledge_up": ("KIND_LEDGE",), "terraces": ("KIND_TERRACE",), "snags": ("KIND_SNAG",),
                      "straddle": ("KIND_STRADDLE",), "rubble": ("KIND_RUBBLE",), "ramps": ("KIND_RAMP",),
                      "chests": ("KIND_BLOCKER_CHEST", "KIND_BLOCKER_WALL"),
                      "walls": ("KIND_BLOCKER_CHEST", "KIND_BLOCKER_WALL"),
                      "blockers": ("KIND_BLOCKER_CHEST", "KIND_BLOCKER_WALL")}
BLOCKER_KINDS_ROWS = ("chests", "walls", "blockers")


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def site_raster():
    """W1's pure ``site_raster`` (KIND constants, ``world_pixel``, ``load_layers_dump``), path-loaded."""
    return _load(SITE_RASTER_PY, "site_teacher_site_raster")


def site_task_math():
    """W5's pure ``site_task_math`` (``blocker_mask_dilated``, ``chassis_points``, ``blocker_contact``)."""
    return _load(SITE_TASK_MATH_PY, "site_teacher_site_task_math")


def obs_layout():
    return _load(OBS_LAYOUT_PY, "site_teacher_obs_layout")


def rules_sha256() -> str:
    """sha256 of THIS file: the frozen rules' identity (the read-out records it beside every attribution)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def kind_of_scenario(scenario: str) -> str:
    """``site_<kind>__omni[_twin]`` -> kind; ``field_*`` / ``holes*`` -> ``field``."""
    s = scenario.split("__", 1)[0]
    if s.startswith("site_"):
        k = s[len("site_"):]
        if k not in RULES:
            raise ValueError(f"scenario {scenario!r}: kind {k!r} not in {sorted(RULES)}")
        return k
    return "field"


# ------------------------------------------------------------------------------------------- the raster lookup
class Raster:
    """The row's global layers (``load_layers_dump``) with nearest-pixel lookups in world metres.

    ``kind`` / ``level_m`` / ``surface0_m`` are the global arrays; ``to_pixel(x, y) -> (gx, gy, on)`` maps world
    xy to (row, col) indices of those arrays (``site_raster.world_pixel``; off-terrain points read KIND_GROUND /
    level 0). Derived masks (riser cells, distances) are built lazily and cached."""

    def __init__(self, kind, level_m, surface0_m, hs: float, to_pixel, consts: dict):
        self.kind = np.asarray(kind)
        self.level = np.asarray(level_m, dtype=np.float64)
        self.surface0 = np.asarray(surface0_m, dtype=np.float64)
        self.hs = float(hs)
        self._to_pixel = to_pixel
        self.K = consts
        self._cache = {}

    @classmethod
    def from_dump(cls, path: Path) -> "Raster":
        sr = site_raster()
        d = sr.load_layers_dump(path)
        if not bool(np.asarray(d.get("site", True))):
            raise ValueError(f"{path}: not a site generator's dump (site False): no kind raster to attribute on")
        vs = float(np.asarray(d["vs"]))
        frame = sr.TileFrame(size_xy=tuple(float(v) for v in np.asarray(d["size_xy"]).reshape(-1)[:2]),
                             hs=float(np.asarray(d["hs"])), vs=vs,
                             tile_px=tuple(int(v) for v in np.asarray(d["tile_px"]).reshape(-1)[:2]),
                             grid_rc=tuple(int(v) for v in np.asarray(d["grid_rc"]).reshape(-1)[:2]))
        origins = np.asarray(d["terrain_origins"], dtype=np.float64)

        def to_pixel(x, y):
            gx, gy, on = sr.world_pixel(np.asarray(x, np.float64), np.asarray(y, np.float64), frame, origins)
            return np.asarray(gx), np.asarray(gy), np.asarray(on, bool)

        consts = {n: int(getattr(sr, n)) for n in dir(sr) if n.startswith("KIND_") and isinstance(getattr(sr, n), int)}
        consts["VOID_KINDS"] = tuple(int(k) for k in sr.VOID_KINDS)
        consts["BLOCKER_KINDS"] = tuple(int(k) for k in sr.BLOCKER_KINDS)
        return cls(d["kind"], np.asarray(d["level"], np.float64) * vs, np.asarray(d["surface0"], np.float64) * vs,
                   frame.hs, to_pixel, consts)

    # -- lookups (x, y any matching shapes)
    def _px(self, x, y):
        gx, gy, on = self._to_pixel(x, y)
        gx = np.clip(np.asarray(gx, np.int64), 0, self.kind.shape[0] - 1)
        gy = np.clip(np.asarray(gy, np.int64), 0, self.kind.shape[1] - 1)
        return gx, gy, np.asarray(on, bool)

    def lookup(self, arr, x, y, off):
        gx, gy, on = self._px(x, y)
        return np.where(on, arr[gx, gy], off)

    def kind_at(self, x, y):
        return self.lookup(self.kind, x, y, self.K.get("KIND_GROUND", 0))

    def level_at(self, x, y):
        return self.lookup(self.level, x, y, 0.0)

    def mask_at(self, mask, x, y):
        return self.lookup(mask, x, y, False).astype(bool)

    def value_at(self, arr, x, y, off=0.0):
        return self.lookup(arr, x, y, off)

    # -- derived
    def _cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def riser_mask(self):
        """Cells with a 4-neighbour LEVEL step >= 0.05 m (both sides of the step are marked)."""
        def mk():
            lv = self.level
            m = np.zeros(lv.shape, bool)
            dx = np.abs(np.diff(lv, axis=0)) >= RISER_STEP_M - 1e-9
            dy = np.abs(np.diff(lv, axis=1)) >= RISER_STEP_M - 1e-9
            m[:-1] |= dx
            m[1:] |= dx
            m[:, :-1] |= dy
            m[:, 1:] |= dy
            return m
        return self._cached("riser", mk)

    def dist_m(self, mask_key: str, mask_fn):
        """Euclidean distance (m) from every cell to the nearest cell of a mask (scipy EDT; inf when empty)."""
        def mk():
            from scipy import ndimage  # noqa: PLC0415
            m = mask_fn()
            if not m.any():
                return np.full(m.shape, np.inf)
            return ndimage.distance_transform_edt(~m) * self.hs
        return self._cached(f"dist:{mask_key}", mk)

    def riser_upper_level(self):
        """Per cell: the highest level within RISER_NEAR_M (the upper side of a nearby riser)."""
        def mk():
            from scipy import ndimage  # noqa: PLC0415
            r = int(math.ceil(RISER_NEAR_M / self.hs))
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            fp = (np.hypot(yy, xx) * self.hs) <= RISER_NEAR_M + 1e-9
            return ndimage.maximum_filter(self.level, footprint=fp, mode="nearest")
        return self._cached("upper", mk)

    def kind_mask(self, kinds):
        kinds = tuple(int(k) for k in kinds)
        return self._cached(f"kind:{kinds}", lambda: np.isin(self.kind, kinds))

    def rubble_step_mask(self):
        """RUBBLE cells with a 4-neighbour surface0 step >= 0.10 m."""
        def mk():
            s = self.surface0
            st = np.zeros(s.shape, bool)
            dx = np.abs(np.diff(s, axis=0)) >= RUBBLE_STEP_M - 1e-9
            dy = np.abs(np.diff(s, axis=1)) >= RUBBLE_STEP_M - 1e-9
            st[:-1] |= dx
            st[1:] |= dx
            st[:, :-1] |= dy
            st[:, 1:] |= dy
            return st & (self.kind == self.K["KIND_RUBBLE"])
        return self._cached("rubble", mk)


# ------------------------------------------------------------------------------------------- per-episode data
def quat_pitch(q):
    """Pitch (rad) of IsaacLab (w, x, y, z) quaternions (..., 4)."""
    q = np.asarray(q, np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))


def quat_yaw(q):
    q = np.asarray(q, np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def load_episodes(stamp: Path) -> list[dict]:
    """Per episode of a stamp: env_index, n_steps, reason, dt and the raw arrays the rules read (trimmed to
    n_steps)."""
    stamp = Path(stamp)
    sm = json.loads((stamp / "scenario_metrics.json").read_text())
    rm = json.loads((stamp / "run_meta.json").read_text())
    body_names = list(rm.get("body_names") or [])
    leg_names = list(rm.get("leg_link_names") or [])
    out = []
    for e in sm["episodes"]:
        ei, n = int(e["env_index"]), int(e["n_steps"])
        with np.load(stamp / "raw" / f"episode_{ei:02d}.npz") as z:
            ep = {k: z[k][:n] for k in ("foot_pos_w", "foot_force_norm", "terrain_z", "root_pos_w", "root_quat_w",
                                         "body_pos_w", "leg_contact_force", "segment_id") if k in z.files}
            ep["dt"] = float(z["dt"]) if "dt" in z.files else 0.02
        ep.update(env_index=ei, n_steps=n, reason=str(e["termination_reason"]))
        ep["leg_pos_w"] = (ep["body_pos_w"][:, [body_names.index(nm) for nm in leg_names]]
                           if "body_pos_w" in ep and leg_names and all(nm in body_names for nm in leg_names) else None)
        out.append(ep)
    return out


def is_fall(ep: dict) -> bool:
    """A non-timeout termination that is not a completed schedule (``fall`` / ``terminated_other``)."""
    return ep["reason"] not in ("schedule_complete", "timeout", "running")


# ------------------------------------------------------------------------------------------- events
def events(ep: dict, kind: str, R: Raster | None) -> np.ndarray:
    """(n_steps,) bool: the per-step hazard event of the row's rule family (the table in the docstring)."""
    rule = RULES[kind]
    n = ep["n_steps"]
    if rule == "none":
        return np.zeros(n, bool)
    if rule == "field_void":
        return (np.asarray(ep["terrain_z"]) < FIELD_VOID_Z).any(axis=1)
    if R is None:
        raise ValueError(f"kind {kind}: the rule needs the row's layers dump")
    fx, fy = ep["foot_pos_w"][..., 0], ep["foot_pos_w"][..., 1]
    if rule == "void":
        return np.isin(R.kind_at(fx, fy), R.K["VOID_KINDS"]).any(axis=1)
    if rule == "ledge_down":
        return _ledge_down(ep, R)
    if rule == "ledge_up":
        return _ledge_up(ep, R)
    if rule == "terraces":
        return _ledge_down(ep, R) | _ledge_up(ep, R)
    if rule == "rubble":
        return R.mask_at(R.rubble_step_mask(), fx, fy).any(axis=1)
    if rule == "body":
        return body_contact_events(ep, kind, R)
    raise ValueError(rule)


def _ledge_down(ep, R):
    fx, fy = ep["foot_pos_w"][..., 0], ep["foot_pos_w"][..., 1]
    root = R.level_at(ep["root_pos_w"][:, 0], ep["root_pos_w"][:, 1])
    return (R.level_at(fx, fy) < root[:, None] - LEDGE_DROP_M).any(axis=1)


def _riser_contact(xy_z, force, R):
    """(n, k) bool: bodies with force > 50 N within 0.15 m of a riser cell, z < the upper level there + 0.10."""
    x, y, z = xy_z[..., 0], xy_z[..., 1], xy_z[..., 2]
    dist = R.value_at(R.dist_m("riser", R.riser_mask), x, y, off=np.inf)
    upper = R.value_at(R.riser_upper_level(), x, y, off=0.0)
    return (np.asarray(force) > CONTACT_N) & (dist <= RISER_NEAR_M + 1e-9) & (z < upper + RISER_Z_MARGIN_M)


def _ledge_up(ep, R):
    hit = _riser_contact(ep["foot_pos_w"], ep["foot_force_norm"], R).any(axis=1)
    if ep.get("leg_pos_w") is not None and "leg_contact_force" in ep:
        hit |= _riser_contact(ep["leg_pos_w"], ep["leg_contact_force"], R).any(axis=1)
    rx, ry = ep["root_pos_w"][:, 0], ep["root_pos_w"][:, 1]
    near = R.value_at(R.dist_m("riser", R.riser_mask), rx, ry, off=np.inf) <= PITCH_NEAR_RISER_M + 1e-9
    return hit | ((np.abs(quat_pitch(ep["root_quat_w"])) > PITCH_RAD) & near)


def body_contact_events(ep, kind, R):
    """Snags / straddle: a non-foot body with force > 50 N within 0.15 m of a cell of that kind. Links from the raw
    npz (positions + contact force norms); the chassis from the crash recorder (``crash`` attached by
    :func:`attach_crash`: |F_xy| and xy per non-foot body, chassis first) when present."""
    kmask_fn = lambda: R.kind_mask([R.K[k] for k in HAZARD_PIXEL_KINDS[kind]])  # noqa: E731
    dist = R.dist_m(f"kind:{kind}", kmask_fn)
    n = ep["n_steps"]
    hit = np.zeros(n, bool)
    cr = ep.get("crash")
    if cr is not None:
        f, xy = cr["f_xy"][:n].astype(np.float64), cr["xy"][:n].astype(np.float64)
        d = R.value_at(dist, xy[..., 0], xy[..., 1], off=np.inf)
        hit |= ((f > CONTACT_N) & (d <= BODY_NEAR_M + 1e-9)).any(axis=1)
    elif ep.get("leg_pos_w") is not None:
        d = R.value_at(dist, ep["leg_pos_w"][..., 0], ep["leg_pos_w"][..., 1], off=np.inf)
        hit |= ((np.asarray(ep["leg_contact_force"]) > CONTACT_N) & (d <= BODY_NEAR_M + 1e-9)).any(axis=1)
    return hit


# ------------------------------------------------------------------------------------------- windows
def _steps(seconds: float, dt: float) -> int:
    return int(round(seconds / dt))


def first_after_prologue(ep: dict) -> int:
    seg = ep.get("segment_id")
    if seg is None or not (np.asarray(seg) > 0).any():
        return 0
    return int(np.argmax(np.asarray(seg) > 0))


def windows(start: int, stop: int, w: int) -> list[tuple[int, int]]:
    """Non-overlapping [a, a + w) windows inside [start, stop) (a partial last window is dropped)."""
    return [(a, a + w) for a in range(start, stop - w + 1, w)]


def fall_window(ep: dict) -> tuple[int, int]:
    w = _steps(FALL_WINDOW_S, ep["dt"])
    return max(0, ep["n_steps"] - w), ep["n_steps"]


def base_windows(eps: list, ev: dict) -> dict:
    """The window counts of BOTH base sources, ``{"completed": {"windows", "hits"}, "fallback": {...}}``: the
    completed episodes' windows after the prologue, and the falling episodes' windows after the prologue ending
    >= 2.0 s before their fall. :func:`base_rate_of` chooses between them (the read-out pools them over env seeds
    first, so one row takes one source)."""
    out = {"completed": {"windows": 0, "hits": 0}, "fallback": {"windows": 0, "hits": 0}}
    for ep in eps:
        if ep["reason"] == "schedule_complete":
            src, stop = "completed", ep["n_steps"]
        elif is_fall(ep):
            src, stop = "fallback", ep["n_steps"] - _steps(FALLBACK_GAP_S, ep["dt"]) + 1
        else:
            continue
        w = _steps(BASE_WINDOW_S, ep["dt"])
        for a, b in windows(first_after_prologue(ep), stop, w):
            out[src]["windows"] += 1
            out[src]["hits"] += bool(ev[ep["env_index"]][a:b].any())
    return out


def base_rate_of(counts: dict) -> dict:
    """The completed-episode window rate, with the PLAN item-4 fallback (see the docstring), from
    :func:`base_windows` counts (``counts`` is carried in the result)."""
    tot, hits = counts["completed"]["windows"], counts["completed"]["hits"]
    ftot, fhits = counts["fallback"]["windows"], counts["fallback"]["hits"]
    if tot >= MIN_WINDOWS:
        return {"source": "completed", "windows": tot, "hits": hits, "rate": hits / tot, "counts": counts}
    if ftot >= MIN_WINDOWS:
        return {"source": "fallback_falling_ge2s", "windows": ftot, "hits": fhits, "rate": fhits / ftot,
                "completed_windows": tot, "counts": counts}
    return {"source": "undefined", "windows": ftot, "hits": fhits, "rate": None, "completed_windows": tot,
            "why": f"{tot} completed-episode windows and {ftot} fallback windows (< {MIN_WINDOWS} each)",
            "counts": counts}


def base_rate(eps: list, ev: dict) -> dict:
    """The completed-episode window rate, with the PLAN item-4 fallback (see the docstring)."""
    return base_rate_of(base_windows(eps, ev))


def fall_attribution(eps: list, ev: dict) -> dict:
    """The fall-window event rate, the base rate, and the hazard-caused verdict of one row."""
    falls = [ep for ep in eps if is_fall(ep)]
    hit = []
    for ep in falls:
        a, b = fall_window(ep)
        hit.append(bool(ev[ep["env_index"]][a:b].any()))
    base = base_rate(eps, ev)
    out = {"n_episodes": len(eps), "n_falls": len(falls), "n_fall_window_events": int(sum(hit)),
           "fall_window_rate": (sum(hit) / len(falls)) if falls else None, "base": base,
           "fall_envs_with_event": [ep["env_index"] for ep, h in zip(falls, hit) if h]}
    if base["rate"] is None:
        out.update(hazard_caused=None, eligible=False, why=base["why"])
    elif out["fall_window_rate"] is None:
        out.update(hazard_caused=False, eligible=True, why="no falls")
    else:
        d = out["fall_window_rate"] - base["rate"]
        out.update(rate_minus_base=d, eligible=True,
                   hazard_caused=bool(d >= HAZARD_RATE_MIN - 1e-12 and base["rate"] <= BASE_MAX + 1e-12))
    return out


# ------------------------------------------------------------------------------------------- crash (gate e)
def load_crash(crash_dir: Path) -> dict:
    """The crash recorder (``site_rec.py --crash``): per wave ``f_xy`` (T, N, B) float16 |F_xy|, ``xy`` (T, N, B, 2),
    ``heading`` (T, N), ``body_names`` (B, ``site_task_math`` order). A field / site row is one wave."""
    crash_dir = Path(crash_dir)
    meta = json.loads((crash_dir / "meta.json").read_text())
    if not meta.get("complete"):
        raise ValueError(f"{crash_dir}: recorder meta.json is not complete")
    files = sorted(crash_dir.glob("crash_w*.npz"))
    if len(files) != 1:
        raise ValueError(f"{crash_dir}: {len(files)} crash waves (a site / field row is one pass)")
    with np.load(files[0], allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def attach_crash(eps: list, crash: dict) -> None:
    """Attach the per-episode slice of the crash recorder (env axis = env_index) as ``ep["crash"]``."""
    names = [str(s) for s in crash["body_names"]]
    for ep in eps:
        e = ep["env_index"]
        ep["crash"] = {"f_xy": crash["f_xy"][:, e], "xy": crash["xy"][:, e], "heading": crash["heading"][:, e],
                       "body_names": names}


def crash_steps(ep: dict, R: Raster, crash_n: float) -> np.ndarray:
    """(n_steps,) bool: a blocker contact (W5's ``blocker_contact``) of any non-foot body; the chassis (body named
    ``body``) is near when any of its 9 ``chassis_points`` is on a dilated blocker cell, a link when its origin is."""
    import torch  # noqa: PLC0415
    stm = site_task_math()
    cr = ep["crash"]
    n = ep["n_steps"]
    near_mask = np.asarray(stm.blocker_mask_dilated(torch.as_tensor(R.kind), px=BLOCKER_DILATE_PX).cpu().numpy(), bool)
    xy = cr["xy"][:n].astype(np.float64)
    near = R.mask_at(near_mask, xy[..., 0], xy[..., 1])                       # (n, B)
    names = cr["body_names"]
    if "body" in names:
        b = names.index("body")
        pts = stm.chassis_points(torch.as_tensor(xy[:, b], dtype=torch.float32),
                                 torch.as_tensor(cr["heading"][:n], dtype=torch.float32)).numpy()   # (n, 9, 2)
        near[:, b] = R.mask_at(near_mask, pts[..., 0], pts[..., 1]).any(axis=1)
    f = torch.as_tensor(cr["f_xy"][:n].astype(np.float32))
    hit = stm.blocker_contact(f, torch.as_tensor(near), float(crash_n)).numpy()
    return np.asarray(hit, bool).any(axis=1)


def crash_attribution(eps: list, R: Raster, crash_n: float) -> dict:
    """Gate e: a crash episode = any crash step outside its fall window; falls and crashes per episode."""
    per = {}
    for ep in eps:
        st = crash_steps(ep, R, crash_n)
        if is_fall(ep):
            a, _b = fall_window(ep)
            st = st[:a]
        per[ep["env_index"]] = {"crash": bool(st.any()), "fall": is_fall(ep), "crash_steps": int(st.sum())}
    n = len(per)
    return {"crash_n": float(crash_n), "n": n, "crash_rate": sum(v["crash"] for v in per.values()) / n if n else None,
            "fall_rate": sum(v["fall"] for v in per.values()) / n if n else None, "per_episode": per}


def crash_force_quantiles(eps: list, qs=(0.5, 0.9, 0.99, 0.999)) -> dict:
    """STOP-0 input of the crash-force rule (DESIGN §11.3 item 1): quantiles of non-foot |F_xy| over every step
    OUTSIDE fall windows (field_light rows)."""
    vals = []
    for ep in eps:
        cr = ep.get("crash")
        if cr is None:
            continue
        stop = fall_window(ep)[0] if is_fall(ep) else ep["n_steps"]
        vals.append(cr["f_xy"][:stop].astype(np.float64).reshape(-1))
    if not vals:
        return {"n": 0}
    v = np.concatenate(vals)
    return {"n": int(v.size), **{f"p{q * 100:g}": float(np.quantile(v, q)) for q in qs}}


# ------------------------------------------------------------------------------------------- scan visibility
def scan_visibility(eps: list, ev: dict, kind: str, R: Raster) -> dict:
    """The share of falls whose state 0.5 s before the first event in the fall window has a v1 ray on a hazard
    cell of the row's kind."""
    grid = np.asarray(obs_layout().scan_grid_points("v1"), np.float64)           # (108, 2) body-yaw frame
    kinds = [R.K[k] for k in HAZARD_PIXEL_KINDS.get(kind, ())]
    if not kinds:
        return {"n": 0, "share": None, "why": f"kind {kind} has no hazard cells"}
    seen, n, skipped = 0, 0, 0
    for ep in eps:
        if not is_fall(ep):
            continue
        a, b = fall_window(ep)
        idx = np.flatnonzero(ev[ep["env_index"]][a:b])
        if idx.size == 0:
            skipped += 1
            continue
        t = max(0, a + int(idx[0]) - _steps(VISIBILITY_LEAD_S, ep["dt"]))
        yaw = quat_yaw(ep["root_quat_w"][t])
        c, s = math.cos(yaw), math.sin(yaw)
        px = ep["root_pos_w"][t, 0] + c * grid[:, 0] - s * grid[:, 1]
        py = ep["root_pos_w"][t, 1] + s * grid[:, 0] + c * grid[:, 1]
        n += 1
        seen += bool(np.isin(R.kind_at(px, py), kinds).any())
    return {"n": n, "visible": seen, "share": (seen / n) if n else None, "falls_without_event": skipped,
            "lead_s": VISIBILITY_LEAD_S}


# ------------------------------------------------------------------------------------------- one row
def attribute_row(stamp: Path, kind: str, *, layers: Path | None = None, crash_dir: Path | None = None,
                  crash_n: float | None = None) -> dict:
    stamp = Path(stamp)
    rec = stamp / "site_rec"
    layers = layers or (rec / "layers.npz")
    crash_dir = crash_dir or rec
    eps = load_episodes(stamp)
    out = {"stamp": str(stamp), "kind": kind, "rule": RULES[kind], "rules_sha256": rules_sha256(),
           "rules": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}}
    R = None
    if RULES[kind] not in ("field_void",) and Path(layers).is_file():
        R = Raster.from_dump(Path(layers))
    has_crash = Path(crash_dir).is_dir() and (Path(crash_dir) / "meta.json").is_file()
    if has_crash:
        attach_crash(eps, load_crash(Path(crash_dir)))
    ev = {ep["env_index"]: events(ep, kind, R) for ep in eps}
    out["falls"] = fall_attribution(eps, ev)
    out["completion"] = sum(ep["reason"] == "schedule_complete" for ep in eps) / len(eps) if eps else None
    if R is not None and kind in HAZARD_PIXEL_KINDS and kind not in BLOCKER_KINDS_ROWS:
        out["scan_visibility"] = scan_visibility(eps, ev, kind, R)
    if has_crash:
        out["crash_force_quantiles"] = crash_force_quantiles(eps)
        if crash_n is not None and R is not None:
            out["crash"] = crash_attribution(eps, R, float(crash_n))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stamp", type=Path, required=True)
    ap.add_argument("--kind", default=None, help="the row's kind (default: from run_meta scenario_id)")
    ap.add_argument("--layers", type=Path, default=None)
    ap.add_argument("--crash-dir", type=Path, default=None)
    ap.add_argument("--crash-n", type=float, default=None, help="gate-e force threshold (N; the thresholds file's)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    kind = a.kind or kind_of_scenario(json.loads((a.stamp / "run_meta.json").read_text())["scenario_id"])
    res = attribute_row(a.stamp, kind, layers=a.layers, crash_dir=a.crash_dir, crash_n=a.crash_n)
    txt = json.dumps(res, indent=1, default=float)
    if a.out:
        a.out.write_text(txt)
    f = res["falls"]
    print(f"ATTRIBUTION kind={kind} falls={f['n_falls']} fall_window_rate={f['fall_window_rate']} "
          f"base={f['base'].get('rate')} ({f['base']['source']}) hazard_caused={f.get('hazard_caused')} "
          f"crash_rate={(res.get('crash') or {}).get('crash_rate')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
