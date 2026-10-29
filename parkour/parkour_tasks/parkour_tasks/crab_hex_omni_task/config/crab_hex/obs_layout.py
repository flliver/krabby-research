# SPDX-License-Identifier: BSD-3-Clause
"""Observation layout v2 + the scan-ablation knob (construction-site teacher, DESIGN §4-§5, 2026-10-28).

THE ONE SOURCE every consumer of the omni policy observation's column map reads: the observation term
(``mdp/crab_hex_omni_observations.py``), the runner cfgs (``agents/rsl_rl_ppo_cfg._apply_obs_layout``), the
mirror (``mdp/crab_hex_omni_mirror.py``), the runner's record check, and the campaign's CPU probes / read-out
(``experiments/2026-10-28_site_teacher/scripts``). ALL THREE KNOBS ARE DEFAULT OFF AND SET BY NO PRESET: unset,
blank or at their off spelling they write NOTHING into an env or agent cfg.

==================================  ===============================================================================
variable                            what it writes when armed
==================================  ===============================================================================
``KRABBY_OMNI_OBS_LAYOUT=v2``       env: omni obs term ``params["obs_layout"] = "v2"`` and the height scanner's
                                    pattern (the cfg INSTANCE's, 0.15 m over 3.3 x 4.5 m: 23 x 31 rays); runner:
                                    the network slices of :func:`network_sizes` into ``policy.actor``, its
                                    ``state_history_encoder`` and ``estimator``, and ``cfg.obs_layout`` (the
                                    :func:`layout_record`). ``v1`` / blank = off (T*'s layout, width 1149)
``KRABBY_OMNI_HIST_FRAMES=3``       runner only: the history encoder reads the newest 3 frames (``num_hist`` 3).
                                    ``10`` / blank = off. REFUSED under v1 (T*'s encoder is a 10-step conv)
``KRABBY_OMNI_SCAN_ABLATE=<mode>``  env only, EVAL ONLY (refused unless the env cfg class name ends in ``PLAY``):
                                    obs term ``params["scan_ablate"]``; ``flat`` / ``zero`` / ``freeze`` replace
                                    the terrain columns (:func:`terrain_slice`) after the clip. ``off`` / blank
                                    = off. Never an ``EVAL_CARRY`` key: ablated twin rows set it in their own
                                    manifest ``env:`` block
==================================  ===============================================================================

THE TWO LAYOUTS (DESIGN §4.2). v1 = T*'s, unchanged: prop 89 | scan 108 | priv_explicit 9 | priv_latent 53 |
history 10 x 89 = 1149. v2 = 1924: prop 89 (tile flags 11-12 the constant field pair) | scan 713 (23 x 31,
re-centred at 1.05 m, symmetric about both body planes) | foot patches 150 (6 feet x 5 x 5 at 0.08 m) |
priv_explicit 9 | priv_latent 53 (mass column normalised, ``(m - 158.76) / 100``) | reserved 20 (mu_eff 6,
payload 1, action delay 1, soil sinkage 6, soil stiffness 6) | history 10 x 89.

NETWORK SLICES ARE NOT THE TRUE BLOCKS UNDER v1 (bug (a)). T*'s network reads ``num_prop`` 75 / ``num_scan`` 132
/ ``num_priv_latent`` 41 off the 1149 vector, so its "scan" slice holds the true action / contact / scan /
velocity columns; :func:`network_sizes` returns those legacy numbers for v1 (documented, never written) and the
true blocks for v2. The estimator's input and write slice ALWAYS come from the network sizes
(:func:`estimator_io`), never from the true layout (DESIGN §4.4, B2).

Pure at module scope (no Isaac, no torch: the two tensor helpers import torch lazily), path-loaded and
re-exported by ``omni_knobs.py`` the way ``payload_knobs.py`` is (the campaign driver's knob whitelist reads
``dir(omni_knobs)``). See ``tests/unit/test_site_obs_layout.py``.
"""

from __future__ import annotations

import copy
import math
import os

# ------------------------------------------------------------------------------ variables (DESIGN §1.2)
OBS_LAYOUT_VAR, OBS_HIST_FRAMES_VAR, SCAN_ABLATE_VAR = ("KRABBY_OMNI_OBS_LAYOUT", "KRABBY_OMNI_HIST_FRAMES",
                                                        "KRABBY_OMNI_SCAN_ABLATE")

#: Every spelling the parsers accept (the first of each is the default, i.e. off).
LAYOUTS = ("v1", "v2")
HIST_FRAMES = (10, 3)
ABLATE_MODES = ("off", "flat", "zero", "freeze")

#: The per-step proprio vector (``obs_buf``) and the observation history depth (both layouts).
N_PROP = 89
OBS_HISTORY_FRAMES = 10

#: The height-scan grid of each layout (IsaacLab ``grid_pattern``, ordering ``xy``) and its re-centring offset:
#: a ray reads ``clip(z_scanner - z_hit - offset_m, -1, 1)``. v2's 1.05 m is ``-GROUND_OFFSET_FROM_ROOT_M``
#: (``crab_hex_forward_task/config/crab_hex/agents/parkour_mdp_cfg.py``; a test greps the literal), so flat
#: ground at the settled stance reads ~0.
SCAN = {"v1": dict(resolution=0.3, size=(2.4, 3.4), nx=9, ny=12, offset_m=0.3),
        "v2": dict(resolution=0.15, size=(3.3, 4.5), nx=23, ny=31, offset_m=1.05)}
SCAN_CLIP = 1.0

#: Foot patches (v2): ``PATCH_N x PATCH_N`` samples at ``PATCH_PITCH_M`` around each foot, feet in this order.
PATCH_N, PATCH_PITCH_M, FEET = 5, 0.08, ("FL", "FR", "ML", "MR", "RL", "RR")

#: The v2 mass column: ``(m - MASS_REF_KG) / MASS_SCALE_KG`` (158.76 kg = the body link; 0-180 kg payload -> 0-1.8).
MASS_REF_KG, MASS_SCALE_KG = 158.76, 100.0

#: The v2 reserved privileged channels, in column order (name, width).
RESERVED_V2 = (("mu_eff", 6), ("payload", 1), ("delay", 1), ("soil_sinkage", 6), ("soil_stiffness", 6))

#: The constant tile-flag pair v2 writes into prop columns 11-12 (``omni_student_step.FIELD_TILE_FLAGS``).
TILE_FLAG_PAIR = (1.0, 0.0)
TILE_FLAG_COLS = (11, 12)

#: The v2 priv_latent mass column, local to the priv_latent block (the true column is 961).
MASS_COL_IN_LATENT = 0
#: The legacy (v1) network slices, bug (a): ``crab_hex_rl_cfg.CrabHexParkourRslRlBaseCfg`` / ``ParkourRslRlBaseCfg``.
V1_NETWORK_SIZES = {"num_prop": 75, "num_scan": 132, "num_priv_explicit": 9, "num_priv_latent": 41, "num_hist": 10}

#: The omni obs term params the knobs write (read by ``CrabHexOmniParkourObservations``).
OBS_LAYOUT_PARAM = "obs_layout"
SCAN_ABLATE_PARAM = "scan_ablate"
#: The scanner offset the v2 grid needs (on both mirror planes: the omni scene's ``SCANNER_OFFSET_POS``).
REQUIRED_SCANNER_OFFSET_XY = (0.0, 0.0)

#: Every variable here, and the subset an eval row carries (``run_phases.EVAL_CARRY``; the ablation is per row).
OBS_LAYOUT_VARS = (OBS_LAYOUT_VAR, OBS_HIST_FRAMES_VAR, SCAN_ABLATE_VAR)
EVAL_CARRY_VARS = (OBS_LAYOUT_VAR, OBS_HIST_FRAMES_VAR)
EVAL_CARRY_DEFAULTS = {OBS_LAYOUT_VAR: "v1", OBS_HIST_FRAMES_VAR: "10"}

__all__ = [
    "OBS_LAYOUT_VAR", "OBS_HIST_FRAMES_VAR", "SCAN_ABLATE_VAR", "OBS_LAYOUT_KNOB_PARSERS", "OBS_LAYOUT_VARS",
    "EVAL_CARRY_VARS", "EVAL_CARRY_DEFAULTS",
    "LAYOUTS", "HIST_FRAMES", "ABLATE_MODES", "N_PROP", "OBS_HISTORY_FRAMES", "SCAN", "SCAN_CLIP",
    "PATCH_N", "PATCH_PITCH_M", "FEET", "MASS_REF_KG", "MASS_SCALE_KG", "RESERVED_V2", "TILE_FLAG_PAIR",
    "TILE_FLAG_COLS", "MASS_COL_IN_LATENT", "V1_NETWORK_SIZES", "OBS_LAYOUT_PARAM", "SCAN_ABLATE_PARAM",
    "REQUIRED_SCANNER_OFFSET_XY",
    "blocks", "block_slices", "total_width", "terrain_slice", "terrain_width", "network_sizes", "estimator_io",
    "layout_record", "parse_layout", "parse_hist_frames", "parse_scan_ablate", "scan_grid_points",
    "patch_offsets", "flat_reading", "ablate_terrain", "apply_obs_layout_knobs", "apply_v2_scanner",
]


# ------------------------------------------------------------------------------ the column map
def _check_layout(layout) -> str:
    """``layout`` -> ``"v1"`` / ``"v2"`` (``None`` = v1), or a named ``ValueError`` (never a fallback)."""
    token = "v1" if layout is None else str(layout).strip().lower()
    if token not in LAYOUTS:
        raise ValueError(f"observation layout must be one of {LAYOUTS}, got {layout!r}")
    return token


def blocks(layout) -> tuple[tuple[str, int], ...]:
    """The TRUE blocks of a layout's observation, in column order: ``((name, width), ...)``.

    v1: prop 89, scan 108, priv_explicit 9, priv_latent 53, history 890 (1149). v2: DESIGN §4.2's rows (1924).
    """
    layout = _check_layout(layout)
    scan = SCAN[layout]["nx"] * SCAN[layout]["ny"]
    history = ("history", OBS_HISTORY_FRAMES * N_PROP)
    if layout == "v1":
        return (("prop", N_PROP), ("scan", scan), ("priv_explicit", 9), ("priv_latent", 53), history)
    return (("prop", N_PROP), ("scan", scan), ("foot_patches", len(FEET) * PATCH_N * PATCH_N),
            ("priv_explicit", 9), ("priv_latent", 53), ("reserved", sum(w for _n, w in RESERVED_V2)), history)


def block_slices(layout) -> dict[str, slice]:
    """``{name: slice}`` of :func:`blocks` (true columns)."""
    out, off = {}, 0
    for name, width in blocks(layout):
        out[name] = slice(off, off + width)
        off += width
    return out


def total_width(layout) -> int:
    """1149 (v1) / 1924 (v2)."""
    return sum(w for _n, w in blocks(layout))


def terrain_slice(layout) -> slice:
    """The terrain columns the scan ablation replaces: v1 ``89:197`` (scan); v2 ``89:952`` (scan + foot patches)."""
    sl = block_slices(layout)
    end = sl["foot_patches"].stop if "foot_patches" in sl else sl["scan"].stop
    return slice(sl["scan"].start, end)


def terrain_width(layout) -> int:
    """Width of :func:`terrain_slice` (108 / 863): what the obs term's ``_get_heights`` returns."""
    sl = terrain_slice(layout)
    return sl.stop - sl.start


def network_sizes(layout, hist_frames=10) -> dict:
    """The NETWORK slices ``{num_prop, num_scan, num_priv_explicit, num_priv_latent, num_hist}`` of a layout.

    v1: the legacy T* slicing ``{75, 132, 9, 41, 10}`` (bug (a); documentary -- nothing writes it). v2: the true
    blocks ``{89, 863, 9, 73, H}`` (scan = scan + foot patches, priv_latent = priv_latent + reserved), asserted to
    tile the 1924 columns with a 10-frame history: only the history ENCODER input is H frames.
    """
    layout = _check_layout(layout)
    hist = int(hist_frames)
    if hist not in HIST_FRAMES:
        raise ValueError(f"hist_frames must be one of {HIST_FRAMES}, got {hist_frames!r}")
    if layout == "v1":
        if hist != OBS_HISTORY_FRAMES:
            raise ValueError(f"hist_frames={hist} under v1: T*'s history encoder is a {OBS_HISTORY_FRAMES}-step conv "
                             f"({OBS_HIST_FRAMES_VAR}=3 needs {OBS_LAYOUT_VAR}=v2)")
        return dict(V1_NETWORK_SIZES)
    sl = block_slices("v2")
    sizes = {
        "num_prop": N_PROP,
        "num_scan": terrain_width("v2"),
        "num_priv_explicit": sl["priv_explicit"].stop - sl["priv_explicit"].start,
        "num_priv_latent": (sl["priv_latent"].stop - sl["priv_latent"].start)
        + (sl["reserved"].stop - sl["reserved"].start),
        "num_hist": hist,
    }
    width = (sizes["num_prop"] + sizes["num_scan"] + sizes["num_priv_explicit"] + sizes["num_priv_latent"]
             + OBS_HISTORY_FRAMES * sizes["num_prop"])
    assert width == total_width("v2") == 1924, (
        f"v2 network sizes {sizes} tile {width} columns, not total_width('v2') = {total_width('v2')}")
    return sizes


def estimator_io(layout) -> tuple[slice, slice]:
    """``(input, write)`` column slices of the estimator, from the NETWORK sizes (DESIGN §4.4, B2).

    v1 (T*): ``0:75`` -> ``207:216`` (true priv_latent columns, bug (a)); v2: ``0:89`` -> ``952:961`` (the true
    priv_explicit block).
    """
    s = network_sizes(layout)
    start = s["num_prop"] + s["num_scan"]
    return slice(0, s["num_prop"]), slice(start, start + s["num_priv_explicit"])


def layout_record(layout, hist_frames=10) -> dict | None:
    """The record a v2 agent cfg (``cfg.obs_layout``) and checkpoint (``omni_obs_layout``) carry; None for v1.

    Plain lists / ints / strs only, so the record compares equal after a yaml or ``torch.save`` round trip.
    """
    layout = _check_layout(layout)
    network_sizes(layout, hist_frames)              # validates the pair (3 under v1 raises)
    if layout == "v1":
        return None
    return {"layout": layout, "width": total_width(layout), "hist_frames": int(hist_frames),
            "blocks": [[name, int(width)] for name, width in blocks(layout)]}


# ------------------------------------------------------------------------------ parsers (DESIGN §1.2)
def _blank(text) -> bool:
    return text is None or not str(text).strip()


def parse_layout(text) -> str | None:
    """``KRABBY_OMNI_OBS_LAYOUT`` -> ``"v2"``, or None for OFF (blank / ``v1``); anything else raises."""
    if _blank(text):
        return None
    token = str(text).strip().lower()
    if token not in LAYOUTS:
        raise ValueError(f"{OBS_LAYOUT_VAR} must be one of {LAYOUTS}, got {text!r}")
    return None if token == LAYOUTS[0] else token


def parse_hist_frames(text, layout=None) -> int | None:
    """``KRABBY_OMNI_HIST_FRAMES`` -> ``3``, or None for OFF (blank / ``10``); anything else raises.

    ``layout`` (optional; a layout spelling, ``"v1"`` / ``"v2"``): with it, 3 under v1 raises. Without it (None)
    the parser alone cannot see the composition -- the appliers and the driver check it.
    """
    if _blank(text):
        return None
    token = str(text).strip()
    try:
        value = int(token)
    except ValueError as exc:
        raise ValueError(f"{OBS_HIST_FRAMES_VAR} must be one of {HIST_FRAMES}, got {text!r}") from exc
    if str(value) != token or value not in HIST_FRAMES:
        raise ValueError(f"{OBS_HIST_FRAMES_VAR} must be one of {HIST_FRAMES}, got {text!r}")
    if value == HIST_FRAMES[0]:
        return None
    if layout is not None:                       # only a GIVEN layout is checked (callers pass ``parsed or "v1"``)
        if _check_layout(layout) == "v1":
            raise ValueError(f"{OBS_HIST_FRAMES_VAR}={text!r} under {OBS_LAYOUT_VAR}=v1: T*'s history encoder is a "
                             f"{OBS_HISTORY_FRAMES}-step conv; the short-history branch is a v2 rebuild only")
    return value


def parse_scan_ablate(text) -> str | None:
    """``KRABBY_OMNI_SCAN_ABLATE`` -> ``"flat"`` / ``"zero"`` / ``"freeze"``, or None for OFF (blank / ``off``)."""
    if _blank(text):
        return None
    token = str(text).strip().lower()
    if token not in ABLATE_MODES:
        raise ValueError(f"{SCAN_ABLATE_VAR} must be one of {ABLATE_MODES}, got {text!r}")
    return None if token == ABLATE_MODES[0] else token


#: The driver's round-trip table (``run_candidates.knob_parsers``): ``text -> value | None``.
OBS_LAYOUT_KNOB_PARSERS = {OBS_LAYOUT_VAR: parse_layout, OBS_HIST_FRAMES_VAR: parse_hist_frames,
                           SCAN_ABLATE_VAR: parse_scan_ablate}


# ------------------------------------------------------------------------------ geometry
def scan_grid_points(layout):
    """``(nx * ny, 2)`` float64 body-yaw-frame ray xy of a layout's scan, flat index ``k = iy * nx + ix``.

    IsaacLab ``grid_pattern`` (ordering ``xy``): ``x = -size_x / 2 + resolution * ix``, the same for y; the
    meshgrid ``indexing="xy"`` flattens iy-major. The scanner offset adds nothing in xy (it is ``(0, 0, 20)``).
    """
    import numpy as np  # noqa: PLC0415

    p = SCAN[_check_layout(layout)]
    xs = -p["size"][0] / 2.0 + p["resolution"] * np.arange(p["nx"])
    ys = -p["size"][1] / 2.0 + p["resolution"] * np.arange(p["ny"])
    gx, gy = np.meshgrid(xs, ys, indexing="xy")      # (ny, nx)
    return np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)


def patch_offsets():
    """``(25, 2)`` float64 foot-patch offsets ``((i - 2) * 0.08, (j - 2) * 0.08)``, (i, j) order, i major.

    i is the body-yaw-frame x index and j the y index; the sample point is ``foot_xy + R(psi) @ offset``.
    """
    import numpy as np  # noqa: PLC0415

    c = (PATCH_N - 1) // 2
    ij = np.array([(i, j) for i in range(PATCH_N) for j in range(PATCH_N)], dtype=np.float64)
    return (ij - c) * PATCH_PITCH_M


def flat_reading(z_scanner, z_level, layout):
    """``clip(z_s - z_level - offset_m, -1, 1)``: the layout's own flat-ground reading at this stance height.

    ``z_scanner`` (N,) is the scanner origin's z (the chassis body), ``z_level`` (N,) the NOMINAL ground under the
    body centre (``site_raster.level_under``; 0 on ring / field). Returns (N,) in ``z_scanner``'s dtype / device.
    """
    import torch  # noqa: PLC0415

    off = SCAN[_check_layout(layout)]["offset_m"]
    z_s = torch.as_tensor(z_scanner)
    raw = z_s - torch.as_tensor(z_level, dtype=z_s.dtype, device=z_s.device) - off
    return torch.clip(raw, -SCAN_CLIP, SCAN_CLIP)


def ablate_terrain(block, mode, *, flat_value=None, frozen=None):
    """The terrain block under an ablation ``mode`` (DESIGN §5). ``"off"`` returns ``block`` ITSELF.

    ``block`` (N, n_terrain): the clipped live terrain columns. ``"flat"``: every column = ``flat_value`` ((N,) per
    env, or a scalar; :func:`flat_reading`). ``"zero"``: zeros. ``"freeze"``: ``frozen`` (N, n_terrain), the held
    per-env capture the obs term keeps (the capture / reset bookkeeping is the term's). Never in place.
    """
    import torch  # noqa: PLC0415

    token = ABLATE_MODES[0] if mode is None else str(mode).strip().lower()
    if token == "off":
        return block
    if token == "zero":
        return torch.zeros_like(block)
    if token == "flat":
        if flat_value is None:
            raise ValueError("ablate_terrain('flat') needs flat_value (the layout's flat reading per env)")
        fv = torch.as_tensor(flat_value, dtype=block.dtype, device=block.device)
        if fv.ndim == 1:
            fv = fv[:, None]
        return fv.expand_as(block).clone()
    if token == "freeze":
        if frozen is None:
            raise ValueError("ablate_terrain('freeze') needs the held per-env block (frozen)")
        if tuple(frozen.shape) != tuple(block.shape):
            raise ValueError(f"ablate_terrain('freeze'): frozen {tuple(frozen.shape)} != block {tuple(block.shape)}")
        return frozen.clone()
    raise ValueError(f"ablation mode must be one of {ABLATE_MODES}, got {mode!r}")


# ------------------------------------------------------------------------------ application (env side)
def _omni_obs_terms(cfg):
    """Every observation term whose func is the omni observation class (by attribute) -- ``motion_knobs``' rule."""
    found = []
    groups = getattr(cfg, "observations", None)
    for gname in ("policy", "critic"):
        group = getattr(groups, gname, None)
        if group is None:
            continue
        for tname, term in vars(group).items():
            if hasattr(getattr(term, "func", None), "OBSERVED_COMMAND_SLOTS"):
                found.append((gname, tname, term))
    return found


def apply_v2_scanner(cfg) -> None:
    """The v2 scan grid on the env cfg INSTANCE's height scanner (a copy of its pattern cfg, never a default).

    ``_resolve_layout``-style readers read ``scene.height_scanner.pattern_cfg`` live, so a mutated class default
    or module-level object would leak v2 into every later v1 cfg built in the process: the pattern cfg is
    deep-copied onto the instance before it is changed. Refuses an off-plane scanner offset or a ``yx`` grid
    (the v2 mirror's scan permutation assumes a centred ``xy`` grid).
    """
    scanner = getattr(getattr(cfg, "scene", None), "height_scanner", None)
    if scanner is None:
        raise RuntimeError(f"{OBS_LAYOUT_VAR}=v2 needs scene.height_scanner, which this env cfg lacks")
    pos = tuple(float(v) for v in getattr(scanner.offset, "pos", (0.0, 0.0, 0.0)))
    if any(abs(a - b) > 1e-12 for a, b in zip(pos[:2], REQUIRED_SCANNER_OFFSET_XY)):
        raise RuntimeError(f"{OBS_LAYOUT_VAR}=v2 needs the height scanner centred in xy (the omni scene's "
                           f"{REQUIRED_SCANNER_OFFSET_XY}); got offset {pos}")
    pattern = copy.deepcopy(scanner.pattern_cfg)
    if getattr(pattern, "ordering", "xy") != "xy":
        raise RuntimeError(f"{OBS_LAYOUT_VAR}=v2 needs an 'xy' scan grid, got {pattern.ordering!r}")
    p = SCAN["v2"]
    pattern.resolution = p["resolution"]
    pattern.size = list(p["size"])
    for size, n in zip(p["size"], (p["nx"], p["ny"])):        # the grid_pattern count, by its own formula
        assert int(math.ceil((size + 1.0e-9) / p["resolution"])) == n, (size, n)
    scanner.pattern_cfg = pattern


def apply_obs_layout_knobs(cfg, environ=None) -> None:
    """Apply the env-side observation-layout knobs to a built omni env cfg (writes nothing while they are off).

    Called by ``omni_knobs.apply_omni_knobs`` (after ``_refuse_v2_head_extensions``). ``KRABBY_OMNI_HIST_FRAMES``
    is runner-side only; here it is parsed for the v1 refusal and otherwise ignored.
    """
    env = os.environ if environ is None else environ
    layout = parse_layout(env.get(OBS_LAYOUT_VAR))
    parse_hist_frames(env.get(OBS_HIST_FRAMES_VAR), layout=layout or LAYOUTS[0])
    ablate = parse_scan_ablate(env.get(SCAN_ABLATE_VAR))
    if ablate is not None and not type(cfg).__name__.endswith("PLAY"):
        raise ValueError(f"{SCAN_ABLATE_VAR}={env.get(SCAN_ABLATE_VAR)!r} is an EVAL-only ablation; "
                         f"{type(cfg).__name__} is a training cfg (its class name does not end in 'PLAY')")
    if layout is None and ablate is None:
        return
    terms = _omni_obs_terms(cfg)
    if not terms:
        var = OBS_LAYOUT_VAR if layout is not None else SCAN_ABLATE_VAR
        raise RuntimeError(f"{var} is set but no omni observation term is installed")
    for _g, _t, term in terms:
        if term.params is None:
            term.params = {}
        if layout is not None:
            term.params[OBS_LAYOUT_PARAM] = layout
        if ablate is not None:
            term.params[SCAN_ABLATE_PARAM] = ablate
    if layout is not None:
        apply_v2_scanner(cfg)
        print(f"[KNOB] {OBS_LAYOUT_VAR}={str(env.get(OBS_LAYOUT_VAR)).strip()} consumed", flush=True)
    if ablate is not None:
        print(f"[KNOB] {SCAN_ABLATE_VAR}={str(env.get(SCAN_ABLATE_VAR)).strip()} consumed", flush=True)
