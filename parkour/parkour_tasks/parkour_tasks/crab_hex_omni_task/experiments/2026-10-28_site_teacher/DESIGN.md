# Design: construction-site teacher, PLAN steps 1–5 (the interface contract)

Five implementers build against this file IN PARALLEL on disjoint files. Paths: `LIB` = `parkour/parkour_isaaclab`,
`TER` = `LIB/terrains`, `MOD` = `parkour/scripts/rsl_rl/modules`, `FWD` =
`parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task`, `OMNI` = `.../crab_hex_omni_task`, `CAMP` =
`OMNI/experiments/2026-10-28_site_teacher`, `TOOLS` = `OMNI/experiments/tools`, `TP` = `TOOLS/pipeline`, `TESTS` =
`tests/unit`. HEAD at design time: `2bcc01ae`. Everything below is checked against the code at that HEAD; where the
PLAN's wording and the code disagree, the code fact is stated and the design follows it.

> **Revision 1 (2026-10-28, after the independent fable review).** Fixed: B1 the blocked-path slack swap set is now
> explicit and pinned against F19's reward sets (§7.4); B2 estimator offsets always come from `network_sizes` (§4.4,
> §8.3); B3 parser tables and `*_VAR` names are a cross-worker contract (§1.2); B4 the v2 mirror returns before
> `_resolve_layout` (§4.7); B5 the v2 refusal of head extensions reads the environment, not params (§4.2); B6 `freeze`
> is per env (§5). The review's eight precision items and six minor notes are folded in where they apply. Where the
> review's evidence was wrong but its fix harmless, the text says so in one line (§6.2 shape map, §8.1 paths, §7.4
> gate-family terms).

## 0. Ground rules (every worker)

1. **Default off, bitwise.** Every new knob unset, blank, or at its off spelling writes NOTHING into an env or agent
   cfg, draws no random number and adds no tensor op on a compute path. New cfg data is set on cfg *instances* only
   when armed (the `lpf_hz` / payload / stroke pattern); no new declared dataclass field on an existing cfg class (it
   would appear in every config dump). Every v1 / T\* process (train, play, eval, export) is bitwise as at HEAD.
2. **Pure where possible.** Every new module named "pure" imports no `isaaclab` / `omni` at module scope (lazy imports
   inside env-facing functions) so CPU tests path-load it. CPU tests never import isaaclab and never start Kit:
   `CUDA_VISIBLE_DEVICES="" /home/nickmagus/krabby/isaac_venv/bin/python -m pytest TESTS/<file>`.
3. **RNG.** Site terrain draws use the generator's ambient `np.random` exactly as `field_layout` does (seeded
   generators must reproduce). Every site-DR draw (events, action term, observation noise) uses a PRIVATE
   `torch.Generator` seeded `env.cfg.seed + salt` (the `omni_events.payload_seed` pattern; salts in §6.6); nothing
   site-related consumes the global torch stream.
4. **House print lines.** `[KNOB] <NAME>=<value> consumed` for each armed knob; `[KNOB] <NAME>=<value> ignored (<why>)`
   only where §3.7 says "ignored".
5. **Skeleton first.** Each worker's first action creates its NEW modules with every public name of this file
   (constants exact, final signatures; bodies may raise `NotImplementedError` except constants and appliers, which
   must already be no-ops when their knobs are unset). Cross-worker imports therefore resolve from hour 0.
6. Workers do not commit and never launch Isaac. Kit smokes (§10.4) are written by the owning worker and run by main
   through the queue (one Isaac process at a time).
7. **Order.** W2, W3, W4 start at once. W1 lands milestone M1 (`OMNI/mdp/site_raster.py` complete + tested,
   §2) before anything else; W5 starts when M1 lands. W2 lands `obs_layout.py`, W3 lands `site_dr.py`'s producers and
   W5 lands `site_task_math.py` first, because W4 imports them.

## 1. File ownership

Each file has exactly one owner. "Edit" = existing file; "create" = new. Test files are owned like code.

| Worker | Files |
|---|---|
| **W1** terrain, raster, reach | create `TER/omni/site_terrains.py` (pure numpy: site layouts, ladders, caps, the two decorated bodies); edit `TER/omni/omni_terrains_cfg.py` (+`OmniSiteTerrainCfg`, `OmniSiteFieldTerrainCfg`), `TER/omni/__init__.py` (export them), `TER/omni/config/__init__.py` (import `omni_site`); create `TER/omni/config/omni_site.py` (`OMNI_SITE_TERRAINS_CFG`); edit `TER/utils.py` (5-value body path), `TER/parkour_terrain_generator.py` (8-tuple, site arrays); create `OMNI/mdp/site_raster.py`, `OMNI/mdp/site_reach.py`; edit `OMNI/mdp/omni_terrain_knobs.py` (site geometry), `OMNI/mdp/omni_events.py` (`spawn_level_z`); tests: create `TESTS/test_site_terrain.py`, `test_site_raster.py`, `test_site_reach.py`, `TESTS/fixtures/gen_omni_field_golden.py` + `omni_field_golden.npz`; edit only if needed `test_crab_hex_omni_field_knobs.py`, `test_crab_hex_omni_terrain_knobs.py`, `test_crab_hex_omni_field_terrain.py`, `test_crab_hex_omni_ring_terrain.py`. `TER/omni/omni_terrains.py` is NOT edited (golden-pinned; site code imports its helpers). |
| **W2** obs layout v2, ablation, network, mirror | create `OMNI/config/crab_hex/obs_layout.py` (pure); edit `OMNI/config/crab_hex/omni_knobs.py` (the one integration hook, §1.1), `OMNI/config/crab_hex/agents/rsl_rl_ppo_cfg.py`, `OMNI/mdp/crab_hex_omni_observations.py`, `OMNI/mdp/crab_hex_omni_mirror.py`, `FWD/mdp/observations.py` (one hook), `MOD/feature_extractors/state_encoder.py`, `MOD/on_policy_runner_with_extractor.py`, `MOD/omni_student_step.py` (v1-only guard); create `CAMP/scripts/obs_dump.py` (Kit smoke); tests: create `test_site_obs_layout.py`, `test_site_obs_v2.py`, `test_site_mirror_v2.py`, `test_site_network_v2.py`; edit as needed `test_crab_hex_omni_observations.py`, `test_crab_hex_observation_hooks.py`, `test_crab_hex_omni_mirror.py`, `test_task4_student.py`, `test_crab_hex_omni_phases.py`. |
| **W3** site physics DR | create `OMNI/config/crab_hex/site_dr_knobs.py` (pure), `OMNI/config/crab_hex/site_keys.py` (pure), `OMNI/mdp/site_dr.py`; edit `FWD/mdp/parkour_actions.py`; create `CAMP/scripts/site_dr_smoke.py` (Kit smoke); tests: create `test_site_dr.py`, `test_site_actions.py`; edit any existing test that pins `parkour_actions.py` only as needed. |
| **W4** measurement + campaign tooling | create in `CAMP/scripts/`: `readout.py`, `site_rec.py` (runpy wrapper), `site_row.sh`, `probes.py`, `attribution.py`, `teacher_load.py`, `make_site_manifest.py`; edit `TOOLS/run_phases.py` (EVAL_CARRY), `TP/pipeline.py` (row strip + gen refusal), `TOOLS/run_candidates.py` (whitelist, parsers, dump audits); tests: create `test_site_teacher_tools.py`; edit as needed `test_crab_hex_omni_gate.py`, `test_task4_pipeline.py`, `test_crab_hex_omni_candidates.py`. |
| **W5** curriculum, rewards, terminations | create `OMNI/mdp/site_task_math.py` (pure torch), `OMNI/mdp/site_rewards.py`, `OMNI/config/crab_hex/site_task_knobs.py` (pure); edit `OMNI/mdp/omni_exposure.py`, `OMNI/mdp/omni_parkour_event.py`; create `CAMP/scripts/replay_site_rewards.py`; tests: create `test_site_task_math.py`, `test_site_curriculum.py`, `test_site_rewards.py`; edit exposure / telemetry tests only if needed. |

Nobody edits `OMNI/mdp/__init__.py` (documentary list; main updates it at close).

### 1.1 Cross-worker contracts (the only places one worker calls another)

| Caller → callee | Contract |
|---|---|
| W2 → W1 | `site_raster.level_under(env, x_w, y_w) -> Tensor` and `site_raster.surface_under(env, x_w, y_w) -> Tensor` (§2.4). |
| W2 → W3 | `site_dr.foot_mu_eff(env, *, refresh: bool = False) -> Tensor (N, 6) float32`; `site_dr.action_delay_steps(env) -> Tensor (N,) float32`; `site_dr.apply_prop_noise_(obs_buf: Tensor (N, 89), level: float, generator: torch.Generator) -> None`; `site_dr.PROP_NOISE_SALT`. W3's applier writes obs-term param `"prop_noise"` (float); W2's term consumes it (§4.9). |
| W2 → W1/W3/W5 | `omni_knobs.apply_omni_knobs` gains, after `_pk.apply_payload_knobs(cfg, env)` and before `_mk.apply_motion_knobs(cfg, env)` (the last three calls stay last), exactly: `_refuse_v2_head_extensions(env)` (W2, §4.2), `_ol.apply_obs_layout_knobs(cfg, env)` (W2), `_sdr.apply_site_dr_knobs(cfg, env)` (W3), `_stk.apply_site_task_knobs(cfg, env)` (W5). Each module is path-loaded like `payload_knobs` (`_OBS_LAYOUT_PY` / `_SITE_DR_KNOBS_PY` / `_SITE_TASK_KNOBS_PY`, module names `crab_hex_omni_obs_layout`, `crab_hex_omni_site_dr_knobs`, `crab_hex_omni_site_task_knobs`) and its `*_VAR` names and parser table are re-exported under the exact names of §1.2 (the driver whitelist reads `dir(omni_knobs)`; the driver's parser table spreads the re-exported dicts). Signature of every applier: `apply_*(cfg, environ) -> None`. |
| W1 → W3 | `site_dr_knobs.parse_friction_floor(environ) -> float \| None` (the lower bound of `KRABBY_SITE_FOOT_FRICTION`, or None when unset) — the ramp cap (§3.3). |
| W5 → W1 | `site_reach.reach_limits()["toe_envelope"] -> (ax_m, ay_m)`: max \|x\| and max \|y\| of the toe (body frame, from the chassis centre) over the yaw × rod grid at h0, all legs. W5 writes `ENVELOPE_AX_M = ax + 0.25`, `ENVELOPE_AY_M = ay + 0.25` (swing margin) as literals in `site_task_math` once `fk_reach.json` exists (placeholders 0.80 / 1.20 until then); a W5 test recomputes them from `reach_limits()` (§7.4). |
| W3 → W5 | W3's `test_site_dr.py` pins `site_keys.EVAL_STRIP_KEYS == site_dr_knobs.EVAL_STRIP_VARS + site_task_knobs.EVAL_STRIP_VARS` (W5's constant, available from W5's skeleton). |
| W4 → W2 | `obs_layout.blocks`, `block_slices`, `terrain_slice`, `total_width`, `flat_reading`, `ablate_terrain`, `scan_grid_points`, `patch_offsets`, `network_sizes` (§4). |
| W4 → W1 | `site_raster.load_layers_dump(path) -> dict`, `site_raster.world_pixel(...)`, KIND constants (§2). |
| W4 → W5 | `site_task_math.blocker_mask_dilated`, `chassis_points`, `blocker_contact`, `void_fraction`, `sole_points`, `near_edge`, `edge_points` (§7.5). |
| W4 → W3 | `site_keys.eval_strip_keys() -> tuple[str, ...]` (§9). |
| W5 → W1 | the whole `site_raster` API, plus `generator.site_*` per-tile arrays through `SiteLayers` (§2.3). |

### 1.2 Knob names and parser tables (the W4 ← W1/W2/W3/W5 contract)

`run_candidates.py` whitelists every `KRABBY_*` value of a `*_VAR` attribute of `omni_knobs` (`dir(k)`, l.3320) and
builds its round-trip table `knob_parsers()` from EXPLICIT dict spreads (l.3241–3292: `**k.MOTION_KNOB_PARSERS`, …,
`**k.PAYLOAD_KNOB_PARSERS`); every whitelisted overlay key also needs an `OVERLAY_DUMP_CHECKS` entry (l.4195). So each
knob module exports exactly these names (in its skeleton, hour 0), and `omni_knobs` re-exports them under the SAME
names (W2):

| module (owner) | `*_VAR` constants (= value) | parser table | parsers (one arg: `text -> value \| None`) |
|---|---|---|---|
| `omni_terrain_knobs` (W1) | `SITE_MIX_VAR = "KRABBY_SITE_MIX"`, `SITE_DIFF_VAR = "KRABBY_SITE_DIFF"`; plus `SITE_GEOM = "site"` (a value, not a var) | `SITE_KNOB_PARSERS` | `parse_site_mix`, `parse_site_diff` |
| `obs_layout` (W2) | `OBS_LAYOUT_VAR = "KRABBY_OMNI_OBS_LAYOUT"`, `OBS_HIST_FRAMES_VAR = "KRABBY_OMNI_HIST_FRAMES"`, `SCAN_ABLATE_VAR = "KRABBY_OMNI_SCAN_ABLATE"` | `OBS_LAYOUT_KNOB_PARSERS` | `parse_layout`, `parse_hist_frames` (layout optional; the 3-under-v1 refusal is the applier's and the driver's composition check), `parse_scan_ablate` |
| `site_dr_knobs` (W3) | `SITE_GROUND_COMBINE_VAR`, `SITE_FOOT_FRICTION_VAR`, `SITE_FOOT_DYN_RATIO_VAR`, `SITE_FOOT_RESTITUTION_VAR`, `SITE_ACTION_DELAY_VAR`, `SITE_PROP_NOISE_VAR`, `SITE_ROD_SCALE_VAR`, `SITE_CAM_SCALE_VAR` (values = §6.1 names) | `SITE_DR_KNOB_PARSERS` | `parse_site_ground_combine`, `parse_site_foot_friction`, `parse_site_foot_dyn_ratio`, `parse_site_foot_restitution`, `parse_site_action_delay`, `parse_site_prop_noise`, `parse_site_rod_scale`, `parse_site_cam_scale` |
| `site_task_knobs` (W5) | `SITE_PROMOTE_VAR`, `SITE_CRASH_N_VAR`, `SITE_VOID_W_VAR`, `SITE_EDGE_W_VAR`, `SITE_BLOCKER_W_VAR`, `SITE_SLACK_VAR`, `SITE_IMPACT_VAR` (values = §7.1 names) | `SITE_TASK_KNOB_PARSERS` | `parse_site_promote`, `parse_site_crash_n`, `parse_site_void_w`, `parse_site_edge_w`, `parse_site_blocker_w`, `parse_site_slack`, `parse_site_impact` |

§4.3's code block uses these exact names. Every parser maps blank and its off spelling to None (the applier then writes
nothing) and raises `ValueError` on a malformed value; parse(format(v)) == v is W4's round-trip test. W4 adds the four
dicts to `knob_parsers()` and one `OVERLAY_DUMP_CHECKS` entry per var, auditing the "lands in" location of §9.
`SCAN_ABLATE_VAR` is eval-only (training cfgs refuse it, §5): W4 adds it to `FORBIDDEN_OVERLAY_KEYS` rather than to the
dump checks, so a recipe can never carry it.

## 2. The kind raster API (W1)

### 2.1 Pixel kinds (int8; `OMNI/mdp/site_raster.py`, pure)

```
KIND_GROUND=0  KIND_PIT=1  KIND_TRENCH=2  KIND_LEDGE=3  KIND_TERRACE=4  KIND_SNAG=5  KIND_STRADDLE=6
KIND_BLOCKER_CHEST=7  KIND_BLOCKER_WALL=8  KIND_RUBBLE=9  KIND_RAMP=10  KIND_FIELD_BLOCK=11  KIND_FIELD_PIT=12
KIND_RESERVED_SOFT=13  KIND_RESERVED_LOWMU=14  KIND_RESERVED_15=15        # P2; never emitted in phase 1
KIND_NAMES = ("ground", "pit", "trench", "ledge", "terrace", "snag", "straddle", "blocker_chest",
              "blocker_wall", "rubble", "ramp", "field_block", "field_pit", "soft", "lowmu", "reserved15")
VOID_KINDS = (KIND_PIT, KIND_TRENCH)                     # the void penalty and STOP-0 "foot over void"
BLOCKER_KINDS = (KIND_BLOCKER_CHEST, KIND_BLOCKER_WALL)  # slack, crash, gate e
```

A pixel's kind is the FEATURE stamped there, independent of roughness. Legacy field pits are `KIND_FIELD_PIT`, never
void (3–9 cm at the trained band).

Column (tile) kinds, also in `site_raster` (index = position, used for per-tile / per-env lookups):

```
SITE_KINDS = ("flat", "field_sparse", "field_dense", "pits", "trench", "ledge_down", "ledge_up", "terraces",
              "snags", "straddle", "chests", "walls", "rubble", "ramps")
SITE_SUBTERRAIN_KEYS = ("parkour_flat", "site_field_sparse", "site_field_dense", "site_pits", "site_trench",
                        "site_ledge_down", "site_ledge_up", "site_terraces", "site_snags", "site_straddle",
                        "site_chests", "site_walls", "site_rubble", "site_ramps")   # same order
POLICY_LEGACY, POLICY_CROSS, POLICY_VOID, POLICY_BLOCKER = 0, 1, 2, 3
SITE_KIND_POLICY = (0, 0, 0, 2, 2, 1, 1, 1, 1, 1, 3, 3, 1, 1)                       # §7.2
```

`"parkour_flat"` keeps its load-bearing name.

### 2.2 Emission (decorator + generator)

- **Body contract (W1, `TER/utils.py`).** A raw body may now return FIVE values
  `(z, goals, goal_heights, riser, layers)`: `riser` is the int16 riser field, which is what the 4th value already
  is for the field (the stamped heights; ramp cells contribute 0 so ramps get no vertical risers). `layers` is a dict in the
  body's own pixel frame (the decorator-reduced 124 × 124 tile):
  `{"kind": int8, "level": int16, "surface0": int16, "material": int8, "tile": {"cross_r": float, "d": float,
  "centre_level_m": float}}`. `level` = the walkable level (vertical units, no features, no roughness);
  `surface0` = the pre-roughness surface (level + every feature, ramps included); `material` = zeros (P2 classes).
- The wrapper pads each array into the bordered frame (border pixels: kind `KIND_GROUND`, level 0, surface0 0,
  material 0) and returns EIGHT values: the seven of today plus `layers_full` (same dict, bordered arrays, `tile`
  unchanged). 3- and 4-value bodies take today's path byte for byte (6 / 7 values).
- **Generator (`TER/parkour_terrain_generator.py`).** `_get_terrain_mesh` returns 8 (`layers = out[7] if len(out) > 7
  else None`); both generation loops unpack it and call `_store_site_layers(row, col, layers)`. Every `site_*`
  attribute is initialised to `None` in `__init__` BEFORE `super().__init__(cfg=cfg, device=device)`, next to
  `self.block_masks = None` (`parkour_terrain_generator.py:27-30`): the generation loops run inside the base
  constructor, so `_store_site_layers` must find the attributes already there. Lazily, on the first
  non-None: `self.site_kind` int8 `(R, C, W, L)` (init `KIND_GROUND`), `self.site_level` int16, `self.site_surface0`
  int16, `self.site_material` int8 (init 0), `self.site_cross_r` float32 `(R, C)` (init NaN), `self.site_d` float32
  `(R, C)` (NaN), `self.site_centre_level_m` float32 `(R, C)` (0). All stay `None` on ring / field / flat-only
  generators (no new array, as `block_masks`).

### 2.3 Global assembly and GPU cache (`site_raster`)

```python
SITE_LAYERS_ATTR = "_krabby_site_layers"      # env attribute; False = "looked, none"

@dataclass(frozen=True)
class TileFrame:
    size_xy: tuple[float, float]; hs: float; vs: float; tile_px: tuple[int, int]; grid_rc: tuple[int, int]

@dataclass
class SiteLayers:
    kind: Tensor            # (R*W, C*L) int8, env.device
    level_m: Tensor         # (R*W, C*L) float32 metres
    surface0_m: Tensor      # (R*W, C*L) float32 metres, pre-roughness
    material: Tensor        # (R*W, C*L) int8 (P1 zeros)
    surface_m: Tensor       # the omni_clearance global height field (metres, roughness included)
    support_m: Tensor       # P1: THE SAME OBJECT as surface_m (asserted `is`); P2: soft cells lowered
    tile_kind: Tensor       # (R, C) int8 index into SITE_KINDS (from terrain_names), -1 if not a site key
    tile_cross_r: Tensor    # (R, C) float32, NaN = no crossing
    tile_d: Tensor          # (R, C) float32 site difficulty
    tile_centre_level_m: Tensor   # (R, C) float32
    frame: TileFrame

def global_layer(per_tile: np.ndarray) -> torch.Tensor      # (R, C, W, L) -> (R*W, C*L), the
                                                              # exposure_stats.global_height_field assembly
def site_layers(env) -> SiteLayers | None                     # built once on env.device, cached on SITE_LAYERS_ATTR
def layer_under(layer, x_w, y_w, tile_centre_w, row, col, frame, off_value) -> Tensor
def kind_under(env, x_w, y_w) -> Tensor      # int8, shape of x_w; KIND_GROUND off-terrain or without site layers
def level_under(env, x_w, y_w) -> Tensor     # float32 m; 0.0 off-terrain or without site layers
def surface_under(env, x_w, y_w) -> Tensor   # float32 m; ANY omni generator (the omni_clearance cache); 0 off-terrain
def support_under(env, x_w, y_w) -> Tensor   # P1 == surface_under; the P2 name
def world_pixel(x_w, y_w, frame, terrain_origins) -> (gx, gy, on_terrain)   # numpy or torch; no own tile needed
def dump_site_layers(env, path) -> None       # CPU npz (§2.5)
def load_layers_dump(path) -> dict
def make_test_layers(kind, level_m, surface0_m, frame, **tile) -> SiteLayers    # CPU, for every worker's tests
```

- **Frame.** World xy (metres) in; the own tile is the omni `base_parkour` term's (`env_origins[:, :2]`,
  `terrain.terrain_levels`, `terrain.terrain_types`) and the pixel is `omni_exposure.tiled_pixel_index` (seam-aware,
  nearest pixel, no interpolation): exactly `omni_clearance.terrain_height_under`'s lookup. `x_w`, `y_w` may be `(n,)`
  or `(n, k)`; the output has their shape.
- **dtypes.** CPU arrays keep int8 / int16 vertical units; GPU `level_m` / `surface0_m` are float32 `= int16 × vs`;
  `kind` / `material` stay int8.
- `surface_m` is fetched through `omni_clearance._height_field_m(env, term)` (the existing cache
  `_krabby_omni_height_field_m`), never a second copy.
- `world_pixel` reproduces `tiled_pixel_index` for a point on any tile from `terrain_origins` (R, C, 3) alone (tile
  `r = floor((x − (o[0,0,0] − sx/2)) / sx)`, pixel `round(local / hs)` clamped); the test pins equality with the
  own-tile lookup on 10⁴ random points.

### 2.4 "Support vs nominal" (reserved for P2)

P1 has one physical surface. `surface_m` is the ray-cast / nominal surface (what the scan, the foot patches and any
camera see: the mesh); `support_m` is where a loaded foot comes to rest. In P1 they are the same tensor
(`support_m is surface_m`, tested). P2's soil model lowers `support_m` on soft `material` cells (lowered colliders
under the nominal ray-cast mesh) without touching `surface_m`; every P1 reader names the one it means
(`surface_under` for perception, `support_under` for contact geometry) so P2 changes no call site. `material` and
`KIND_RESERVED_*` exist for P2 friction / soil classes and are never non-zero in P1.

### 2.5 CPU dump (`dump_site_layers`)

npz: `kind`, `level`, `surface0`, `material` (global int arrays), `height_field` (global int16), `vs`, `hs`,
`size_xy`, `tile_px`, `grid_rc`, `terrain_origins` (R, C, 3), `tile_kind`, `tile_cross_r`, `tile_d`,
`tile_centre_level_m`, `terrain_names` (R, C str), `site` (bool: False on a non-site generator; then only the
height field and frame are written), `mix` (str), `site_d_range`, `gen_d_range`. W4's wrapper writes it once per row.

## 3. Site terrain (W1)

### 3.1 Geometry knob and installation

- `KRABBY_FLAT_TERRAIN_GEOM=site` (existing variable, new value). `omni_terrain_knobs`: `SITE_GEOM = "site"`,
  `OMNI_GEOMS = ("ring", "field", "site")`. `install_omni_terrain_generator` installs `copy.deepcopy(
  OMNI_SITE_TERRAINS_CFG)` for `site` (unchanged for ring / field).
- `require_omni_geom` under `site`: `KRABBY_RING_*` refused (as today under field); `KRABBY_FIELD_*` ALLOWED (they
  configure the legacy-field columns). Under ring / field: today's rules, plus §3.7.
- `apply_omni_ring_knobs` dispatches `site` to a new `apply_omni_site_knobs(cfg, environ, classes=None)`: class
  assertion (every sub-terrain is flat, `OmniSiteFieldTerrainCfg` or `OmniSiteTerrainCfg`, keys exactly
  `SITE_SUBTERRAIN_KEYS`), the FIELD_* knobs on the two legacy keys (`apply_field_geometry` on the filtered
  `{site_field_sparse, site_field_dense, parkour_flat}` mapping), the mix (§3.4), the d mapping (§3.2), the pad radius
  (`KRABBY_FIELD_PAD_R` or 1.7 on EVERY sub-terrain), roughness cap (§3.6), ramp cap (§3.3), the radius sync
  (`clear_radius_m` = pad, `ring_outer_radius_m` = 4.80), `events.reset_root_state.params["spawn_level_z"] = True`
  (§3.8), and refusal of `KRABBY_RSI_FRAC > 0` (RSI frames are flat-ground absolute z; every F19 stage sets 0).
- `OMNI_SITE_TERRAINS_CFG` (`TER/omni/config/omni_site.py`): the field generator's tile size 10 × 10, `border_width`
  20, `num_rows` 10, `num_cols` 20 (rewritten from the mix), `horizontal_scale` 0.08, `vertical_scale` 0.005,
  `slope_threshold` 1.5, `difficulty_range` (0, 1), `curriculum` True, `sub_terrains` in `SITE_SUBTERRAIN_KEYS` order:
  `parkour_flat = OmniFlatTerrainCfg(clear_radius=1.7, ring_outer_radius=4.80)`, `site_field_sparse /
  site_field_dense = OmniSiteFieldTerrainCfg(n_blocks=14 / 28)`, and `site_<kind> = OmniSiteTerrainCfg(kind=<kind>)`.
- `OmniSiteFieldTerrainCfg(OmniFieldTerrainCfg)`: `function = site_terrains.omni_site_field_terrain` = `field_layout`
  + padding + roughness, byte-identical heights to `omni_field_terrain` at the same RNG state (tested), plus layers
  (kind `FIELD_BLOCK` where `raw > 0`, `FIELD_PIT` where `raw < 0`; level 0; `cross_r` NaN). Being a subclass, the
  parkour term's `field_mode` (exact occupancy, seam-aware lookups, field keys) switches on for site generators.
- `OmniSiteTerrainCfg(ExtremeParkourRoughTerrainCfg)`: `function = site_terrains.omni_site_terrain`; fields `kind:
  str`, `clear_radius: float = 1.7`, `ring_outer_radius: float = 4.80`, `field_margin: float = 0.16`,
  `noise_range = (0.02, 0.02)`, `vertical_edges = True`, `site_d_range = (0.0, 1.0)`, `gen_d_range = (0.0, 1.0)`,
  `ramp_max_deg = 20.0`, `max_tries = 64`. The pure body `site_layout(rng, d_site, cfg) -> SiteLayout(raw, riser,
  kind, level, surface0, cross_r)` dispatches on `cfg.kind` to one function per kind (§3.3), reusing
  `omni_terrains._oriented_box_mask`, `_yawed_half_extents`, `_dilate_square`, `_tile_pixel_dims`,
  `_sector_anchor_goals` (imported, not copied).

### 3.2 Site difficulty

`KRABBY_SITE_DIFF=lo:hi` (default `0:1`; `0 <= lo <= hi <= 1`). The generator passes each tile its difficulty `d`
within `gen_d_range = tg.difficulty_range` (set by the forward block's `KRABBY_FLAT_TERRAIN_DIFF`, which keeps
meaning the LEGACY field's band). Site kinds use `u = (d − D_lo) / (D_hi − D_lo)` (`u = 0` if the band is degenerate,
< 1e-9) and `d_site = lo + (hi − lo) u`. In curriculum mode `u = row / 9` exactly, so every kind spans its whole ladder
over the 10 levels whatever DIFF is; in an eval row (random mode) `d_site ~ U(lo, hi)`. The applier writes both
ranges into every `OmniSiteTerrainCfg`.

**Ordering (what the site applier sees).** `install_omni_terrain_generator` runs FIRST in the omni env
`__post_init__`, before `super().__post_init__()`; the forward MODE-light block then runs on the installed site
generator and rewrites `tg.curriculum = False` (back to True only with `KRABBY_FLAT_TERRAIN_CURRICULUM=1`, as for the
field), `tg.difficulty_range` (from `KRABBY_FLAT_TERRAIN_DIFF`), every sub-terrain's `proportion` and `noise_range =
(0.02, 0.02)`, and calls `_apply_crab_hex_bridge_shallow_parkour_geometry`, which keys on forward sub-terrain names and
is inert here (`crab_hex_env_cfg.py:353-368, 639-660`). The site applier runs later, inside `apply_omni_knobs`; it
reads `gen_d_range = tg.difficulty_range` there and REWRITES the proportions from the mix (§3.4), which is why
`FLAT_FRAC` is reported as ignored. The `curriculum True` in §3.1's generator cfg is only the class value; the effective
mode follows the CURRICULUM knob, as on the field.

### 3.3 Kinds, ladders, layouts (tile-centre frame, metres; `R_pad` = pad radius, default 1.7)

Every ladder is `lo + (hi − lo) d_site` with the PLAN's endpoints. Every feature pixel lies inside the ±4.80 square
(the field's yawed-extent rule) and the level is 0 on every pixel with `max(|x|, |y|) >= 4.40` (**seam rule**: tiles
meet at level 0, so no seam cliff). `R_cross` is per tile (`layers["tile"]["cross_r"]`).

| kind | pixel kind | layout | ladder | R_cross |
|---|---|---|---|---|
| pits | PIT | square pits, yaw U(0, π), side `s·U(0.9, 1.1)`, inside the annulus 2.0 ≤ r ≤ 3.6; count `round(0.40 × annulus area / s²)` (cover 0.40, ≤ 120); ≥ 2 px clear ground between pits; centre redrawn up to `max_tries` then skipped (counted) | side s = 0.30→0.70; depth 0.10→0.40 | 4.1 |
| trench | TRENCH | one continuous annulus centred r_c = 2.4, width w | w = 0.15→0.45 (≤ `GAP_CAP`); depth 0.10→0.45 | r_c + w/2 + 0.5 |
| ledge_down | LEDGE (pad disc) | disc r ≤ R_pad raised by h | h = 0.05→0.35 (≤ `DROP_CAP`) | R_pad + 1.5 |
| ledge_up | LEDGE | disc r ≤ R_pad sunk by h | h = 0.05→0.30 (≤ `RISE_CAP`) | R_pad + 1.5 |
| terraces | TERRACE (rings ≠ 0) | risers at r = 1.7, 2.3, 2.9, 3.5; levels from the pad outwards: down variant 0 → −a → −2a → −a → 0, up variant 0 → +a → +2a → +a → 0, variant per tile p = 0.5 | riser a = 0.05→0.20 | 4.0 |
| snags | SNAG | two rings (rails / pipes) at r = 2.2 and 3.0, width 0.16 m | h = 0.03→0.20 | 3.5 |
| straddle | STRADDLE | one ring at r_c = 2.6, width w ~ U(0.25, 0.45) per tile | h = 0.15→0.70 (≤ `STRADDLE_CAP`) | r_c + w/2 + 0.5 |
| chests | BLOCKER_CHEST | n = 4 + round(3 d) boxes, centre 2.4 ≤ r ≤ 4.2, yaw U(0, π); chest footprint U(0.6, 1.2) × U(0.6, 0.8), table (p 0.3) U(1.2, 2.0) × 0.8; pairwise footprint clearance ≥ 2.5 m | h = 0.60→1.20 (±0.05, clipped) | NaN |
| walls | BLOCKER_WALL | k = 2 + round(2 d) tangential segments at r ~ U(2.6, 3.4), thickness 0.20 m; angular coverage at the wall radius ≤ 0.5 and every gap between segment ends ≥ 2.5 m (chord); never a closed ring | length 1.0→4.0 (±0.2); h = 0.80→2.00 | NaN |
| rubble | RUBBLE (all band cells) | annulus 2.0 ≤ r ≤ 3.6 tiled by 0.32 m (4 px) axis-aligned cells, each U(0, h_max) quantised to `vs` | h_max = 0.05→0.25 | 4.1 |
| ramps | RAMP (slopes + plateau) | berm: up-slope 2.0 ≤ r < 2.6, plateau 2.6 ≤ r < 3.0, down-slope 3.0 ≤ r < 3.6; height H = 0.6 tan α (≤ 0.22) | α = 5°→20°, capped at `ramp_max_deg` | 4.1 |

- **Ramp cap ("capped by friction").** `ramp_max_deg = min(20, degrees(atan(μ_floor)) − 3)` where `μ_floor =
  site_dr_knobs.parse_friction_floor(environ)` when the site foot friction is armed, else 20 (the nominal effective
  floor 0.8 holds 20°). With μ_floor 0.25 the cap is 11.0°.
- **Risers.** Every feature edge is vertical: the decorator's `riser` field is the stamped feature + level heights
  with ramp cells contributing 0 (`convert_height_field_to_mesh(riser_field=...)`, as the field's `wall` mode).
- **Blockers vs straddle (PLAN item 12).** Disjoint by construction and tested: a straddle object's crossing width is
  ≤ 0.45 m (stepped over in one swing, body above it: body bottom ≈ 1.05 − 0.159 = 0.89 m > 0.70) and its height
  ≤ 0.70; a chest / table has BOTH footprint sides ≥ 0.60 m and h ≥ 0.60; a wall has h ≥ 0.80. Test: no straddle
  object satisfies the blocker rule `(min side ≥ 0.6 ∧ h ≥ 0.6) ∨ h ≥ 0.8` and every blocker does; kind ids differ.

### 3.4 Column allocation (`KRABBY_SITE_MIX`)

- Grammar: `name=count[,name=count]...`, whitespace around tokens allowed; `name ∈ SITE_KINDS`; `count` a
  non-negative integer (floats refused); duplicates refused; total in [1, 40]; kinds omitted = 0.
  `parse_site_mix(text) -> dict[str, int]` in `SITE_KINDS` order.
- Default when unset under `site`: `DEFAULT_SITE_MIX = "flat=4,field_sparse=2,field_dense=2,pits=2,trench=1,
  ledge_down=1,ledge_up=1,terraces=1,snags=1,straddle=1,chests=1,walls=1,rubble=1,ramps=1"` (20 columns: flat 0.2,
  legacy field 0.2, hazards 0.6; pits get 2 as the holes-row kind).
- Application: `tg.num_cols = total`; each sub-terrain's `proportion = count / total` in `SITE_SUBTERRAIN_KEYS` order
  (zero-count keys stay declared with proportion 0). The generator's curriculum rule (`index / num_cols + 0.001 <
  cumsum(p)`) then gives each kind exactly `count` consecutive columns in canonical order, and the importer spreads
  envs evenly over columns, so the env share of a kind is `count / total`. Tested on the default and on 200 random
  mixes (total ≤ 40). `KRABBY_FLAT_TERRAIN_FLAT_FRAC` is superseded under `site` (print the `ignored` line).

### 3.5 Forced crossing

Ring kinds (trench, ledges, terraces, snags, straddle, rubble, ramps): 100 % of 720 rays from the tile centre
(0.5° apart, traced pad → `R_cross` in 0.02 m steps) cross the hazard (a hazard-kind pixel, or for ledges / terraces a
level change ≥ the riser − 0.01 m). Pits: ≥ 0.80 of rays hit a pit pixel at every d (seeded, 20 tiles per d in
{0, 0.5, 1}). Blockers: at most 0.60 of rays hit a blocker pixel and at least one angular gap has a chord ≥ 2.5 m at the
blocker radius; walls never close a ring. Distances 2.0–2.6 m start the hazard 0.3 m beyond the pad; the toe reach
from the pad centre is ≤ 1.46 m, so a spawn never touches a hazard.

### 3.6 Roughness

Site tiles use `noise_range = (0.02, 0.02)` (the shipped value the forward block writes in MODE light; ±2 cm, within
the PLAN's 1–3 cm cap). The applier refuses any site sub-terrain with `noise_range[1] > 0.03`. Roughness is added after
`surface0` / `riser` are taken, so it never enters the raster or raises a wall.

### 3.7 PLAN item 13 — geometry hangs on `KRABBY_FLAT_TERRAIN_GEOM`

`site` is a value of the existing variable, so every eval row picks its own geometry the way it does today
(`run_phases.eval_env_for` adds `TERRAIN_GEOM_REQUIRED` and the row manifest's `env:` block overrides it), and the
site terrain knobs are not `EVAL_CARRY` keys, so they never reach a row. If `KRABBY_SITE_MIX` / `KRABBY_SITE_DIFF` are
present under ring / field anyway (a hand-composed env), they are IGNORED with the `[KNOB] ... ignored (geometry is
<g>)` line, never refused. Site rows (`CAMP/manifests/scenarios_site.yaml`) set `GEOM=site` and their own mix / band.

### 3.8 Spawn on raised / sunken pads

`omni_events.reset_root_state_ring` gains `spawn_level_z: bool = False`. True (written only under `site`): the spawn z
gains `site_layers.tile_centre_level_m[terrain_levels[ids], terrain_types[ids]]` (0 without site layers). Today's
`origin[:, -1] = 0` path is untouched when False.

### 3.9 Plant caps and the FK reach check (`OMNI/mdp/site_reach.py`, pure numpy)

- Model: `FWD/mdp/crab_hex_foot_fk.leg_points` (A15+B mount, the left-leg sim convention, `sy` for right legs),
  `FWD/mdp/crab_hex_linkage` (rod windows 0.45–0.65 m; `hip_angle_from_length`, `knee_angle_from_length(λk, θh)`),
  `crab_hex_dimensions` (yaw throw ±25°, sim joint limits), path-loaded. Body level at h0 = 1.05 m above the support
  (`GROUND_OFFSET_FROM_ROOT_M`); grid: yaw 11 × hip rod 41 × knee rod 41 per leg, clipped to the joint limits.
- Per leg (ρ = horizontal toe distance from the mount, ρ0 at the default pose; z = toe height above the support):
  `rise_max` = max z over samples with |ρ − ρ0| ≤ 0.25, minus 0.05; `drop_max` = −min z over the same band, minus
  0.05; `step_over_max` = max z over all samples, minus 0.05; `gap_lateral_max` = span of ρ over samples with |z| ≤
  0.02, minus 0.06 (pad width); `gap_fore_aft_max` = span of toe x over the same samples, minus 0.06.
- `reach_limits() -> dict` (per leg + min over legs, plus `toe_envelope = (max |x|, max |y|)` of the toe from the
  chassis centre over the whole grid, all legs, for W5's slack envelope, §1.1); CLI writes `CAMP/fk_reach.json` (`h0`,
  `per_leg`, `min`, `toe_envelope`, `caps`, `inputs_sha256`).
- Caps in `site_terrains.py`: `DROP_CAP_M = min(0.35, drop_max)`, `RISE_CAP_M = min(0.30, rise_max)`, `GAP_CAP_M =
  min(0.45, gap_lateral_max, gap_fore_aft_max)`, `STRADDLE_CAP_M = min(0.70, step_over_max − 0.05)`, written as
  literals once from the JSON. A test recomputes `reach_limits()` and asserts every cap ≤ its limit (a ladder top the
  plant cannot do fails the suite). Ladder values above a cap are clamped to it, and the clamp is recorded in the
  JSON's `caps` block. Caps are kinematic; payload does not enter (gate rows run at 0 kg).

### 3.10 Golden neutrality

Before ANY terrain edit, W1 captures `TESTS/fixtures/omni_field_golden.npz` from HEAD with
`gen_omni_field_golden.py` (the `gen_omni_ring_golden.py` technique): the decorated `omni_field_terrain` 7-tuple
(vertices, faces, origin, goals, goal heights, edge mask, heights, block mask) for (sparse 14, ramp, d 0.5), (dense 28,
wall, d 0.9), (holes-like: kinds 0:0:1, size scale 0.6, wall, d 0.8), seeded. The existing ring / flat goldens and
the new field golden must stay byte-identical; `omni_terrains.py` is not edited.

## 4. Observation layout v2 (W2)

### 4.1 Knobs (`OMNI/config/crab_hex/obs_layout.py`)

`KRABBY_OMNI_OBS_LAYOUT` ∈ {v1, v2} (default v1). `KRABBY_OMNI_HIST_FRAMES` ∈ {10, 3} (default 10; 3 refused under
v1). Both are env-side AND runner-side and both are `EVAL_CARRY` keys (§8.7).

### 4.2 Column map

v1 (unchanged; true layout, width 1149): prop 89 | scan 108 | priv_explicit 9 | priv_latent 53 | history 10 × 89.

v2 (width 1924):

| cols | block | content |
|---|---|---|
| 0–88 | prop (89) | the v1 per-step vector, except cols 11–12 (tile flags) = the constant field pair (1.0, 0.0) on every row, current step and history (§4.10) |
| 89–801 | scan (713) | 23 (x) × 31 (y) grid, flat index `k = iy·23 + ix` (IsaacLab `xy` ordering), body-yaw point `(−1.65 + 0.15 ix, −2.25 + 0.15 iy)` about the chassis body; value `clip(z_s − z_hit − 1.05, −1, 1)` |
| 802–951 | foot patches (150) | feet (FL, FR, ML, MR, RL, RR) × 5 (i) × 5 (j): col `802 + 25 f + 5 i + j`; sample `p = foot_xy + R(ψ)·((i − 2)·0.08, (j − 2)·0.08)`; value `clip(z_s − surface_under(p) − 1.05, −1, 1)` |
| 952–960 | priv_explicit (9) | `lin_vel_b × 2` (3), 0 (3), 0 (3) — unchanged |
| 961–1013 | priv_latent (53) | col 961 = `(m_body − 158.76) / 100`; com (3); friction of shape 0 (1); stiffness ratio (24); damping ratio (24) |
| 1014–1033 | reserved (20) | μ_eff static per foot (6, FL..RR); `payload_kg / 100` (1); realised action delay in policy steps (1); soil sinkage per foot (6, zeros in P1); soil stiffness per foot (6, zeros in P1) |
| 1034–1923 | history (890) | 10 × 89, oldest first; frame j at `1034 + 89 j` |

- `z_s` = `ray_sensor.data.pos_w[:, 2]` (the chassis-body z the scan already uses); `ψ` = `asset.data.heading_w`;
  NaN / inf handling as v1's `_get_heights` (`nan → 0, +inf → 1, −inf → −1`).
- The scan changes only the existing `height_scanner`'s pattern: `resolution = 0.15`, `size = [3.3, 4.5]` (23 × 31,
  symmetric about both body planes; offset stays `(0, 0, 20)`, `attach_yaw_only`). The re-centring offset 1.05 m is
  `−GROUND_OFFSET_FROM_ROOT_M` (a test greps the literal in `FWD/config/crab_hex/agents/parkour_mdp_cfg.py`), so flat
  ground at the settled stance reads ≈ 0, pits read positive, rises negative, ±1 m resolved.
- Foot patches refresh with the scan (the forward term's `common_step_counter % 5 == 0` refresh; the same 0.1 s
  staleness the scan has). They sample the cached height field (nearest pixel), not the mesh: within one pixel of a
  vertical riser a patch value can differ from a ray by up to the riser height (documented, not fixed).
- Feet resolve by name (`asset.find_bodies([f"{l}_Footpad" for l in FEET], preserve_order=True)`), never by sensor
  order. The contact proxy (cols 83–88) keeps its v1 sensor order.
- The scanner edit mutates the env cfg INSTANCE's `scene.height_scanner.pattern_cfg` (as `_apply_crab_height_scanner`
  does, `crab_hex_scene_cfg.py:299-301`), never a class default or a module-level object; the v1 `_resolve_layout`
  reads that instance live, so a mutated default would leak into every later v1 cfg in the process.
- Head extensions (`stand_obs`, `lpf_obs`, `stand_bit_clock`, `stand_proxy_hold`, `stand_mask`) are refused under v2
  (they assume v1 widths / offsets; no F19 stage uses them). `clock_hide` and `cmd_obs_scalar` are allowed.
  **Where the refusal reads (B5).** Those params are written by `_mk.apply_motion_knobs`, which runs AFTER the
  obs-layout applier, so the refusal cannot read params. `omni_knobs._refuse_v2_head_extensions(env)` (W2, called
  immediately before `_ol.apply_obs_layout_knobs`) reads the four environment variables `STAND_OBS_VAR`,
  `ACTION_LPF_OBS_VAR`, `STAND_PROXY_VAR`, `STAND_MASK_VAR` (already re-exported by `omni_knobs`) through the motion
  module's OWN parsers (`_mk.parse_stand_obs`, `_mk.parse_flag`, `_mk.parse_stand_proxy`, `_mk.parse_stand_mask`), so
  the `EVAL_CARRY` default `"0"` every eval row carries counts as off, and raises under v2 naming each armed one.
  Belt check: the v2 term's `__init__` raises if any of the five params is set, and its first `__call__` asserts the
  output width equals `total_width("v2")` (1924) with a message naming both numbers.

### 4.3 `obs_layout.py` (pure) — the one source every consumer reads

```python
OBS_LAYOUT_VAR, OBS_HIST_FRAMES_VAR, SCAN_ABLATE_VAR = ("KRABBY_OMNI_OBS_LAYOUT", "KRABBY_OMNI_HIST_FRAMES",
                                                        "KRABBY_OMNI_SCAN_ABLATE")
OBS_LAYOUT_KNOB_PARSERS = {OBS_LAYOUT_VAR: parse_layout, OBS_HIST_FRAMES_VAR: parse_hist_frames,
                           SCAN_ABLATE_VAR: parse_scan_ablate}                    # §1.2
LAYOUTS = ("v1", "v2"); HIST_FRAMES = (10, 3); ABLATE_MODES = ("off", "flat", "zero", "freeze")
N_PROP = 89; OBS_HISTORY_FRAMES = 10
SCAN = {"v1": dict(resolution=0.3, size=(2.4, 3.4), nx=9, ny=12, offset_m=0.3),
        "v2": dict(resolution=0.15, size=(3.3, 4.5), nx=23, ny=31, offset_m=1.05)}
SCAN_CLIP = 1.0
PATCH_N, PATCH_PITCH_M, FEET = 5, 0.08, ("FL", "FR", "ML", "MR", "RL", "RR")
MASS_REF_KG, MASS_SCALE_KG = 158.76, 100.0
RESERVED_V2 = (("mu_eff", 6), ("payload", 1), ("delay", 1), ("soil_sinkage", 6), ("soil_stiffness", 6))
TILE_FLAG_PAIR = (1.0, 0.0)
def blocks(layout) -> tuple[tuple[str, int], ...]    # v1: prop 89, scan 108, priv_explicit 9, priv_latent 53,
                                                       #     history 890; v2: §4.2 rows in order
def block_slices(layout) -> dict[str, slice]; def total_width(layout) -> int          # 1149 / 1924
def terrain_slice(layout) -> slice                    # v1 89:197; v2 89:952 (scan + patches)
def network_sizes(layout, hist_frames=10) -> dict     # see 4.4 (NETWORK slices; the estimator offsets too)
def estimator_io(layout) -> tuple[slice, slice]       # (input = :num_prop, write = num_prop+num_scan : +9), §4.4
def layout_record(layout, hist_frames) -> dict | None # None for v1
def parse_layout(text) / parse_hist_frames(text, layout=None) / parse_scan_ablate(text)
def scan_grid_points(layout) -> np.ndarray (n, 2)     # the grid_pattern formula, k = iy*nx + ix
def patch_offsets() -> np.ndarray (25, 2)             # (i, j) order, i major
def flat_reading(z_scanner, z_level, layout) -> Tensor   # clip(z_s - z_level - offset_m, -1, 1)
def ablate_terrain(block, mode, *, flat_value=None, frozen=None) -> Tensor   # §5; "off" returns block itself
```

### 4.4 Network blocks and the assert

`network_sizes("v1")` returns the LEGACY network slices `{num_prop: 75, num_scan: 132, num_priv_explicit: 9,
num_priv_latent: 41, num_hist: 10}` (documented as the T\* slicing, bug (a)); nothing is written for v1.
`network_sizes("v2", H)` returns `{89, 863, 9, 73, H}` and asserts `89 + 863 + 9 + 73 + 10 · 89 == 1924 ==
total_width("v2")` (the obs history stays 10 frames; only the history encoder input is H frames). The runner applier
(`rsl_rl_ppo_cfg._apply_obs_layout(cfg, environ)`, called last in all three omni runners' `__post_init__`, the student
runner included so a v2 teacher loads on Student-Play) writes these into `policy.actor`,
`policy.actor.state_history_encoder` and `estimator`, and sets the instance attribute `cfg.obs_layout =
layout_record("v2", H)` (`{"layout": "v2", "width": 1924, "hist_frames": H, "blocks": [...]}`, present in
`agent.yaml` for v2 only). Order, exactly: FlatWalk / Teacher runners `super().__post_init__()` →
`_repoint_symmetry` → `_apply_exploration_knobs` → `_apply_obs_layout`; Student runner
`_student_spec.apply_student_runner_knobs(self)` → `_apply_camera_layout(...)` → `_apply_obs_layout(self, os.environ)`.
The two layout knobs are NOT added to `STUDENT_RUNNER_KNOBS_REFUSED` (they must reach the student runner so
Student-Play `--policy-role teacher` builds a v2 teacher).

**Estimator offsets (B2).** The estimator input width and its write slice ALWAYS come from the network sizes, never
from the true layout: training writes `obs[:, num_prop + num_scan : + num_priv_explicit] = estimator(obs[:, :num_prop])`
with `num_prop` / `num_scan` read from the ESTIMATOR cfg (`ppo_with_extractor.py:423-425, 862-871`), and the harness's
teacher branch and `--canon` path do the same from `agent_cfg.to_dict()["estimator"]` (`eval_crab_hex_gait.py:1313-1316,
1042, 1716-1725`). `obs_layout.estimator_io(layout)` returns `(slice(0, num_prop), slice(num_prop + num_scan, num_prop +
num_scan + 9))` from `network_sizes`:

| layout | estimator input | estimator write | note |
|---|---|---|---|
| v1 (T\*) | `obs[:, 0:75]` | `obs[:, 207:216]` | forward estimator cfg `num_prop = 75`, inherited `num_scan = 132` (`crab_hex_rl_cfg.py:59`); 207:216 are TRUE priv_latent columns (com 3, friction 1, stiffness 5), bug (a) |
| v2 | `obs[:, 0:89]` | `obs[:, 952:961]` | equal to the true priv_explicit block, because v2's network slices are the true blocks |

`_apply_obs_layout` writes `num_prop`, `num_scan`, `num_priv_explicit`, `num_priv_latent` into `estimator` as well as
`policy.actor` (and `num_hist` into the actor and its `state_history_encoder`); a W2 test asserts the three agree.
`DefaultEstimator` is then built as `(num_prop = 89, num_priv_explicit = 9)` for v2 and is unchanged for v1.

**`in_features`.** `Actor.in_features = num_prop + num_scan + num_priv_latent + num_priv_explicit + num_prop · num_hist`
(`actor_critic_with_encoder.py:32`) is 1924 under v2 / H = 10 and 1301 under H = 3 (1007 for v1, not 1149: bug (a)). Its
only reader is `MOD/../exporter.py:97,164` (the dummy trace input of the forward exporter). That exporter is therefore
not valid for an H = 3 head (nor for any v2 head, which the omni export path handles separately); nothing in this
campaign exports a v2 head before P4.

- `OnPolicyRunnerWithExtractor.__init__`: when `train_cfg.get("obs_layout")` is a record, assert `num_obs ==
  record["width"]` and `num_prop + num_scan + num_priv_explicit + num_priv_latent + 10·num_prop == width`.
- `save()` adds `"omni_obs_layout": record` to the checkpoint dict for v2 only (v1 checkpoints unchanged). `load()`:
  the saved record (or the implied v1 when the key is absent) must equal the cfg's record (or v1 when the cfg has
  none), else raise naming the differing fields.
- `Actor.infer_hist_latent` already slices `obs[:, -num_hist·num_prop:]`; history is the last block in both layouts,
  so H = 3 reads the newest 3 frames with no Actor edit. `StateHistoryEncoder` gains `tsteps == 3`:
  `conv_layers = Sequential(Conv1d(3c, c, kernel_size=1), act, Flatten())` (output `3c`, matching `linear_output`).
- Under v2 the estimator (`DefaultEstimator(num_prop=89, num_priv_explicit=9)`, sizes from the estimator cfg the
  applier wrote) writes `obs[:, 952:961]` in training (`train_with_estimated_states`) and in the harness's teacher
  branch; under v1 it keeps writing `obs[:, 207:216]` from `obs[:, :75]`. Nothing else of the eval path changes.
- `OmniStudentStep.from_runner` refuses a runner whose cfg carries a v2 record ("the omni student is v1-only until
  P4"); the harness's `--policy-role teacher` branch never builds it.

### 4.5 Mass column (bug b)

v2 col 961 = `(m − 158.76) / 100` with `m` = the existing `get_masses()[:, body_id]` read (body link, payload and
mass DR included); 0–180 kg of payload maps to 0–1.8, inside the ±100 term clip. v1 keeps the raw mass (T\*).

### 4.6 Reserved-channel producers

- μ_eff (6): `site_dr.foot_mu_eff(env, refresh=...)` (§6.4). The term passes `refresh=True` on its first call after
  its first `reset()` (startup material events run after the observation manager's dimension probe, before the first
  reset); every later call returns the cached value (startup-mode materials never change).
- payload (1): `omni_events.payload_term(env)`; `payload_kg / 100` as float32 on the device; 0 when the payload is off.
- delay (1): `site_dr.action_delay_steps(env)` (§6.3): the realised per-env delay in policy steps.
- soil (12): exact zeros (P2 writes them).

### 4.7 Mirror v2 (`crab_hex_omni_mirror.py`)

`build_mirrors` reads `params["obs_layout"]` off the obs term (absent → v1, today's code byte for byte). v2 builds
`OmniMirrorV2(perm, sign, act_perm, act_sign, obs_dim=1924)` per plane, duck-typing `CrabHexMirror` in full:
attributes `obs_dim`, `obs_perm`, `obs_sign`, `act_perm`, `act_sign` (device tensors) and methods `mirror_obs` /
`mirror_actions` (out = `x[..., perm] * sign`, with the same `obs.shape[-1] != obs_dim` raise). The harness `--canon`
path reads `obs_dim` (`eval_crab_hex_gait.py:1606`) and both methods; the training augmentation reads the methods.

**Dispatch before `_resolve_layout` (B4).** The v2 branch is taken at the TOP of `build_mirrors`, after
`head_signs` / `extend_head` (which are then the unextended tables, §4.2) and BEFORE the `_fwd._resolve_layout` call:
that function infers the history length from `(obs_dim − n_prop − nx·ny − 14 − 2·nj) % n_prop` and raises on 1924
with the 713-ray scanner (remainder 1060, 1060 % 89 = 81). The v2 branch builds the name kwargs itself, with the same
expressions `_resolve_layout` uses: `joint_names = list(robot.joint_names)`, `action_joint_names` from the
`joint_pos` term's `_joint_names` (else `joint_names`), `contact_body_names = [n for n in
sensor.body_names if n.endswith("_Footpad")]` (sensor order), `device = uenv.device`. `_resolve_layout` stays the v1
path only. (Both the harness `--canon` path and the symmetry augmentation go through `build_mirrors`, so this one
branch covers both.)

- prop step map, priv_explicit and the 53 priv_latent columns: from a `_fwd.CrabHexMirror` built with those name
  kwargs, the plane's constants, `scan_nx = scan_ny = 1`, `history_length = 0` (`obs_dim` 152: its `obs_perm[:89]` is the step map;
  `obs_perm[90:152] − 90` is the 62-column priv map in local indices, re-based at col 952), so the head tables and
  joint / action / contact rules are the shipped ones (checked at HEAD);
- scan: `build_scan_permutation(23, 31, "xy", axis)`. This is exact: the v2 grid is symmetric (x ±1.65, y ±2.25).
  v1's grid is not (y runs −1.7 to 1.6), so T\*'s L/R scan mirror is off by 0.1 m; that is unchanged here;
- foot patches: `M_y`: `out[f, i, j] = in[LR(f), i, 4 − j]`; `M_x`: `out[f, i, j] = in[FA(f), 4 − i, j]`, signs +1;
- reserved: μ_eff and both soil blocks permuted by the plane's leg swap on `FEET`, +1; payload, delay +1;
- history: 10 copies of the step map.

The four- and two-image entry points are unchanged and dispatch through `build_mirrors`.

### 4.8 v1 stays bitwise

With every knob unset: the forward hook returns its argument (§4.9); the omni term's `_get_heights` /
`_get_priv_latent` overrides return `super()`'s tensor unchanged; no param is written; the mirror takes today's path;
no runner field is written, so T\* checkpoints load into the same network and act identically. Pinned by tests
(§10.2) and by main's config-dump diff and step-6 neutrality row.

### 4.9 Hooks

- `FWD/mdp/observations.py`: one hook, `obs_buf = self._obs_buf_hook(env, obs_buf)` immediately after the `torch.cat`
  that builds `obs_buf` (before `observations` is concatenated and before the history push); the base method returns
  its argument. Bitwise (same object).
- The omni term overrides it: under v2 write `TILE_FLAG_PAIR` into cols 11–12; if `self.prop_noise > 0`, call
  `site_dr.apply_prop_noise_(obs_buf, self.prop_noise, self._noise_gen)`. The noisy row is what the current step,
  the history and the estimator see.
- New `__call__` keyword params with off defaults: `obs_layout: str = "v1"`, `scan_ablate: str = "off"`, `prop_noise:
  float = 0.0`. All are construction-time (a changed value raises, as `stand_obs`).

### 4.10 Tile flags under v2 (a decision beyond the PLAN; see §11.2)

Cols 11–12 ("not flat tile" / "flat tile") are a non-deployable privileged cue and a blind shortcut ("be careful
here") that gate c would read as perception. v2 writes the constant field pair the omni student already writes
(`omni_student_step.TILE_FLAG_COLS`), so the v2 teacher and any later student see the same constant.

## 5. Scan ablation knob (W2)

`KRABBY_OMNI_SCAN_ABLATE` ∈ {off, flat, zero, freeze}, default off.

- **Where.** Inside the omni term's `_get_heights` override, i.e. at the forward term's 5-step refresh: the real
  terrain block is ALWAYS computed first (same sensor reads in every mode), then replaced, after its ±1 clip. The
  terrain block is never in the history, never read by the estimator, and noise never touches it.
- **Columns.** Terrain columns only: v1 `[89, 197)`, v2 `[89, 952)` (scan and foot patches).
- **flat** (gate mode): every terrain column = `flat_reading(z_s, level_under(env, x_s, y_s), layout)`, with
  `(x_s, y_s, z_s)` the scanner `pos_w` at the refresh, i.e. the body height above the NOMINAL ground under the body
  centre (PLAN item 8). The nominal ground is the level raster (§2.2): the walkable level without features or
  roughness; 0 on ring / field / flat generators (their base plane). It is not the median of the feet, which jumps
  when feet are in a pit, and not the surface under the body, which jumps over a pit. Each layout uses its own offset,
  so this is that layout's own flat-ground reading at the current stance height.
- **zero:** all terrain columns 0.0. **freeze** (report-only): per env, not global (B6). The terrain block refreshes
  for ALL envs every 5 steps (`common_step_counter % 5 == 0`, `FWD/mdp/observations.py:217-227`) while resets are
  per env at arbitrary steps. The term (freeze mode only) allocates `_frozen (N, n_terrain)` float32 and
  `_frozen_valid (N,)` bool (False); its `reset(env_ids)` calls `super().reset(env_ids)` and clears
  `_frozen_valid[env_ids]`; at each refresh, `capture = ~_frozen_valid` rows copy the live (clipped) block into
  `_frozen` and set valid, and the returned block is `_frozen` on every row (just captured or held). Between a reset and
  that env's first refresh it sees the held pre-reset block, the same ≤ 4-step staleness the live scan has (the
  history reset `episode_length_buf <= 1` is unaffected; the terrain block is not in the history). W2's test resets a
  subset of envs between refreshes and checks each env's block equals its own first post-reset capture.
- **Eval-time only.** Read from the process environment at config build, i.e. it must be in the row's env file
  before Kit starts and is never toggled at runtime. The applier writes `params["scan_ablate"]` only when ≠ off and
  refuses it unless `type(cfg).__name__` ends in `PLAY` (training cfgs raise). It is not an `EVAL_CARRY` key: ablated
  twin rows set it in their manifest scenario `env:` block (§8.6).

## 6. Site physics DR (W3)

### 6.1 Knobs (`OMNI/config/crab_hex/site_dr_knobs.py`, pure; all default unset = off)

| knob | value | PLAN dose | writes |
|---|---|---|---|
| `KRABBY_SITE_GROUND_COMBINE` | `average` \| `multiply` | multiply | `multiply`: `scene.terrain.physics_material.friction_combine_mode = "multiply"`, `.restitution_combine_mode = "max"`, and the same on `sim.physics_material` (asserted equal afterwards). `average` = off |
| `KRABBY_SITE_FOOT_FRICTION` | `lo:hi`, 0.05 ≤ lo ≤ hi ≤ 2.0 | 0.25:1.25 | arms `events.site_foot_material` (startup); REQUIRES `GROUND_COMBINE=multiply`, `FOOT_DYN_RATIO` and `FOOT_RESTITUTION` |
| `KRABBY_SITE_FOOT_DYN_RATIO` | `lo:hi`, 0 < lo ≤ hi ≤ 1 | 0.7:1.0 | that event's `dyn_ratio_range` (refused without FOOT_FRICTION) |
| `KRABBY_SITE_FOOT_RESTITUTION` | `lo:hi`, 0 ≤ lo ≤ hi ≤ 1 | 0:0.5 | that event's `restitution_range` (refused without FOOT_FRICTION) |
| `KRABBY_SITE_ACTION_DELAY` | `lo:hi` integers, 0 ≤ lo ≤ hi ≤ history_length − 1 (7) | 0:2 | `actions.joint_pos.site_delay_range` (instance attribute); refused unless `actions.joint_pos.use_delay` is True (every phase mode sets it) |
| `KRABBY_SITE_PROP_NOISE` | float in [0, 2] (0 = off) | 1.0 | obs-term param `"prop_noise"` |
| `KRABBY_SITE_ROD_SCALE` | `lo:hi`, 0.5 ≤ lo ≤ hi ≤ 1.5 | 0.8:1.2 | `actions.joint_pos.site_rod_scale` |
| `KRABBY_SITE_CAM_SCALE` | `lo:hi`, 0.5 ≤ lo ≤ hi ≤ 1.5 | 0.8:1.2 | `actions.joint_pos.site_cam_scale` |

`EVAL_STRIP_VARS` = all eight. `parse_friction_floor(environ)` (for W1). The DR is staged in the spec: the site stage
onward (site → p3a → p3b via `overlay_from`); s1–c6x keep F19's DR.

### 6.2 Friction and restitution (PLAN item 3)

- PhysX combines two materials with the higher-priority mode (average 0 < min 1 < multiply 2 < max 3). The robot's
  shapes keep the USD material's mode (`PlyWood`, no `physxMaterial:*CombineMode` → average); the ground switched to
  `multiply` therefore wins, and effective μ = `1.0 × μ_foot` = the foot draw. Ground restitution is 0 (the
  `RigidBodyMaterialCfg` default), so a `multiply` restitution combine would give 0; the knob sets the ground's
  restitution mode to `max`, giving effective e = `max(0, e_foot)` = the foot draw.
- `site_dr.site_foot_material` (class event, startup, appended after `physics_material`, so the existing all-shape
  draw happens first and the six footpad shapes are then overwritten): per env ONE draw shared by its six feet
  (§11.2): μs ~ U(lo, hi), μd = μs · U(r_lo, r_hi), e ~ U(e_lo, e_hi), private generator (salt `SITE_FOOT_SALT`);
  feet by name in `FEET` order; writes `(μs, μd, e)`; stores the realised `(N, 6, 3)` float32 on
  `env._krabby_site_foot_material` (CPU).
- **Shape map.** The event builds its OWN per-link shape map in `__init__` (it never reads the shipped event's
  state): for each `root_physx_view.link_paths[0]`, `create_rigid_body_view(path).max_shapes`, summed and asserted equal
  to `root_physx_view.max_shapes` (the loop at `LIB/envs/mdp/events.py:339-352`); a foot's shapes are
  `[Σ shapes of earlier links, + its own)` in articulation body order, the foot body index from
  `asset.find_bodies(f"{l}_Footpad")`. (The review read the shipped event as taking its all-shape branch because
  `".*"` collapses to `slice(None)`; at HEAD it does not — `scene_entity_cfg.py:254` compares the PATTERN list
  `[".*"]` with `entity.body_names`, so the per-body branch runs — but both branches write the same thing: ONE bucket
  per env on every shape, μd = μs, restitution from the default `restitution_range (0, 0)`. Building our own map is
  right either way.)
- Side effect, documented: under `multiply`, non-foot shapes' effective friction becomes `1.0 × U(0.6, 2.0)` (the
  existing draw) instead of `(1 + U(0.6, 2.0)) / 2`.

### 6.3 Action delay, rod speed, cam effort (`FWD/mdp/parkour_actions.py`)

All read through `getattr(cfg, "site_…", None)`; None = today's code, bitwise.

- `__init__`: `self.nominal_delay_steps = float(first(cfg.action_delay_steps)) if cfg.use_delay else 0.0` (read
  before any pop; int or list accepted); per-env buffers `self._site_delay` (N,) long, `self._rod_scale` (N, 1),
  `self._cam_scale` (N, 1), created only when armed; nominal cam actuator tensors captured (`effort_limit`,
  `_saturation_effort` of the actuator owning `*_Body_CamShaft_*`; refuse if they are not `(N, 6)` tensors).
- `reset(env_ids)`: draws for the reset rows (private generator, salt `SITE_ACT_SALT`): delay ~ U{lo..hi}, rod scale
  ~ U(lo, hi), cam scale ~ U(lo, hi); cam rows written `effort_limit[ids] = nom[ids] · s`, `_saturation_effort[ids] =
  nom_sat[ids] · s`.
- `process_actions`: with `_site_delay` set, `raw = history[arange(N), H − 1 − delay]`; otherwise the scalar
  `self.delay` path unchanged.
- `_apply_pitch_linkage`: with `_rod_scale` set, `max_step = SPEED · dt · self._rod_scale` (tensor bounds); otherwise
  unchanged.
- `realised_delay_steps() -> (N,) float32`: per-env when armed, else `self.delay` if set and `use_delay`, else
  `nominal_delay_steps`. `self.delay` does not exist until the first `process_actions` (it is created by the first
  `pop(0)` of `self._action_delay_steps`, which ALIASES `cfg.action_delay_steps`, `joint_actions.py:29, 39-41`), and
  the observation manager's dimension probe calls the obs term before any step: so the fallback is
  `getattr(self, "delay", None)` → `nominal_delay_steps` when absent, broadcast to (N,). `nominal_delay_steps` is read
  in `__init__` from the cfg list before any pop (the pop mutates the cfg list itself).

### 6.4 Producers (`OMNI/mdp/site_dr.py`)

```python
COMBINE_PRIORITY = {"average": 0, "min": 1, "multiply": 2, "max": 3}
def combine(a, b, mode) -> Tensor                          # average / min / multiply / max
def effective(a, mode_a, b, mode_b) -> Tensor              # the higher-priority mode applied
def foot_mu_eff(env, *, refresh: bool = False) -> Tensor   # (N, 6) float32 device: effective static mu per foot,
    # foot mu from env._krabby_site_foot_material if present else get_material_properties()[:, foot_shapes, 0];
    # ground mu and both modes from env.cfg.scene.terrain.physics_material; foot mode "average"
def action_delay_steps(env) -> Tensor                      # (N,) float32: action term realised_delay_steps()
PROP_NOISE_SCALE: tuple[float, ...]                        # 89 entries, §6.5
def apply_prop_noise_(obs_buf, level, generator) -> None   # obs_buf += level * scale * U(-1, 1), in place
SITE_FOOT_SALT, SITE_ACT_SALT, PROP_NOISE_SALT             # ints (ASCII of "sitefoot", "siteact", "sitenoise")
```

Under the stripped eval env, μ_eff = `(1.0 + μ_bucket) / 2` ∈ [0.8, 1.5] (ground static 1.0, `default_cfg.py:50-55`;
bucket from `friction_range (0.6, 2.0)`; gate rows never pass `--freeze-friction`) and the delay channel reads 1.0 (phase
modes: `use_delay` True, `action_delay_steps [1, 1]`). That is the nominal value PLAN item 11 asks the obs dump to
show.

### 6.5 Proprioceptive noise scale (obs units, uniform ±)

cols 0–2 ang vel 0.05 (0.2 rad/s × 0.25); 3–4 roll/pitch 0.05 rad; 5–12 0 (commands, facing, flags); 13–14 lin vel
0.2 (0.1 m/s × 2); 15–16 0 (clock); 17–40 joint pos 0.01 rad; 41–64 joint vel 0.075 (1.5 rad/s × 0.05); 65–82 0
(last action); 83–88 current proxy 0.05. Level 1.0 = legged_gym's table. The noise is applied in both layouts, prop
only.

### 6.6 Realised-value smoke (`CAMP/scripts/site_dr_smoke.py`, Kit, main runs)

Builds Omni-Teacher with the site DR knobs (256 envs, v2 layout, fixed `env.cfg.seed`), resets, steps twice, then
reads back:

1. the footpad shapes' `(static, dynamic, restitution)` from `root_physx_view.get_material_properties()`;
2. the ground material prim bound to `/World/ground`: `physics:staticFriction`, `physics:dynamicFriction`,
   `physics:restitution`, `physxMaterial:frictionCombineMode`, `physxMaterial:restitutionCombineMode`;
3. the `PlyWood` material prim's combine attributes (absent → average).

It then computes the effective μs, μd and e per foot with `effective()` and asserts μs ∈ [0.25, 1.25], μd / μs ∈
[0.7, 1.0], e ∈ [0, 0.5], all four modes as expected, and that the obs μ_eff channel equals the computed μs (1e-6). It
also checks that the delay channel equals the action term's per-env delay and that ≥ 1 env holds each of {0, 1, 2}
(asserted, not assumed: deterministic at the fixed seed), and that the rod / cam
scales lie in range. Output: `CAMP/results/site_dr_smoke.json`.

## 7. Curriculum, rewards, terminations (W5)

### 7.1 Knobs (`OMNI/config/crab_hex/site_task_knobs.py`, pure; all default off; all eval-stripped)

| knob | value | writes |
|---|---|---|
| `KRABBY_SITE_PROMOTE` | `1` (off: blank / `0`) | `parkours.base_parkour.site_promote = True` (instance attribute); requires `GEOM=site`. Up / down fractions stay `KRABBY_TERRAIN_PROMOTE` (p2a 0.7:0.4) |
| `KRABBY_SITE_CRASH_N` | float > 0 (N, frozen at STOP 0) | `parkours.base_parkour.site_crash_n`; REQUIRED when `SITE_PROMOTE` is set and the mix has chests + walls > 0, or when `SITE_BLOCKER_W` ≠ 0 |
| `KRABBY_SITE_VOID_W` | float ≤ 0 | adds `rewards.penalty_site_void`; requires site |
| `KRABBY_SITE_EDGE_W` | float ≤ 0 | adds `rewards.penalty_site_edge` (the 5 cm term); requires site |
| `KRABBY_SITE_BLOCKER_W` | float ≤ 0 | adds `rewards.penalty_site_blocker_contact`; requires site and CRASH_N |
| `KRABBY_SITE_SLACK` | `1` | swaps the tracking funcs (§7.4); requires site |
| `KRABBY_SITE_IMPACT` | ω_lim rad/s > 0 | adds `terminations.site_impact` (time_out False); any geometry |

`EVAL_STRIP_VARS` = all seven. "Requires site" = the applier raises when `read_omni_geom(environ) != "site"`.

### 7.2 Promotion (`omni_exposure.promotion_mask_site`; `promotion_mask` itself unchanged)

```python
def promotion_mask_site(track, cmd, failed, crossed, crash, policy_cls, up_frac, down_frac, min_cmd)
    -> tuple[Tensor, Tensor]       # all (n,), aligned over the resetting envs
```

Here `active = cmd ≥ min_cmd` (1.0 m), `ratio = track / max(cmd, 1e-6)`, `failed` = the episode ended on
`crab_failure` or `site_impact`, `crossed = ep_r_max ≥ tile_cross_r` (False where NaN), and `crash` = any crash step
this episode (§7.5).

| policy class (`SITE_KIND_POLICY`) | up | down |
|---|---|---|
| LEGACY (flat, field_sparse, field_dense) | active ∧ ratio > up ∧ ¬failed | failed ∨ (active ∧ ratio < down) |
| CROSS (ledge_down, ledge_up, terraces, snags, straddle, rubble, ramps) | active ∧ ratio > up ∧ ¬failed ∧ crossed | failed ∨ (active ∧ ratio < down) |
| VOID (pits, trench) — lenient demotion | as CROSS | failed ∧ ¬crossed |
| BLOCKER (chests, walls) | active ∧ ¬failed ∧ ¬crash | failed ∨ crash |

The two masks are disjoint (tested). VOID demotes only a fall that never crossed: stopping at the rim holds, and a
fall after a crossing holds. BLOCKER demotes only on a fall or crash (PLAN item 1), so correct stopping never
net-demotes it. Consequence (the PLAN's choice, item 1): BLOCKER "up" has no movement term, so a blocker column climbs
to level 9 on any non-fall, non-crash episode; `site_level/chests` and `site_level/walls` say nothing about behaviour,
and the STOP-1 read-out prints them as "uninformative" (blockers are already exempt from the stall and slope rules).
An episode commanded less than `R_cross` cannot cross and therefore never promotes a crossing kind.
Loop-back at the top level is the existing rule (a promotion past level 9 is sent to a random level). Kinds start at
levels 0–2 (the importer default `max_init_terrain_level = 2`; Play cfgs clear it).

### 7.3 Parkour term site mode (`omni_parkour_event.py`)

- `self.site_mode = site_raster.site_layers(env) is not None` (set in `__init__`; False on ring / field, so their
  keys, metrics and code paths are untouched).
- **Legacy field metrics on site generators.** `OmniSiteFieldTerrainCfg` subclasses `OmniFieldTerrainCfg`, so
  `is_field_generator` (`omni_terrain_knobs.py:506-509`, by `isinstance`) turns the term's `field_mode` on for every
  site generator, as intended. The 7th decorator value (`block_masks`, `stamped != 0`) then marks EVERY site feature as
  "block", a ledge pad under the spawn included, so `ep_block_steps`, `is_obst_tile`, `track_ratio_obst_p50` and the
  spawn-spread statistics change meaning on site tiles. They are still computed (no code change) but are NOT read on
  site stages: the STOP-1 rules, the extension rule and the read-out use the per-kind `site_*` keys below only.
- Per-episode accumulators (site mode only): `ep_crash` (bool, when `site_crash_n` is set), with the existing
  `ep_r_max` reused for `crossed`; the tile kind is `tile_kind[terrain_levels, terrain_types]` read at reset before
  the tile moves.
- `_resample_command`: with `cfg.site_promote` (getattr, default False), `promotion_mask_site` replaces
  `promotion_mask`; otherwise today's rule.
- `_failure_flags` in site mode: `crab_failure | site_impact` (the latter only if the term exists).
- Telemetry (site mode, whether or not promotion is armed; no cfg field). Per reset call:
  `site_level/<kind>` (mean level of envs on that kind, read before tiles move; absent if none), `site_promote/<kind>`,
  `site_demote/<kind>` (applied counts). Ledger window (lazy, absent until non-empty; last `exposure_window` episodes of
  that kind): `site_crossed_frac/<kind>`, `site_fail_frac/<kind>`, `site_track_p50/<kind>` (median promotion ratio,
  the `track_ratio_obst_p50` rule), `site_crash_frac/<kind>` (blocker kinds). Logged as `Metrics/base_parkour/<key>`.
  The STOP-1 stall rule and the extension slope rule read these (§8.1 `--stop1`).

### 7.4 Reward and termination terms (`site_rewards.py`; per-step masks cached on the env, keyed by
`common_step_counter`)

- `penalty_site_void(env, sensor_cfg, asset_cfg, contact_threshold=2.0, sole_radius_m=0.04)` = Σ_f c_f · v_f.
  Contact `c_f` = the `reward_feet_edge` filter (‖F‖ > 2 N now or at the previous sensor step); `v_f` =
  `void_fraction(kind at sole_points(foot, ψ, 0.04))` = the share of 9 sole points (centre + 8 on a 0.04 m circle,
  the footpad's half-diagonal) on `VOID_KINDS` cells. Inside a pit this is 1; at a rim it is the overhang share
  (BeamDojo's sole test on the raster). Ledges, terraces, rubble and field pits are never void, so legitimate descents
  pay 0.
- `penalty_site_edge(env, sensor_cfg, asset_cfg, contact_threshold=2.0, radius_m=0.05, step_min_m=0.05)` = Σ_f c_f ·
  1[max − min of `surface0` at 5 points (foot, foot ± 0.05 m along world x and y) ≥ 0.05 m]. A step of 5 cm or more
  within 5 cm of a loaded foot; ramps (≤ 3 mm per 5 cm at 20°) never trigger.
- `penalty_site_blocker_contact(env, crash_force_n)` = the number of non-foot bodies in blocker contact this step
  (§7.5).
- **Blocked-path slack.** `blocked_now(env) -> (N,) bool`. The command direction in the body frame is `φ =
  atan2(c_y, c_x)` and the leg envelope radius is `r_env(φ) = 1 / sqrt(cos²φ / AX² + sin²φ / AY²)` with `AX, AY =
  site_task_math.ENVELOPE_AX_M, ENVELOPE_AY_M` (the FK toe envelope from `site_reach` + 0.25 m swing margin, §1.1;
  placeholders 0.80 / 1.20 until `fk_reach.json` exists; the default-pose toes are at |x| 0.389, |y| 0.971–0.984, the
  yawed reach is larger, so no hand-quoted number is used). Probe points (body frame) `(r_env + 0.1 k)·ĉ + o·n̂`, k =
  1..6 (0.6 m beyond the envelope), o ∈ {−0.4, 0, +0.4}, are mapped to the world with the root xy and ψ. The env is
  blocked if any probe is on a `BLOCKER_KINDS` cell and ‖c_xy‖ ≥ 0.05.
- **What the slack swaps (B1).** On a blocked row every reward term that reads the PLANAR command sees `c_eff`: the
  command with cols 0–1 replaced by `torch.where(blocked[:, None], 0, cmd[:, :2])` (cols ≥ 2, the yaw rate and facing,
  untouched). The PLAN premise is "stopping is not penalised", and in F19's reward set that is broken not only by the
  target terms but also by command-gated terms that tax a six-foot stance (`penalty_excess_feet_contact_forward`,
  `max_feet_on_ground 4`: 2 × 0.2 per step for standing on six feet) and paid by stepping terms that reward stepping in
  place at the wall (air time, stride). So the swap set is every planar-command reader except the ε-weight clock pair,
  read from F19 p2a's `params/env.yaml` (`2026-10-21_23-06-12_seed19_X06_p2a_A15pB`, nonzero weights):

  | term (name kept) | func | weight | on a blocked row with `c_eff` |
  |---|---|---|---|
  | `track_lin_vel_xy_exp` | IsaacLab `track_lin_vel_xy_exp` | +1.25 | target 0: standing pays the full exp |
  | `penalty_tracking_error_l1` | `rewards.penalty_tracking_error_l1` | −2.0 (`KRABBY_TRACK_L1_W`) | `‖0 − v_xy‖`: standing pays 0, pushing pays |
  | `penalty_lin_vel_y` | `penalty_cross_command_vel_l2` | −3.0 | speed 0 < 0.12: gated off (zero direction is defined, `_command_dir_and_speed`) |
  | `reward_forward_progress_along_command` | same | +0.6 | gated off: no income for approaching the wall |
  | `reward_stride_length` | `RewardStrideLength` | +0.5 | gated off |
  | `reward_feet_air_time_positive` | same | +0.8 | gated off (`‖cmd_xy‖ > 0.1`): no income for stepping in place |
  | `penalty_excess_feet_contact_forward` | `penalty_excess_feet_in_contact_forward` | −0.2 | gate off: a six-foot stance is free |
  | `penalty_foot_idle_when_forward` | `PenaltyFootIdleWhenForward` | −0.12 | gate off |
  | `reward_tracking_goal_vel`, `reward_obstacle_clearance` | omni twins | 0 in p2a | swapped only when weight ≠ 0 |

  KEEP (nonzero weight, pinned by name): `track_ang_vel_z_exp`, `reward_yaw_progress`, `reward_tracking_yaw` (yaw /
  facing only, so a blocked robot may still turn in place); `reward_clock_schedule`, `reward_clock_swing_apex` (weight
  0.001; they must price the clock the ACTION term runs on the true command); and the command-free terms
  (`reward_orientation`, `reward_lin_vel_z`, `penalty_tibia_deviation_in_stance`, `reward_collision`,
  `reward_feet_edge`, `reward_feet_stumble`, `reward_action_rate`, `reward_delta_torques`). The applier raises on any
  nonzero-weight term whose func is in neither list (a new reader cannot slip through), and W5's test pins both lists
  against the nonzero-weight terms of F19 p2a, p3a and p3b `params/env.yaml` (the stages that will carry the slack;
  skipped with a message if the run dirs are absent). This REJECTS the review's "gate family keeps the true command":
  the excess-feet gate alone would charge a stopped robot 0.4 per step (2 excess feet × 0.2), about a third of the
  1.25 exp slack it is meant to keep, and the L1 term 2.0·‖cmd‖ on top.
- **Mechanism (one kernel, bitwise on unblocked rows).** No kernel is re-implemented. `site_rewards._SlackEnv(env)`
  is an attribute-delegating view whose `command_manager.get_command(name)` returns the `c_eff` tensor for the slack
  command (`base_velocity`) and delegates everything else (`get_term`, `cfg`, `scene`, sensors). Function terms are
  swapped for module-level named twins, `<name>_slack(env, **params) = <orig>(_SlackEnv(env), **params)`
  (`track_lin_vel_xy_exp_slack`, `penalty_tracking_error_l1_slack`, `penalty_cross_command_vel_l2_slack`,
  `reward_forward_progress_along_command_slack`, `reward_feet_air_time_positive_slack`,
  `penalty_excess_feet_in_contact_forward_slack`, `reward_tracking_command_vel_on_obstacle_slack`,
  `reward_obstacle_clearance_omni_slack`); class terms by subclasses whose `__call__(self, env, ...)` calls
  `super().__call__(_SlackEnv(env), ...)` (`RewardStrideLengthSlack`, `PenaltyFootIdleWhenForwardSlack`; their
  `__init__` gets the real env). Every twin carries its original's EXACT parameter signature: IsaacLab's
  `_resolve_common_term_cfg` compares the func's parameter set with the term's params (`manager_base.py:363-373`), so a
  `**params` twin would raise. Set `twin.__signature__ = inspect.signature(orig)` (or write the signature out); never
  `functools.wraps`, which copies `__module__` / `__name__` and would make `params/env.yaml` show the ORIGINAL
  `module:name`, hiding the swap from the dump audit. A test runs the manager's signature check on every twin and
  greps the twin's `module:name` in a dumped cfg. The swap changes `func` only: term names, `params` and weights stay, so the weight
  `KRABBY_TRACK_L1_W` wrote in the forward rewards `__post_init__` (a `CANARY_KEYS` member, `run_phases.py:86`) is the
  twin's weight (tested: weight before == after for every swapped term). Tests: with `blocked` all False each twin is
  bitwise its original on stubs; with `blocked` True a standing robot pays 0 on every swapped penalty and the full exp.
  `KRABBY_OMNI_TRACK_FACING_SIGMA` together with `SITE_SLACK` is refused (it swaps the same func). The command itself,
  the observation, the promotion integrals and every KEEP term are untouched.
- `terminate_site_impact(env, ang_rate_limit, asset_cfg)` = ‖`root_ang_vel_b[:, :2]`‖ > ω_lim (a hard pitch / roll
  impact).

### 7.5 `site_task_math.py` (pure torch; W4 imports it)

```python
def crossed(r_max, cross_r) -> Tensor[bool]
def promotion_site(...)                                   # the §7.2 table (promotion_mask_site calls it)
ENVELOPE_AX_M, ENVELOPE_AY_M = 0.80, 1.20                # placeholders; rewritten from fk_reach.json (§1.1, §7.4)
def envelope_radius(phi, ax=ENVELOPE_AX_M, ay=ENVELOPE_AY_M) -> Tensor
def blocked_probe_points(root_xy, heading, cmd_xy_b, *, ax=ENVELOPE_AX_M, ay=ENVELOPE_AY_M, depth=0.6, step=0.1,
                         lateral=(-0.4, 0.0, 0.4), min_speed=0.05) -> tuple[Tensor (N,P,2), Tensor (N,)]
def blocked_from_kinds(kinds (N,P), active (N,)) -> Tensor (N,)
def sole_points(foot_xy (N,F,2), heading (N,), radius=0.04, n_ring=8) -> Tensor (N,F,9,2)
def void_fraction(kinds (N,F,9)) -> Tensor (N,F)
def edge_points(foot_xy (N,F,2), radius=0.05) -> Tensor (N,F,5,2)
def near_edge(surface0 (N,F,5), step_min=0.05) -> Tensor (N,F) bool
def chassis_points(root_xy, heading, size=(0.7112, 1.2192)) -> Tensor (N,9,2)  # centre, 4 corners, 4 mid-edges
def blocker_mask_dilated(kind_global, px=2) -> Tensor bool   # BLOCKER_KINDS dilated by px (0.16 m): "near"
def blocker_contact(f_xy_norm (N,B), near (N,B), threshold_n) -> Tensor (N,B) bool
def impact(ang_vel_b_xy (N,2), limit) -> Tensor (N,) bool
```

Non-foot bodies are `body` (chassis) and `.*_Hip`, `.*_Femur`, `.*_Tibia`, resolved by NAME in both the
`contact_forces` sensor and the articulation. A link is near a blocker when its origin xy is on a dilated-blocker pixel;
the chassis is near when any of its 9 points is. A crash step requires horizontal force ‖F_xy‖ > `site_crash_n` while
near. Vertical ground contact does not count, and the gate-e recorder additionally drops the fall window (§8.5).

### 7.6 Offline replay (repo rule; `CAMP/scripts/replay_site_rewards.py`)

The script replays every new term on saved raw npz plus their layers dumps: T\* step-6 site rows (completed =
healthy, fallen = degenerate, the ledge_down row for the legal-descent case) and T\* field_hard es1 for the impact
false-positive rate. It reports per-episode term means and trigger times. Pre-registered acceptance, read by main
before any site training:

- void, edge and blocker: degenerate mean ≥ 3 × healthy mean. For void, the 9 sole points (0.04 m circle) are read on
  the nearest-pixel kind raster at 0.08 m pitch, so a rim overhang is quantised to whole pixels (typically all 9
  points on one or two pixels): the replay reports the per-step `v_f` histogram, and the 3× rule is read on episode
  means, never on single steps;
- the void penalty is EXACTLY 0 on every completed ledge_down episode;
- impact: ≤ 0.01 of completed healthy episodes trigger, and ≥ 0.5 of falls trigger ≥ 0.2 s before `crab_failure`.

ω_lim is chosen there as `max(1.5, 1.25 × p99.9 of ‖ω_xy‖ over completed T* field_hard es1 steps)`.

## 8. Measurement tooling (W4)

### 8.1 Read-out (`CAMP/scripts/readout.py`)

Modelled on `2026-10-27_s81_student/scripts/readout.py`: the same row resolution (`row()`: exact slot, ambiguous =
BAD, `tp_row.json` rc 0, clean `code_state.json`), the pipeline modules loaded under pipeline.py's names, and
`thresholds.field_episodes`, `paired_completion_se` (seed `DEFAULT_SEED`, `n_boot` 4000) and
`select_student.completion_pairs`.

- Modes: `--f19` (recompute F19's `sel` numbers from F19's saved rows and match the recorded ones to 1e-12, exit 1
  otherwise), `--stop0`, `--stop1`, `--gates es12 | es34`, `--replication`.
- **Roots (no relative `parkour/outputs`).** This worktree has its own `parkour/outputs` and `parkour/logs`, which do
  NOT hold F19's rows, and `tp_lib.REPO` resolves to the worktree, so neither a relative path nor `tp_lib.REPO` reaches
  them. (The review proposed `tp_lib.REPO` / `LOG_ROOT`; that is right for campaign rows, wrong for F19's.) So:
  `F19_LR` = the absolute main-checkout path `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr`
  (the s81 read-out's `OUTS` convention, overridable with `--f19-lr`); T\*'s saved rows likewise; this campaign's rows
  = `<TP_OUT>/lr` of the queue that produced them (`--rows-root`, default the campaign spec's `TP_OUT`); checkpoints
  through `tp_lib.LOG_ROOT` or an absolute path recorded in the row's `tp_row.json`. Every root is printed in the
  read-out's JSON.
- Every gate reads `CAMP/thresholds_site_v1.json` (schema in the script's docstring; main fills it at STOP 0).
- Pairing is on `(row, es, env_index)`; "pooled" concatenates keys. `CI95 = diff ± 1.96 · SE`. Differences ≤ 0.04
  are never flagged as effects.
- Gates a–e, confirmation and replication follow the PLAN's table literally. Gate a reuses `gate_read` (suite floors,
  `cat_summary`), `thresholds.side22_read` and `payload_read`; gate d reads `probes.py` output; gate e reads
  `attribution.py` output.
- `--stop0` per candidate row: T\* pooled completion (n = 200), falls, the fall attribution (§8.5), traversability
  (row d band vs `fk_reach.json` caps), scan visibility, T\*'s `flat` gap with SE and CI, the qualification verdict;
  the validity control (T\* suite and field_light gaps ≤ 0.05); quantiles for the crash-force rule (§11.3); T\*
  completed-episode median translate tracking ratio per row (the b co-gate input).
- `--stop1`: pilot gain, ablation gap, saliency contrast ratio, field_hard vs T\* − 0.10, blocker crash vs T\*, and
  the stall rule from tfevents: a non-blocker kind is stalled if `site_level/<kind>` (mean of the last 100 iterations)
  < 2.0 and `site_track_p50/<kind>` < 0.4. Plus the per-kind level slope (OLS over the last 1000 iterations) for the
  step-8 extension rule; the slope threshold is a spec input. `site_level/chests` and `site_level/walls` are printed
  tagged "uninformative about behaviour" (§7.2); blocker behaviour is read only from the crash recorder. Only `site_*`
  keys are read on site stages, never the legacy field metrics (§7.3).

### 8.2 Observation-bank and site recorder (`CAMP/scripts/site_rec.py`, runpy wrapper)

A wrapper modelled on `OMNI/experiments/2026-10-26_sen0581_cameras/probe_isaac/s81_probe8.py` (not under
`2026-10-27_s81_student`): the unmodified harness runs, and the wrapper makes no RNG draws and no
env writes (bitwise neutrality vs an unwrapped row is a main smoke). Arguments after `--` go to the harness.

- `--layers` (always on): `site_raster.dump_site_layers` once, after env construction.
- `--crash` (default on for site rows): every step, `|F_xy|` (float16) and xy (float16) of every non-foot body in
  `site_task_math` name order, the chassis heading, and the step's `done` / termination term flags.
- `--banks` (about 2× row cost): at every `--cadence` steps (default 10), the policy group observation as returned to
  the harness (hooked on the instance's `observation_manager.compute`; raw, before the estimator write), the action
  the harness then applies (hooked on the unwrapped `step`), `env_index`, `t`, `root_pos_w`, `root_quat_w`,
  `foot_pos_w` (FEET order), foot force norms, `scan_z`, `level_under(scanner xy)`, `vel_command_b`, the command
  slot.
- Output `<stamp-sibling>/site_rec/{layers.npz, crash_w<k>.npz, bank_w<k>.npz, meta.json}` with `complete: true`
  written last.

`CAMP/scripts/site_row.sh` has `gate_row.sh`'s exact contract (args, `TP_*` env, `TP_STRIP_KEYS`, waits, memory cap,
stamp checks, `code_state.json`, `tp_row.json`) and launches the wrapper instead of the harness. Every site row and
blocker row runs through it; bank rows add `--banks`.

### 8.3 CPU probes (`CAMP/scripts/probes.py`, with `teacher_load.py`)

- `teacher_load.load(ckpt) -> (actor, estimator, layout)`: build `CrabHexActorCriticRMA` on CPU with the omni teacher
  runner's literal dims (actor 512-256-128, scan encoder 128-64-32, priv encoder 64-20, ELU, history channel 10, `soft`
  std) and `obs_layout.network_sizes(layout, H)` (layout / H from the checkpoint's `omni_obs_layout`, absent = v1);
  strict `load_state_dict`.
- Eval forward, exactly the harness's: `(est_in, est_out) = obs_layout.estimator_io(layout)` (NETWORK offsets, §4.4:
  v1 / T\* `0:75` → `207:216`; v2 `0:89` → `952:961`); `x_e = x.clone(); x_e[:, est_out] = estimator(x[:, est_in]);
  a = actor(x_e, hist_encoding=True)`. Never the true priv_explicit block for v1 (197:206): the harness never runs that
  forward, so gate d would read a different network. Gradients are taken w.r.t. the raw `x` through the estimator
  module's differentiable forward (not a `no_grad` inference wrapper); the overwritten columns `est_out` then carry zero
  direct attribution. The scan never feeds the estimator in either layout (its input is `:75` / `:89`), so the scan
  saliency does not depend on this choice; the IG shares do. A W4 test checks the CPU forward against the harness's
  write on a synthetic v1 and v2 batch.
- **Scan saliency** (gate d, STOP 1): `S(x) = Σ_{i ∈ terrain_slice} Σ_d |∂a_d / ∂x_i|` on the eval forward. Hazard
  state: some terrain-column sample point (scan grid and v2 patches, placed from the bank's root pose / feet with
  `scan_grid_points` / `patch_offsets`) lies on a cell of the row's primary hazard kind. No-hazard state: every sample
  point is `KIND_GROUND`. Phase bins: from foot forces (> 1 N): tripod A stance {FL, MR, RL}, tripod B stance, all six
  in stance, other. `contrast = Σ_b w_b mean_haz,b(S) / Σ_b w_b mean_nohaz,b(S)`, `w_b` = the hazard states' bin
  shares; bins with no reference states are dropped and listed. The reference pool is the same row's no-hazard states,
  pooled with the teacher's suite-row bank when the row alone gives < 2000 states (recorded).
- **IG shares** (report-only): baseline = the `flat` terrain block (from `scan_z`, `level_root`) with per-group bank
  means elsewhere; 64 Riemann steps; attribution `|IG|` summed over action dims; group shares over the TRUE blocks
  (`obs_layout.blocks`: v1 89 | 108 | 9 | 53 | 890), per row and phase bin; completeness checked to 1e-3.
- **Flat counterfactual:** `‖a(x) − a(ablate_terrain(x, "flat"))‖₂` on hazard states vs no-hazard states.

### 8.4 Manifests (`CAMP/scripts/make_site_manifest.py`)

Writes `CAMP/manifests/scenarios_site.yaml` deterministically from a small yaml spec. Per kind: a
`site_<kind>__omni` scenario (field_hard's 8-hold schedule, 80 s, 100 episodes, `role: teacher`, env: `MODE light`,
`FLAT_FRAC 0.0`, `GEOM site`, `SITE_MIX <kind>=20`, `SITE_DIFF lo:hi`, `DIFF 0.20:1.0`). A `site_blockers__omni` row
uses `chests=10,walls=10`. Every scenario (and field_hard, field_light, suite) gets a `_flat` twin adding
`KRABBY_OMNI_SCAN_ABLATE: flat`, plus report-only `_zero` / `_freeze` twins and the `_sitedr` report rows (site DR
keys in their env block). Main fixes the d bands at step 6.

### 8.5 Attribution (`CAMP/scripts/attribution.py`, pure; rules frozen before T\*'s site rows are read)

Fall window = the last 1.0 s (50 policy steps of 0.02 s) before a non-timeout termination. The hazard event per step
depends on the kind:

| kind | hazard event |
|---|---|
| pits, trench | a foot's xy on a `VOID_KINDS` cell |
| ledge_down | a foot's xy on a cell whose level < level(root xy) − 0.05 |
| ledge_up (PLAN item 4) | riser contact OR pitch. Riser contact: a foot or leg link (leg force norm > 50 N) within 0.15 m of a riser cell (a 4-neighbour level step ≥ 0.05) with link z < upper level + 0.10. Pitch: \|pitch\| > 0.25 rad while the root is within 1.5 m of a riser. |
| terraces | the ledge_down rule ∨ the ledge_up rule |
| snags, straddle | a non-foot body (chassis from `--crash`, links) with force > 50 N within 0.15 m of that kind |
| rubble | a foot on a `RUBBLE` cell with a 4-neighbour `surface0` step ≥ 0.10 m |
| ramps | none (blind-traversable; never primary) |

On field rows the "foot over void" rule is `terrain_z < −0.05` from the raw npz (the established holes statistic).

- **Base rate:** the share of completed episodes' non-overlapping 1.0 s windows after the prologue that contain an
  event. Fallback (PLAN item 4) when there are fewer than 20 such windows: the falling episodes' windows ending ≥ 2.0 s
  before their fall. Fewer than 20 again means undefined and the row is ineligible.
- **Hazard-caused:** fall-window rate − base ≥ 0.70 and base ≤ 0.10.
- **Gate-e crash episode:** any step outside the fall window with `blocker_contact` (W5's functions, threshold from
  the thresholds file).
- **Scan visibility:** at the state 0.5 s before each falling episode's first hazard event, at least one of T\*'s v1
  rays lies on a hazard cell. The share is reported.

### 8.6 Pipeline strip (PLAN "stage rows strip the site-DR keys", made exact)

Pipeline rows are built by `run_phases.eval_env_for` (`TP/pipeline.composed_envs`). It keeps only `CANARY_KEYS`,
`EVAL_CARRY` (+ defaults), the fixed eval keys (RSI off, debug vis off, `TERRAIN_GEOM_REQUIRED`, the plant) and the
row's manifest `env:` block. Site DR, impact-termination, reward and curriculum keys are none of these, so they cannot
reach a row through composition. Two belt-and-braces measures make that exact:

- `TP/pipeline.py`: a stage may declare `row_strip: [KRABBY_*...]` (validated ⊆ `site_keys.eval_strip_keys()`); its
  gate rows and payload level rows pass `TP_STRIP_KEYS = refused ∪ row_strip`, so `tp_row.json` records it.
- `gen` REFUSES a composed row env that carries any key of `eval_strip_keys()`, unless the row family declares
  `site_dr_report: true` (the report-only rows under site DR, which are also exempt from the strip).

### 8.7 Tool edits

- `TOOLS/run_phases.py`: `EVAL_CARRY += ("KRABBY_OMNI_OBS_LAYOUT", "KRABBY_OMNI_HIST_FRAMES")`, `EVAL_CARRY_DEFAULTS
  += {"KRABBY_OMNI_OBS_LAYOUT": "v1", "KRABBY_OMNI_HIST_FRAMES": "10"}` (both off values write nothing, so a T\* row's
  cfg is unchanged; `resolution.required_carry_keys` stays satisfied). This moves `eval_sha` (§11.4).
- `TOOLS/run_candidates.py`: the whitelist picks the new `*_VAR` names up from `dir(omni_knobs)` by itself;
  `knob_parsers()` gains `**k.SITE_KNOB_PARSERS, **k.OBS_LAYOUT_KNOB_PARSERS, **k.SITE_DR_KNOB_PARSERS,
  **k.SITE_TASK_KNOB_PARSERS` (names fixed in §1.2); one `OVERLAY_DUMP_CHECKS` entry per var except
  `SCAN_ABLATE_VAR` (added to `FORBIDDEN_OVERLAY_KEYS`), auditing the cfg location §9 names (env.yaml / agent.yaml; the
  slack check greps the twins' `module:name`, §7.4). `parse_terrain_geom` accepts `site` through `OMNI_GEOMS`.

## 9. Knob inventory

| knob | owner | default (off) | parsed in | lands in | eval rows |
|---|---|---|---|---|---|
| `KRABBY_FLAT_TERRAIN_GEOM=site` | W1 | ring (existing var) | `omni_terrain_knobs` | generator install + site applier | row manifest sets its own |
| `KRABBY_SITE_MIX` | W1 | `DEFAULT_SITE_MIX` under site; ignored elsewhere | `omni_terrain_knobs.parse_site_mix` | sub-terrain proportions, `num_cols` | not carried; site rows set it |
| `KRABBY_SITE_DIFF` | W1 | 0:1 | `parse_site_diff` | `site_d_range`, `gen_d_range` | site rows set it |
| `KRABBY_OMNI_OBS_LAYOUT` | W2 | v1 | `obs_layout` (env + runner) | obs param `obs_layout`, scanner pattern, runner sizes, `cfg.obs_layout` | EVAL_CARRY (default v1) |
| `KRABBY_OMNI_HIST_FRAMES` | W2 | 10 | `obs_layout` (runner) | actor / encoder `num_hist` | EVAL_CARRY (default 10) |
| `KRABBY_OMNI_SCAN_ABLATE` | W2 | off | `obs_layout` (env, PLAY only) | obs param `scan_ablate` | row manifest only |
| `KRABBY_SITE_GROUND_COMBINE` | W3 | average | `site_dr_knobs` | terrain + sim physics material | strip |
| `KRABBY_SITE_FOOT_FRICTION` | W3 | unset | `site_dr_knobs` | `events.site_foot_material` | strip |
| `KRABBY_SITE_FOOT_DYN_RATIO` | W3 | unset | `site_dr_knobs` | same event | strip |
| `KRABBY_SITE_FOOT_RESTITUTION` | W3 | unset | `site_dr_knobs` | same event | strip |
| `KRABBY_SITE_ACTION_DELAY` | W3 | unset | `site_dr_knobs` | `actions.joint_pos.site_delay_range` | strip |
| `KRABBY_SITE_PROP_NOISE` | W3 | 0 | `site_dr_knobs` | obs param `prop_noise` | strip |
| `KRABBY_SITE_ROD_SCALE` | W3 | unset | `site_dr_knobs` | `actions.joint_pos.site_rod_scale` | strip |
| `KRABBY_SITE_CAM_SCALE` | W3 | unset | `site_dr_knobs` | `actions.joint_pos.site_cam_scale` | strip |
| `KRABBY_SITE_PROMOTE` | W5 | off | `site_task_knobs` | `parkours.base_parkour.site_promote` | strip |
| `KRABBY_SITE_CRASH_N` | W5 | unset | `site_task_knobs` | `parkours.base_parkour.site_crash_n`, blocker term param | strip (gate e reads the thresholds file) |
| `KRABBY_SITE_VOID_W` | W5 | unset | `site_task_knobs` | `rewards.penalty_site_void` | strip |
| `KRABBY_SITE_EDGE_W` | W5 | unset | `site_task_knobs` | `rewards.penalty_site_edge` | strip |
| `KRABBY_SITE_BLOCKER_W` | W5 | unset | `site_task_knobs` | `rewards.penalty_site_blocker_contact` | strip |
| `KRABBY_SITE_SLACK` | W5 | off | `site_task_knobs` | tracking func swaps | strip |
| `KRABBY_SITE_IMPACT` | W5 | unset | `site_task_knobs` | `terminations.site_impact` | strip |

`site_keys.EVAL_STRIP_KEYS` is the literal tuple of the 15 "strip" names in this table's order; `eval_strip_keys()`
returns it. A W3 test pins it to `site_dr_knobs.EVAL_STRIP_VARS + site_task_knobs.EVAL_STRIP_VARS`.

## 10. Tests and neutrality

### 10.1 Neutrality guarantees (each a test or a named main check)

1. **Golden terrain:** ring, flat and the new field goldens byte-identical (W1); 3- and 4-value bodies return 6 / 7
   values exactly as before.
2. **v1 observation bitwise:** before editing, W2 pins a digest of the omni term's output (stub-exec pattern of
   `test_crab_hex_omni_observations.py`, three steps incl. a fresh episode) and of the forward term; with every knob
   unset both are unchanged after the edit.
3. **Network:** the v1 `ActorCriticRMA` state_dict keys / shapes and a seeded forward on a 1149 input are pinned from
   the unedited code; the T\* checkpoint path loads strictly (CPU, synthetic state_dict of the same shapes).
4. **Mirror v1** unchanged (existing tests stay green).
5. **Action term:** with the site attributes absent, `process_actions` / `_apply_pitch_linkage` outputs on a stand-in
   are bitwise the pinned HEAD values.
6. **Appliers:** each applier on a cfg stand-in with its knobs unset leaves a deep-compared cfg identical (W1, W2, W3,
   W5).
7. **Parkour term:** on ring / field generators the metric key set and promotion path are unchanged.
8. **Main, Kit, before step 6:** `t4_dump_cfgs.py` dumps of every F19 target (s1 … p3b, Walk-Play, Student-Play)
   before and after in the same worktree must be byte-identical; then the PLAN's step-6 T\* field_hard@1 neutrality
   row, bitwise.

### 10.2 Per-worker CPU tests (minimum)

- **W1:** golden capture first; per kind: ladder values at d ∈ {0, 0.5, 1}, caps respected, kind raster consistent
  with heights (void cells below level, blockers above), seam rule, forced-crossing ray test (§3.5), blockers never
  closed, straddle / blocker disjointness, determinism under a seeded `RandomState`, vertical risers and riser-free
  ramps; the 8-value decorator in the bordered frame; generator storage incl. tiles generated before allocation;
  `site_raster` assembly = `global_height_field` convention, `layer_under` = `tiled_pixel_index`, `world_pixel` = own-
  tile lookup, off-terrain values, `support_m is surface_m`; `parse_site_mix` / `parse_site_diff` grammar; column map
  exactness; geometry dispatch (site accepted, RING_* refused under site, FIELD_* applied to legacy columns, SITE_*
  ignored with a print under ring / field); `spawn_level_z` off = unchanged, on = +centre level; `site_reach` limits,
  caps ≤ limits, JSON schema.
- **W2:** `obs_layout` widths, slices, `network_sizes` assert, grid points = the IsaacLab formula and symmetric to
  1e-6, patch offsets, reserved order; v2 term on stubs (width 1924, flat ground → scan and patches ≈ 0 at z_s − level
  = 1.05, mass normalisation, tile flags constant in obs and history, reserved channels from stub producers, noise hook
  called); ablation modes (flat value per env from the level, zero, freeze holds until reset, off returns the same
  object, PLAY-only refusal, construction-time refusal, per-env freeze under staggered resets); v2 head-extension
  refusal from the environment with the `"0"` carry defaults accepted (§4.2); `estimator_io` and the estimator cfg
  sizes written by `_apply_obs_layout` (v1 none, v2 89 / 952:961); `build_mirrors` under v2 never calls
  `_resolve_layout` (monkeypatched to raise) and exposes `obs_dim` / `obs_perm` / `act_perm`; mirror v2 involution (`perm[perm] = id`, `sign · sign[perm] =
  1`) for both planes, `M_x M_y = M_y M_x`, the scan perm equals the reflected grid positions, patch / reserved /
  history maps, v1 path unchanged; `tsteps = 3` encoder shape; Actor with v2 sizes on (N, 1924), `infer_hist_latent`
  with H = 3 reading the last 267 columns; runner record save / load matrix (v1 ↔ v1 ok, v2 ckpt under v1 raises, v1
  ckpt under v2 raises, width assert); student-step guard.
- **W3:** parsers and refusal combos; `combine` / `effective` truth table incl. priority; the foot event on a stand-in
  physx view (feet only, shared draw per env, μd = μs · ratio, ranges, private generator leaves the global stream
  untouched); per-env delay selection, rod-scale slew, cam actuator rows written and other rows untouched;
  `realised_delay_steps` nominal = 1.0 in a phase-mode cfg; noise zero on unscaled columns, bounded, and no draw at
  level 0; `foot_mu_eff` refresh semantics; `site_keys` literal.
- **W4:** `--f19` validation (skipped with a message if the F19 rows are absent on the machine); knob round-trips
  over the four §1.2 tables and a dump check per var; the CPU eval forward equals the harness write at network
  offsets (§8.3); pairing / CI on
  synthetic stamps; saliency = finite differences on a tiny random actor; IG completeness; attribution rules and the
  base-rate fallback on synthetic arrays; crash attribution via W5's functions; manifest generator determinism;
  `EVAL_CARRY` defaults pin; `TP_ROW_DRY` shows `row_strip`; gen refuses a leaked site key.
- **W5:** the §7.2 truth table (every class × failed / crossed / crash / active), masks disjoint, `promotion_mask`
  unchanged; `crossed` with NaN; `blocked_probe_points` geometry (envelope, hit / miss, below min speed); void
  fraction (interior 1, rim partial, ledge / terrace / field pit 0); `near_edge` on a 5 cm step vs a ramp;
  `blocker_contact` (horizontal over threshold near a blocker only; vertical ground force ignored; chassis points);
  impact threshold; appliers (unset writes nothing; armed adds exactly the named terms; requires-site refusals; slack
  SWAP / KEEP lists pinned against F19 p2a / p3a / p3b, unknown nonzero-weight reader raises, twins bitwise on unblocked
  rows, signatures pass the manager check, weights unchanged by the swap); `ENVELOPE_AX_M / AY_M` recomputed from
  `site_reach`; the parkour term's site-mode telemetry keys on a stand-in; replay script on synthetic npz.

### 10.3 Integration (main, CPU)

The full `tests/unit` suite with `CUDA_VISIBLE_DEVICES=""`, then the fable review the PLAN schedules for step 5.

### 10.4 Kit smokes (written by owners, run by main through the queue)

`CAMP/scripts/obs_dump.py` (W2: v1 vs v2 on Student-Play under the stripped eval env and at a payload level row; block
widths, mass column, flat readings, μ_eff and delay channels = their nominal realised values), `site_dr_smoke.py`
(W3, §6.6), the `site_rec.py` neutrality pair (W4: wrapped vs unwrapped row bitwise), and a 50-iteration training smoke
per new path (PLAN Verification).

## 11. Resolutions and open questions

### 11.1 PLAN "Left for implementation" items assigned here

1. **Curriculum inputs.** `promotion_mask_site` takes `failed` (crab_failure ∨ site_impact), `crossed` (`ep_r_max ≥
   R_cross` per tile, §3.3 table) and `crash`. Blockers have no crossed term and demote only on a fall or crash;
   void kinds demote only on a fall without a crossing (§7.2).
3. **Friction and restitution dose.** Ground friction `multiply` + ground restitution `max` (ground e = 0); a
   custom startup event draws μs, μd = μs · ratio and e for the footpad shapes; the smoke reads all three coefficients,
   both ground combine modes and the robot material's modes and recomputes the effective values (§6.2, §6.6).
8. **`flat` stance reference.** The level raster under the body centre: the walkable level with features and
   roughness removed (pit interiors read their rim, pads their own level), 0 on non-site generators (§5).
11. **Latency channel.** `action_delay_steps` reports the realised delay (per-env when armed; the scalar `delay` =
    1.0 in the stripped eval env). The obs dump checks it there (§6.4, §10.4).
12. **Chest vs straddle overlap.** Separated by footprint and height (§3.3), tested.
13. **Geometry knob.** `site` is a value of `KRABBY_FLAT_TERRAIN_GEOM`; rows choose their geometry through the
    existing eval composition; site terrain knobs never reach a row and are ignored, not refused, outside `site`
    (§3.7).
16. **Known difference (velocity).** T\*'s network "scan" slice (cols 75–206) contained the true `lin_vel_b × 2` (cols
    197–205), so T\* acted on TRUE velocity while its estimator learned com / friction / stiffness columns. v2 puts the
    velocity in the estimator slot (952–960): actions use the ESTIMATED 3-D velocity in training rollouts and in every
    eval row. The planar velocity also stays in prop cols 13–14 (true, both layouts), so the difference reduces to vz
    and a noisier copy of vx / vy. Accepted as the deployable path. The obs dump and the probes report the estimator's
    velocity error on the banks; gate a's no-regression is therefore a fair-or-harder test for v2.

### 11.2 Decisions beyond the PLAN (flagged for the fable review and main)

- v2 tile flags constant (§4.10).
- One foot-friction draw per env shared by the six feet (the surface condition is shared in P1; the six μ_eff
  channels are equal in P1 and become informative under P2's per-cell classes).
- The legacy `KRABBY_EDGE_W` term (`reward_feet_edge`) is NOT the 5 cm term and is not reused. It indexes the
  global edge mask with `world_to_pixel`, which drifts one pixel per tile row (up to 9 px = 0.72 m on the 10-row omni
  terrain, the drift `omni_exposure.tile_pixel_index` documents). It marks only the one-pixel riser columns (no
  dilation at `edge_width_thresh` 0.05 / hs 0.08) and is gated on `terrain_levels > 3`. Recommendation for the spec:
  site and later stages replace `KRABBY_EDGE_W=-0.3` with `KRABBY_SITE_EDGE_W=-0.3` (same per-foot count, correctly
  registered), confirmed by the §7.6 replay; the pilot keeps F19's knobs plus the step-4 terms.

### 11.3 Open questions (main decides at the named stop; none blocks implementation)

1. **Crash force threshold** (STOP 0): proposed rule `F_thr = max(50 N, 3 × p99 of non-foot ‖F_xy‖ on field_light
   rows outside fall windows)`; the `--stop0` read-out prints the inputs.
2. **ω_lim** for the impact termination: set from the §7.6 replay rule before the pilot.
3. **Pits ray coverage 0.80** (scatter is not a ring): if STOP 0 finds T\* routes between pits, the remedy is a higher
   cover in the band, not a ring (the trench is the ring kind).
4. **`eval_sha` moves** with the `EVAL_CARRY` edit (and `code_sha` with every edit above): accepted at this campaign's
   start per the hash-pin rule (edit and re-pin at a milestone). The step-6 neutrality row compares RESULTS bitwise;
   its env file gains the two default keys, which write nothing.
5. **Separate void critic** (lit review §5: BeamDojo's double critic) is not in the PLAN and not built; it is
   reported as a candidate remedy only.
6. **Slack scope (new in revision 1).** The §7.4 swap set removes stepping income (air time, stride) on blocked rows
   as well as the tracking penalties. That is a decision beyond the PLAN's "tracking target goes to 0" wording, taken
   because F19's gated terms otherwise tax standing; it is flagged for the step-5 fable review. If the §7.6 replay
   shows blocked-row stepping is rare on T\*, nothing changes; the alternative (target terms only, gates on the true
   command) is one list edit before the pilot, never after it.
7. **Slack pin source.** The SWAP / KEEP lists are pinned against F19 p2a / p3a / p3b `params/env.yaml` in the main
   checkout's `parkour/logs/rsl_rl/crab_hex_omni_teacher/`; the site-stage spec must not add a nonzero-weight
   planar-command reader without extending the lists (the applier raises if it does).

### 11.4 Review dispositions (revision 1, one line each where the review was wrong)

- §6.2: the shipped material event does NOT collapse `".*"` to `slice(None)` (IsaacLab compares the pattern list with
  the body names); the outcome the review relied on (one bucket per env on all shapes) holds anyway, and W3 builds
  its own shape map as the review asked.
- §8.1: `tp_lib.REPO` / `LOG_ROOT` resolve to the worktree, which lacks F19's rows; F19 is read from the main checkout's
  absolute path, campaign rows from the queue's `TP_OUT`.
- §7.4: the "gate family keeps the true command" fix is rejected; F19's excess-feet and foot-idle gates and the
  air-time / stride incomes all take `c_eff` (reason in §7.4). The review's swap of the L1 and cross-velocity terms is
  adopted.
- Minor note on the envelope: DESIGN quoted one number (|x| ≤ 0.55), not two; the review's remedy (derive `ax, ay` from
  `site_reach`) is adopted anyway (§1.1, §7.4).
- B3's "seven W3 parsers": W3 owns eight knobs; §1.2 names all eight.
