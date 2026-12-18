"""Measured physical-hardware dimensions for the Krabby hexapod (single source of truth).

Every number the robot model is generated from lives here, in the units it was measured
in (inches / pounds), with metric values derived. ``assets/scripts/generate_crab.py``
consumes this module to emit ``assets/crab.usda`` (the plant of record) and the variants under
``assets/variants/`` (incl. the legacy golden); sim-side config (defaults,
limits, actuator parameters) imports the derived constants so the USD and the configs can
never drift apart.

Provenance (2026-08-20 measurement session, user-confirmed against CAD):
- CAD cross-check parsed ``~/krabby/joint_specs/KrabV3-Legs.svg`` numerically (1 SVG unit
  = 1 mm). Femur hinge-to-hinge 23.0 in comes from CAD (both CAD versions agree; the
  stated 23.5 in was approximate). Tibia knee-to-toe 32.5 in and the 3.0 in knee lever are
  AS-BUILT values that supersede the SVG (31.3 in / 4.76 in hole).
- ROMs (yaw +-25 deg, hip 45-150 deg, knee 5-140 deg) supersede the 2026-08-13 set.
  Hip ROM is measured from vertical-UP: 45 deg = femur raised (retracted), 150 deg =
  femur extended down. Knee ROM is the interior femur-tibia angle.
- The hip is a VERTICAL plate door-hinged to the body side face (corrected 2026-08-20
  evening from the user's video review — the first model wrongly read it as a horizontal
  outboard beam). The yaw axis is the plate's inboard vertical edge, flush with the wall;
  the femur pivot is mid-width (2.5 in outboard), 22.334 in below the plate's top tip.
  The hip-pitch actuator hangs from the CAD small hole 2.08 in from the TOP tip (~20.3 in
  above the femur pivot); the knee actuator anchors near the pivot on the plate.
- Masses are all-inclusive: body 350 lb with everything in it, each leg 26.2 lb including
  both linear actuators. Leg parts are 1 in plywood; the per-link split below is estimated
  from part volumes + actuator bodies at their anchor positions, normalized to the
  measured leg total. Replace the estimates with real part weights if ever available.
- 2026-09 leg-mount change (splay 15 deg / outer axes 2.5 in, see the leg-mount layout block):
  chosen from the sim morphology campaigns (``.../experiments/2026-09-02_1446_leg_mount_morphology``,
  ``2026-09-04_1105_morph_x_exposure``, ``2026-09-06_2130_a15b_lineage``); it is a rigid mount
  transform, so every other measurement here is unchanged.

This module is stdlib-only (no torch, no Isaac) so the USD generator and unit tests can
import it directly (sys.path insertion of this directory, same pattern as
``test_crab_hex_cam_mapping.py``).
"""

import math
import os

IN_TO_M = 0.0254
LB_TO_KG = 0.45359237

# --------------------------------------------------------------------------------------
# Body / chassis
# --------------------------------------------------------------------------------------
BODY_LENGTH_X_IN = 28.0  # travel-direction dimension; the leg rows run along this side
BODY_WIDTH_Y_IN = 48.0  # lateral dimension between the two leg-bearing side faces
BODY_HEIGHT_IN = 12.5
# 2026-11-16 body-mass correction (user): the 350 lb all-inclusive figure of the 2026-08-20 session
# is superseded. Wood frame ~84 lb + six Z5D120 yaw gearmotors (assumed 11 lb each; no published
# weight -- comparable 90 mm 120 W gearmotors with a 5GU head list 4-5 kg) + ~44 lb of batteries
# = 194 lb (main plant). The no-battery body (150 lb) is plant ``A15+B_nobatt`` (and the 500 N hip
# plant ``A15+B_yh8hip``). Every plant generated before this date (incl. the trained policies of
# record) used LEGACY_BODY_MASS_LB; the ``A15+B_350lb`` plant keeps that body.
BODY_FRAME_MASS_LB = 84.0
YAW_GEARMOTOR_MASS_LB = 11.0  # assumed (user, 2026-11-16) pending a weighing
BATTERY_MASS_LB = 44.0
BODY_NO_BATTERY_MASS_LB = BODY_FRAME_MASS_LB + 6.0 * YAW_GEARMOTOR_MASS_LB  # 150.0
BODY_MASS_LB = BODY_NO_BATTERY_MASS_LB + BATTERY_MASS_LB  # 194.0
LEGACY_BODY_MASS_LB = 350.0  # 2026-08-20 all-inclusive (batteries, electronics, yaw gearmotors)

BODY_SIZE_M = (
    BODY_LENGTH_X_IN * IN_TO_M,  # 0.7112
    BODY_WIDTH_Y_IN * IN_TO_M,  # 1.2192
    BODY_HEIGHT_IN * IN_TO_M,  # 0.3175
)

# --------------------------------------------------------------------------------------
# Leg mount layout (3 legs per 28-inch side; yaw hinge flush with the body side face)
# --------------------------------------------------------------------------------------
# Plant of record since 2026-09-09 ("A15+B", leg-mount morphology campaigns 2026-09-02..09-07,
# user decision 2026-09-06): the outer yaw axes are re-hinged to 2.5 in from the body ends
# (axes at +-(14 - 2.5) = +-11.5 in from body centre along X; middle leg at 0) and the
# front/rear leg mounts are shimmed 15 deg outward (row F toes toward -x, row R toward +x;
# mid legs never splay). The 2026-08-20 build measured the axes at 5.5 in with no splay --
# kept below as the LEGACY values (``assets/variants/crab_simple__splay00_axis5p5in.usda``; every
# checkpoint before the a15b lineage was trained on that geometry).
OUTER_LEG_AXIS_FROM_BODY_END_IN = 2.5
OUTER_ROW_SPLAY_DEG = 15.0
LEGACY_OUTER_LEG_AXIS_FROM_BODY_END_IN = 5.5  # measured to the yaw axis (2026-08-20)
LEGACY_OUTER_ROW_SPLAY_DEG = 0.0
LEG_MOUNT_Y_M = BODY_WIDTH_Y_IN / 2.0 * IN_TO_M  # yaw axis sits on the side face plane

# --------------------------------------------------------------------------------------
# Hip plate (VERTICAL 1-in plywood plate, corrected 2026-08-20 evening from video review:
# door-hinged to the body side face along its inboard vertical edge — the yaw axis. It
# extends 5 in horizontally outboard and sticks ~6.6 in past the top and bottom of the
# 12.5 in body. The femur pivot pin is mid-width (2.5 in outboard of the wall), 3.25 in
# below the body bottom = 22.334 in below the plate's top tip. The earlier model read the
# 22.3 in dimension as a HORIZONTAL outboard beam — wrong by ~0.5 m of leg offset.)
# --------------------------------------------------------------------------------------
PLY_THICKNESS_IN = 1.0
HIP_PLATE_LENGTH_IN = 25.667  # CAD part length — runs VERTICALLY
HIP_PLATE_WIDTH_IN = 5.0  # horizontal outboard extent from the side face
FEMUR_PIVOT_FROM_PLATE_TOP_IN = 22.334  # top tip -> femur pivot, CAD ("tip to hinge")
LEGACY_FEMUR_PIVOT_OUTBOARD_IN = 2.5  # middle of the plate width, from the wall (CAD)
# Femur pivot is 3.25 in below the body bottom face.
LEGACY_FEMUR_PIVOT_BELOW_BODY_IN = 3.25
# The femur pivot of the RUNTIME leg geometry (see "Leg geometry" below): these names are re-bound there to the
# selected geometry's pivot (the 2026-11-24 measured leg's is ~3.2 in outboard in its plane and 2.57 in ABOVE the belly). The plate
# invariant and the link mass model below always use the LEGACY (CAD) pivot, so the USD generator stays env-free.
FEMUR_PIVOT_OUTBOARD_IN = LEGACY_FEMUR_PIVOT_OUTBOARD_IN
FEMUR_PIVOT_BELOW_BODY_IN = LEGACY_FEMUR_PIVOT_BELOW_BODY_IN
# Linear-actuator rear anchors on the plate:
HIP_ACT_ANCHOR_FROM_TOP_TIP_IN = 2.08  # CAD small hole near the plate's TOP tip

FEMUR_PIVOT_OUTBOARD_M = FEMUR_PIVOT_OUTBOARD_IN * IN_TO_M  # 0.0635
# Femur pivot z relative to the body center (z-up, body center at 0):
FEMUR_PIVOT_Z_M = -(BODY_HEIGHT_IN / 2.0 + FEMUR_PIVOT_BELOW_BODY_IN) * IN_TO_M
# Derived invariant: the plate is centered on the body's mid-height EXACTLY (pivot
# 3.25 in below a 12.5 in body, 22.334 in below the top of a 25.667 in plate =>
# top tip = +half-plate-length). Assert so a future measurement change that breaks the
# symmetry is noticed rather than silently mis-centered.
HIP_PLATE_CENTER_Z_M = -(BODY_HEIGHT_IN / 2.0 + LEGACY_FEMUR_PIVOT_BELOW_BODY_IN) * IN_TO_M + (
    FEMUR_PIVOT_FROM_PLATE_TOP_IN - HIP_PLATE_LENGTH_IN / 2.0
) * IN_TO_M
assert abs(HIP_PLATE_CENTER_Z_M) < 1e-3, (
    f"hip plate no longer centered on the body ({HIP_PLATE_CENTER_Z_M:+.4f} m); "
    "update the generator's plate placement if this is a real measurement change"
)

# --------------------------------------------------------------------------------------
# Femur (1-in plywood plate, hangs from the hip beam's outboard pivot)
# --------------------------------------------------------------------------------------
FEMUR_PART_LENGTH_IN = 29.667  # CAD part length (hinges 3.33 in from each end)
FEMUR_WIDTH_IN = 5.0
FEMUR_HINGE_TO_HINGE_IN = 23.0  # CAD-confirmed (23.5 was approximate)
FEMUR_ACT_ATTACH_FROM_HIP_PIVOT_IN = 4.74  # inner hole, all legs (4.74/5.86 patterns)

FEMUR_HINGE_TO_HINGE_M = FEMUR_HINGE_TO_HINGE_IN * IN_TO_M  # 0.5842

# --------------------------------------------------------------------------------------
# Tibia (tapered 1-in plywood plank; bare plywood toe, no pad and no foot sensor)
# --------------------------------------------------------------------------------------
TIBIA_KNEE_TO_TOE_IN = 32.5  # as-built (supersedes the 31.3 in SVG value)
TIBIA_ABOVE_KNEE_IN = 6.83  # CAD: knee pivot to the top end (carries the actuator lever)
TIBIA_WIDTH_IN = 5.0  # at the knee; the plank tapers toward the toe
TIBIA_ACT_LEVER_IN = 3.0  # knee-actuator attachment above the knee pivot (as-built hole)
TIBIA_TAPER_VOLUME_FACTOR = 0.75  # tapered plank vs full rectangle, for mass estimate

TIBIA_KNEE_TO_TOE_M = TIBIA_KNEE_TO_TOE_IN * IN_TO_M  # 0.8255
TIBIA_PART_LENGTH_IN = TIBIA_ABOVE_KNEE_IN + TIBIA_KNEE_TO_TOE_IN  # 39.33

# --------------------------------------------------------------------------------------
# Joint ranges of motion (hardware conventions, 2026-08-20)
# --------------------------------------------------------------------------------------
YAW_THROW_DEG = 25.0  # +-25 deg, measured; supersedes the SVG-derived 28.54 deg
# LEGACY (2026-08-20) pitch ranges -- every trained policy. The measured 2026-11-24 leg has its own
# (``HW_*`` below); the module-level ranges follow ``KRABBY_LEG_GEOMETRY`` (see "Leg geometry").
# Hip: measured from vertical-UP; 45 deg = femur raised/retracted, 150 deg = down/extended.
LEGACY_HIP_ROM_FROM_UP_DEG = (45.0, 150.0)
# Knee: interior femur-tibia angle; 140 deg = extended, 5 deg = retracted/folded.
LEGACY_KNEE_INTERIOR_ROM_DEG = (5.0, 140.0)

# --------------------------------------------------------------------------------------
# Leg geometry (2026-11-24): which pitch linkage + joint ranges the plant has.
# --------------------------------------------------------------------------------------
# ``KRABBY_LEG_GEOMETRY`` (read once, at import, like KRABBY_HIP_ACTUATOR; plant ``A15+B_hw1124`` sets it):
#   ``legacy``        (default) the 2026-08-20 CAD/estimate linkage every trained policy used;
#   ``hw_2026_11_24`` the leg MEASURED on the robot on 2026-11-24 (docs/leg-geometry-measurements-2026-11-24.md and
#                     the laptop's DATA replies the same day): femur pivot ~3.0 in outboard and 2.5-2.65 in ABOVE the belly
#                     (the CAD has 2.5 out, 3.25 below; the hip plate rides ~5.8 in higher with it); hip 42 deg up .. 68 deg down over its 1069 counts (203 mm of
#                     rod, 5.27 counts/mm); the FEMUR-mounted knee (interior 19 deg at the curl stop .. 133 deg at full
#                     retraction over 779 counts, 146 mm, its anchor in the femur's outer hole); both pitch actuators the
#                     YH8-523D class (500 N rated).
# Link lengths (femur 23.0 in measured) and the CAD outlines are the same in both. The numbers below are refit v2
# (``crab_hex_omni_task/experiments/2026-11-24_stand_retrain/results/refit_leg_v4.json``; a unit test pins the copy).
# The HIP linkage is an EQUIVALENT rigid four-bar fitted to the measured femur angle vs hall counts (tape, phone and
# square at counts 0 / 478 / 482 / 612 / 846 / 1069) and the measured rod travel; its side lengths are NOT the robot's
# (the measured 15.9 / 4.75 in triangle pinned at the femur bolt cannot reproduce the angles -- the real rotation axis
# is under investigation). By virtual work its rod travel per radian is the real one, so rod speed and rod force map to
# hip speed and torque correctly for a rigid joint; the ~2 deg of compliance seen under the leg's own weight is not
# modelled. The knee is a physical fit (anchor measured 17.14 in from the knee) to six tibia inclinations; its four-bar
# cannot follow their shape exactly: tibia directions within ~4.7 deg, the interior angles read at 508-706 3.2-6.9 deg low.
LEG_GEOMETRY_LEGACY = "legacy"
LEG_GEOMETRY_HW_2026_11_24 = "hw_2026_11_24"
# P6a2 (2026-12-18): the measured leg (femur pivot, links and femur-mounted knee exactly as ``hw_2026_11_24``) with the
# robot's SLA08 hips on the LEGACY geometry's SLA08 pins (Nick 12-17: the hips are SLA08 on the old mounts): body pin
# 21 in above the femur pivot on the plate's mid-line, femur pin 4.74 in out on the femur axis (``SLA08_HIP_PIN_*_IN``
# below), rod window 450-650 mm; the hip actuator is the labelled SLA08-24-100-200-450 (200 N, 100 mm/s,
# ``HIP_ACTUATOR_SLA08_24_100_200``, Nick 12-18). Plant ``A15+B_hw1124_sla08``. Only the hip differs from hw_2026_11_24.
LEG_GEOMETRY_HW_2026_11_24_SLA08 = "hw_2026_11_24_sla08"
LEG_GEOMETRIES = (LEG_GEOMETRY_LEGACY, LEG_GEOMETRY_HW_2026_11_24, LEG_GEOMETRY_HW_2026_11_24_SLA08)
# The geometries on the MEASURED leg (its femur pivot, hip plate and femur-mounted knee); which HIP they carry is
# :data:`HW_FIT_HIP_GEOMETRIES` (the fitted equivalent linkage + YH8-523D) or the SLA08 on the legacy pins.
HW_LEG_GEOMETRIES = (LEG_GEOMETRY_HW_2026_11_24, LEG_GEOMETRY_HW_2026_11_24_SLA08)
HW_FIT_HIP_GEOMETRIES = (LEG_GEOMETRY_HW_2026_11_24,)
LEG_GEOMETRY_NAME = os.environ.get("KRABBY_LEG_GEOMETRY", "").strip() or LEG_GEOMETRY_LEGACY
if LEG_GEOMETRY_NAME not in LEG_GEOMETRIES:
    raise ValueError(f"KRABBY_LEG_GEOMETRY={LEG_GEOMETRY_NAME!r}; known: {LEG_GEOMETRIES}")

# Hall encoders on both pitch actuators (firmware hallcal-1123: both edges of hall A, direction from B).
HALL_COUNTS_PER_MM = 5.33
HW_HIP_FULL_COUNTS = 1069  # switch to switch; count 0 = rod retracted = femur curled up (FR measured 1070)
HW_KNEE_FULL_COUNTS = 779  # count 0 = the leg's own curl stop (rod extended); 779 = rod retracted (switch); 779-790 seen
HW_FIT_2026_11_24 = {
    # hip (EQUIVALENT linkage, see above): rod from an anchor (uA outboard, zA up from the femur pivot) to a femur pin at
    # radius a_f, dp deg from the femur axis toward its upper edge; Lh0 = equivalent pin-to-pin at count 0 (only its
    # TRAVEL, counts / hip_cpm, is physical); hip_cpm = the hip's hall counts per mm of rod (label 203.2 mm over 1069 counts = 5.26; ruler 5.34-5.44).
    "a_f": 6.7296,
    "dp": -3.18149,
    "uA": 0.678564,
    "zA": 6.69509,
    "Lh0": 5.16579,
    "hip_cpm": 5.27336,
    # knee (on the femur): anchor D in from the knee toward the pivot, on the femur axis (measured: the outer femur hole);
    # tibia lever pin at radius r above the knee, dk deg from the tibia axis toward its actuator-arm edge; b0 = interior
    # angle at count 0 (the curl stop).
    "r": 3.44963,
    "dk": 17.0837,
    "D": 17.1406,
    "b0": 19.5308,
    # femur pivot: pu outboard of the side wall IN THE LEG PLANE (the ruler's 3.0 in is pu * cos(leg yaw); measured yaw 13.2 deg), ph relative to the
    # belly plane (+ up), inches (measured +2.5 tape / +2.65 diagonal)
    "pu": 3.04196,
    "ph": 2.56103,
}


def hw_hip_rod_in(counts: float) -> float:
    """Measured leg: hip pin-to-pin rod length (in, fit-equivalent) at hip hall ``counts``."""
    return HW_FIT_2026_11_24["Lh0"] + counts / HW_FIT_2026_11_24["hip_cpm"] / 25.4


def hw_hip_deg(counts: float) -> float:
    """Measured leg: femur angle below horizontal (sim convention, deg) at hip hall ``counts`` (fitted_leg.hip_angle_deg)."""
    p = HW_FIT_2026_11_24
    mag_a = math.hypot(p["uA"], p["zA"])
    cos_arg = (mag_a * mag_a + p["a_f"] ** 2 - hw_hip_rod_in(counts) ** 2) / (2.0 * mag_a * p["a_f"])
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_arg))) - math.atan2(p["zA"], p["uA"])) + p["dp"]


def hw_knee_rod_in(counts: float) -> float:
    """Measured leg: knee pin-to-pin rod length (in) at knee hall ``counts`` (the rod SHORTENS as counts rise)."""
    p = HW_FIT_2026_11_24
    rod0 = math.sqrt(p["D"] ** 2 + p["r"] ** 2 + 2.0 * p["r"] * p["D"] * math.cos(math.radians(p["b0"] + p["dk"])))
    return rod0 - counts / HALL_COUNTS_PER_MM / 25.4


def hw_knee_interior_deg(counts: float) -> float:
    """Measured leg: interior femur-tibia angle (deg) at knee hall ``counts`` (fitted_leg.knee_interior_deg)."""
    p = HW_FIT_2026_11_24
    rod = hw_knee_rod_in(counts)
    cos_arg = (rod * rod - p["D"] ** 2 - p["r"] ** 2) / (2.0 * p["r"] * p["D"])
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_arg)))) - p["dk"]


# Measured ranges = the angles at the hall ends (count 0 / full), i.e. exactly the rod window the linkage clamps to.
HW_HIP_ROM_FROM_UP_DEG = (hw_hip_deg(0) + 90.0, hw_hip_deg(HW_HIP_FULL_COUNTS) + 90.0)  # (22.0, 160.7)
HW_KNEE_INTERIOR_ROM_DEG = (hw_knee_interior_deg(0), hw_knee_interior_deg(HW_KNEE_FULL_COUNTS))  # (8.0, 133.7)

# The SLA08 hip's pins of the legacy geometry (crab_hex_linkage ``SLA08_HIP_ANCHOR_*`` / ``FEMUR_ATTACH_R_M`` read
# these): femur-pivot frame, +u outboard, +d DOWN, inches. Body (plate) pin on the plate's mid-line 21 in above the
# femur pivot; femur pin FEMUR_ACT_ATTACH_FROM_HIP_PIVOT_IN (4.74 in) out on the femur axis (phase 0).
SLA08_HIP_PIN_U_IN = 0.0
SLA08_HIP_PIN_D_IN = -21.0
SLA08_ROD_WINDOW_M = (0.450, 0.650)  # the SLA08's retracted length .. + stroke (both SLA08 dicts below; module-checked)


def sla08_hip_deg(rod_m: float) -> float:
    """SLA08 hip on the legacy pins: sim hip angle (deg; 0 = femur horizontal, + = down) at pin-to-pin ``rod_m`` (m)
    -- crab_hex_linkage.hip_angle_from_length's law of cosines, env-free (the USD generator's joint ranges)."""
    a = FEMUR_ACT_ATTACH_FROM_HIP_PIVOT_IN * IN_TO_M
    u, d = SLA08_HIP_PIN_U_IN * IN_TO_M, SLA08_HIP_PIN_D_IN * IN_TO_M
    mag_a = math.hypot(u, d)
    cos_arg = (a * a + mag_a * mag_a - rod_m * rod_m) / (2.0 * a * mag_a)
    return math.degrees(math.atan2(d, u) + math.acos(max(-1.0, min(1.0, cos_arg))))


# hw_2026_11_24_sla08: the hip's range is the SLA08 window on those pins (-48.7 .. +74.0 deg sim; the 650 mm end is
# ~16.0 deg (3.8 mm of rod) short of dead centre, lever ~27 mm there); the knee's is the measured leg's.
HW_SLA08_HIP_ROM_FROM_UP_DEG = (sla08_hip_deg(SLA08_ROD_WINDOW_M[0]) + 90.0, sla08_hip_deg(SLA08_ROD_WINDOW_M[1]) + 90.0)


def pitch_rom_deg(geometry: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """(hip ROM from vertical-up, knee interior ROM), degrees, of a leg geometry (env-free: the USD generator uses it)."""
    if geometry == LEG_GEOMETRY_LEGACY:
        return LEGACY_HIP_ROM_FROM_UP_DEG, LEGACY_KNEE_INTERIOR_ROM_DEG
    if geometry == LEG_GEOMETRY_HW_2026_11_24:
        return HW_HIP_ROM_FROM_UP_DEG, HW_KNEE_INTERIOR_ROM_DEG
    if geometry == LEG_GEOMETRY_HW_2026_11_24_SLA08:
        return HW_SLA08_HIP_ROM_FROM_UP_DEG, HW_KNEE_INTERIOR_ROM_DEG
    raise ValueError(f"unknown leg geometry {geometry!r}; known: {LEG_GEOMETRIES}")


# Sim conventions (unchanged from the existing model):
#   hip:  0 = femur horizontal, positive = femur down  => sim = 90 - angle_from_down
#         angle_from_down = 180 - angle_from_up
#   knee: 0 = tibia perpendicular to femur (interior 90), positive folds the toe inboard
#         (left legs)                                   => sim = 90 - interior
#   Right legs (FR/MR/RR) carry a 180-deg Z frame flip (localRot0 = (0,0,1,0)), so their
#   knee limits mirror: R = (-L_upper, -L_lower).
def pitch_sim_limits_deg(geometry: str) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """(hip, left knee, right knee) sim joint limits in degrees of a leg geometry (env-free)."""
    hip_rom, knee_rom = pitch_rom_deg(geometry)
    hip_from_down = (180.0 - hip_rom[1], 180.0 - hip_rom[0])
    hip = (90.0 - hip_from_down[1], 90.0 - hip_from_down[0])
    knee_left = (90.0 - knee_rom[1], 90.0 - knee_rom[0])
    knee_right = (-knee_left[1], -knee_left[0])
    return hip, knee_left, knee_right


# Runtime ranges of the selected geometry (what the linkage, sh_kin and the readers see).
HIP_ROM_FROM_UP_DEG, KNEE_INTERIOR_ROM_DEG = pitch_rom_deg(LEG_GEOMETRY_NAME)
HIP_SIM_LIMITS_DEG, KNEE_SIM_LIMITS_LEFT_DEG, KNEE_SIM_LIMITS_RIGHT_DEG = pitch_sim_limits_deg(LEG_GEOMETRY_NAME)


# Hip plate of the measured leg (DATA p2, 2026-11-24): its BOTTOM end is ~flush with the belly (0-0.25 in above it) and its
# top ~24 in above the belly (the CAD plate is centred on the body, 6.6 in past both faces, and 25.667 in long -- the real one
# looks ~1.7 in shorter; the USD keeps the CAD length and places the bottom end, the end the curled tibia passes).
HW_HIP_PLATE_BOTTOM_ABOVE_BELLY_IN = 0.125


def hip_plate_center_z_m(geometry: str) -> float:
    """Hip plate centre height relative to the body centre (m) of a leg geometry (env-free)."""
    if geometry == LEG_GEOMETRY_LEGACY:
        return HIP_PLATE_CENTER_Z_M
    if geometry in HW_LEG_GEOMETRIES:
        return (-BODY_HEIGHT_IN / 2.0 + HW_HIP_PLATE_BOTTOM_ABOVE_BELLY_IN + HIP_PLATE_LENGTH_IN / 2.0) * IN_TO_M
    raise ValueError(f"unknown leg geometry {geometry!r}; known: {LEG_GEOMETRIES}")


def femur_pivot_in(geometry: str) -> tuple[float, float]:
    """(outboard of the side wall, below the belly plane) of the femur pivot, inches, of a leg geometry (env-free)."""
    if geometry == LEG_GEOMETRY_LEGACY:
        return LEGACY_FEMUR_PIVOT_OUTBOARD_IN, LEGACY_FEMUR_PIVOT_BELOW_BODY_IN
    if geometry in HW_LEG_GEOMETRIES:
        return HW_FIT_2026_11_24["pu"], -HW_FIT_2026_11_24["ph"]
    raise ValueError(f"unknown leg geometry {geometry!r}; known: {LEG_GEOMETRIES}")


def femur_pivot_m(geometry: str) -> tuple[float, float]:
    """(outboard of the side wall, z relative to the body centre) of the femur pivot, metres (env-free)."""
    out_in, below_in = femur_pivot_in(geometry)
    return out_in * IN_TO_M, -(BODY_HEIGHT_IN / 2.0 + below_in) * IN_TO_M


# Runtime pivot of the selected geometry (foot FK, sh_kin and the readers use these names).
FEMUR_PIVOT_OUTBOARD_IN, FEMUR_PIVOT_BELOW_BODY_IN = femur_pivot_in(LEG_GEOMETRY_NAME)
FEMUR_PIVOT_OUTBOARD_M, FEMUR_PIVOT_Z_M = femur_pivot_m(LEG_GEOMETRY_NAME)
# Passive Body_Hip hard stop: wide enough that the soft limit (0.9x) clears the cam throw.
YAW_HARD_LIMIT_DEG = 28.0  # soft = 25.2 deg > 25.0 deg cam throw

# Joint defaults live in crab_hex_linkage.py (hip_default_rad / knee_default_left_rad):
# the hardware-natural neutral is both actuators at exact mid-stroke, which requires the
# linkage geometry, not just the ROM table.

# --------------------------------------------------------------------------------------
# Actuators (user-confirmed against hardware/Uno-v0.2/motor-sourcing-summary.md)
# --------------------------------------------------------------------------------------
# Hip-pitch: Sunline SLA08-24 (label: SLA08-24-100-200, 24 V, IP65, max 10 A).
HIP_ACTUATOR_SLA08 = {
    "force_n": 2000.0,
    "stroke_m": 0.200,
    "speed_loaded_m_s": 0.028,
    "retracted_len_m": 0.450,  # from the label's trailing -450; verify on hardware
    "mass_kg_est": 3.0,
}
# NOTE (P6a2, 2026-12-18): the 2000 N / 28 mm/s figures above are a variant that does not exist (Nick 12-18, from the
# actuator labels: "same as bench. there is no 2000N variant"). They stay as they are because every trained policy and
# plant before P6a2 ran them (changing them would change the default plant); correcting them is a follow-up.
#
# The robot's hips as labelled (plans/orin-stand-net/P3-calibration/ANSWERS.md "Labels", 12-18): item
# SLA08-24-100-200-450 -- stroke 200 mm (from 450 mm retracted: the same 450-650 mm window), load force 200 N, load
# speed 100 mm/s, max current 10 A, 24 VDC, inner limit switches. Only plant A15+B_hw1124_sla08 (leg geometry
# hw_2026_11_24_sla08) uses it. The label gives no self-lock (holding) force: a 100 mm/s screw may well be
# backdrivable, so nothing here assumes the 2800 N of the nonexistent variant.
HIP_ACTUATOR_SLA08_24_100_200 = {
    "force_n": 200.0,
    "stroke_m": 0.200,
    "speed_loaded_m_s": 0.100,
    "retracted_len_m": 0.450,
    "mass_kg_est": HIP_ACTUATOR_SLA08["mass_kg_est"],  # unweighed; link masses never follow this dict
}
# the window the hw_2026_11_24_sla08 joint ranges were computed from (defined above them) is both SLA08 dicts'
for _spec in (HIP_ACTUATOR_SLA08, HIP_ACTUATOR_SLA08_24_100_200):
    if SLA08_ROD_WINDOW_M != (_spec["retracted_len_m"], _spec["retracted_len_m"] + _spec["stroke_m"]):
        raise AssertionError("SLA08_ROD_WINDOW_M drifted from an SLA08 actuator dict")
del _spec
# 2026-11-16 hip swap candidate (user): Yuhuang YH8-523D-203.2-333.2-24-40-500-HALL (label: stroke
# 203.2 mm, 24 V, 40 mm/s, 500 N, 80 W, duty max 10 % / 2 min per 18 min). 333.2 mm retracted
# pin-to-pin is read from the part number -- verify on hardware. Loaded speed 33 mm/s is the
# sourcing doc's YH8-523D figure at 500 N (the label's 40 mm/s is the no-load class).
HIP_ACTUATOR_YH8_500 = {
    "force_n": 500.0,
    "stroke_m": 0.2032,
    "speed_loaded_m_s": 0.033,
    "retracted_len_m": 0.3332,
    "mass_kg_est": 1.5,
}
# ``KRABBY_HIP_ACTUATOR`` selects the hip-pitch actuator for the LINKAGE (rod window, rod speed,
# rated force, anchor -- see crab_hex_linkage): ``sla08`` (default, every trained policy) or
# ``yh8_500`` (plant ``A15+B_yh8hip``). Link MASSES never follow it: the USD is generated from the
# measured 26.2 lb leg built with the SLA08 (see _RAW_LINK_KG), so the generator stays env-free.
HIP_ACTUATORS = {"sla08": HIP_ACTUATOR_SLA08, "yh8_500": HIP_ACTUATOR_YH8_500}
HIP_ACTUATOR_NAME = os.environ.get("KRABBY_HIP_ACTUATOR", "").strip() or "sla08"
if HIP_ACTUATOR_NAME not in HIP_ACTUATORS:
    raise ValueError(f"KRABBY_HIP_ACTUATOR={HIP_ACTUATOR_NAME!r}; known: {sorted(HIP_ACTUATORS)}")
HIP_ACTUATOR = HIP_ACTUATORS[HIP_ACTUATOR_NAME]
# Knee: Yuhuang YH8-523D. (LEGACY window: the hip-plate-era estimate every trained policy used. The link
# masses always use this dict, so the USD generator stays env-free.)
LEGACY_KNEE_ACTUATOR = {
    "force_n": 500.0,
    "stroke_m": 0.200,
    "speed_loaded_m_s": 0.033,
    "retracted_len_m": 0.450,  # assumed same class; verify on hardware
    "mass_kg_est": 1.5,
}
KNEE_ACTUATOR = LEGACY_KNEE_ACTUATOR

# Measured leg (KRABBY_LEG_GEOMETRY=hw_2026_11_24): both pitch actuators are the YH8-523D class (the owner swapped the
# hips to the knees' smaller motor; 2026-11-24). Rod windows are the measured hall travel (hip 1069 counts = the label's
# 203.2 mm; knee 779 counts = 146.2 mm at 5.33 counts/mm from the leg's curl stop to the retracted switch), placed where the
# refit puts them; the hip's absolute lengths are those of its EQUIVALENT linkage (only the travel is physical). Speeds are
# the 2026-11-24 mid-stroke measurements at PWM 200 (the highest in use) with the leg hanging: hip 27.8 out / 25.5 back ->
# 26.6 mm/s, knee 33.2 / 33.8 -> 33.5 mm/s; under load they slow (the knee crawled ~3 mm/s lifting the outstretched leg at
# PWM 128), which this model does not derate. Force is the YH8-523D's 500 N rating, pending the bench push (MEAS f1).
HW_HIP_ACTUATOR = {
    "force_n": 500.0,
    "stroke_m": HW_HIP_FULL_COUNTS / HW_FIT_2026_11_24["hip_cpm"] / 1000.0,
    "speed_loaded_m_s": 0.0266,
    "retracted_len_m": hw_hip_rod_in(0) * IN_TO_M,
    "mass_kg_est": HIP_ACTUATOR_YH8_500["mass_kg_est"],
}
HW_KNEE_ACTUATOR = {
    "force_n": 500.0,
    "stroke_m": HW_KNEE_FULL_COUNTS / HALL_COUNTS_PER_MM / 1000.0,
    "speed_loaded_m_s": 0.0335,
    "retracted_len_m": hw_knee_rod_in(HW_KNEE_FULL_COUNTS) * IN_TO_M,  # the knee rod is SHORTEST at full counts
    "mass_kg_est": LEGACY_KNEE_ACTUATOR["mass_kg_est"],
}
if LEG_GEOMETRY_NAME == LEG_GEOMETRY_HW_2026_11_24:
    # the measured leg carries the YH8-523D hip: refuse a contradictory KRABBY_HIP_ACTUATOR (plant A15+B_hw1124
    # sets yh8_500, which also keeps the scene config's hip-actuator import check consistent)
    if HIP_ACTUATOR_NAME != "yh8_500":
        raise ValueError(
            f"KRABBY_LEG_GEOMETRY={LEG_GEOMETRY_NAME!r} needs KRABBY_HIP_ACTUATOR=yh8_500 (got {HIP_ACTUATOR_NAME!r}); "
            "use KRABBY_PLANT=A15+B_hw1124"
        )
    HIP_ACTUATOR = HW_HIP_ACTUATOR
    KNEE_ACTUATOR = HW_KNEE_ACTUATOR
elif LEG_GEOMETRY_NAME == LEG_GEOMETRY_HW_2026_11_24_SLA08:
    # the measured leg with the SLA08 hip on the legacy pins (P6a2): refuse any other KRABBY_HIP_ACTUATOR (plant
    # A15+B_hw1124_sla08 sets none, i.e. the default sla08); the hip is the LABELLED SLA08-24-100-200-450 (200 N,
    # 100 mm/s), not HIP_ACTUATOR_SLA08; the knee is the measured leg's
    if HIP_ACTUATOR_NAME != "sla08":
        raise ValueError(
            f"KRABBY_LEG_GEOMETRY={LEG_GEOMETRY_NAME!r} carries the SLA08 hip, so it needs KRABBY_HIP_ACTUATOR=sla08 "
            f"(got {HIP_ACTUATOR_NAME!r}); use KRABBY_PLANT=A15+B_hw1124_sla08"
        )
    HIP_ACTUATOR = HIP_ACTUATOR_SLA08_24_100_200
    KNEE_ACTUATOR = HW_KNEE_ACTUATOR
# Yaw: 24 V brushed gearmotor through the Whitworth quick-return crank.
YAW_MOTOR = {"speed_rpm": 30.0, "torque_nm": 20.0}
# Commanded-speed acceleration limit for the cam channels (gait-formation Phase 0):
# the real gearmotor cannot step 0 -> 30 RPM instantly; ramping full speed over ~0.5 s
# is a conservative hardware-faithful bound. Also removes the instant-full-throttle
# wheelie exploit structurally (both smoke tests) and serves gait smoothness.
CAM_ACCEL_LIMIT_RAD_S2 = math.pi / 0.5
# Whitworth ratio from the measured throw (overrides the SVG-derived K = 0.4778: the
# hardware sweep is the ground truth for the built crank/slot geometry).
YAW_K = math.sin(math.radians(YAW_THROW_DEG))  # 0.42262

# Gait clock (gait-formation-v2 Phase 1, 2026-08-22): cadence-to-command mapping for the
# clock-referenced contact-schedule reward. Endpoints anchored to hardware: the top of the
# formation command band maps to the cam motor's full speed (30 RPM = 0.5 rev/s — one gait
# cycle per cam revolution), and commands below the env's lin-vel clip are stops (clock
# frozen, all-stance schedule). Phase-0 scripted-gait probes measured ~0.07 m/s at
# 0.25 rev/s under the standard tripod phasing (setAB fixture), so the linear map is a
# specification the policy must beat with better phasing, not a kinematic identity.
CLOCK_F_MAX_REV_S = 0.5
CLOCK_V_MAX_M_S = 0.35
CLOCK_CMD_STOP_M_S = 0.2

# --------------------------------------------------------------------------------------
# Masses (per-link split estimated, normalized to the measured totals)
# --------------------------------------------------------------------------------------
LEG_MASS_LB = 26.2  # includes both linear actuators
CAMSHAFT_MASS_KG = 0.3  # virtual cam rotor (kept; carries the pinned diagonalInertia)
CAMSHAFT_DIAGONAL_INERTIA = 0.015  # placeholder pending hardware measurement (see scene cfg)
FOOTPAD_MASS_KG = 0.05  # toe-tip collision proxy (represents the bare plywood toe)

PLY_DENSITY_KG_M3 = 680.0  # birch plywood
_IN3_TO_M3 = IN_TO_M**3


def _ply_mass_kg(volume_in3: float) -> float:
    return volume_in3 * _IN3_TO_M3 * PLY_DENSITY_KG_M3


_HIP_PLY_KG = _ply_mass_kg(HIP_PLATE_LENGTH_IN * HIP_PLATE_WIDTH_IN * PLY_THICKNESS_IN)
_FEMUR_PLY_KG = _ply_mass_kg(FEMUR_PART_LENGTH_IN * FEMUR_WIDTH_IN * PLY_THICKNESS_IN)
_TIBIA_PLY_KG = _ply_mass_kg(
    TIBIA_PART_LENGTH_IN * TIBIA_WIDTH_IN * PLY_THICKNESS_IN * TIBIA_TAPER_VOLUME_FACTOR
)

# Both actuator bodies ride on the hip beam (anchored on its top edge).
# NOTE(knee-mount, 2026-11-24): on the robot the KNEE actuator rides on the femur, not the hip
# plate (crab_hex_linkage.KNEE_MOUNT_FEMUR). Its mass is still booked to the hip link here and
# in the generated USD; moving it to the femur is a plant (asset) change, not yet made.
_RAW_LINK_KG = {
    "hip": _HIP_PLY_KG + HIP_ACTUATOR_SLA08["mass_kg_est"] + LEGACY_KNEE_ACTUATOR["mass_kg_est"],
    "femur": _FEMUR_PLY_KG,
    "tibia": _TIBIA_PLY_KG,
}
_LEG_BUDGET_KG = LEG_MASS_LB * LB_TO_KG - CAMSHAFT_MASS_KG - FOOTPAD_MASS_KG
_MASS_SCALE = _LEG_BUDGET_KG / sum(_RAW_LINK_KG.values())  # hardware/fasteners pro-rated

LEG_LINK_MASSES_KG = {name: kg * _MASS_SCALE for name, kg in _RAW_LINK_KG.items()}
LEG_MASS_KG = LEG_MASS_LB * LB_TO_KG
# The virtual cam rotor is budgeted INSIDE the leg's measured 26.2 lb (see _LEG_BUDGET_KG
# above), so each leg's prims -- links + footpad + camshaft -- sum to exactly the measured
# weight and the body keeps its full measured mass.
BODY_MASS_KG = BODY_MASS_LB * LB_TO_KG
TOTAL_MASS_KG = BODY_MASS_KG + 6.0 * LEG_MASS_KG  # 159.30 (230.06 before 2026-11-16)
LEGACY_BODY_MASS_KG = LEGACY_BODY_MASS_LB * LB_TO_KG
LEGACY_TOTAL_MASS_KG = LEGACY_BODY_MASS_KG + 6.0 * LEG_MASS_KG  # 230.06

# Hip-link center of mass in the PLATE plane, as signed fractions of the plate's width
# (positive = outboard of the plate center) and length (positive = up from the plate
# center); used pre-scale in the USD's authored centerOfMass. Components:
# - plywood plate at its own center (mid-width, mid-length);
# - hip actuator hanging from the top-tip anchor hole, CG ~35% of the way down toward
#   the femur attachment (motor end up);
# - knee actuator near the femur pivot, CG at its rear anchor (~2.3 in outboard of the
#   pivot, i.e. near the plate's outboard edge, at pivot height).
_PLATE_HALF_LEN_IN = HIP_PLATE_LENGTH_IN / 2.0
_PIVOT_Z_FROM_CENTER_IN = _PLATE_HALF_LEN_IN - FEMUR_PIVOT_FROM_PLATE_TOP_IN  # -9.50
_HIP_ACT_ANCHOR_Z_IN = _PLATE_HALF_LEN_IN - HIP_ACT_ANCHOR_FROM_TOP_TIP_IN  # +10.75
_HIP_ACT_CG_Z_IN = _HIP_ACT_ANCHOR_Z_IN - 0.35 * (_HIP_ACT_ANCHOR_Z_IN - _PIVOT_Z_FROM_CENTER_IN)
_KNEE_ACT_CG_Y_FROM_WALL_IN = LEGACY_FEMUR_PIVOT_OUTBOARD_IN + 2.333  # near the outboard edge

_HIP_COM_Y_FROM_WALL_IN = (
    _HIP_PLY_KG * (HIP_PLATE_WIDTH_IN / 2.0)
    + HIP_ACTUATOR_SLA08["mass_kg_est"] * LEGACY_FEMUR_PIVOT_OUTBOARD_IN
    + LEGACY_KNEE_ACTUATOR["mass_kg_est"] * _KNEE_ACT_CG_Y_FROM_WALL_IN
) / _RAW_LINK_KG["hip"]
_HIP_COM_Z_FROM_CENTER_IN = (
    _HIP_PLY_KG * 0.0
    + HIP_ACTUATOR_SLA08["mass_kg_est"] * _HIP_ACT_CG_Z_IN
    + LEGACY_KNEE_ACTUATOR["mass_kg_est"] * _PIVOT_Z_FROM_CENTER_IN
) / _RAW_LINK_KG["hip"]

HIP_COM_WIDTH_FRACTION = (_HIP_COM_Y_FROM_WALL_IN - HIP_PLATE_WIDTH_IN / 2.0) / HIP_PLATE_WIDTH_IN
HIP_COM_LENGTH_FRACTION = _HIP_COM_Z_FROM_CENTER_IN / HIP_PLATE_LENGTH_IN

# Exports for the mesh-era generator (PLAN C): the hip link is a composite of the plywood
# plate mesh plus the two actuator point masses. Positions are in the extractor's plate
# frame: (b, z) with +b = the WALL/hinge side of the mid-width line, z up from the plate
# center. The hip actuator hangs mid-width; the knee actuator sits ~2.33 in OUTBOARD of
# mid-width (negative b) at pivot height.
HIP_ACT_POINT_MASS_KG = HIP_ACTUATOR_SLA08["mass_kg_est"] * _MASS_SCALE
KNEE_ACT_POINT_MASS_KG = LEGACY_KNEE_ACTUATOR["mass_kg_est"] * _MASS_SCALE
HIP_ACT_CG_PLATE_IN = (0.0, _HIP_ACT_CG_Z_IN)
KNEE_ACT_CG_PLATE_IN = (-(_KNEE_ACT_CG_Y_FROM_WALL_IN - HIP_PLATE_WIDTH_IN / 2.0), _PIVOT_Z_FROM_CENTER_IN)

# --------------------------------------------------------------------------------------
# Friction (bare plywood everywhere, including the toe: no rubber feet on hardware)
# --------------------------------------------------------------------------------------
PLYWOOD_STATIC_FRICTION = 0.45
PLYWOOD_DYNAMIC_FRICTION = 0.35
PLYWOOD_RESTITUTION = 0.1
