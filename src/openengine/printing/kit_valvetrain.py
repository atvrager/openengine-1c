"""3D-printable SOHC valvetrain and 5-gear 2:1 timing drive kit builder via build123d.

Generates watertight, support-friendly B-Rep solids in scaled master assembly
world coordinates (``s = cfg.scale``, cylinder deck ``Z = 0``, crank axis
``(0, 0, -159.0 * s)``, cam axis ``(0, 0, +76.5 * s)``), posed kinematically
at ``crank_angle_deg`` for direct hand-crankable assembly with ``kit_rotating``
and ``kit_housings``.
"""

import functools
import math
from typing import Dict

from build123d import (
    Align,
    Axis,
    Box,
    BuildLine,
    BuildPart,
    BuildSketch,
    CenterArc,
    Circle,
    Cone,
    Cylinder,
    Line,
    Locations,
    Mode,
    Part,
    Plane,
    Polygon,
    Rectangle,
    extrude,
    loft,
    make_face,
    revolve,
)
import numpy as np

from openengine.dynamics.sohc_cam import SOHCCamshaft, ValvetrainMassSpring
from openengine.printing.primitives import (
    make_compliant_wave_spring,
    make_keyed_bore_cutter,
    make_keyed_shaft_solid,
    make_teardrop_bore_cutter,
)
from openengine.printing.tolerances import (
    KitPart,
    PrintKitConfig,
    min_printable_wall_mm,
    running_clearance_radial_mm,
    slip_clearance_radial_mm,
)

# Master world datum constants (1:1 mm) matching OpenEngine CAD twin & kit blueprint.
CRANK_AXIS_Z_MM: float = -159.0
CAM_AXIS_Z_MM: float = 76.5
TIMING_CENTER_DISTANCE_MM: float = CAM_AXIS_Z_MM - CRANK_AXIS_Z_MM  # 235.5 mm
TIMING_PLANE_Y_MM: float = 56.0
TIMING_TUNNEL_WALL_Y_MM: float = 48.0
MIN_GEAR_FACE_WIDTH_MM: float = 4.0
GEAR_FACE_WIDTH_1TO1_MM: float = 11.2

# 5-gear 2:1 timing train parameters: 14T crank + 3x 24T idlers + 28T cam (sum = 93*m).
CRANK_GEAR_TEETH: int = 14
IDLER_GEAR_TEETH: int = 24
CAM_GEAR_TEETH: int = 28
TIMING_MODULE_DIVISOR: float = 93.0
IDLER_K_STEPS: tuple[int, int, int] = (19, 43, 67)
GEAR_PRESSURE_ANGLE_DEG: float = 20.0
GEAR_ADDENDUM_COEFF: float = 1.0
GEAR_DEDENDUM_COEFF: float = 1.25
GEAR_BACKLASH_MM: float = 0.20
GEAR_INVOLUTE_SAMPLES: int = 7

# Timing shaft / pin / socket mating dimensions.
CRANK_TIMING_JOURNAL_R_1TO1_MM: float = 10.0
CRANK_TIMING_FLAT_MIN_MM: float = 1.5
CRANK_TIMING_FLAT_1TO1_MM: float = 3.0
IDLER_PIN_MIN_R_MM: float = 2.0
IDLER_PIN_R_1TO1_MM: float = 5.0
IDLER_PIN_MIN_Y_1TO1_MM: float = 41.4
IDLER_PIN_MAX_Y_1TO1_MM: float = 67.5
IDLER_SOCKET_START_Y_1TO1_MM: float = 41.0
IDLER_DETENT_BUMP_MM: float = 0.14
IDLER_SHOULDER_MAX_DR_MM: float = 1.0
IDLER_SHOULDER_MIN_DR_MM: float = 0.5
IDLER_GEAR_AXIAL_CLEAR_MM: float = 0.15
IDLER_PIN_CHAMFER_MM: float = 0.30
IDLER_PIN_BED_CHAMFER_MM: float = 0.15

# Split keyed SOHC camshaft dimensions.
CAM_CORE_MIN_R_MM: float = 3.0
CAM_CORE_R_1TO1_MM: float = 10.0
CAM_NOSE_MIN_R_MM: float = 2.5
CAM_NOSE_R_1TO1_MM: float = 8.0
CAM_FLAT_MIN_MM: float = 1.2
CAM_FLAT_1TO1_MM: float = 2.4
CAM_LOBE_FLAT_X_MIN_MM: float = 1.0
CAM_LOBE_FLAT_X_1TO1_MM: float = 2.0
CAM_LOBE_FLAT_Z_MIN_MM: float = 0.8
CAM_LOBE_FLAT_Z_1TO1_MM: float = 1.6
CAM_CORE_MIN_Y_1TO1_MM: float = -32.0
CAM_CORE_FLANGE_END_Y_1TO1_MM: float = -30.05
CAM_CORE_KEY_START_Y_1TO1_MM: float = -15.5
CAM_CORE_KEY_END_Y_1TO1_MM: float = 40.0
CAM_CORE_NOSE_START_Y_1TO1_MM: float = 40.0
CAM_CORE_NOSE_END_Y_1TO1_MM: float = 62.0
CAM_BASE_R_1TO1_MM: float = 16.0
CAM_LOBE_WIDTH_1TO1_MM: float = 10.0
CAM_INTAKE_Y_1TO1_MM: float = -8.0
CAM_EXHAUST_Y_1TO1_MM: float = 8.0
CAM_SLEEVE_HALF_Y_1TO1_MM: float = 3.0
CAM_SLEEVE_R_1TO1_MM: float = 13.5

# Rocker arms & shafts.
ROCKER_PIVOT_X_1TO1_MM: float = 19.5
ROCKER_PIVOT_Z_1TO1_MM: float = 100.0
ROCKER_SHAFT_MIN_R_MM: float = 1.3
ROCKER_SHAFT_R_1TO1_MM: float = 3.2
ROCKER_SHAFT_MIN_FLANGE_T_MM: float = 0.8
ROCKER_SHAFT_FLANGE_T_1TO1_MM: float = 1.5
ROCKER_SHAFT_MAX_Y_1TO1_MM: float = 25.4
ROCKER_DETENT_BUMP_MM: float = 0.12
ROCKER_TOWER_FRONT_Y_1TO1_MM: float = -30.0
ROCKER_TOWER_BAY_HALF_X_1TO1_MM: float = 45.0
ROCKER_TOWER_BAY_HALF_Y_1TO1_MM: float = 17.5
ROCKER_THICK_Y_1TO1_MM: float = 9.0
ROCKER_BOSS_R_1TO1_MM: float = 5.5
ROCKER_RATIO: float = 1.15
ROCKER_CONTACT_SCALE: float = 1.05
ROCKER_CAM_LASH_MM: float = 0.28

# Poppet valves, flat-printed compliant serpentine leaf springs, and snap retainers.
HEAD_TOP_DECK_Z_1TO1_MM: float = 52.0
VALVE_IN_X_1TO1_MM: float = 16.0
VALVE_EX_X_1TO1_MM: float = -16.0
VALVE_SEAT_Z_1TO1_MM: float = 6.0
VALVE_TILT_DEG: float = 15.0
VALVE_HEAD_IN_1TO1_MM: float = 30.0
VALVE_HEAD_EX_1TO1_MM: float = 26.0
VALVE_STEM_MIN_D_MM: float = 3.5
VALVE_STEM_D_1TO1_MM: float = 5.0
VALVE_MARGIN_MIN_MM: float = 1.2
VALVE_MARGIN_1TO1_MM: float = 0.8
VALVE_SEAT_H_MIN_MM: float = 0.8
VALVE_SEAT_H_1TO1_MM: float = 1.8
VALVE_NECK_BLEND_1TO1_MM: float = 8.0
VALVE_RETAINER_BOT_S_1TO1_MM: float = 70.0

SPRING_THICK_X_MIN_MM: float = 2.0
SPRING_THICK_X_MAX_MM: float = 5.0
SPRING_THICK_X_1TO1_MM: float = 5.0
SPRING_WALL_CLEAR_MM: float = 0.35
SPRING_BAY_Y_CLEAR_MM: float = 0.65
SPRING_FOOT_RATIO: float = 0.72
SPRING_FOOT_DEPTH_MIN_MM: float = 1.6
SPRING_FOOT_DEPTH_1TO1_MM: float = 4.0
SPRING_LEAF_T_MIN_MM: float = 0.75
SPRING_LEAF_T_1TO1_MM: float = 1.6
SPRING_SERPENTINE_BARS: int = 4
SPRING_MIN_ACTIVE_HEIGHT_MM: float = 4.2

RETAINER_FLANGE_MIN_H_MM: float = 1.6
RETAINER_FLANGE_H_1TO1_MM: float = 3.4
RETAINER_PINCH_MM: float = 0.06
VALVE_GROOVE_AXIAL_CLEAR_MM: float = 0.10
VALVE_NECK_MIN_R_MM: float = 1.05
VALVE_NECK_MIN_STEP_MM: float = 0.65

HALF_FACTOR: float = 0.5
ROT_90_DEG: float = 90.0
ROT_180_DEG: float = 180.0
CUT_MARGIN_MM: float = 2.0


def _ensure_single_part(shape: Part, label: str) -> Part:
  """Normalize a build123d shape into a valid single-solid Part."""
  solids = list(shape.solids())
  if len(solids) != 1:
    raise RuntimeError(f"Expected 1 solid for {label}, got {len(solids)}")
  out = Part(children=solids)
  out.label = label
  return out


def _timing_params(cfg: PrintKitConfig) -> tuple[float, float, float, float, float]:
  """Return (scale, module_mm, face_width_mm, gear_y_mm, pin_r_mm)."""
  s = cfg.scale
  cd = TIMING_CENTER_DISTANCE_MM * s
  module_mm = cd / TIMING_MODULE_DIVISOR
  face_w = max(MIN_GEAR_FACE_WIDTH_MM, GEAR_FACE_WIDTH_1TO1_MM * s)
  gear_y = TIMING_PLANE_Y_MM * s
  pin_r = max(IDLER_PIN_MIN_R_MM, IDLER_PIN_R_1TO1_MM * s)
  return s, module_mm, face_w, gear_y, pin_r


def _involute_gear_profile_xy(
    n_teeth: int,
    module_mm: float,
    backlash_mm: float = GEAR_BACKLASH_MM,
) -> list[tuple[float, float]]:
  """Generate closed 2D involute spur gear polygon with tooth 0 centered on +Y."""
  alpha = math.radians(GEAR_PRESSURE_ANGLE_DEG)
  rp = HALF_FACTOR * n_teeth * module_mm
  rb = rp * math.cos(alpha)
  ra = rp + (GEAR_ADDENDUM_COEFF * module_mm)
  rr = max(HALF_FACTOR * module_mm, rp - (GEAR_DEDENDUM_COEFF * module_mm))

  inv_alpha = math.tan(alpha) - alpha
  tooth_thick_p = (HALF_FACTOR * math.pi * module_mm) - (HALF_FACTOR * backlash_mm)
  half_ang_b = (HALF_FACTOR * tooth_thick_p / rp) + inv_alpha
  pitch_ang = (2.0 * math.pi) / n_teeth

  r_start = max(rb, rr)
  t_start = math.sqrt(max(0.0, ((r_start / rb) ** 2) - 1.0))
  t_tip = math.sqrt(max(0.0, ((ra / rb) ** 2) - 1.0))

  pts: list[tuple[float, float]] = []
  n_inv = GEAR_INVOLUTE_SAMPLES
  for k in range(n_teeth):
    c_ang = k * pitch_ang
    ang_v = c_ang - (HALF_FACTOR * pitch_ang)
    pts.append((rr * math.sin(ang_v), rr * math.cos(ang_v)))
    if rr < rb:
      pts.append((rr * math.sin(c_ang - half_ang_b), rr * math.cos(c_ang - half_ang_b)))

    for j in range(n_inv):
      t = t_start + ((t_tip - t_start) * (j / (n_inv - 1)))
      r = rb * math.sqrt(1.0 + (t * t))
      ang = c_ang - (half_ang_b - (t - math.atan(t)))
      pts.append((r * math.sin(ang), r * math.cos(ang)))

    for j in range(n_inv - 1, -1, -1):
      t = t_start + ((t_tip - t_start) * (j / (n_inv - 1)))
      r = rb * math.sqrt(1.0 + (t * t))
      ang = c_ang + (half_ang_b - (t - math.atan(t)))
      pts.append((r * math.sin(ang), r * math.cos(ang)))

    if rr < rb:
      pts.append((rr * math.sin(c_ang + half_ang_b), rr * math.cos(c_ang + half_ang_b)))

  return pts


@functools.lru_cache(maxsize=1)
def _cam_kinematics_engine() -> SOHCCamshaft:
  """Lightweight cached SOHC camshaft kinematics instance avoiding B-Rep mass lookup."""
  return SOHCCamshaft(spring_params=ValvetrainMassSpring(valve_mass_kg=0.04, retainer_mass_kg=0.01))


@functools.lru_cache(maxsize=2)
def _sample_cam_lobe_1to1(is_intake: bool) -> tuple[tuple[float, float], ...]:
  """Cached 1:1 (px, pz) cam lobe contour points matching valvetrain_hardware.py."""
  cam = _cam_kinematics_engine()
  params = cam.intake_params if is_intake else cam.exhaust_params
  theta_samples = np.linspace(0.0, 720.0, 120, endpoint=False)
  lifts_mm = cam.evaluate_valve_lift_crank_angle(params, theta_samples) * 1000.0 / params.rocker_ratio
  coords: list[tuple[float, float]] = []
  for th_deg, lift_mm in zip(theta_samples, lifts_mm):
    r_pt = CAM_BASE_R_1TO1_MM + float(lift_mm)
    gamma_rad = math.radians(-0.5 * float(th_deg))
    coords.append((r_pt * math.sin(gamma_rad), r_pt * math.cos(gamma_rad)))
  return tuple(coords)


@functools.lru_cache(maxsize=32)
def _cached_wave_spring(r_out_mm: float, r_in_mm: float, height_mm: float) -> Part:
  """Cached compliant wave spring solid for given rounded dimensions."""
  return make_compliant_wave_spring(
      outer_radius_mm=r_out_mm,
      inner_radius_mm=r_in_mm,
      free_height_mm=height_mm,
      wire_radial_mm=r_out_mm - r_in_mm,
      waves=3,
      turns=2,
  )


@functools.lru_cache(maxsize=16)
def _cached_gear_solid_xy(
    n_teeth: int,
    module_mm: float,
    face_w: float,
    bore_radius_mm: float,
    flat_depth_mm: float | None,
    clearance_mm: float,
) -> Part:
  """Cached spur gear centered at origin in XY with bore subtracted along Z."""
  if flat_depth_mm is not None:
    bore_cutter_xy = make_keyed_bore_cutter(
        radius_mm=bore_radius_mm,
        length_mm=face_w + CUT_MARGIN_MM,
        flat_depth_mm=flat_depth_mm,
        clearance_mm=clearance_mm,
    ).translate((0.0, 0.0, -(HALF_FACTOR * face_w) - (HALF_FACTOR * CUT_MARGIN_MM)))
  else:
    with BuildPart() as round_bp:
      Cylinder(radius=bore_radius_mm + clearance_mm, height=face_w + CUT_MARGIN_MM)
    bore_cutter_xy = round_bp.part

  pts = _involute_gear_profile_xy(n_teeth=n_teeth, module_mm=module_mm)
  with BuildPart() as gear_bp:
    with BuildSketch(Plane.XY):
      Polygon(pts)
    extrude(amount=HALF_FACTOR * face_w, both=True)
  return Part(gear_bp.part.cut(bore_cutter_xy).wrapped)


def _pose_gear_xy(
    name: str,
    gear_xy: Part,
    y_center: float,
    z_center: float,
    phase_rot_y_deg: float,
) -> Part:
  """Map XY gear (+X->+X, +Y->+Z, Z->-Y) and pose at (0, y_center, z_center)."""
  gear_world = gear_xy.rotate(Axis.X, ROT_90_DEG).rotate(Axis.Y, phase_rot_y_deg).translate(
      (0.0, y_center, z_center)
  )
  return _ensure_single_part(gear_world, name)


@functools.lru_cache(maxsize=8)
def _cached_idler_pin_local(
    s: float,
    face_w: float,
    gear_y: float,
    pin_r: float,
    r_slip: float,
) -> Part:
  """Cached stepped, support-free idler pin along +Y with -Y snap-detent bead for retention."""
  y_min = IDLER_PIN_MIN_Y_1TO1_MM * s
  y_max = IDLER_PIN_MAX_Y_1TO1_MM * s
  y_wall = TIMING_TUNNEL_WALL_Y_MM * s
  y_shoulder_end = gear_y - (HALF_FACTOR * face_w) - IDLER_GEAR_AXIAL_CLEAR_MM

  gap = y_shoulder_end - y_wall
  # <= 41-deg cone keeps discrete STL facets safely above the 45-deg overhang threshold.
  shoulder_dr = min(
      IDLER_SHOULDER_MAX_DR_MM,
      max(IDLER_SHOULDER_MIN_DR_MM, gap * 0.78),
  )
  r_shoulder = pin_r + shoulder_dr
  flare_len = min(gap * 0.96, shoulder_dr * 1.18)
  y_flare_end = y_wall + flare_len

  chamf_bed = min(IDLER_PIN_BED_CHAMFER_MM, 0.12 * pin_r)
  chamf_tip = min(IDLER_PIN_CHAMFER_MM, 0.25 * pin_r)

  # Build along +Z (z = Y - y_min) so -Y end sits on z=0, then rotate -90 deg X -> +Y.
  total_len = y_max - y_min
  z_wall = y_wall - y_min
  z_flare = y_flare_end - y_min
  z_sh_end = y_shoulder_end - y_min

  # 41-deg ramped snap-detent retention bead on -Y socket stub (zero overhang, 0.000 mm3 seated collision)
  z_det = ((IDLER_SOCKET_START_Y_1TO1_MM + 3.0) * s) - y_min
  det_half_flat = max(0.25, 0.45 * s)
  r_bead = pin_r + r_slip + IDLER_DETENT_BUMP_MM
  det_slope = (r_bead - pin_r) * 1.15
  z_det_0 = max(chamf_bed + 0.05, z_det - det_half_flat - det_slope)
  z_det_1 = max(z_det_0 + 0.05, z_det - det_half_flat)
  z_det_2 = min(z_wall - 0.1, z_det + det_half_flat)
  z_det_3 = min(z_wall - 0.02, z_det + det_half_flat + det_slope)

  profile_pts: list[tuple[float, float]] = [
      (0.0, 0.0),
      (pin_r - chamf_bed, 0.0),
      (pin_r, chamf_bed),
      (pin_r, z_det_0),
      (r_bead, z_det_1),
      (r_bead, z_det_2),
      (pin_r, z_det_3),
      (pin_r, z_wall),
      (r_shoulder, z_flare),
  ]
  if z_sh_end > z_flare + 1.0e-4:
    profile_pts.append((r_shoulder, z_sh_end))
  profile_pts.extend([
      (pin_r, z_sh_end),
      (pin_r, total_len - chamf_tip),
      (pin_r - chamf_tip, total_len),
      (0.0, total_len),
  ])

  with BuildPart() as pin_bp:
    with BuildSketch(Plane.XZ):
      Polygon(profile_pts)
    revolve(axis=Axis.Z)

  return pin_bp.part.rotate(Axis.X, -ROT_90_DEG).translate((0.0, y_min, 0.0))


def _make_chiral_keyed_cylinder(
    radius_mm: float,
    length_mm: float,
    flat_x_mm: float,
    flat_y_mm: float,
) -> Part:
  """Build a chiral 2-flat cylinder along +Z (flats on +X and -Y -> +X/+Z world after -90 X).

  Has zero rotational symmetries in 3D, blocking 180-deg flips around X, Y, and Z while
  preserving >200 deg of continuous cylindrical bearing arc on the load side.
  """
  cut_pad = radius_mm + 2.0
  x_flat = radius_mm - flat_x_mm
  y_flat = -(radius_mm - flat_y_mm)
  with BuildPart() as bp:
    Cylinder(radius=radius_mm, height=length_mm, align=(Align.CENTER, Align.CENTER, Align.MIN))
    with Locations((x_flat + HALF_FACTOR * cut_pad, 0.0, HALF_FACTOR * length_mm)):
      Box(cut_pad, 2.0 * cut_pad, length_mm + 2.0, mode=Mode.SUBTRACT)
    with Locations((0.0, y_flat - HALF_FACTOR * cut_pad, HALF_FACTOR * length_mm)):
      Box(2.0 * cut_pad, cut_pad, length_mm + 2.0, mode=Mode.SUBTRACT)
  return bp.part


def _cam_specs(cfg: PrintKitConfig) -> tuple[float, float, float, float, float, float]:
  """Return (scale, cam_core_r, cam_nose_r, nose_flat_d, lobe_flat_x, lobe_flat_z)."""
  s = cfg.scale
  core_r = max(CAM_CORE_MIN_R_MM, CAM_CORE_R_1TO1_MM * s)
  nose_r = max(CAM_NOSE_MIN_R_MM, CAM_NOSE_R_1TO1_MM * s)
  flat_d = max(CAM_FLAT_MIN_MM, CAM_FLAT_1TO1_MM * s)
  lobe_flat_x = max(CAM_LOBE_FLAT_X_MIN_MM, CAM_LOBE_FLAT_X_1TO1_MM * s)
  lobe_flat_z = max(CAM_LOBE_FLAT_Z_MIN_MM, CAM_LOBE_FLAT_Z_1TO1_MM * s)
  return s, core_r, nose_r, flat_d, lobe_flat_x, lobe_flat_z


@functools.lru_cache(maxsize=8)
def _cached_camshaft_core_local(
    s: float,
    core_r: float,
    nose_r: float,
    flat_d: float,
    lobe_flat_x: float,
    lobe_flat_z: float,
    face_w: float,
    gear_y: float,
) -> Part:
  """Cached unposed chiral-keyed camshaft core with continuous rear keyway for lobe slide-on."""
  flange_r = core_r + max(1.2, 2.0 * s)

  y_flange_0 = CAM_CORE_MIN_Y_1TO1_MM * s
  y_flange_1 = CAM_CORE_FLANGE_END_Y_1TO1_MM * s
  y_key_0 = CAM_CORE_KEY_START_Y_1TO1_MM * s
  y_nose_0 = CAM_CORE_NOSE_START_Y_1TO1_MM * s
  y_nose_1 = max(CAM_CORE_NOSE_END_Y_1TO1_MM * s, gear_y + HALF_FACTOR * face_w)

  with BuildPart() as flange_bp:
    Cylinder(radius=flange_r, height=y_flange_1 - y_flange_0, align=(Align.CENTER, Align.CENTER, Align.MIN))
  flange_part = flange_bp.part.translate((0.0, 0.0, y_flange_0))

  with BuildPart() as front_bp:
    Cylinder(radius=core_r, height=y_key_0 - y_flange_1, align=(Align.CENTER, Align.CENTER, Align.MIN))
  front_part = front_bp.part.translate((0.0, 0.0, y_flange_1))

  # Continuous chiral 2-flat keyway running all the way through rear bearing journal to y_nose_0
  # so kit_cam_lobes (27) slides cleanly onto 26 from +Y and can only fit in ONE orientation!
  key_part = _make_chiral_keyed_cylinder(
      radius_mm=core_r,
      length_mm=y_nose_0 - y_key_0,
      flat_x_mm=lobe_flat_x,
      flat_y_mm=lobe_flat_z,
  ).translate((0.0, 0.0, y_key_0))

  nose_part = make_keyed_shaft_solid(
      radius_mm=nose_r,
      length_mm=y_nose_1 - y_nose_0,
      flat_depth_mm=flat_d,
  ).translate((0.0, 0.0, y_nose_0))

  core_z = flange_part.fuse(front_part, key_part, nose_part)
  return core_z.rotate(Axis.X, -ROT_90_DEG)


def _build_camshaft_core(cfg: PrintKitConfig, cam_angle_deg: float) -> Part:
  """Pose split chiral-keyed camshaft core at cam_angle_deg."""
  s, core_r, nose_r, flat_d, lobe_flat_x, lobe_flat_z = _cam_specs(cfg)
  _, _, face_w, gear_y, _ = _timing_params(cfg)
  core_local = _cached_camshaft_core_local(s, core_r, nose_r, flat_d, lobe_flat_x, lobe_flat_z, face_w, gear_y)
  core_world = core_local.rotate(Axis.Y, cam_angle_deg).translate((0.0, 0.0, CAM_AXIS_Z_MM * s))
  return _ensure_single_part(core_world, "kit_camshaft_core")


def _build_lobe_solid_xy(is_intake: bool, s: float, z_start: float, width_mm: float) -> Part:
  """Extrude one smooth 4-5-6-7 polynomial cam lobe along +Z (mapped to +Y later)."""
  pts_xy = [(px * s, -pz * s) for px, pz in _sample_cam_lobe_1to1(is_intake)]
  with BuildPart() as lobe_bp:
    with BuildSketch(Plane.XY.offset(z_start)):
      Polygon(pts_xy)
    extrude(amount=width_mm)
  return lobe_bp.part


@functools.lru_cache(maxsize=8)
def _cached_cam_lobes_local(
    s: float,
    core_r: float,
    lobe_flat_x: float,
    lobe_flat_z: float,
    r_slip: float,
    min_wall: float,
) -> Part:
  """Cached unposed dual-lobe chiral-keyed sleeve in world orientation at cam_angle=0."""
  lobe_w = CAM_LOBE_WIDTH_1TO1_MM * s
  y_in = CAM_INTAKE_Y_1TO1_MM * s
  y_ex = CAM_EXHAUST_Y_1TO1_MM * s
  half_spacer = CAM_SLEEVE_HALF_Y_1TO1_MM * s
  base_r = CAM_BASE_R_1TO1_MM * s
  sleeve_r = min(base_r, max(core_r + r_slip + min_wall, CAM_SLEEVE_R_1TO1_MM * s))

  in_lobe = _build_lobe_solid_xy(True, s, z_start=y_in - (HALF_FACTOR * lobe_w), width_mm=lobe_w)
  ex_lobe = _build_lobe_solid_xy(False, s, z_start=y_ex - (HALF_FACTOR * lobe_w), width_mm=lobe_w)

  with BuildPart() as spacer_bp:
    with Locations((0.0, 0.0, -half_spacer)):
      Cylinder(radius=sleeve_r, height=2.0 * half_spacer, align=(Align.CENTER, Align.CENTER, Align.MIN))
    flare_h = max(0.3, min(half_spacer, base_r - sleeve_r))
    if base_r > sleeve_r + 1.0e-4:
      with Locations((0.0, 0.0, half_spacer - flare_h)):
        Cone(
            bottom_radius=sleeve_r,
            top_radius=base_r,
            height=flare_h,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )

  total_span = (2.0 * half_spacer) + (2.0 * lobe_w)
  bore_cut = _make_chiral_keyed_cylinder(
      radius_mm=core_r + r_slip,
      length_mm=total_span + CUT_MARGIN_MM,
      flat_x_mm=lobe_flat_x,
      flat_y_mm=lobe_flat_z,
  ).translate((0.0, 0.0, -(HALF_FACTOR * total_span) - (HALF_FACTOR * CUT_MARGIN_MM)))

  sleeve_xy = Part(in_lobe.fuse(ex_lobe, spacer_bp.part).cut(bore_cut).wrapped)
  return sleeve_xy.rotate(Axis.X, -ROT_90_DEG)


def _build_cam_lobes(cfg: PrintKitConfig, cam_angle_deg: float) -> Part:
  """Pose dual-lobe chiral-keyed cam sleeve at cam_angle_deg."""
  s, core_r, _, _, lobe_flat_x, lobe_flat_z = _cam_specs(cfg)
  r_slip = slip_clearance_radial_mm(cfg)
  min_wall = min_printable_wall_mm(cfg)
  sleeve_local = _cached_cam_lobes_local(s, core_r, lobe_flat_x, lobe_flat_z, r_slip, min_wall)
  sleeve_world = sleeve_local.rotate(Axis.Y, cam_angle_deg).translate((0.0, 0.0, CAM_AXIS_Z_MM * s))
  return _ensure_single_part(sleeve_world, "kit_cam_lobes")


@functools.lru_cache(maxsize=8)
def _cached_rocker_shaft_local(s: float, r_slip: float) -> tuple[Part, float]:
  """Cached stepped rocker shaft reaching 16's rear bulkhead with subtle front retention bead."""
  shaft_r = max(ROCKER_SHAFT_MIN_R_MM, ROCKER_SHAFT_R_1TO1_MM * s)
  flange_r = shaft_r + min(1.5, 2.0 * s)
  flange_t = max(ROCKER_SHAFT_MIN_FLANGE_T_MM, ROCKER_SHAFT_FLANGE_T_1TO1_MM * s)

  y_front_face = (ROCKER_TOWER_FRONT_Y_1TO1_MM * s) - (0.05 * s)
  y_flange_0 = min(-31.0 * s, y_front_face - flange_t)
  y_rear_end = ROCKER_SHAFT_MAX_Y_1TO1_MM * s
  chamf = min(0.3, 0.25 * shaft_r)

  total_len = y_rear_end - y_flange_0
  z_step = y_front_face - y_flange_0

  # 41-deg ramped retention bead inside 16's front bulkhead (Y = -25.0*s; never passes through 29!)
  z_det = (-25.0 * s) - y_flange_0
  det_half_flat = max(0.25, 0.4 * s)
  r_bead = shaft_r + r_slip + ROCKER_DETENT_BUMP_MM
  det_slope = (r_bead - shaft_r) * 1.15
  z_det_0 = max(z_step + 0.05, z_det - det_half_flat - det_slope)
  z_det_1 = max(z_det_0 + 0.05, z_det - det_half_flat)
  z_det_2 = z_det + det_half_flat
  z_det_3 = z_det + det_half_flat + det_slope

  pts = [
      (0.0, 0.0),
      (flange_r, 0.0),
      (flange_r, z_step),
      (shaft_r, z_step),
      (shaft_r, z_det_0),
      (r_bead, z_det_1),
      (r_bead, z_det_2),
      (shaft_r, z_det_3),
      (shaft_r, total_len - chamf),
      (shaft_r - chamf, total_len),
      (0.0, total_len),
  ]
  with BuildPart() as shaft_bp:
    with BuildSketch(Plane.XZ):
      Polygon(pts)
    revolve(axis=Axis.Z)

  return shaft_bp.part.rotate(Axis.X, -ROT_90_DEG), y_flange_0


@functools.lru_cache(maxsize=8)
def _cached_rocker_arm_intake(
    s: float,
    r_run: float,
    min_wall: float,
    fx0: float,
    fz0: float,
    fork_t_z: float,
    r_neck: float,
    r_cap: float,
) -> Part:
  """Cached full-bay-hub SOHC rocker arm with teardrop bore and positive-capture U-fork.

  Extends the cylindrical pivot hub across the entire cam tower inner bay so the rocker is
  axially locked over its cam lobe with zero extra spacer parts, while remaining 180-deg
  Z-symmetric (identical STL for intake & exhaust). Prints top-spine down ``(180, 0, 0)``
  with 0% overhang and zero supports.
  """
  shaft_r = max(ROCKER_SHAFT_MIN_R_MM, ROCKER_SHAFT_R_1TO1_MM * s)
  bore_r = shaft_r + r_run
  boss_r = max(ROCKER_BOSS_R_1TO1_MM * s, bore_r + min_wall + 0.15)

  px = ROCKER_PIVOT_X_1TO1_MM * s
  py_cam = CAM_INTAKE_Y_1TO1_MM * s
  pz = ROCKER_PIVOT_Z_1TO1_MM * s
  thick_y = ROCKER_THICK_Y_1TO1_MM * s
  hub_half_y = (ROCKER_TOWER_BAY_HALF_Y_1TO1_MM * s) - r_run

  # Flat print-bed spine plane at Z_top = pz + boss_r with 45-deg hub tangents (0% overhang).
  z_bed = pz + boss_r
  r_pad = 2.6 * s
  z_pad_c = ((CAM_AXIS_Z_MM + CAM_BASE_R_1TO1_MM) * s) + ROCKER_CAM_LASH_MM + r_pad
  bridge_t = max(2.0, 4.6 * s)

  sh = boss_r / math.sqrt(2.0)
  z_hub_top_x = sh + (z_bed - (pz + sh))
  with BuildPart() as hub_bp:
    with BuildSketch(Plane(origin=(0.0, 0.0, 0.0), x_dir=(1.0, 0.0, 0.0), z_dir=(0.0, -1.0, 0.0))):
      with Locations((px, pz)):
        Circle(radius=boss_r)
      Polygon([
          (px - sh, pz + sh),
          (px - z_hub_top_x, z_bed),
          (px + z_hub_top_x, z_bed),
          (px + sh, pz + sh),
          (px, pz),
      ])
    extrude(amount=hub_half_y, both=True)

  # High horizontal bridge flush with z_bed + vertical cam follower pad stem clearing cam lobe peak.
  body_plane = Plane(origin=(0.0, py_cam, 0.0), x_dir=(1.0, 0.0, 0.0), z_dir=(0.0, -1.0, 0.0))
  with BuildPart() as cam_bp:
    with BuildSketch(body_plane):
      with Locations((HALF_FACTOR * (px - r_pad), z_bed - (HALF_FACTOR * bridge_t))):
        Rectangle(px + r_pad, bridge_t)
      stem_h = z_bed - z_pad_c
      with Locations((0.0, z_pad_c + (HALF_FACTOR * stem_h))):
        Rectangle(2.0 * r_pad, stem_h)
      with Locations((0.0, z_pad_c)):
        Circle(radius=r_pad)
    extrude(amount=HALF_FACTOR * thick_y, both=True)

  # Outboard positive-capture U-fork centered at Y=0 straddling the valve neck groove.
  slot_half_y = r_neck + r_run + 0.05
  cap_clear_y = r_cap + r_run + 0.25
  ledge_w = max(0.3, cap_clear_y - slot_half_y)
  ledge_bevel_z = 1.15 * ledge_w  # 41-deg self-supporting bevel on +Z_world tine faces
  outer_wall_t = max(1.2, 2.4 * s)
  fork_half_y = cap_clear_y + outer_wall_t

  z_fork_top = fz0 + (HALF_FACTOR * fork_t_z)
  z_fork_bot = fz0 - (HALF_FACTOR * fork_t_z)
  z_bevel_top = z_fork_top + ledge_bevel_z
  # Keep bottom inboard fork edge clear of opposite cam lobe nose at full peak lift.
  x_fork_in = fx0 - (0.55 * r_neck)
  x_fork_out = min((ROCKER_TOWER_BAY_HALF_X_1TO1_MM - 0.8) * s, fx0 + max(3.0, 6.8 * s))
  # Top 41-deg self-supporting ramp from hub bed plane down to outer fork tip.
  x_hub_top = max(px + (0.2 * boss_r), x_fork_out - (0.88 * (z_bed - z_bevel_top)))
  ramp_span_x = max(1.0, x_fork_out - x_hub_top)

  def _z_ramp(x_val: float) -> float:
    if x_val <= x_hub_top:
      return z_bed
    return z_bevel_top + (((x_fork_out - x_val) / ramp_span_x) * (z_bed - z_bevel_top))

  # Convex, strictly non-self-intersecting cam-clearing arm profile across all scales (0.4..1.0).
  min_arm_z = max(1.6, 3.2 * s)
  x_elbow = min(x_fork_in - (0.8 * s), px + (0.55 * (x_fork_in - px)))
  z_elbow = min(_z_ramp(x_elbow) - min_arm_z, pz - (0.15 * boss_r))
  z_hub_bot = min(z_elbow, pz - (0.25 * boss_r))

  arm_solids: list[Part] = []
  # Inner connecting web slightly inset in Y (avoids coplanar T-edge seam with outer gusset walls).
  x_bridge_end = max(x_elbow + (0.5 * s), min(x_fork_in, fx0 - r_cap - r_run - 0.2))
  z_bridge_top = _z_ramp(x_bridge_end) - 0.05
  z_bridge_bot = min(z_bridge_top - min_arm_z, z_elbow)
  with BuildPart() as bridge_bp:
    with BuildSketch(Plane.XZ):
      Polygon([
          (px, z_bed - 0.02),
          (min(x_hub_top, x_bridge_end - 0.2), z_bed - 0.02),
          (x_bridge_end, z_bridge_top),
          (x_bridge_end, z_bridge_bot),
          (px + (0.3 * boss_r), z_hub_bot),
      ])
    extrude(amount=cap_clear_y + (0.4 * outer_wall_t), both=True)
  arm_solids.append(bridge_bp.part)

  for y_sgn in (-1.0, 1.0):
    y_mid = y_sgn * HALF_FACTOR * (cap_clear_y + fork_half_y)
    with BuildPart() as wall_bp:
      with BuildSketch(Plane(origin=(0.0, y_mid, 0.0), x_dir=(1.0, 0.0, 0.0), z_dir=(0.0, -1.0, 0.0))):
        Polygon([
            (px, z_bed),
            (x_hub_top, z_bed),
            (x_fork_out, z_bevel_top),
            (x_fork_out, z_fork_bot),
            (x_fork_in, z_fork_bot),
            (x_elbow, z_elbow),
            (px + (0.3 * boss_r), z_hub_bot),
        ])
      extrude(amount=HALF_FACTOR * outer_wall_t, both=True)
    arm_solids.append(wall_bp.part)

    with BuildPart() as tine_bp:
      with BuildSketch(Plane.YZ.offset(x_fork_in)):
        Polygon([
            (y_sgn * slot_half_y, z_fork_bot),
            (y_sgn * (cap_clear_y + (0.5 * outer_wall_t)), z_fork_bot),
            (y_sgn * (cap_clear_y + (0.5 * outer_wall_t)), z_bevel_top - 0.02),
            (y_sgn * cap_clear_y, z_bevel_top - 0.02),
            (y_sgn * slot_half_y, z_fork_top),
        ])
      extrude(amount=x_fork_out - x_fork_in)
    arm_solids.append(tine_bp.part)

  # 45-deg teardrop pivot bore (crest pointing -Z_world = +Z_build when printed (180, 0, 0)).
  bore_cut = (
      make_teardrop_bore_cutter(bore_r, (2.0 * hub_half_y) + CUT_MARGIN_MM, axis="Y")
      .rotate(Axis.Y, ROT_180_DEG)
      .translate((px, 0.0, pz))
  )

  arm = Part(hub_bp.part.fuse(cam_bp.part, *arm_solids).cut(bore_cut).wrapped)
  return _ensure_single_part(arm, "kit_rocker_arm")


def _build_base_rocker_arm_intake(cfg: PrintKitConfig, specs: dict[str, float]) -> Part:
  """Return cached intake-side full-hub forked rocker arm at rest."""
  return _cached_rocker_arm_intake(
      cfg.scale,
      running_clearance_radial_mm(cfg),
      min_printable_wall_mm(cfg),
      round(specs["fx0"], 4),
      round(specs["fz0"], 4),
      round(specs["fork_t_z"], 4),
      round(specs["r_neck"], 4),
      round(specs["r_cap"], 4),
  )


def _solve_rocker_angle_deg(specs: dict[str, float], lift_mm: float) -> float:
  """Solve exact rocker pivot rotation so the U-fork tracks valve lift along the inclined stem."""
  if lift_mm <= 1.0e-6:
    return 0.0
  s = specs["s"]
  px = ROCKER_PIVOT_X_1TO1_MM * s
  pz = ROCKER_PIVOT_Z_1TO1_MM * s
  fx0 = specs["fx0"]
  fz0 = specs["fz0"]
  dfx = fx0 - px
  dfz = fz0 - pz
  sin_t = math.sin(math.radians(VALVE_TILT_DEG))
  cos_t = math.cos(math.radians(VALVE_TILT_DEG))

  lo, hi = 0.0, 42.0
  for _ in range(36):
    mid = HALF_FACTOR * (lo + hi)
    rad = math.radians(mid)
    fx = px + (dfx * math.cos(rad)) + (dfz * math.sin(rad))
    fz = pz - (dfx * math.sin(rad)) + (dfz * math.cos(rad))
    v_lift = -(((fx - fx0) * sin_t) + ((fz - fz0) * cos_t))
    if v_lift < lift_mm:
      lo = mid
    else:
      hi = mid
  return HALF_FACTOR * (lo + hi)


def _pose_rocker_arm(
    base_intake_arm: Part,
    specs: dict[str, float],
    is_intake: bool,
    lift_mm: float,
    label: str,
) -> Part:
  """Pose the canonical full-hub forked rocker arm to intake or exhaust side at current lift."""
  s = specs["s"]
  rot_deg = _solve_rocker_angle_deg(specs, lift_mm)
  if is_intake:
    posed = base_intake_arm.rotate(
        Axis((ROCKER_PIVOT_X_1TO1_MM * s, 0.0, ROCKER_PIVOT_Z_1TO1_MM * s), (0.0, 1.0, 0.0)),
        rot_deg,
    )
  else:
    posed = base_intake_arm.rotate(Axis.Z, ROT_180_DEG).rotate(
        Axis((-ROCKER_PIVOT_X_1TO1_MM * s, 0.0, ROCKER_PIVOT_Z_1TO1_MM * s), (0.0, 1.0, 0.0)),
        -rot_deg,
    )
  return _ensure_single_part(posed, label)


def _valve_and_spring_specs(cfg: PrintKitConfig) -> dict[str, float]:
  """Compute consistent clamped valve stem, fork groove, serpentine leaf spring, and retainer specs."""
  s = cfg.scale
  r_run = running_clearance_radial_mm(cfg)
  r_slip = slip_clearance_radial_mm(cfg)
  sin_t = math.sin(math.radians(VALVE_TILT_DEG))
  cos_t = math.cos(math.radians(VALVE_TILT_DEG))

  r_stem = HALF_FACTOR * max(VALVE_STEM_MIN_D_MM, VALVE_STEM_D_1TO1_MM * s)
  r_neck = max(VALVE_NECK_MIN_R_MM, r_stem - max(VALVE_NECK_MIN_STEP_MM, 0.36 * r_stem))
  # Top pull-up drive button matches r_stem so the valve inserts cleanly up through the head guide!
  r_cap = r_stem
  margin = max(VALVE_MARGIN_MIN_MM, VALVE_MARGIN_1TO1_MM * s)
  seat_h = max(VALVE_SEAT_H_MIN_MM, VALVE_SEAT_H_1TO1_MM * s)

  # Retainer (33) snaps onto lower neck [s_ret_bot, s_ret_top]; U-fork (29) straddles upper neck.
  ret_flange_h = max(RETAINER_FLANGE_MIN_H_MM, RETAINER_FLANGE_H_1TO1_MM * s)
  s_ret_bot = VALVE_RETAINER_BOT_S_1TO1_MM * s
  s_ret_top = s_ret_bot + ret_flange_h

  fork_t_z = max(1.6, 3.2 * s)
  slot_half_y = r_neck + r_run + 0.05
  cap_clear_y = r_cap + r_run + 0.25
  ledge_bevel_z = 1.15 * max(0.3, cap_clear_y - slot_half_y)

  s_fork_mid = s_ret_top + max(1.4, 2.8 * s) + (HALF_FACTOR * fork_t_z)
  s_cap_bot = s_fork_mid + (HALF_FACTOR * fork_t_z) + max(0.85, 1.7 * s) + (0.45 * ledge_bevel_z)
  flare_h = 1.18 * (r_cap - r_neck)
  s_cap_cyl = s_cap_bot + flare_h
  stem_len = s_cap_cyl + max(1.0, 2.0 * s)

  fx0 = (VALVE_IN_X_1TO1_MM * s) + (sin_t * s_fork_mid)
  fz0 = (VALVE_SEAT_Z_1TO1_MM * s) + (cos_t * s_fork_mid)

  # Retainer outer radius clears cam tower inner wall (45*s) while overlapping serpentine leaf spring.
  ret_cx0 = (VALVE_IN_X_1TO1_MM * s) + (sin_t * s_ret_bot)
  ret_cz0 = (VALVE_SEAT_Z_1TO1_MM * s) + (cos_t * s_ret_bot)
  max_r_ret = (((ROCKER_TOWER_BAY_HALF_X_1TO1_MM * s) - 0.6) - ret_cx0) / cos_t
  r_ret_out = min(max_r_ret, max(r_stem + 2.0, 9.6 * s))

  # Flat-printed serpentine leaf spring (32) standing vertically outboard inside tower bay,
  # foot-anchored into cylinder_head top deck (Z = 52*s) and pushing up beneath retainer (33).
  spr_thick_x = max(SPRING_THICK_X_MIN_MM, min(SPRING_THICK_X_MAX_MM, SPRING_THICK_X_1TO1_MM * s))
  x_spr_max = (ROCKER_TOWER_BAY_HALF_X_1TO1_MM * s) - SPRING_WALL_CLEAR_MM
  x_spr_mid = x_spr_max - (HALF_FACTOR * spr_thick_x)
  z_deck = HEAD_TOP_DECK_Z_1TO1_MM * s
  z_ret_over_spr_0 = ret_cz0 - ((x_spr_max - ret_cx0) * math.tan(math.radians(VALVE_TILT_DEG))) - 0.25
  spring_installed_h = max(SPRING_MIN_ACTIVE_HEIGHT_MM, z_ret_over_spr_0 - z_deck)

  spr_w_y = 2.0 * ((ROCKER_TOWER_BAY_HALF_Y_1TO1_MM * s) - SPRING_BAY_Y_CLEAR_MM)
  leaf_t = max(SPRING_LEAF_T_MIN_MM, SPRING_LEAF_T_1TO1_MM * s)
  foot_w = min(spr_w_y, max(4.0, SPRING_FOOT_RATIO * spr_w_y))
  foot_d = max(SPRING_FOOT_DEPTH_MIN_MM, SPRING_FOOT_DEPTH_1TO1_MM * s)

  return {
      "s": s,
      "r_run": r_run,
      "r_slip": r_slip,
      "r_stem": r_stem,
      "r_neck": r_neck,
      "r_cap": r_cap,
      "margin": margin,
      "seat_h": seat_h,
      "stem_len": stem_len,
      "ret_flange_h": ret_flange_h,
      "s_ret_bot": s_ret_bot,
      "s_ret_top": s_ret_top,
      "s_fork_mid": s_fork_mid,
      "s_cap_bot": s_cap_bot,
      "s_cap_cyl": s_cap_cyl,
      "fork_t_z": fork_t_z,
      "fx0": fx0,
      "fz0": fz0,
      "r_ret_out": r_ret_out,
      "spr_thick_x": spr_thick_x,
      "x_spr_mid": x_spr_mid,
      "z_deck": z_deck,
      "spr_w_y": spr_w_y,
      "leaf_t": leaf_t,
      "foot_w": foot_w,
      "foot_d": foot_d,
      "spring_installed_h": spring_installed_h,
  }


def _place_on_valve_axis(part: Part, is_intake: bool, s: float, s_offset_mm: float) -> Part:
  """Orient a local +Z valve-axis part and place it along intake/exhaust inclined axis."""
  sin_t = math.sin(math.radians(VALVE_TILT_DEG))
  cos_t = math.cos(math.radians(VALVE_TILT_DEG))
  if is_intake:
    vx = VALVE_IN_X_1TO1_MM * s
    axis_dir = (sin_t, 0.0, cos_t)
    rot_y = VALVE_TILT_DEG
  else:
    vx = VALVE_EX_X_1TO1_MM * s
    axis_dir = (-sin_t, 0.0, cos_t)
    rot_y = -VALVE_TILT_DEG

  px = vx + (axis_dir[0] * s_offset_mm)
  pz = (VALVE_SEAT_Z_1TO1_MM * s) + (axis_dir[2] * s_offset_mm)
  return part.rotate(Axis.Y, rot_y).translate((px, 0.0, pz))


@functools.lru_cache(maxsize=8)
def _cached_poppet_valve_local(
    s: float,
    is_intake: bool,
    r_stem: float,
    margin: float,
    seat_h: float,
    stem_len: float,
    r_neck: float,
    r_cap: float,
    groove_bot: float,
    cap_bot: float,
    cap_cyl: float,
) -> Part:
  """Cached unposed poppet valve revolved along +Z with <=40-deg top pull-up button cap."""
  head_d = (VALVE_HEAD_IN_1TO1_MM if is_intake else VALVE_HEAD_EX_1TO1_MM) * s
  r_head = HALF_FACTOR * head_d
  r_seat_top = r_head - seat_h
  neck_blend = VALVE_NECK_BLEND_1TO1_MM * s

  pts = [
      (0.0, 0.0),
      (r_head, 0.0),
      (r_head, margin),
      (r_seat_top, margin + seat_h),
      (r_stem, margin + seat_h + neck_blend),
      (r_stem, groove_bot),
      (r_neck, groove_bot),
      (r_neck, cap_bot),
      (r_cap, cap_cyl),
      (r_cap, stem_len),
      (0.0, stem_len),
  ]
  with BuildPart() as valve_bp:
    with BuildSketch(Plane.XZ):
      Polygon(pts)
    revolve(axis=Axis.Z)
  return valve_bp.part


def _build_poppet_valve(
    specs: dict[str, float],
    is_intake: bool,
    lift_mm: float,
    label: str,
) -> Part:
  """Pose printable intake/exhaust poppet valve along valve axis at lift_mm."""
  s = specs["s"]
  valve_local = _cached_poppet_valve_local(
      s=s,
      is_intake=is_intake,
      r_stem=specs["r_stem"],
      margin=specs["margin"],
      seat_h=specs["seat_h"],
      stem_len=round(specs["stem_len"], 4),
      r_neck=specs["r_neck"],
      r_cap=specs["r_cap"],
      groove_bot=round(specs["s_ret_bot"] - VALVE_GROOVE_AXIAL_CLEAR_MM, 4),
      cap_bot=round(specs["s_cap_bot"], 4),
      cap_cyl=round(specs["s_cap_cyl"], 4),
  )
  placed = _place_on_valve_axis(valve_local, is_intake=is_intake, s=s, s_offset_mm=-lift_mm)
  return _ensure_single_part(placed, label)


@functools.lru_cache(maxsize=32)
def _cached_serpentine_spring(
    width_y: float,
    height_z: float,
    thick_x: float,
    leaf_t: float,
    foot_w: float,
    foot_d: float,
    n_bars: int = SPRING_SERPENTINE_BARS,
) -> Part:
  """Single-sketch flat-printable compliant serpentine leaf spring in YZ extruded along X."""
  hw = HALF_FACTOR * width_y
  z0 = HALF_FACTOR * leaf_t
  z1 = height_z - (0.7 * leaf_t)
  pitch = (z1 - z0) / n_bars
  r_turn = HALF_FACTOR * pitch
  y_turn = max(1.0, hw - r_turn - (HALF_FACTOR * leaf_t))
  pad_half = min(y_turn, max(1.8, 0.22 * width_y))
  chamf = min(0.4, 0.2 * foot_d)

  def _uturn_pts(y_c: float, za: float, zb: float, sgn: float) -> list[tuple[float, float]]:
    zm = HALF_FACTOR * (za + zb)
    rm = HALF_FACTOR * (zb - za)
    ro = rm + (HALF_FACTOR * leaf_t)
    ri = max(0.20, rm - (HALF_FACTOR * leaf_t))
    pts: list[tuple[float, float]] = []
    for idx in range(17):
      ang = math.radians(-90.0 + (180.0 * idx / 16))
      pts.append((y_c + (sgn * ro * math.cos(ang)), zm + (ro * math.sin(ang))))
    for idx in range(16, -1, -1):
      ang = math.radians(-90.0 + (180.0 * idx / 16))
      pts.append((y_c + (sgn * ri * math.cos(ang)), zm + (ri * math.sin(ang))))
    return pts

  z_lvls = [z0 + (i * pitch) for i in range(n_bars + 1)]
  with BuildPart() as spr_bp:
    with BuildSketch(Plane.YZ):
      Polygon([
          (-HALF_FACTOR * foot_w + chamf, -foot_d),
          (HALF_FACTOR * foot_w - chamf, -foot_d),
          (HALF_FACTOR * foot_w, -foot_d + chamf),
          (HALF_FACTOR * foot_w, HALF_FACTOR * leaf_t),
          (-HALF_FACTOR * foot_w, HALF_FACTOR * leaf_t),
          (-HALF_FACTOR * foot_w, -foot_d + chamf),
      ])
      with Locations((HALF_FACTOR * ((-HALF_FACTOR * foot_w) + y_turn), z_lvls[0])):
        Rectangle(y_turn + (HALF_FACTOR * foot_w) + 0.04, leaf_t)
      side = 1.0
      for idx in range(n_bars):
        Polygon(_uturn_pts(side * y_turn, z_lvls[idx], z_lvls[idx + 1], side))
        if idx < n_bars - 1:
          with Locations((0.0, z_lvls[idx + 1])):
            Rectangle((2.0 * y_turn) + 0.04, leaf_t)
        else:
          ya, yb = side * y_turn, -side * pad_half
          with Locations((HALF_FACTOR * (ya + yb), z_lvls[idx + 1])):
            Rectangle(abs(ya - yb) + 0.04, leaf_t)
          with Locations((0.0, z_lvls[idx + 1] + (0.1 * leaf_t))):
            Rectangle(2.0 * pad_half, 1.2 * leaf_t)
        side = -side
    extrude(amount=HALF_FACTOR * thick_x, both=True)
  return Part(children=list(spr_bp.part.solids()))


def _build_valve_spring(
    specs: dict[str, float],
    is_intake: bool,
    lift_mm: float,
    label: str,
) -> Part:
  """Build a flat-printed serpentine leaf valve spring anchored in head deck beneath retainer."""
  cos_t = math.cos(math.radians(VALVE_TILT_DEG))
  spring_h = round(max(SPRING_MIN_ACTIVE_HEIGHT_MM, specs["spring_installed_h"] - (lift_mm * cos_t)), 4)
  spring_local = _cached_serpentine_spring(
      round(specs["spr_w_y"], 4),
      spring_h,
      round(specs["spr_thick_x"], 4),
      round(specs["leaf_t"], 4),
      round(specs["foot_w"], 4),
      round(specs["foot_d"], 4),
  )
  if is_intake:
    placed = spring_local.translate((specs["x_spr_mid"], 0.0, specs["z_deck"]))
  else:
    placed = spring_local.rotate(Axis.Z, ROT_180_DEG).translate((-specs["x_spr_mid"], 0.0, specs["z_deck"]))
  return _ensure_single_part(placed, label)


@functools.lru_cache(maxsize=8)
def _cached_spring_retainer_local(
    r_out: float,
    r_neck: float,
    r_slip: float,
    flange_h: float,
) -> Part:
  """Cached canonical side-snap C-slot retainer thrust collar along local +Z."""
  r_bore_flange = r_neck + min(0.15, r_slip)
  slot_half_flange = max(0.5, r_neck - RETAINER_PINCH_MM)
  slot_len = r_out + 1.0

  with BuildPart() as ret_bp:
    with Locations((0.0, 0.0, HALF_FACTOR * flange_h)):
      Cylinder(radius=r_out, height=flange_h)
      Cylinder(radius=r_bore_flange, height=flange_h + 0.4, mode=Mode.SUBTRACT)
    with Locations((0.0, HALF_FACTOR * slot_len, HALF_FACTOR * flange_h)):
      Box(2.0 * slot_half_flange, slot_len, flange_h + 0.4, mode=Mode.SUBTRACT)

  return ret_bp.part


def _solve_scaled_lifts(crank_angle_deg: float, s: float) -> tuple[float, float, float, float]:
  """Evaluate 4-stroke valve lifts without CAD twin rebuilds.

  Returns:
    ``(in_lift_1to1_mm, ex_lift_1to1_mm, in_lift_scaled_mm, ex_lift_scaled_mm)``.
  """
  cam = _cam_kinematics_engine()
  th_arr = np.array([crank_angle_deg], dtype=float)
  in_1to1 = float(cam.evaluate_valve_lift_crank_angle(cam.intake_params, th_arr)[0] * 1000.0)
  ex_1to1 = float(cam.evaluate_valve_lift_crank_angle(cam.exhaust_params, th_arr)[0] * 1000.0)
  return in_1to1, ex_1to1, in_1to1 * s, ex_1to1 * s


def _build_all_posed_components(
    cfg: PrintKitConfig,
    crank_angle_deg: float,
) -> dict[str, KitPart]:
  """Construct all 20 physical valvetrain instances posed at crank_angle_deg."""
  s, module_mm, face_w, gear_y, pin_r = _timing_params(cfg)
  _, _, cam_nose_r, cam_flat_d, _, _ = _cam_specs(cfg)
  r_run = running_clearance_radial_mm(cfg)
  r_slip = slip_clearance_radial_mm(cfg)

  lift_in_1to1, lift_ex_1to1, lift_in_mm, lift_ex_mm = _solve_scaled_lifts(crank_angle_deg, s)
  cam_angle_deg = HALF_FACTOR * crank_angle_deg

  # 1. 5-Gear 2:1 timing drive + 3 stepped idler pins.
  crank_gear_xy = _cached_gear_solid_xy(
      CRANK_GEAR_TEETH,
      module_mm,
      face_w,
      CRANK_TIMING_JOURNAL_R_1TO1_MM * s,
      max(CRANK_TIMING_FLAT_MIN_MM, CRANK_TIMING_FLAT_1TO1_MM * s),
      r_slip,
  )
  crank_gear = _pose_gear_xy(
      "kit_timing_gear_crank_14t",
      crank_gear_xy,
      y_center=gear_y,
      z_center=CRANK_AXIS_Z_MM * s,
      phase_rot_y_deg=crank_angle_deg,
  )

  idler_gear_xy = _cached_gear_solid_xy(IDLER_GEAR_TEETH, module_mm, face_w, pin_r, None, r_run)
  idler_pin_local = _cached_idler_pin_local(s, face_w, gear_y, pin_r, r_slip)

  idler_ratio = CRANK_GEAR_TEETH / IDLER_GEAR_TEETH
  idler_phases_deg = (
      7.5 - (crank_angle_deg * idler_ratio),
      crank_angle_deg * idler_ratio,
      7.5 - (crank_angle_deg * idler_ratio),
  )
  idler_z_centers = tuple((CRANK_AXIS_Z_MM * s) + (k * module_mm) for k in IDLER_K_STEPS)

  cam_gear_xy = _cached_gear_solid_xy(
      CAM_GEAR_TEETH,
      module_mm,
      face_w,
      cam_nose_r,
      cam_flat_d,
      r_slip,
  )
  cam_gear = _pose_gear_xy(
      "kit_timing_gear_cam_28t",
      cam_gear_xy,
      y_center=gear_y,
      z_center=CAM_AXIS_Z_MM * s,
      phase_rot_y_deg=cam_angle_deg,
  )

  # 2. Split keyed camshaft + dual-lobe sleeve.
  cam_core = _build_camshaft_core(cfg, cam_angle_deg=cam_angle_deg)
  cam_lobes = _build_cam_lobes(cfg, cam_angle_deg=cam_angle_deg)

  # 3. Valves, flat-printed serpentine leaf springs, and side-snap retainers.
  specs = _valve_and_spring_specs(cfg)
  valve_in = _build_poppet_valve(specs, True, lift_in_mm, "kit_valve_intake")
  valve_ex = _build_poppet_valve(specs, False, lift_ex_mm, "kit_valve_exhaust")
  spring_in = _build_valve_spring(specs, True, lift_in_mm, "kit_valve_spring_intake")
  spring_ex = _build_valve_spring(specs, False, lift_ex_mm, "kit_valve_spring_exhaust")
  ret_local = _cached_spring_retainer_local(
      round(specs["r_ret_out"], 4),
      specs["r_neck"],
      specs["r_slip"],
      round(specs["ret_flange_h"], 4),
  )
  retainer_in = _ensure_single_part(
      _place_on_valve_axis(ret_local, True, s, specs["s_ret_bot"] - lift_in_mm),
      "kit_spring_retainer_intake",
  )
  retainer_ex = _ensure_single_part(
      _place_on_valve_axis(ret_local, False, s, specs["s_ret_bot"] - lift_ex_mm),
      "kit_spring_retainer_exhaust",
  )

  # 4. Rocker shafts & full-bay-hub forked rocker arms.
  r_shaft_local, r_shaft_y0 = _cached_rocker_shaft_local(s, r_slip)
  rocker_shaft_in = _ensure_single_part(
      r_shaft_local.translate((ROCKER_PIVOT_X_1TO1_MM * s, r_shaft_y0, ROCKER_PIVOT_Z_1TO1_MM * s)),
      "kit_rocker_shaft_intake",
  )
  rocker_shaft_ex = _ensure_single_part(
      r_shaft_local.translate((-ROCKER_PIVOT_X_1TO1_MM * s, r_shaft_y0, ROCKER_PIVOT_Z_1TO1_MM * s)),
      "kit_rocker_shaft_exhaust",
  )
  base_arm = _build_base_rocker_arm_intake(cfg, specs)
  rocker_in = _pose_rocker_arm(base_arm, specs, True, lift_in_mm, "kit_rocker_arm_intake")
  rocker_ex = _pose_rocker_arm(base_arm, specs, False, lift_ex_mm, "kit_rocker_arm_exhaust")

  parts: Dict[str, KitPart] = {
      "kit_timing_gear_crank_14t": KitPart(
          name="kit_timing_gear_crank_14t",
          part=crank_gear,
          quantity=1,
          category="timing_drive",
          preferred_rotation_xyz_deg=(ROT_90_DEG, 0.0, 0.0),
          notes="14T involute crank timing gear with D-keyed bore.",
      ),
  }
  for idx, (z_i, ph_i) in enumerate(zip(idler_z_centers, idler_phases_deg), start=1):
    g_name = f"kit_timing_gear_idler_24t_{idx}"
    p_name = f"kit_timing_idler_pin_{idx}"
    parts[g_name] = KitPart(
        name=g_name,
        part=_pose_gear_xy(g_name, idler_gear_xy, y_center=gear_y, z_center=z_i, phase_rot_y_deg=ph_i),
        quantity=1,
        category="timing_drive",
        preferred_rotation_xyz_deg=(ROT_90_DEG, 0.0, 0.0),
        notes=f"24T involute timing idler gear #{idx}.",
    )
    parts[p_name] = KitPart(
        name=p_name,
        part=_ensure_single_part(idler_pin_local.translate((0.0, 0.0, z_i)), p_name),
        quantity=1,
        category="timing_drive",
        preferred_rotation_xyz_deg=(ROT_90_DEG, 0.0, 0.0),
        notes=f"Stepped timing idler pin #{idx} with 45-deg flared shoulder.",
    )

  parts.update({
      "kit_timing_gear_cam_28t": KitPart(
          name="kit_timing_gear_cam_28t",
          part=cam_gear,
          quantity=1,
          category="timing_drive",
          preferred_rotation_xyz_deg=(ROT_90_DEG, 0.0, 0.0),
          notes="28T involute cam timing gear with D-keyed bore.",
      ),
      "kit_camshaft_core": KitPart(
          name="kit_camshaft_core",
          part=cam_core,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(ROT_90_DEG, 0.0, 0.0),
          notes="Split D-keyed SOHC camshaft core sliding axially from -Y.",
      ),
      "kit_cam_lobes": KitPart(
          name="kit_cam_lobes",
          part=cam_lobes,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(ROT_90_DEG, 0.0, 0.0),
          notes="Dual 4-5-6-7 polynomial intake/exhaust lobe sleeve with D-keyed bore.",
      ),
      "kit_rocker_shaft_intake": KitPart(
          name="kit_rocker_shaft_intake",
          part=rocker_shaft_in,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(ROT_90_DEG, 0.0, 0.0),
          notes="Intake rocker pivot shaft with front retaining flange.",
      ),
      "kit_rocker_shaft_exhaust": KitPart(
          name="kit_rocker_shaft_exhaust",
          part=rocker_shaft_ex,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(ROT_90_DEG, 0.0, 0.0),
          notes="Exhaust rocker pivot shaft with front retaining flange.",
      ),
      "kit_rocker_arm_intake": KitPart(
          name="kit_rocker_arm_intake",
          part=rocker_in,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(ROT_180_DEG, 0.0, 0.0),
          notes="Intake full-bay-hub rocker arm with positive-capture valve U-fork.",
      ),
      "kit_rocker_arm_exhaust": KitPart(
          name="kit_rocker_arm_exhaust",
          part=rocker_ex,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(ROT_180_DEG, 0.0, 0.0),
          notes="Exhaust full-bay-hub rocker arm with positive-capture valve U-fork.",
      ),
      "kit_valve_intake": KitPart(
          name="kit_valve_intake",
          part=valve_in,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(0.0, -VALVE_TILT_DEG, 0.0),
          notes="Intake poppet valve with retainer/fork neck groove and top pull-up drive button.",
      ),
      "kit_valve_exhaust": KitPart(
          name="kit_valve_exhaust",
          part=valve_ex,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(0.0, VALVE_TILT_DEG, 0.0),
          notes="Exhaust poppet valve with retainer/fork neck groove and top pull-up drive button.",
      ),
      "kit_valve_spring_intake": KitPart(
          name="kit_valve_spring_intake",
          part=spring_in,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(0.0, ROT_90_DEG, 0.0),
          notes="Flat-printed compliant serpentine leaf intake valve return spring.",
      ),
      "kit_valve_spring_exhaust": KitPart(
          name="kit_valve_spring_exhaust",
          part=spring_ex,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(0.0, ROT_90_DEG, 0.0),
          notes="Flat-printed compliant serpentine leaf exhaust valve return spring.",
      ),
      "kit_spring_retainer_intake": KitPart(
          name="kit_spring_retainer_intake",
          part=retainer_in,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(ROT_180_DEG, VALVE_TILT_DEG, 0.0),
          notes="Side-snap C-slot intake valve spring retainer collar.",
      ),
      "kit_spring_retainer_exhaust": KitPart(
          name="kit_spring_retainer_exhaust",
          part=retainer_ex,
          quantity=1,
          category="valvetrain",
          preferred_rotation_xyz_deg=(ROT_180_DEG, -VALVE_TILT_DEG, 0.0),
          notes="Side-snap C-slot exhaust valve spring retainer collar.",
      ),
  })
  return parts


def build_kit_valvetrain_parts(
    cfg: PrintKitConfig,
    crank_angle_deg: float = 0.0,
) -> dict[str, KitPart]:
  """Return the 12 canonical STL BOM KitParts for the valvetrain and timing drive."""
  all_parts = _build_all_posed_components(cfg, crank_angle_deg=crank_angle_deg)

  def _retag(key: str, canonical_name: str, quantity: int, notes: str) -> KitPart:
    kp = all_parts[key]
    kp.part.label = canonical_name
    return KitPart(
        name=canonical_name,
        part=kp.part,
        quantity=quantity,
        category=kp.category,
        preferred_rotation_xyz_deg=kp.preferred_rotation_xyz_deg,
        notes=notes,
    )

  return {
      "kit_timing_gear_crank_14t": all_parts["kit_timing_gear_crank_14t"],
      "kit_timing_gear_idler_24t": _retag(
          "kit_timing_gear_idler_24t_1",
          "kit_timing_gear_idler_24t",
          quantity=3,
          notes="24T involute timing idler gear (print 3x for k=19,43,67).",
      ),
      "kit_timing_gear_cam_28t": all_parts["kit_timing_gear_cam_28t"],
      "kit_timing_idler_pin": _retag(
          "kit_timing_idler_pin_1",
          "kit_timing_idler_pin",
          quantity=3,
          notes="Stepped timing idler pin with 45-deg flared shoulder (print 3x).",
      ),
      "kit_camshaft_core": all_parts["kit_camshaft_core"],
      "kit_cam_lobes": all_parts["kit_cam_lobes"],
      "kit_rocker_shaft": _retag(
          "kit_rocker_shaft_intake",
          "kit_rocker_shaft",
          quantity=2,
          notes="Rocker pivot shaft with front retaining flange (print 2x).",
      ),
      "kit_rocker_arm": _retag(
          "kit_rocker_arm_intake",
          "kit_rocker_arm",
          quantity=2,
          notes="Full-bay-hub SOHC rocker arm with positive-capture valve U-fork (print 2x).",
      ),
      "kit_valve_intake": all_parts["kit_valve_intake"],
      "kit_valve_exhaust": all_parts["kit_valve_exhaust"],
      "kit_valve_spring": _retag(
          "kit_valve_spring_intake",
          "kit_valve_spring",
          quantity=2,
          notes="Flat-printed compliant serpentine leaf valve return spring (print 2x).",
      ),
      "kit_spring_retainer": _retag(
          "kit_spring_retainer_intake",
          "kit_spring_retainer",
          quantity=2,
          notes="Side-snap C-slot valve spring retainer collar (print 2x).",
      ),
  }


def build_kit_valvetrain_assembly_parts(
    cfg: PrintKitConfig,
    crank_angle_deg: float = 0.0,
) -> dict[str, KitPart]:
  """Return all 20 individually posed valvetrain KitPart instances for assembly checks."""
  return _build_all_posed_components(cfg, crank_angle_deg=crank_angle_deg)
