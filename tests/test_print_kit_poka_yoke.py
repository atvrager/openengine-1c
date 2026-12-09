"""Slide-on assembly path, full-kit poka-yoke, and support-free printability tests."""

import math

from build123d import Part
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
import pytest

from openengine.printing.analysis import analyze_part_printability
from openengine.printing.kit_assembly import build_full_kit_assembly_parts
from openengine.printing.orientation import orient_part_for_printing
from openengine.printing.tolerances import PrintKitConfig


def _bake(part: Part) -> Part:
  """Bake any nested build123d Location into raw OCCT B-Rep coordinates."""
  return Part(BRepBuilderAPI_Transform(part.wrapped, gp_Trsf(), True).Shape())


def _shift_baked(part: Part, dx: float, dy: float, dz: float) -> Part:
  tr = gp_Trsf()
  tr.SetTranslation(gp_Vec(dx, dy, dz))
  return Part(BRepBuilderAPI_Transform(part.wrapped, tr, True).Shape())


def _rot_about_baked(
    part: Part,
    origin: tuple[float, float, float],
    axis_dir: tuple[float, float, float],
    deg: float,
) -> Part:
  tr = gp_Trsf()
  tr.SetRotation(gp_Ax1(gp_Pnt(*origin), gp_Dir(*axis_dir)), math.radians(deg))
  return Part(BRepBuilderAPI_Transform(part.wrapped, tr, True).Shape())


def _ivol(a: Part, b: Part) -> float:
  inter = a.intersect(b)
  return sum(s.volume for s in inter.solids()) if inter else 0.0


@pytest.fixture(scope="module")
def baked_asm_05x() -> dict[str, Part]:
  cfg = PrintKitConfig(scale=0.5, filament="PETG", clearance_bias_mm=-0.1)
  asm = build_full_kit_assembly_parts(cfg, crank_angle_deg=0.0)
  return {k: _bake(v.part) for k, v in asm.items()}


def test_slide_on_assembly_paths_zero_ship_in_a_bottle(baked_asm_05x: dict[str, Part]) -> None:
  """Every sliding shaft/gear/lobe/pin must travel freely along its physical insertion axis."""
  b = baked_asm_05x
  slide_cases = (
      ("27 cam lobes onto 26 core from +Y", "kit_cam_lobes", "kit_camshaft_core", (0, 1, 0), range(0, 36, 3), 0.02),
      ("26 core into 16 tower from -Y", "kit_camshaft_core", "kit_cam_tower", (0, 1, 0), range(-45, 1, 3), 0.02),
      ("24 cam gear onto 26 core from +Y", "kit_timing_gear_cam_28t", "kit_camshaft_core", (0, 1, 0), range(0, 16, 2), 0.02),
      ("22 crank gear onto 02 crank from +Y", "kit_timing_gear_crank_14t", "kit_crank_right", (0, 1, 0), range(0, 26, 2), 0.02),
      ("09 flywheel onto 01 crank from -Y", "kit_flywheel", "kit_crank_left", (0, 1, 0), range(-20, 1, 2), 1.5),
      ("10 hand crank onto 02 from +Y", "kit_hand_crank", "kit_crank_right", (0, 1, 0), range(0, 18, 2), 1.5),
      ("28 rocker shaft into 29 rocker from -Y", "kit_rocker_shaft_intake", "kit_rocker_arm_intake", (0, 1, 0), range(-26, 1, 3), 0.02),
      ("23 idler gear onto 25 pin from +Y", "kit_timing_gear_idler_24t_1", "kit_timing_idler_pin_1", (0, 1, 0), range(0, 14, 2), 0.02),
      ("30 intake valve upward through 15 head guide", "kit_valve_intake", "kit_cylinder_head", (math.sin(math.radians(15.0)), 0, math.cos(math.radians(15.0))), range(-32, 1, 4), 0.02),
      ("32 serpentine spring foot into 15 deck slot", "kit_valve_spring_intake", "kit_cylinder_head", (0, 0, 1), range(0, 10, 2), 0.02),
  )
  for label, mv_key, st_key, axis_vec, steps, tol in slide_cases:
    hits = []
    for d in steps:
      vol = _ivol(_shift_baked(b[mv_key], axis_vec[0] * d, axis_vec[1] * d, axis_vec[2] * d), b[st_key])
      if vol > tol:
        hits.append((d, round(vol, 3)))
    assert not hits, f"Slide-on path blocked for {label}: {hits}"

  # Verify 28 rocker shaft engages deeply into 16 cam tower's rear bulkhead (Y > 8.75 mm)
  assert b["kit_rocker_shaft_intake"].bounding_box().max.Y > 12.0

  # Verify 25 idler pin & 28 rocker shaft clear when seated and have detent click retention on pull-out
  assert _ivol(b["kit_timing_idler_pin_1"], b["kit_crankcase_right"]) <= 1e-3
  assert max(
      _ivol(_shift_baked(b["kit_timing_idler_pin_1"], 0.0, dy, 0.0), b["kit_crankcase_right"])
      for dy in (0.5, 1.0, 1.5, 2.0)
  ) > 0.2

  assert _ivol(b["kit_rocker_shaft_intake"], b["kit_cam_tower"]) <= 1e-3
  assert max(
      _ivol(_shift_baked(b["kit_rocker_shaft_intake"], 0.0, -dy, 0.0), b["kit_cam_tower"])
      for dy in (0.5, 1.0, 1.5, 2.0)
  ) > 0.1

  # Verify 29 full-bay rocker hub is axially locked inside 16 tower bay (<= 0.5 mm axial play)
  rk_bb = b["kit_rocker_arm_intake"].bounding_box()
  assert rk_bb.min.Y <= -8.4 and rk_bb.max.Y >= 8.4
  assert _ivol(_shift_baked(b["kit_rocker_arm_intake"], 0.0, 1.0, 0.0), b["kit_cam_tower"]) > 5.0
  assert _ivol(_shift_baked(b["kit_rocker_arm_intake"], 0.0, -1.0, 0.0), b["kit_cam_tower"]) > 5.0

  # Verify 29 U-fork positively captures 30 valve top pull-up button cap (blocks valve drop-out!)
  sin15, cos15 = math.sin(math.radians(15.0)), math.cos(math.radians(15.0))
  assert _ivol(b["kit_rocker_arm_intake"], b["kit_valve_intake"]) <= 1e-3
  assert max(
      _ivol(_shift_baked(b["kit_valve_intake"], -d * sin15, 0.0, -d * cos15), b["kit_rocker_arm_intake"])
      for d in (2.0, 3.0, 4.0)
  ) > 0.5


def test_full_kit_poka_yoke_blocks_every_wrong_way_orientation(baked_asm_05x: dict[str, Part]) -> None:
  """Every asymmetric part in the 33-part kit must hard-interfere if reversed/flipped 180 deg."""
  b = baked_asm_05x
  z_crank = -159.0 * 0.5
  z_cp = (-159.0 + 27.0) * 0.5
  z_cam = 76.5 * 0.5
  z_tc = 0.5 * (-196.0 + 106.5) * 0.5

  wrong_orientations = (
      ("01 crank backwards in 12 case_r", _rot_about_baked(b["kit_crank_left"], (0, 0, z_crank), (0, 0, 1), 180), b["kit_crankcase_right"], 50.0),
      ("03 crankpin 180 deg Y in 01", _rot_about_baked(b["kit_crankpin"], (0, 0, z_cp), (0, 1, 0), 180), b["kit_crank_left"], 20.0),
      ("05 conrod cap 180 deg Z on 04 beam", _rot_about_baked(b["kit_conrod_cap"], (0, 0, 0), (0, 0, 1), 180), b["kit_conrod_beam"], 8.0),
      ("08 main bushing upside-down 180 deg in 11", _rot_about_baked(b["kit_main_bushing_left"], (0, 0, z_crank), (0, 1, 0), 180), b["kit_crankcase_left"], 100.0),
      ("08 main bushing rotated 15 deg in 11", _rot_about_baked(b["kit_main_bushing_left"], (0, 0, z_crank), (0, 1, 0), 15), b["kit_crankcase_left"], 2.0),
      ("09 flywheel 180 deg Y on 01", _rot_about_baked(b["kit_flywheel"], (0, 0, z_crank), (0, 1, 0), 180), b["kit_crank_left"], 50.0),
      ("09 flywheel 90 deg Y on 01", _rot_about_baked(b["kit_flywheel"], (0, 0, z_crank), (0, 1, 0), 90), b["kit_crank_left"], 50.0),
      ("10 hand crank 180 deg Y on 02", _rot_about_baked(b["kit_hand_crank"], (0, 0, z_crank), (0, 1, 0), 180), b["kit_crank_right"], 40.0),
      ("13 sump pan backwards 180 deg Z on 12", _rot_about_baked(b["kit_sump_pan"], (0, 0, 0), (0, 0, 1), 180), b["kit_crankcase_right"], 50.0),
      ("14 block backwards 180 deg Z on 11", _rot_about_baked(b["kit_cylinder_block"], (0, 0, 0), (0, 0, 1), 180), b["kit_crankcase_left"], 10.0),
      ("15 head backwards 180 deg Z on 14", _rot_about_baked(b["kit_cylinder_head"], (0, 0, 0), (0, 0, 1), 180), b["kit_cylinder_block"], 40.0),
      ("16 tower backwards 180 deg Z on 15", _rot_about_baked(b["kit_cam_tower"], (0, 0, 0), (0, 0, 1), 180), b["kit_cylinder_head"], 100.0),
      ("17 cover backwards 180 deg Z on 16", _rot_about_baked(b["kit_cam_cover"], (0, 0, 0), (0, 0, 1), 180), b["kit_cam_tower"], 80.0),
      ("18 timing cover upside-down 180 deg Y on 12", _rot_about_baked(b["kit_right_timing_cover"], (0, 0, z_tc), (0, 1, 0), 180), b["kit_crankcase_right"], 100.0),
      ("19 fan shroud upside-down 180 deg Y on 11", _rot_about_baked(b["kit_fan_shroud"], (0, 0, z_crank), (0, 1, 0), 180), b["kit_crankcase_left"], 100.0),
      ("20 intake upside-down 180 deg X on 15", _rot_about_baked(b["kit_intake_carb_unit"], (0, 0, 34.0 * 0.5), (1, 0, 0), 180), b["kit_cylinder_head"], 30.0),
      ("22 crank gear 180 deg Y on 02", _rot_about_baked(b["kit_timing_gear_crank_14t"], (0, 0, z_crank), (0, 1, 0), 180), b["kit_crank_right"], 25.0),
      ("24 cam gear 180 deg Y on 26", _rot_about_baked(b["kit_timing_gear_cam_28t"], (0, 0, z_cam), (0, 1, 0), 180), b["kit_camshaft_core"], 15.0),
      ("27 cam lobes 180 deg X flip on 26", _rot_about_baked(b["kit_cam_lobes"], (0, 0, z_cam), (1, 0, 0), 180), b["kit_camshaft_core"], 20.0),
      ("27 cam lobes 180 deg Y rot on 26", _rot_about_baked(b["kit_cam_lobes"], (0, 0, z_cam), (0, 1, 0), 180), b["kit_camshaft_core"], 40.0),
      ("27 cam lobes 180 deg Z flip on 26", _rot_about_baked(b["kit_cam_lobes"], (0, 0, z_cam), (0, 0, 1), 180), b["kit_camshaft_core"], 25.0),
  )

  for label, wrong_part, host_part, min_vol in wrong_orientations:
    vol = _ivol(wrong_part, host_part)
    assert vol >= min_vol, f"Poka-yoke failed for {label}: interference={vol:.2f} mm^3 < {min_vol} mm^3"


def test_support_free_refinements_at_05x_petg() -> None:
  """Verify refined rotating & timing parts print completely support-free at 0.5x PETG."""
  cfg = PrintKitConfig(scale=0.5, filament="PETG", clearance_bias_mm=-0.1)
  asm = build_full_kit_assembly_parts(cfg, crank_angle_deg=0.0)
  expected_support_free = (
      "kit_crank_left",
      "kit_crank_right",
      "kit_crankpin",
      "kit_conrod_beam",
      "kit_conrod_cap",
      "kit_wrist_pin",
      "kit_main_bushing_left",
      "kit_flywheel",
      "kit_hand_crank",
      "kit_timing_gear_crank_14t",
      "kit_timing_gear_cam_28t",
      "kit_timing_idler_pin_1",
      "kit_camshaft_core",
      "kit_rocker_shaft_intake",
      "kit_rocker_arm_intake",
      "kit_valve_intake",
      "kit_valve_spring_intake",
      "kit_spring_retainer_intake",
      "kit_cam_cover",
      "kit_right_timing_cover",
  )
  for key in expected_support_free:
    kp = asm[key]
    op = orient_part_for_printing(kp.part, part_name=kp.name, preferred_rotation_xyz_deg=kp.preferred_rotation_xyz_deg)
    rep = analyze_part_printability(op.oriented_part, kp.name, cfg=cfg)
    assert rep.support_recommendation == "none", (
        f"{key} expected support_recommendation='none', got {rep.support_recommendation} "
        f"(ovh={rep.overhang_area_mm2:.2f} mm^2)"
    )
