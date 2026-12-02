"""Physical 2-digit part ID debossing for 3D-printed OpenEngine model kit parts."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

from build123d import (
    Align,
    BuildPart,
    BuildSketch,
    Face,
    FontStyle,
    Part,
    Plane,
    Solid,
    Text,
    Vector,
    extrude,
)
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_IN
from OCP.gp import gp_Pnt

DEFAULT_STAMP_DEPTH_MM: float = 0.4
DEFAULT_MIN_BACKING_MM: float = 0.35
DEFAULT_FONT_SIZES_MM: tuple[float, ...] = (8.0, 6.5, 5.5, 4.5, 3.8, 3.2, 2.8)
DEFAULT_ANGLES_DEG: tuple[float, ...] = (0.0, 90.0, 45.0, -45.0)
Z0_FACE_MAX_Z_MM: float = 0.05
Z0_NORMAL_Z_MAX: float = -0.95
CUT_OVERSHOOT_MM: float = 0.02
MIN_CLEARANCE_SEARCH_MM: float = 0.65
MAX_CANDIDATE_CENTERS: int = 16
MIN_STAMP_VOLUME_REMOVED_MM3: float = 0.02

CANONICAL_PART_ORDER: tuple[str, ...] = (
    "kit_crank_left",
    "kit_crank_right",
    "kit_crankpin",
    "kit_conrod_beam",
    "kit_conrod_cap",
    "kit_piston",
    "kit_wrist_pin",
    "kit_main_bushing",
    "kit_flywheel",
    "kit_hand_crank",
    "kit_crankcase_left",
    "kit_crankcase_right",
    "kit_sump_pan",
    "kit_cylinder_block",
    "kit_cylinder_head",
    "kit_cam_tower",
    "kit_cam_cover",
    "kit_right_timing_cover",
    "kit_fan_shroud",
    "kit_intake_carb_unit",
    "kit_spark_plug",
    "kit_timing_gear_crank_14t",
    "kit_timing_gear_idler_24t",
    "kit_timing_gear_cam_28t",
    "kit_timing_idler_pin",
    "kit_camshaft_core",
    "kit_cam_lobes",
    "kit_rocker_shaft",
    "kit_rocker_arm",
    "kit_valve_intake",
    "kit_valve_exhaust",
    "kit_valve_spring",
    "kit_spring_retainer",
)

CANONICAL_PART_IDS: dict[str, str] = {
    name: f"{idx:02d}" for idx, name in enumerate(CANONICAL_PART_ORDER, start=1)
}

ASSEMBLY_KEY_TO_BOM_KEY: dict[str, str] = {
    "kit_main_bushing_left": "kit_main_bushing",
    "kit_main_bushing_right": "kit_main_bushing",
    "kit_timing_gear_idler_24t_1": "kit_timing_gear_idler_24t",
    "kit_timing_gear_idler_24t_2": "kit_timing_gear_idler_24t",
    "kit_timing_gear_idler_24t_3": "kit_timing_gear_idler_24t",
    "kit_timing_idler_pin_1": "kit_timing_idler_pin",
    "kit_timing_idler_pin_2": "kit_timing_idler_pin",
    "kit_timing_idler_pin_3": "kit_timing_idler_pin",
    "kit_rocker_shaft_intake": "kit_rocker_shaft",
    "kit_rocker_shaft_exhaust": "kit_rocker_shaft",
    "kit_rocker_arm_intake": "kit_rocker_arm",
    "kit_rocker_arm_exhaust": "kit_rocker_arm",
    "kit_valve_spring_intake": "kit_valve_spring",
    "kit_valve_spring_exhaust": "kit_valve_spring",
    "kit_spring_retainer_intake": "kit_spring_retainer",
    "kit_spring_retainer_exhaust": "kit_spring_retainer",
}


@dataclass(frozen=True, slots=True)
class PartStampResult:
  """Result of debossing a 2-digit part ID onto the build-plate face of an oriented part."""

  part_id: str
  part: Part
  applied: bool
  font_size_mm: float
  depth_mm: float
  center_xy_mm: Optional[tuple[float, float]]
  angle_deg: float
  footprint_bbox_xy: Optional[tuple[float, float, float, float]]
  reason: str


def resolve_bom_part_key(part_name: str) -> str:
  """Map either a canonical BOM key or an assembly instance key to its canonical BOM key."""
  return ASSEMBLY_KEY_TO_BOM_KEY.get(part_name, part_name)


def get_part_id(part_name: str) -> Optional[str]:
  """Return the canonical 2-digit ID (``'01'``..``'33'``) for a kit part name, or None."""
  return CANONICAL_PART_IDS.get(resolve_bom_part_key(part_name))


def _find_z0_planar_faces(part: Part) -> list[Face]:
  """Collect downward-facing planar faces resting on the build plate (Z ≈ 0)."""
  faces: list[Face] = []
  for face in part.faces():
    try:
      if face.normal_at().Z < Z0_NORMAL_Z_MAX and abs(face.center().Z) < Z0_FACE_MAX_Z_MM:
        faces.append(face)
    except Exception:
      continue
  return faces


def _sample_interior_candidates(
    faces: Sequence[Face],
    classifier: BRepClass_FaceClassifier,
) -> list[tuple[float, float, float, Face]]:
  """Sample interior points on ``Z=0`` faces ranked by distance to face boundary edges."""
  candidates: list[tuple[float, float, float, Face]] = []
  for face in faces:
    bb = face.bounding_box()
    nx = max(11, min(29, int(bb.size.X / 1.2) + 3))
    ny = max(11, min(29, int(bb.size.Y / 1.2) + 3))
    xs = (
        [bb.min.X + 0.25 + (i / (nx - 1)) * max(0.0, bb.size.X - 0.5) for i in range(nx)]
        if bb.size.X > 0.6
        else [0.5 * (bb.min.X + bb.max.X)]
    )
    ys = (
        [bb.min.Y + 0.25 + (j / (ny - 1)) * max(0.0, bb.size.Y - 0.5) for j in range(ny)]
        if bb.size.Y > 0.6
        else [0.5 * (bb.min.Y + bb.max.Y)]
    )
    edges = list(face.edges())
    for x in xs:
      for y in ys:
        classifier.Perform(face.wrapped, gp_Pnt(float(x), float(y), 0.0), 1.0e-4)
        if classifier.State() != TopAbs_IN:
          continue
        edge_dist = min(edge.distance_to(Vector(float(x), float(y), 0.0)) for edge in edges)
        if edge_dist >= MIN_CLEARANCE_SEARCH_MM:
          candidates.append((edge_dist, float(x), float(y), face))

  candidates.sort(key=lambda item: item[0], reverse=True)
  return candidates[:MAX_CANDIDATE_CENTERS]


def _sample_text_wire_points(label: str, font_size_mm: float) -> tuple[list[tuple[float, float]], float]:
  """Return local 2D perimeter sample points and half-min-dimension for bold ``Text``."""
  with BuildSketch() as sketch_builder:
    Text(label, font_size=font_size_mm, font_style=FontStyle.BOLD, align=(Align.CENTER, Align.CENTER))
  pts: list[tuple[float, float]] = []
  for wire in sketch_builder.sketch.wires():
    for edge in wire.edges():
      for u in (0.0, 0.5, 1.0):
        pt = edge.position_at(u)
        pts.append((float(pt.X), float(pt.Y)))
  bb = sketch_builder.sketch.bounding_box()
  half_min = 0.5 * min(float(bb.size.X), float(bb.size.Y))
  return pts, half_min


def _all_points_in_face_and_solid(
    face: Face,
    face_classifier: BRepClass_FaceClassifier,
    solid_classifier: BRepClass3d_SolidClassifier,
    world_pts_xy: Sequence[tuple[float, float]],
    backing_z_mm: float,
) -> bool:
  """Verify all text boundary points stay strictly inside ``face`` and have solid backing."""
  for px, py in world_pts_xy:
    face_classifier.Perform(face.wrapped, gp_Pnt(px, py, 0.0), 1.0e-4)
    if face_classifier.State() != TopAbs_IN:
      return False
    solid_classifier.Perform(gp_Pnt(px, py, backing_z_mm), 1.0e-4)
    if solid_classifier.State() != TopAbs_IN:
      return False
  return True


def _preserve_part_metadata(source: Part, target: Part) -> Part:
  """Copy label and color metadata onto a modified Part."""
  if source.label:
    target.label = source.label
  if source.color is not None:
    target.color = source.color
  return target


def stamp_part_id(
    part: Part,
    part_id: str,
    *,
    depth_mm: float = DEFAULT_STAMP_DEPTH_MM,
    min_backing_mm: float = DEFAULT_MIN_BACKING_MM,
    font_sizes_mm: Sequence[float] = DEFAULT_FONT_SIZES_MM,
    angles_deg: Sequence[float] = DEFAULT_ANGLES_DEG,
) -> PartStampResult:
  """Deboss a forward-reading 2-digit ``part_id`` onto the ``Z=0`` build-plate face.

  Uses ``Plane(z_dir=(0, 0, -1))`` so text reads left-to-right when viewing the bottom
  face after printing, verifies solid backing above the cut, and confirms the result
  remains a single valid B-Rep solid resting on ``Z = 0``.
  """
  solids = list(part.solids())
  if len(solids) != 1:
    return PartStampResult(
        part_id=part_id,
        part=part,
        applied=False,
        font_size_mm=0.0,
        depth_mm=0.0,
        center_xy_mm=None,
        angle_deg=0.0,
        footprint_bbox_xy=None,
        reason="non_single_solid",
    )

  z0_faces = _find_z0_planar_faces(part)
  if not z0_faces:
    return PartStampResult(
        part_id=part_id,
        part=part,
        applied=False,
        font_size_mm=0.0,
        depth_mm=0.0,
        center_xy_mm=None,
        angle_deg=0.0,
        footprint_bbox_xy=None,
        reason="no_z0_face",
    )

  face_classifier = BRepClass_FaceClassifier()
  solid_classifier = BRepClass3d_SolidClassifier(solids[0].wrapped)
  candidates = _sample_interior_candidates(z0_faces, face_classifier)
  if not candidates:
    return PartStampResult(
        part_id=part_id,
        part=part,
        applied=False,
        font_size_mm=0.0,
        depth_mm=0.0,
        center_xy_mm=None,
        angle_deg=0.0,
        footprint_bbox_xy=None,
        reason="too_narrow",
    )

  orig_vol = float(part.volume)
  backing_z = float(depth_mm) + float(min_backing_mm)

  for font_size in font_sizes_mm:
    text_pts, half_min = _sample_text_wire_points(part_id, float(font_size))
    for edge_dist, cx, cy, face in candidates:
      if edge_dist < half_min + 0.15:
        continue
      for angle_deg in angles_deg:
        rad = math.radians(float(angle_deg))
        ca, sa = math.cos(rad), math.sin(rad)
        # Plane z_dir=(0,0,-1) maps local (lx, ly) -> (cx + lx*ca + ly*sa, cy + lx*sa - ly*ca)
        world_pts = [(cx + lx * ca + ly * sa, cy + lx * sa - ly * ca) for lx, ly in text_pts]
        if not _all_points_in_face_and_solid(
            face, face_classifier, solid_classifier, world_pts, backing_z
        ):
          continue

        stamp_plane = Plane(
            origin=(cx, cy, -CUT_OVERSHOOT_MM),
            x_dir=(ca, sa, 0.0),
            z_dir=(0.0, 0.0, -1.0),
        )
        with BuildPart() as cutter_builder:
          with BuildSketch(stamp_plane):
            Text(
                part_id,
                font_size=float(font_size),
                font_style=FontStyle.BOLD,
                align=(Align.CENTER, Align.CENTER),
            )
          extrude(amount=-(float(depth_mm) + CUT_OVERSHOOT_MM))

        cut_result = part.cut(cutter_builder.part)
        res_solids = list(cut_result.solids())
        if (
            len(res_solids) == 1
            and cut_result.is_valid
            and float(cut_result.volume) < orig_vol - MIN_STAMP_VOLUME_REMOVED_MM3
            and float(cut_result.bounding_box().min.Z) >= -1.0e-4
        ):
          out_part = _preserve_part_metadata(part, Part(children=[Solid(res_solids[0].wrapped)]))
          cbb = cutter_builder.part.bounding_box()
          pad = 0.05
          footprint = (
              float(cbb.min.X) - pad,
              float(cbb.max.X) + pad,
              float(cbb.min.Y) - pad,
              float(cbb.max.Y) + pad,
          )
          return PartStampResult(
              part_id=part_id,
              part=out_part,
              applied=True,
              font_size_mm=float(font_size),
              depth_mm=float(depth_mm),
              center_xy_mm=(cx, cy),
              angle_deg=float(angle_deg),
              footprint_bbox_xy=footprint,
              reason="ok",
          )

  return PartStampResult(
      part_id=part_id,
      part=part,
      applied=False,
      font_size_mm=0.0,
      depth_mm=0.0,
      center_xy_mm=None,
      angle_deg=0.0,
      footprint_bbox_xy=None,
      reason="no_fit",
  )
