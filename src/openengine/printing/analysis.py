"""Binary STL export, watertightness verification, and FDM printability analysis."""

from dataclasses import dataclass
import math
from pathlib import Path
import struct
import tempfile
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

from build123d import Part, export_stl
import numpy as np

from openengine.printing.materials import DEFAULT_FILAMENT_NAME
from openengine.printing.orientation import (
    DEFAULT_MAX_OVERHANG_DEG,
    DEFAULT_PRINT_VOLUME_MM,
    VOLUME_FIT_EPS_MM,
    apply_shrinkage_compensation,
    compute_mesh_print_metrics,
    orient_part_for_printing,
)

if TYPE_CHECKING:
  from openengine.printing.tolerances import PrintKitConfig

STL_HEADER_BYTES: int = 80
STL_COUNT_BYTES: int = 4
STL_PREFIX_BYTES: int = STL_HEADER_BYTES + STL_COUNT_BYTES
STL_TRIANGLE_BYTES: int = 50
MM3_PER_CM3: float = 1000.0
SECONDS_PER_MINUTE: float = 60.0
PCT_DIVISOR: float = 100.0
HALF_FACTOR: float = 0.5
THIRD_FACTOR: float = 1.0 / 3.0
TET_VOLUME_DIVISOR: float = 6.0
HORIZ_NORMAL_Z_THRESHOLD: float = 0.7071067811865475

DEFAULT_LINEAR_DEFLECTION_MM: float = 0.005
DEFAULT_ANGULAR_DEFLECTION_RAD: float = 0.03
DEFAULT_DENSITY_G_CM3: float = 1.27
DEFAULT_INFILL_PCT: float = 20.0
DEFAULT_WALL_LOOPS: int = 3
DEFAULT_TOP_BOTTOM_LAYERS: int = 4
DEFAULT_NOZZLE_DIAM_MM: float = 0.4
DEFAULT_LAYER_HEIGHT_MM: float = 0.2
DEFAULT_VOLUMETRIC_FLOW_MM3_S: float = 8.0
DEFAULT_SUPPORT_MASS_OVERHEAD_PCT: float = 15.0
DEFAULT_BRIM_WIDTH_MM: float = 5.0
BUILDPLATE_SUPPORT_OVERHEAD_FRAC: float = 0.5

MIN_OVERHANG_AREA_MM2: float = 2.0
MIN_OVERHANG_PCT: float = 0.5
OCCLUDED_SUPPORT_FRAC_THRESHOLD: float = 0.15
MAX_BUILDPLATE_ONLY_OVERHANG_PCT: float = 35.0
MAX_OCCLUSION_SAMPLES: int = 400
RAY_BELOW_MIN_Z_MM: float = 0.25
RAY_SELF_CLEARANCE_Z_MM: float = 0.30
BARYCENTRIC_DET_EPS: float = 1.0e-12
MIN_TRI_TWICE_AREA_MM2: float = 1.0e-12

SLENDER_HEIGHT_BASE_RATIO: float = 2.5
LOW_CONTACT_AREA_BRIM_MM2: float = 100.0
LOW_CONTACT_MIN_HEIGHT_MM: float = 15.0
SPARSE_CONTACT_FOOTPRINT_FRAC: float = 0.10
SPARSE_CONTACT_MIN_HEIGHT_MM: float = 20.0
MIN_BASE_DIM_MM: float = 0.1

MIN_FLOW_CM3_MIN: float = 0.03
LAYER_OVERHEAD_MIN: float = 0.04
PRINT_SETUP_OVERHEAD_MIN: float = 1.0
BUILDPLATE_SUPPORT_TIME_MULT: float = 1.08
TREE_SUPPORT_TIME_MULT: float = 1.12

BINARY_STL_DTYPE: np.dtype = np.dtype([
    ("normal", "<f4", (3,)),
    ("v0", "<f4", (3,)),
    ("v1", "<f4", (3,)),
    ("v2", "<f4", (3,)),
    ("attr", "<u2"),
])


@dataclass
class PartPrintReport:
  """Printability, STL mesh, mass, and print-time report for a single printable Part."""

  part_name: str
  stl_path: Path
  quantity: int
  oriented_dims_mm: Tuple[float, float, float]
  fits_print_volume: bool
  contact_area_mm2: float
  overhang_area_mm2: float
  overhang_pct: float
  support_recommendation: str
  brim_recommended: bool
  volume_cm3: float
  estimated_mass_g: float
  estimated_print_time_min: float
  triangle_count: int
  watertight: bool
  warnings: List[str]
  filament_type: str = DEFAULT_FILAMENT_NAME
  part_id: Optional[str] = None
  stamped: bool = False


def _read_binary_stl_arrays(
    stl_path: Path,
) -> Tuple[int, bool, np.ndarray, np.ndarray, np.ndarray, float]:
  """Parse binary STL, check closed-manifold watertightness, and return triangle arrays + signed volume."""
  data = stl_path.read_bytes()
  if len(data) < STL_PREFIX_BYTES:
    empty = np.zeros((0, 3), dtype=np.float64)
    return 0, False, empty, empty, empty, 0.0

  tri_count = int(struct.unpack("<I", data[STL_HEADER_BYTES:STL_PREFIX_BYTES])[0])
  expected_size = STL_PREFIX_BYTES + (STL_TRIANGLE_BYTES * tri_count)
  if tri_count <= 0 or len(data) != expected_size:
    empty = np.zeros((0, 3), dtype=np.float64)
    return tri_count, False, empty, empty, empty, 0.0

  records = np.frombuffer(data, dtype=BINARY_STL_DTYPE, offset=STL_PREFIX_BYTES, count=tri_count)
  v0_f32 = records["v0"].copy()
  v1_f32 = records["v1"].copy()
  v2_f32 = records["v2"].copy()

  v0 = v0_f32.astype(np.float64)
  v1 = v1_f32.astype(np.float64)
  v2 = v2_f32.astype(np.float64)
  if not (np.all(np.isfinite(v0)) and np.all(np.isfinite(v1)) and np.all(np.isfinite(v2))):
    return tri_count, False, v0, v1, v2, 0.0

  cross = np.cross(v1 - v0, v2 - v0)
  signed_vol_mm3 = float(np.sum(np.einsum("ij,ij->i", v0, cross))) / TET_VOLUME_DIVISOR

  # Canonicalize -0.0 to +0.0 so identical float32 coordinates share identical byte keys.
  v0_f32[v0_f32 == 0.0] = 0.0
  v1_f32[v1_f32 == 0.0] = 0.0
  v2_f32[v2_f32 == 0.0] = 0.0

  edge_a = np.concatenate((v0_f32, v1_f32, v2_f32), axis=0)
  edge_b = np.concatenate((v1_f32, v2_f32, v0_f32), axis=0)
  non_degenerate = np.any(edge_a != edge_b, axis=1)
  edge_a = edge_a[non_degenerate]
  edge_b = edge_b[non_degenerate]

  swap = (
      (edge_a[:, 0] > edge_b[:, 0])
      | (
          (edge_a[:, 0] == edge_b[:, 0])
          & (
              (edge_a[:, 1] > edge_b[:, 1])
              | ((edge_a[:, 1] == edge_b[:, 1]) & (edge_a[:, 2] > edge_b[:, 2]))
          )
      )
  )
  e_min = np.where(swap[:, None], edge_b, edge_a)
  e_max = np.where(swap[:, None], edge_a, edge_b)
  edge_keys = np.ascontiguousarray(np.concatenate((e_min, e_max), axis=1)).view("V24").ravel()
  _, counts = np.unique(edge_keys, return_counts=True)

  watertight = (counts.size > 0) and bool(np.all(counts >= 2)) and (signed_vol_mm3 > 0.0)
  return tri_count, watertight, v0, v1, v2, signed_vol_mm3


def export_part_stl(
    part: Part,
    stl_path: Path,
    linear_deflection: float = DEFAULT_LINEAR_DEFLECTION_MM,
    angular_deflection: float = DEFAULT_ANGULAR_DEFLECTION_RAD,
) -> Tuple[Path, int, bool]:
  """Export a build123d Part to binary STL (mm) and verify triangle count & watertightness."""
  target_path = Path(stl_path)
  target_path.parent.mkdir(parents=True, exist_ok=True)
  exported = export_stl(
      part,
      str(target_path),
      tolerance=linear_deflection,
      angular_tolerance=angular_deflection,
      ascii_format=False,
  )
  if not exported or not target_path.is_file():
    return target_path, 0, False

  tri_count, watertight, _, _, _, _ = _read_binary_stl_arrays(target_path)
  return target_path, tri_count, watertight


def _occluded_overhang_fraction(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    max_overhang_deg: float,
) -> float:
  """Estimate fraction of overhanging area blocked below by lower part geometry."""
  cross = np.cross(v1 - v0, v2 - v0)
  twice_area = np.linalg.norm(cross, axis=1)
  valid = twice_area > MIN_TRI_TWICE_AREA_MM2
  if not np.any(valid):
    return 0.0

  v0_v = v0[valid]
  v1_v = v1[valid]
  v2_v = v2[valid]
  areas = HALF_FACTOR * twice_area[valid]
  nz = cross[valid, 2] / twice_area[valid]

  min_z = float(min(np.min(v0_v[:, 2]), np.min(v1_v[:, 2]), np.min(v2_v[:, 2])))
  z_max = np.maximum(np.maximum(v0_v[:, 2], v1_v[:, 2]), v2_v[:, 2]) - min_z
  z_cen = THIRD_FACTOR * (v0_v[:, 2] + v1_v[:, 2] + v2_v[:, 2]) - min_z

  clamped_deg = max(0.0, min(89.99, float(max_overhang_deg)))
  overhang_nz_limit = -math.sin(math.radians(clamped_deg)) - 1.0e-3
  oh_mask = (z_max > 0.2) & (nz < overhang_nz_limit)
  oh_indices = np.where(oh_mask)[0]
  if oh_indices.size == 0:
    return 0.0

  if oh_indices.size > MAX_OCCLUSION_SAMPLES:
    top_order = np.argsort(-areas[oh_indices])[:MAX_OCCLUSION_SAMPLES]
    oh_indices = oh_indices[top_order]

  tri_xmin = np.minimum(np.minimum(v0_v[:, 0], v1_v[:, 0]), v2_v[:, 0])
  tri_xmax = np.maximum(np.maximum(v0_v[:, 0], v1_v[:, 0]), v2_v[:, 0])
  tri_ymin = np.minimum(np.minimum(v0_v[:, 1], v1_v[:, 1]), v2_v[:, 1])
  tri_ymax = np.maximum(np.maximum(v0_v[:, 1], v1_v[:, 1]), v2_v[:, 1])

  blocker_mask = z_cen > RAY_BELOW_MIN_Z_MM
  blocked_area = 0.0
  sampled_area = float(np.sum(areas[oh_indices]))

  for idx in oh_indices:
    cx = THIRD_FACTOR * (v0_v[idx, 0] + v1_v[idx, 0] + v2_v[idx, 0])
    cy = THIRD_FACTOR * (v0_v[idx, 1] + v1_v[idx, 1] + v2_v[idx, 1])
    cz = z_cen[idx]
    cand = (
        blocker_mask
        & (z_cen < cz - RAY_SELF_CLEARANCE_Z_MM)
        & (tri_xmin <= cx)
        & (cx <= tri_xmax)
        & (tri_ymin <= cy)
        & (cy <= tri_ymax)
    )
    if not np.any(cand):
      continue

    ax, ay = v0_v[cand, 0], v0_v[cand, 1]
    bx, by = v1_v[cand, 0], v1_v[cand, 1]
    cx_tri, cy_tri = v2_v[cand, 0], v2_v[cand, 1]
    vec0_x, vec0_y = cx_tri - ax, cy_tri - ay
    vec1_x, vec1_y = bx - ax, by - ay
    vec2_x, vec2_y = cx - ax, cy - ay

    dot00 = (vec0_x * vec0_x) + (vec0_y * vec0_y)
    dot01 = (vec0_x * vec1_x) + (vec0_y * vec1_y)
    dot02 = (vec0_x * vec2_x) + (vec0_y * vec2_y)
    dot11 = (vec1_x * vec1_x) + (vec1_y * vec1_y)
    dot12 = (vec1_x * vec2_x) + (vec1_y * vec2_y)
    denom = (dot00 * dot11) - (dot01 * dot01)
    valid_tri = np.abs(denom) > BARYCENTRIC_DET_EPS
    if not np.any(valid_tri):
      continue

    u = np.zeros_like(denom)
    v = np.zeros_like(denom)
    u[valid_tri] = ((dot11[valid_tri] * dot02[valid_tri]) - (dot01[valid_tri] * dot12[valid_tri])) / denom[valid_tri]
    v[valid_tri] = ((dot00[valid_tri] * dot12[valid_tri]) - (dot01[valid_tri] * dot02[valid_tri])) / denom[valid_tri]
    if np.any(valid_tri & (u >= 0.0) & (v >= 0.0) & ((u + v) <= 1.0)):
      blocked_area += float(areas[idx])

  return blocked_area / max(sampled_area, 1.0e-12)


def _recommend_supports(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    overhang_area_mm2: float,
    overhang_pct: float,
    max_overhang_deg: float,
) -> str:
  """Select support strategy: 'none', 'buildplate_only', or 'tree_supports'."""
  if overhang_area_mm2 <= MIN_OVERHANG_AREA_MM2 and overhang_pct <= MIN_OVERHANG_PCT:
    return "none"
  occluded_frac = _occluded_overhang_fraction(v0, v1, v2, max_overhang_deg=max_overhang_deg)
  if occluded_frac > OCCLUDED_SUPPORT_FRAC_THRESHOLD or overhang_pct > MAX_BUILDPLATE_ONLY_OVERHANG_PCT:
    return "tree_supports"
  return "buildplate_only"


def _recommend_brim(
    dims_xyz: Tuple[float, float, float],
    contact_area_mm2: float,
) -> bool:
  """Return True when slender aspect ratio or small bed contact warrants a brim."""
  dx, dy, dz = dims_xyz
  min_base = max(min(dx, dy), MIN_BASE_DIM_MM)
  eq_contact_width = math.sqrt(max(contact_area_mm2, 0.0)) if contact_area_mm2 > 0.0 else min_base
  effective_base = max(min(min_base, eq_contact_width), MIN_BASE_DIM_MM)

  if (dz / effective_base) > SLENDER_HEIGHT_BASE_RATIO:
    return True
  if contact_area_mm2 < LOW_CONTACT_AREA_BRIM_MM2 and dz > LOW_CONTACT_MIN_HEIGHT_MM:
    return True
  footprint = max(dx * dy, MIN_BASE_DIM_MM)
  if (contact_area_mm2 < SPARSE_CONTACT_FOOTPRINT_FRAC * footprint) and dz > SPARSE_CONTACT_MIN_HEIGHT_MM:
    return True
  return False


def _split_horizontal_and_side_area_mm2(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> Tuple[float, float]:
  """Partition mesh surface area into horizontal (top/bottom) and vertical/sloped wall areas."""
  if v0.size == 0:
    return 0.0, 0.0
  cross = np.cross(v1 - v0, v2 - v0)
  twice_area = np.linalg.norm(cross, axis=1)
  valid = twice_area > MIN_TRI_TWICE_AREA_MM2
  if not np.any(valid):
    return 0.0, 0.0
  areas = HALF_FACTOR * twice_area[valid]
  abs_nz = np.abs(cross[valid, 2] / twice_area[valid])
  horiz_mask = abs_nz >= HORIZ_NORMAL_Z_THRESHOLD
  horiz_area = float(np.sum(areas[horiz_mask]))
  side_area = float(np.sum(areas[~horiz_mask]))
  return horiz_area, side_area


def _resolve_process_settings(
    cfg: Optional["PrintKitConfig"],
    max_overhang_deg: Optional[float],
    print_volume_mm: Optional[Tuple[float, float, float]],
    density_g_cm3: Optional[float],
    infill_pct: Optional[float],
    wall_loops: Optional[int],
    top_bottom_layers: Optional[int],
    nozzle_diameter_mm: Optional[float],
    layer_height_mm: Optional[float],
    volumetric_flow_mm3_s: Optional[float],
    support_mass_overhead_pct: Optional[float],
    brim_width_mm: Optional[float],
) -> Tuple[float, Tuple[float, float, float], float, float, int, int, float, float, float, float, float]:
  """Resolve filament and printer parameters from optional PrintKitConfig and overrides."""
  resolved_oh = DEFAULT_MAX_OVERHANG_DEG
  resolved_vol = DEFAULT_PRINT_VOLUME_MM
  resolved_density = DEFAULT_DENSITY_G_CM3
  resolved_infill = DEFAULT_INFILL_PCT
  resolved_walls = DEFAULT_WALL_LOOPS
  resolved_tb_layers = DEFAULT_TOP_BOTTOM_LAYERS
  resolved_nozzle = DEFAULT_NOZZLE_DIAM_MM
  resolved_layer = DEFAULT_LAYER_HEIGHT_MM
  resolved_flow = DEFAULT_VOLUMETRIC_FLOW_MM3_S
  resolved_sup_pct = DEFAULT_SUPPORT_MASS_OVERHEAD_PCT
  resolved_brim_w = DEFAULT_BRIM_WIDTH_MM

  if cfg is not None:
    from openengine.printing.materials import get_filament_profile

    profile = get_filament_profile(cfg.filament)
    resolved_oh = float(profile.max_overhang_deg)
    resolved_density = float(profile.density_g_cm3)
    resolved_vol = tuple(float(v) for v in cfg.print_volume_mm)  # type: ignore[assignment]
    resolved_infill = float(cfg.infill_pct)
    resolved_walls = int(cfg.wall_loops)
    resolved_tb_layers = int(cfg.top_bottom_layers)
    resolved_nozzle = float(cfg.nozzle_diameter_mm)
    resolved_layer = float(cfg.layer_height_mm)
    resolved_flow = float(cfg.volumetric_flow_mm3_s)
    resolved_sup_pct = float(cfg.support_mass_overhead_pct)
    resolved_brim_w = float(cfg.brim_width_mm)

  return (
      float(max_overhang_deg) if max_overhang_deg is not None else resolved_oh,
      tuple(float(v) for v in print_volume_mm) if print_volume_mm is not None else resolved_vol,  # type: ignore[return-value]
      float(density_g_cm3) if density_g_cm3 is not None else resolved_density,
      float(infill_pct) if infill_pct is not None else resolved_infill,
      int(wall_loops) if wall_loops is not None else resolved_walls,
      int(top_bottom_layers) if top_bottom_layers is not None else resolved_tb_layers,
      float(nozzle_diameter_mm) if nozzle_diameter_mm is not None else resolved_nozzle,
      float(layer_height_mm) if layer_height_mm is not None else resolved_layer,
      float(volumetric_flow_mm3_s) if volumetric_flow_mm3_s is not None else resolved_flow,
      float(support_mass_overhead_pct) if support_mass_overhead_pct is not None else resolved_sup_pct,
      float(brim_width_mm) if brim_width_mm is not None else resolved_brim_w,
  )


def analyze_part_printability(
    part: Part,
    part_name: str,
    stl_path: Optional[Union[Path, str]] = None,
    cfg: Optional["PrintKitConfig"] = None,
    quantity: int = 1,
    *,
    max_overhang_deg: Optional[float] = None,
    print_volume_mm: Optional[Tuple[float, float, float]] = None,
    density_g_cm3: Optional[float] = None,
    infill_pct: Optional[float] = None,
    wall_loops: Optional[int] = None,
    top_bottom_layers: Optional[int] = None,
    nozzle_diameter_mm: Optional[float] = None,
    layer_height_mm: Optional[float] = None,
    volumetric_flow_mm3_s: Optional[float] = None,
    support_mass_overhead_pct: Optional[float] = None,
    brim_width_mm: Optional[float] = None,
    linear_deflection: Optional[float] = None,
    angular_deflection: Optional[float] = None,
    orient_first: bool = False,
    preferred_rotation_xyz_deg: Optional[Tuple[float, float, float]] = None,
    compensate_shrinkage: bool = False,
    filament_type: Optional[str] = None,
    part_id: Optional[str] = None,
    stamped: bool = False,
    ignore_z0_pocket: Optional[Tuple[float, float, float, float, float]] = None,
) -> PartPrintReport:
  """Export a Part to binary STL and evaluate printability, supports, mass, and print time."""
  resolved_filament_type = (
      str(filament_type)
      if filament_type is not None
      else (cfg.filament_profile.name if cfg is not None else DEFAULT_FILAMENT_NAME)
  )
  (
      eff_oh_deg,
      eff_vol_mm,
      eff_density,
      eff_infill_pct,
      eff_wall_loops,
      eff_tb_layers,
      eff_nozzle_mm,
      eff_layer_mm,
      eff_flow_mm3_s,
      eff_sup_overhead_pct,
      eff_brim_width_mm,
  ) = _resolve_process_settings(
      cfg=cfg,
      max_overhang_deg=max_overhang_deg,
      print_volume_mm=print_volume_mm,
      density_g_cm3=density_g_cm3,
      infill_pct=infill_pct,
      wall_loops=wall_loops,
      top_bottom_layers=top_bottom_layers,
      nozzle_diameter_mm=nozzle_diameter_mm,
      layer_height_mm=layer_height_mm,
      volumetric_flow_mm3_s=volumetric_flow_mm3_s,
      support_mass_overhead_pct=support_mass_overhead_pct,
      brim_width_mm=brim_width_mm,
  )

  if linear_deflection is None or angular_deflection is None:
    cfg_lin, cfg_ang = (
        cfg.mesh_deflections
        if cfg is not None
        else (DEFAULT_LINEAR_DEFLECTION_MM, DEFAULT_ANGULAR_DEFLECTION_RAD)
    )
    eff_lin_deflection = float(linear_deflection) if linear_deflection is not None else cfg_lin
    eff_ang_deflection = float(angular_deflection) if angular_deflection is not None else cfg_ang
  else:
    eff_lin_deflection = float(linear_deflection)
    eff_ang_deflection = float(angular_deflection)

  target_part = part
  if orient_first:
    target_part = orient_part_for_printing(
        part=part,
        part_name=part_name,
        max_overhang_deg=eff_oh_deg,
        print_volume_mm=eff_vol_mm,
        preferred_rotation_xyz_deg=preferred_rotation_xyz_deg,
    ).oriented_part

  nominal_brep_vol_mm3 = float(target_part.volume)
  if compensate_shrinkage and cfg is not None:
    from openengine.printing.tolerances import shrinkage_compensation_xyz

    target_part = apply_shrinkage_compensation(
        target_part,
        shrinkage_compensation_xyz(cfg.filament_profile),
    )

  if stl_path is None:
    with tempfile.TemporaryDirectory() as tmp_dir:
      tmp_stl = Path(tmp_dir) / f"{part_name}.stl"
      _, tri_count, watertight = export_part_stl(
          target_part,
          tmp_stl,
          linear_deflection=eff_lin_deflection,
          angular_deflection=eff_ang_deflection,
      )
      _, _, v0, v1, v2, signed_vol_mm3 = _read_binary_stl_arrays(tmp_stl)
    report_stl_path = Path(f"{part_name}.stl")
  else:
    report_stl_path, tri_count, watertight = export_part_stl(
        target_part,
        Path(stl_path),
        linear_deflection=eff_lin_deflection,
        angular_deflection=eff_ang_deflection,
    )
    _, _, v0, v1, v2, signed_vol_mm3 = _read_binary_stl_arrays(report_stl_path)

  bbox = target_part.bounding_box()
  oriented_dims_mm = (float(bbox.size.X), float(bbox.size.Y), float(bbox.size.Z))
  fits_print_volume = (
      oriented_dims_mm[0] <= eff_vol_mm[0] + VOLUME_FIT_EPS_MM
      and oriented_dims_mm[1] <= eff_vol_mm[1] + VOLUME_FIT_EPS_MM
      and oriented_dims_mm[2] <= eff_vol_mm[2] + VOLUME_FIT_EPS_MM
  )

  metrics = compute_mesh_print_metrics(
      v0,
      v1,
      v2,
      max_overhang_deg=eff_oh_deg,
      ignore_z0_pocket=ignore_z0_pocket,
  )
  support_rec = _recommend_supports(
      v0=v0,
      v1=v1,
      v2=v2,
      overhang_area_mm2=metrics.overhang_area_mm2,
      overhang_pct=metrics.overhang_pct,
      max_overhang_deg=eff_oh_deg,
  )
  brim_rec = _recommend_brim(oriented_dims_mm, metrics.contact_area_mm2)

  vol_cm3 = (nominal_brep_vol_mm3 if nominal_brep_vol_mm3 > 0.0 else max(0.0, signed_vol_mm3)) / MM3_PER_CM3

  horiz_area_mm2, side_area_mm2 = _split_horizontal_and_side_area_mm2(v0, v1, v2)
  wall_thickness_mm = max(eff_wall_loops, 1) * max(eff_nozzle_mm, 0.1)
  tb_thickness_mm = max(eff_tb_layers, 1) * max(eff_layer_mm, 0.04)
  shell_vol_cm3 = min(
      vol_cm3,
      ((side_area_mm2 * wall_thickness_mm) + (horiz_area_mm2 * tb_thickness_mm)) / MM3_PER_CM3,
  )
  core_vol_cm3 = max(0.0, vol_cm3 - shell_vol_cm3)
  infill_frac = max(0.0, min(1.0, eff_infill_pct / PCT_DIVISOR))
  part_filament_cm3 = shell_vol_cm3 + (core_vol_cm3 * infill_frac)

  if support_rec == "tree_supports":
    support_vol_cm3 = part_filament_cm3 * (eff_sup_overhead_pct / PCT_DIVISOR)
  elif support_rec == "buildplate_only":
    support_vol_cm3 = part_filament_cm3 * (
        BUILDPLATE_SUPPORT_OVERHEAD_FRAC * eff_sup_overhead_pct / PCT_DIVISOR
    )
  else:
    support_vol_cm3 = 0.0

  if brim_rec and eff_brim_width_mm > 0.0:
    dx_mm, dy_mm, _ = oriented_dims_mm
    brim_perim_mm = min(
        2.0 * (dx_mm + dy_mm),
        4.0 * math.sqrt(max(metrics.contact_area_mm2, 0.25 * dx_mm * dy_mm)),
    )
    brim_vol_cm3 = (brim_perim_mm * eff_brim_width_mm * max(eff_layer_mm, 0.04)) / MM3_PER_CM3
  else:
    brim_vol_cm3 = 0.0

  effective_filament_cm3 = part_filament_cm3 + support_vol_cm3 + brim_vol_cm3
  estimated_mass_g = effective_filament_cm3 * eff_density

  eff_flow_cm3_min = max(
      MIN_FLOW_CM3_MIN,
      (eff_flow_mm3_s * SECONDS_PER_MINUTE) / MM3_PER_CM3,
  )
  num_layers = oriented_dims_mm[2] / max(eff_layer_mm, 0.05)
  base_time_min = (
      PRINT_SETUP_OVERHEAD_MIN
      + (effective_filament_cm3 / eff_flow_cm3_min)
      + (num_layers * LAYER_OVERHEAD_MIN)
  )
  if support_rec == "tree_supports":
    base_time_min *= TREE_SUPPORT_TIME_MULT
  elif support_rec == "buildplate_only":
    base_time_min *= BUILDPLATE_SUPPORT_TIME_MULT

  warnings_list: List[str] = []
  if tri_count == 0:
    warnings_list.append("STL export produced zero triangles")
  if not watertight:
    warnings_list.append("STL mesh is not closed-manifold watertight")
  if not fits_print_volume:
    warnings_list.append(
        f"Oriented dimensions ({oriented_dims_mm[0]:.1f}x{oriented_dims_mm[1]:.1f}x{oriented_dims_mm[2]:.1f} mm) "
        f"exceed print volume ({eff_vol_mm[0]:.1f}x{eff_vol_mm[1]:.1f}x{eff_vol_mm[2]:.1f} mm)"
    )
  if brim_rec:
    warnings_list.append(
        f"Slender height-to-base ratio or low contact area ({metrics.contact_area_mm2:.1f} mm^2); brim recommended"
    )
  if support_rec == "tree_supports":
    warnings_list.append(
        f"Occluded/extensive overhangs ({metrics.overhang_area_mm2:.1f} mm^2, {metrics.overhang_pct:.1f}%) "
        f"above {eff_oh_deg:.1f} deg require tree supports"
    )
  elif support_rec == "buildplate_only":
    warnings_list.append(
        f"Overhangs ({metrics.overhang_area_mm2:.1f} mm^2, {metrics.overhang_pct:.1f}%) "
        f"above {eff_oh_deg:.1f} deg need buildplate-only supports"
    )

  return PartPrintReport(
      part_name=part_name,
      stl_path=report_stl_path,
      quantity=int(quantity),
      oriented_dims_mm=oriented_dims_mm,
      fits_print_volume=fits_print_volume,
      contact_area_mm2=metrics.contact_area_mm2,
      overhang_area_mm2=metrics.overhang_area_mm2,
      overhang_pct=metrics.overhang_pct,
      support_recommendation=support_rec,
      brim_recommended=brim_rec,
      volume_cm3=vol_cm3,
      estimated_mass_g=estimated_mass_g,
      estimated_print_time_min=base_time_min,
      triangle_count=tri_count,
      watertight=watertight,
      warnings=warnings_list,
      filament_type=resolved_filament_type,
      part_id=part_id,
      stamped=bool(stamped),
  )
