"""IKEA-style monochrome CAD line-art PDF assembly manual generator for OpenEngine print kits.

Models the build as an explicit, validated assembly state machine across ``main`` and
boxed bench sub-assemblies (``sub_head`` = ``A``, ``sub_cam`` = ``B``) so no installed
part ever disappears between pages and every physical insertion trajectory is honored.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from build123d import Part
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import matplotlib.pyplot as plt
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepLib import BRepLib
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

from openengine.printing.stamping import (
    CANONICAL_PART_IDS,
    CANONICAL_PART_ORDER,
    get_part_id,
    resolve_bom_part_key,
)
from openengine.printing.tolerances import KitPart, PrintKitConfig

PAGE_WIDTH_IN: float = 11.0
PAGE_HEIGHT_IN: float = 8.5
DEFAULT_HLR_DEFLECTION_MM: float = 0.08
COVER_HLR_DEFLECTION_MM: float = 0.12
INVENTORY_PER_PAGE: int = 18
INVENTORY_COLS: int = 6
INVENTORY_ROWS: int = 3

ACTIVE_LW: float = 1.35
COVER_LW: float = 0.80
CONTEXT_LW: float = 0.55
CONTEXT_COLOR: str = "#7A7A7A"
DASH_LW: float = 0.85
ARROW_LW: float = 1.65

SUBASSEMBLY_BADGES: dict[str, str] = {
    "sub_head": "A",
    "sub_cam": "B",
}


@dataclass(frozen=True, slots=True)
class _CalloutSpec:
  """Callout badge pointing to a 3D anchor in the current step's exploded frame."""

  label: str
  anchor_3d_unscaled: tuple[float, float, float]
  badge_offset_frac: tuple[float, float]
  qty: int = 1
  is_subasm_badge: bool = False


@dataclass(frozen=True, slots=True)
class _MotionCue:
  """Dashed guide line, bold assembly arrow, and optional snap-click glyph."""

  from_3d_unscaled: tuple[float, float, float]
  to_3d_unscaled: tuple[float, float, float]
  snap_click: bool = False
  draw_arrow: bool = True
  draw_dash: bool = True


@dataclass(frozen=True, slots=True)
class _AddedPartSpec:
  """One brand-new assembly instance introduced (optionally exploded) in a step."""

  asm_key: str
  offset_unscaled: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class _MergedSubAsmSpec:
  """A previously completed bench sub-assembly merged rigidly into the target assembly."""

  subasm_name: str
  offset_unscaled: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class _ManualStepSpec:
  """Declarative state-transition specification for one pictorial IKEA-style step page."""

  step_num: int
  target_asm: str
  view_dir: tuple[float, float, float]
  add_parts: tuple[_AddedPartSpec, ...] = ()
  merge_subasms: tuple[_MergedSubAsmSpec, ...] = ()
  cues: tuple[_MotionCue, ...] = ()
  callouts: tuple[_CalloutSpec, ...] = ()
  inset_badge: Optional[str] = None
  inset_draw_mode: Optional[str] = None
  inset_rect: tuple[float, float, float, float] = (0.74, 0.71, 0.21, 0.22)
  extra_rotation_cue: Optional[tuple[float, float, float]] = None


@dataclass(frozen=True, slots=True)
class ResolvedManualStep:
  """Evaluated state-machine snapshot for a single manual step page."""

  spec: _ManualStepSpec
  context_keys: tuple[str, ...]
  active_placements: tuple[tuple[str, tuple[float, float, float]], ...]
  after_keys: tuple[str, ...]
  parts_tray_items: tuple[tuple[str, str, int], ...]
  merged_badges: tuple[str, ...]


def _camera_basis(view_dir: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Compute orthonormal ``(x_ax, y_ax, z_ax)`` matching OCCT ``HLRAlgo_Projector``."""
  vec = np.asarray(view_dir, dtype=np.float64)
  norm = float(np.linalg.norm(vec))
  if norm < 1.0e-9:
    vec = np.array([1.0, -1.0, 0.7], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
  z_ax = vec / norm

  up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  x_raw = np.cross(up, z_ax)
  if float(np.linalg.norm(x_raw)) < 1.0e-6:
    x_raw = np.array([1.0, 0.0, 0.0], dtype=np.float64)
  x_ax = x_raw / float(np.linalg.norm(x_raw))
  y_ax = np.cross(z_ax, x_ax)
  return x_ax, y_ax, z_ax


def _project_pt(pt3: Sequence[float], x_ax: np.ndarray, y_ax: np.ndarray) -> tuple[float, float]:
  """Project a 3D world point onto the 2D HLR camera plane."""
  arr = np.asarray(pt3, dtype=np.float64)
  return float(np.dot(arr, x_ax)), float(np.dot(arr, y_ax))


def _compound_to_polylines(comp: object, deflection: float) -> list[list[tuple[float, float]]]:
  """Discretize visible HLR edges from one OCCT TopoDS_Shape into 2D polylines."""
  if comp is None or comp.IsNull():
    return []
  BRepLib.BuildCurves3d_s(comp)
  lines: list[list[tuple[float, float]]] = []
  exp = TopExp_Explorer(comp, TopAbs_EDGE)
  while exp.More():
    edge = TopoDS.Edge(exp.Current())
    disc = GCPnts_QuasiUniformDeflection(BRepAdaptor_Curve(edge), float(deflection))
    if disc.IsDone() and disc.NbPoints() >= 2:
      pts = [
          (float(disc.Value(i).X()), float(disc.Value(i).Y()))
          for i in range(1, disc.NbPoints() + 1)
      ]
      lines.append(pts)
    exp.Next()
  return lines


def _extract_hlr_polylines(
    shapes: Sequence[Part],
    view_dir: tuple[float, float, float],
    deflection: float = DEFAULT_HLR_DEFLECTION_MM,
) -> tuple[list[list[tuple[float, float]]], np.ndarray, np.ndarray]:
  """Run OCCT ``HLRBRep_Algo`` hidden-line removal on ``shapes`` and return 2D polylines."""
  x_ax, y_ax, z_ax = _camera_basis(view_dir)
  ax = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(*z_ax), gp_Dir(*x_ax))
  projector = HLRAlgo_Projector(ax)

  hlr = HLRBRep_Algo()
  for shape in shapes:
    hlr.Add(shape.wrapped)
  hlr.Projector(projector)
  hlr.Update()
  hlr.Hide()

  hlr_shapes = HLRBRep_HLRToShape(hlr)
  polylines = _compound_to_polylines(hlr_shapes.VCompound(), deflection)
  polylines.extend(_compound_to_polylines(hlr_shapes.OutLineVCompound(), deflection))
  return polylines, x_ax, y_ax


def _extract_hlr_layered_polylines(
    context_shapes: Sequence[Part],
    active_shapes: Sequence[Part],
    view_dir: tuple[float, float, float],
    deflection: float = DEFAULT_HLR_DEFLECTION_MM,
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]], np.ndarray, np.ndarray]:
  """Run single-pass OCCT HLR with full inter-part occlusion, split into context vs active edges."""
  x_ax, y_ax, z_ax = _camera_basis(view_dir)
  ax = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(*z_ax), gp_Dir(*x_ax))
  projector = HLRAlgo_Projector(ax)

  hlr = HLRBRep_Algo()
  ctx_wrapped = [s.wrapped for s in context_shapes]
  act_wrapped = [s.wrapped for s in active_shapes]
  for w in ctx_wrapped:
    hlr.Add(w)
  for w in act_wrapped:
    hlr.Add(w)
  hlr.Projector(projector)
  hlr.Update()
  hlr.Hide()

  hlr_shapes = HLRBRep_HLRToShape(hlr)
  context_lines: list[list[tuple[float, float]]] = []
  for w in ctx_wrapped:
    context_lines.extend(_compound_to_polylines(hlr_shapes.VCompound(w), deflection))
    context_lines.extend(_compound_to_polylines(hlr_shapes.OutLineVCompound(w), deflection))

  active_lines: list[list[tuple[float, float]]] = []
  for w in act_wrapped:
    active_lines.extend(_compound_to_polylines(hlr_shapes.VCompound(w), deflection))
    active_lines.extend(_compound_to_polylines(hlr_shapes.OutLineVCompound(w), deflection))

  return context_lines, active_lines, x_ax, y_ax


def _bounds_of_polylines(
    *line_groups: Sequence[Sequence[tuple[float, float]]],
) -> tuple[float, float, float, float]:
  """Return ``(xmin, xmax, ymin, ymax)`` across polyline groups."""
  xs: list[float] = []
  ys: list[float] = []
  for grp in line_groups:
    for poly in grp:
      for x, y in poly:
        xs.append(x)
        ys.append(y)
  if not xs:
    return (-10.0, 10.0, -10.0, 10.0)
  return (min(xs), max(xs), min(ys), max(ys))


def _fit_axes_to_bounds(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    pad_frac: float = 0.16,
) -> tuple[float, float, float, float]:
  """Set equal-aspect limits around ``bounds`` matched to the axes box with zero warnings."""
  xmin, xmax, ymin, ymax = bounds
  span_x = max(1.0, xmax - xmin)
  span_y = max(1.0, ymax - ymin)
  px = pad_frac * span_x
  py = pad_frac * span_y
  x0, x1 = xmin - px, xmax + px
  y0, y1 = ymin - py, ymax + py
  w_data = x1 - x0
  h_data = y1 - y0

  fig = ax.get_figure()
  fig_w, fig_h = fig.get_size_inches()
  pos = ax.get_position()
  box_aspect = max(1.0e-3, (pos.width * fig_w) / max(1.0e-3, pos.height * fig_h))
  data_aspect = w_data / max(1.0e-3, h_data)
  if data_aspect < box_aspect:
    extra_x = 0.5 * ((h_data * box_aspect) - w_data)
    x0 -= extra_x
    x1 += extra_x
  elif data_aspect > box_aspect:
    extra_y = 0.5 * ((w_data / box_aspect) - h_data)
    y0 -= extra_y
    y1 += extra_y

  ax.set_xlim(x0, x1)
  ax.set_ylim(y0, y1)
  ax.set_aspect("equal", adjustable="box")
  return (x0, x1, y0, y1)


def _draw_snap_starburst(ax: plt.Axes, x: float, y: float, radius: float) -> None:
  """Draw a crisp monochrome IKEA-style snap-click starburst glyph at ``(x, y)``."""
  angles = np.linspace(0.0, 2.0 * np.pi, 9, endpoint=False)
  for idx, ang in enumerate(angles):
    r0 = 0.45 * radius
    r1 = (1.05 if idx % 2 == 0 else 0.78) * radius
    ax.plot(
        [x + r0 * np.cos(ang), x + r1 * np.cos(ang)],
        [y + r0 * np.sin(ang), y + r1 * np.sin(ang)],
        color="black",
        linewidth=1.2,
        solid_capstyle="round",
        clip_on=False,
        zorder=12,
    )
  ax.add_patch(
      Circle(
          (x, y),
          0.25 * radius,
          facecolor="white",
          edgecolor="black",
          linewidth=1.1,
          clip_on=False,
          zorder=13,
      )
  )


def _draw_callout_badge(
    ax: plt.Axes,
    anchor_xy: tuple[float, float],
    badge_xy: tuple[float, float],
    label: str,
    qty: int,
    radius_data: float,
    *,
    is_subasm_badge: bool = False,
) -> None:
  """Draw a leader line + dot and circular (part ID) or square (sub-assembly) badge."""
  ax.plot(
      [anchor_xy[0], badge_xy[0]],
      [anchor_xy[1], badge_xy[1]],
      color="black",
      linewidth=0.95,
      clip_on=False,
      zorder=14,
  )
  ax.scatter([anchor_xy[0]], [anchor_xy[1]], s=18, color="black", clip_on=False, zorder=15)

  if is_subasm_badge:
    side = 2.0 * radius_data
    ax.add_patch(
        FancyBboxPatch(
            (badge_xy[0] - radius_data, badge_xy[1] - radius_data),
            side,
            side,
            boxstyle="round,pad=0.02",
            facecolor="black",
            edgecolor="black",
            linewidth=1.5,
            clip_on=False,
            zorder=16,
        )
    )
    txt_color = "white"
  else:
    ax.add_patch(
        Circle(
            badge_xy,
            radius_data,
            facecolor="white",
            edgecolor="black",
            linewidth=1.5,
            clip_on=False,
            zorder=16,
        )
    )
    txt_color = "black"

  ax.text(
      badge_xy[0],
      badge_xy[1],
      label,
      ha="center",
      va="center",
      fontsize=10.5,
      fontweight="bold",
      color=txt_color,
      family="sans-serif",
      clip_on=False,
      zorder=17,
  )
  if qty > 1:
    qx = badge_xy[0] + 1.38 * radius_data
    qy = badge_xy[1] + 0.55 * radius_data
    ax.text(
        qx,
        qy,
        f"{qty}x",
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="black",
        family="sans-serif",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="black", linewidth=1.0),
        clip_on=False,
        zorder=17,
    )


def _draw_page_chrome(
    fig: plt.Figure,
    page_num: int,
    total_pages: int,
    badge_text: Optional[str] = None,
    subasm_badge: Optional[str] = None,
) -> None:
  """Draw minimalist IKEA-style step badge, optional bench sub-assembly tag, and page counter."""
  if badge_text is not None:
    fig.text(
        0.045,
        0.935,
        badge_text,
        ha="left",
        va="top",
        fontsize=24,
        fontweight="bold",
        color="black",
        family="sans-serif",
        bbox=dict(boxstyle="square,pad=0.28", facecolor="white", edgecolor="black", linewidth=2.2),
    )
  if subasm_badge is not None:
    fig.text(
        0.125,
        0.935,
        subasm_badge,
        ha="left",
        va="top",
        fontsize=20,
        fontweight="bold",
        color="white",
        family="sans-serif",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="black", edgecolor="black", linewidth=1.8),
    )
  fig.text(
      0.955,
      0.035,
      f"{page_num} / {total_pages}",
      ha="right",
      va="bottom",
      fontsize=9.5,
      fontweight="bold",
      color="black",
      family="sans-serif",
  )


def _draw_parts_tray(
    fig: plt.Figure,
    parts_tray_items: Sequence[tuple[str, str, int]],
    merged_badges: Sequence[str],
    part_colors: Optional[Mapping[str, str]],
) -> None:
  """Draw a compact IKEA 'parts needed for this step' tray box below the step number."""
  row_count = len(parts_tray_items) + len(merged_badges)
  if row_count == 0:
    return

  row_h = 0.040
  box_h = min(0.42, 0.030 + (row_count * row_h))
  box_w = 0.165 if part_colors else 0.115
  tax = fig.add_axes([0.045, 0.825 - box_h, box_w, box_h])
  tax.set_xlim(0.0, 10.0)
  tax.set_ylim(0.0, float(row_count) + 0.5)
  tax.set_xticks([])
  tax.set_yticks([])
  for spine in tax.spines.values():
    spine.set_linewidth(1.3)
    spine.set_color("black")

  y_cursor = float(row_count) - 0.25
  for sub_badge in merged_badges:
    tax.text(
        2.0,
        y_cursor,
        sub_badge,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="black", edgecolor="black", linewidth=1.1),
    )
    tax.text(4.3, y_cursor, "1x", ha="left", va="center", fontsize=9.5, fontweight="bold", color="black")
    y_cursor -= 1.0

  for part_id, bom_key, qty in parts_tray_items:
    tax.text(
        2.0,
        y_cursor,
        part_id,
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="black",
        bbox=dict(boxstyle="circle,pad=0.18", facecolor="white", edgecolor="black", linewidth=1.1),
    )
    qty_x = 4.2 if part_colors else 4.8
    tax.text(qty_x, y_cursor, f"{qty}x", ha="left", va="center", fontsize=9.5, fontweight="bold", color="black")
    if part_colors is not None:
      col_name = part_colors.get(bom_key, "")
      if col_name:
        tax.text(
            9.5,
            y_cursor,
            col_name,
            ha="right",
            va="center",
            fontsize=7.8,
            fontweight="bold",
            color="black",
        )
    y_cursor -= 1.0


def _draw_no_tools_icons(ax: plt.Axes) -> None:
  """Draw pure pictorial IKEA-style tool-free snap-assembly icon strip."""
  ax.set_xlim(0.0, 10.0)
  ax.set_ylim(0.0, 2.2)
  ax.set_aspect("equal")
  ax.axis("off")

  cx1, cy1, r = 1.4, 1.1, 0.72
  ax.add_patch(Circle((cx1, cy1), r, facecolor="white", edgecolor="black", linewidth=1.8))
  ax.plot([cx1 - 0.35, cx1 + 0.35], [cy1 - 0.35, cy1 + 0.35], color="black", linewidth=2.4)
  ax.add_patch(Rectangle((cx1 + 0.25, cy1 + 0.25), 0.20, 0.20, angle=45, facecolor="black", edgecolor="black"))
  ax.plot([cx1 - 0.52, cx1 + 0.52], [cy1 + 0.52, cy1 - 0.52], color="black", linewidth=2.2)

  cx2, cy2 = 3.5, 1.1
  ax.add_patch(Circle((cx2, cy2), r, facecolor="white", edgecolor="black", linewidth=1.8))
  ax.add_patch(Rectangle((cx2 - 0.22, cy2 - 0.40), 0.44, 0.55, facecolor="white", edgecolor="black", linewidth=1.5))
  ax.add_patch(Polygon([(cx2 - 0.10, cy2 + 0.15), (cx2 + 0.10, cy2 + 0.15), (cx2, cy2 + 0.45)], closed=True, facecolor="black"))
  ax.plot([cx2 - 0.52, cx2 + 0.52], [cy2 + 0.52, cy2 - 0.52], color="black", linewidth=2.2)

  cx3, cy3 = 5.6, 1.1
  ax.add_patch(FancyBboxPatch((cx3 - 0.72, cy3 - 0.72), 1.44, 1.44, boxstyle="round,pad=0.05", facecolor="white", edgecolor="black", linewidth=1.8))
  ax.annotate(
      "",
      xy=(cx3, cy3 - 0.08),
      xytext=(cx3, cy3 + 0.52),
      arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.25", lw=2.0, color="black"),
  )
  ax.plot([cx3 - 0.45, cx3 + 0.45], [cy3 - 0.42, cy3 - 0.42], color="black", linewidth=2.0)
  _draw_snap_starburst(ax, cx3 + 0.36, cy3 - 0.18, radius=0.20)


def _draw_inset_box(
    fig: plt.Figure,
    mode: str,
    badge: Optional[str],
    rect: tuple[float, float, float, float] = (0.74, 0.71, 0.21, 0.22),
) -> None:
  """Draw a minimalist IKEA detail box at ``rect`` on a step page."""
  iax = fig.add_axes(list(rect))
  iax.set_xlim(0.0, 10.0)
  iax.set_ylim(0.0, 8.0)
  iax.set_aspect("equal")
  iax.set_xticks([])
  iax.set_yticks([])
  for spine in iax.spines.values():
    spine.set_linewidth(1.5)
    spine.set_color("black")

  if badge:
    iax.add_patch(Circle((1.3, 6.7), 0.82, facecolor="white", edgecolor="black", linewidth=1.4))
    iax.text(1.3, 6.7, badge, ha="center", va="center", fontsize=9.5, fontweight="bold", color="black")

  if mode == "crankpin_dflat":
    iax.add_patch(Circle((5.2, 3.6), 1.85, facecolor="white", edgecolor="black", linewidth=1.6))
    iax.add_patch(Rectangle((3.2, 4.95), 4.0, 0.9, facecolor="white", edgecolor="none"))
    iax.plot([3.85, 6.55], [4.95, 4.95], color="black", linewidth=1.8)
    iax.annotate("", xy=(5.2, 7.1), xytext=(5.2, 5.2), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.35", lw=1.8, color="black"))
  elif mode == "bushing_key_up":
    # Teardrop-keyed main bushing (08): pointed apex faces DOWN (-Z) into crankcase teardrop pocket
    cx, cy, r_out = 5.2, 4.4, 1.85
    angs = np.linspace(np.radians(-45.0), np.radians(225.0), 36)
    pts = [(cx + r_out * float(np.cos(a)), cy + r_out * float(np.sin(a))) for a in angs]
    pts.append((cx, cy - r_out * 1.414))
    iax.add_patch(Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=1.6))
    iax.add_patch(Circle((cx, cy), 1.0, facecolor="white", edgecolor="black", linewidth=1.5))
    iax.annotate("", xy=(cx, 0.55), xytext=(cx, 1.7), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.35", lw=1.8, color="black"))
  elif mode == "flywheel_teeth_out":
    iax.add_patch(Circle((5.2, 3.8), 2.1, facecolor="white", edgecolor="black", linewidth=1.5))
    iax.add_patch(Circle((5.2, 3.8), 1.25, facecolor="white", edgecolor="black", linewidth=1.2, linestyle="--"))
    iax.text(5.2, 3.8, "18-1", ha="center", va="center", fontsize=9.0, fontweight="bold")
    iax.annotate("", xy=(8.6, 3.8), xytext=(7.4, 3.8), arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.32", lw=1.6, color="black"))
  elif mode == "valve_intake_exhaust":
    iax.add_patch(Circle((3.2, 3.8), 1.65, facecolor="white", edgecolor="black", linewidth=1.5))
    iax.text(3.2, 3.8, "30", ha="center", va="center", fontsize=9.0, fontweight="bold")
    iax.text(5.2, 3.8, ">", ha="center", va="center", fontsize=14.0, fontweight="bold")
    iax.add_patch(Circle((7.2, 3.8), 1.25, facecolor="white", edgecolor="black", linewidth=1.5))
    iax.text(7.2, 3.8, "31", ha="center", va="center", fontsize=9.0, fontweight="bold")
    iax.text(3.2, 1.3, "+X", ha="center", va="center", fontsize=9.0, fontweight="bold")
    iax.text(7.2, 1.3, "-X", ha="center", va="center", fontsize=9.0, fontweight="bold")
  elif mode == "tdc_sync":
    iax.add_patch(Circle((3.0, 3.6), 1.4, facecolor="white", edgecolor="black", linewidth=1.4))
    iax.add_patch(Circle((3.0, 4.4), 0.45, facecolor="black", edgecolor="black"))
    iax.annotate("", xy=(3.0, 6.8), xytext=(3.0, 5.1), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.3", lw=1.6, color="black"))
    iax.text(3.0, 1.3, "0°", ha="center", va="center", fontsize=10.5, fontweight="bold")
    for gy, gr in ((2.0, 0.65), (3.6, 0.95), (5.5, 1.1)):
      iax.add_patch(Circle((7.2, gy), gr, facecolor="white", edgecolor="black", linewidth=1.3))
    iax.text(7.2, 0.7, "2:1", ha="center", va="center", fontsize=9.5, fontweight="bold")


def _build_manual_steps() -> tuple[_ManualStepSpec, ...]:
  """Return the 15 state-machine assembly steps preserving all installed parts monotonically."""
  return (
      # Step 1 (main): Conrod + Cap around Crankpin
      _ManualStepSpec(
          step_num=1,
          target_asm="main",
          view_dir=(1.05, -1.25, 0.65),
          add_parts=(
              _AddedPartSpec("kit_crankpin", (0.0, 0.0, 0.0)),
              _AddedPartSpec("kit_conrod_beam", (0.0, 0.0, 22.0)),
              _AddedPartSpec("kit_conrod_cap", (0.0, 0.0, -34.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, -76.0), (0.0, 0.0, -108.0), snap_click=False),
              _MotionCue((-22.0, 0.0, -162.0), (-22.0, 0.0, -135.0), snap_click=True),
              _MotionCue((22.0, 0.0, -162.0), (22.0, 0.0, -135.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("04", (0.0, 0.0, -25.0), (0.24, 0.10)),
              _CalloutSpec("03", (0.0, -10.0, -132.0), (-0.26, 0.02)),
              _CalloutSpec("05", (0.0, 0.0, -173.0), (0.24, -0.08)),
          ),
          inset_badge="03",
          inset_draw_mode="crankpin_dflat",
      ),
      # Step 2 (main): Crankshaft Left & Right Webs onto Crankpin
      _ManualStepSpec(
          step_num=2,
          target_asm="main",
          view_dir=(-1.10, -1.30, 0.65),
          add_parts=(
              _AddedPartSpec("kit_crank_left", (0.0, -48.0, 0.0)),
              _AddedPartSpec("kit_crank_right", (0.0, 48.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, -72.0, -132.0), (0.0, -24.0, -132.0), snap_click=True),
              _MotionCue((0.0, 72.0, -132.0), (0.0, 24.0, -132.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("02", (0.0, 102.0, -182.0), (-0.20, -0.10)),
              _CalloutSpec("01", (0.0, -102.0, -182.0), (0.20, -0.10)),
          ),
      ),
      # Step 3 (main): Piston & Wrist Pin
      _ManualStepSpec(
          step_num=3,
          target_asm="main",
          view_dir=(-1.05, -1.25, 0.70),
          add_parts=(
              _AddedPartSpec("kit_piston", (0.0, 0.0, 56.0)),
              _AddedPartSpec("kit_wrist_pin", (0.0, -76.0, 56.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, 28.0), (0.0, 0.0, -12.0), snap_click=False),
              _MotionCue((0.0, -68.0, 32.0), (0.0, -34.0, 32.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("06", (0.0, 0.0, 48.0), (-0.24, 0.10)),
              _CalloutSpec("07", (0.0, -82.0, 32.0), (0.24, 0.06)),
          ),
      ),
      # Step 4 (main): Main Bushings (2x, +Z Key Tab UP)
      _ManualStepSpec(
          step_num=4,
          target_asm="main",
          view_dir=(-1.10, -1.30, 0.65),
          add_parts=(
              _AddedPartSpec("kit_main_bushing_left", (0.0, -54.0, 0.0)),
              _AddedPartSpec("kit_main_bushing_right", (0.0, 54.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, -82.0, -159.0), (0.0, -44.0, -159.0), snap_click=False),
              _MotionCue((0.0, 82.0, -159.0), (0.0, 44.0, -159.0), snap_click=False),
          ),
          callouts=(
              _CalloutSpec("08", (0.0, -90.0, -142.0), (0.22, -0.04), qty=2),
          ),
          inset_badge="08",
          inset_draw_mode="bushing_key_up",
      ),
      # Step 5 (main): Close Crankcase Halves over Rotating Core & Bushings
      _ManualStepSpec(
          step_num=5,
          target_asm="main",
          view_dir=(-1.10, -1.30, 0.65),
          add_parts=(
              _AddedPartSpec("kit_crankcase_left", (0.0, -64.0, 0.0)),
              _AddedPartSpec("kit_crankcase_right", (0.0, 64.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, -78.0, -160.0), (0.0, -34.0, -160.0), snap_click=True),
              _MotionCue((0.0, 78.0, -160.0), (0.0, 34.0, -160.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("12", (40.0, 88.0, -120.0), (-0.28, 0.16)),
              _CalloutSpec("11", (-40.0, -88.0, -120.0), (0.30, 0.10)),
          ),
      ),
      # Step 6 (main): Sump Pan & Flywheel (Flywheel installs AFTER Crankcase is closed!)
      _ManualStepSpec(
          step_num=6,
          target_asm="main",
          view_dir=(-1.10, -1.30, 0.65),
          add_parts=(
              _AddedPartSpec("kit_sump_pan", (0.0, 0.0, -56.0)),
              _AddedPartSpec("kit_flywheel", (0.0, -56.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, -280.0), (0.0, 0.0, -242.0), snap_click=True),
              _MotionCue((0.0, -118.0, -159.0), (0.0, -74.0, -159.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("13", (-38.0, 0.0, -310.0), (-0.24, -0.06)),
              _CalloutSpec("09", (0.0, -135.0, -125.0), (0.20, 0.04)),
          ),
          inset_badge="09",
          inset_draw_mode="flywheel_teeth_out",
      ),
      # Step 7 (main): Cylinder Block over Piston
      _ManualStepSpec(
          step_num=7,
          target_asm="main",
          view_dir=(-1.05, -1.30, 0.65),
          add_parts=(
              _AddedPartSpec("kit_cylinder_block", (0.0, 0.0, 68.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, -15.0), (0.0, 0.0, -75.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("14", (-35.0, -20.0, 40.0), (-0.24, 0.10)),
          ),
      ),
      # Step 8 (sub_head = A): Bench Sub-Assembly A — Cylinder Head + Valves, Springs & Retainers
      _ManualStepSpec(
          step_num=8,
          target_asm="sub_head",
          view_dir=(1.05, -1.25, 0.72),
          add_parts=(
              _AddedPartSpec("kit_cylinder_head", (0.0, 0.0, 0.0)),
              _AddedPartSpec("kit_valve_intake", (14.0, 0.0, -56.0)),
              _AddedPartSpec("kit_valve_exhaust", (-14.0, 0.0, -56.0)),
              _AddedPartSpec("kit_valve_spring_intake", (14.0, 0.0, 48.0)),
              _AddedPartSpec("kit_valve_spring_exhaust", (-14.0, 0.0, 48.0)),
              _AddedPartSpec("kit_spring_retainer_intake", (24.0, 0.0, 92.0)),
              _AddedPartSpec("kit_spring_retainer_exhaust", (-24.0, 0.0, 92.0)),
          ),
          cues=(
              _MotionCue((26.0, 0.0, -32.0), (26.0, 0.0, 8.0), snap_click=False),
              _MotionCue((-26.0, 0.0, -32.0), (-26.0, 0.0, 8.0), snap_click=False),
              _MotionCue((34.0, 0.0, 128.0), (34.0, 0.0, 68.0), snap_click=True),
              _MotionCue((-34.0, 0.0, 128.0), (-34.0, 0.0, 68.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("15", (0.0, -55.0, 26.0), (-0.24, -0.02)),
              _CalloutSpec("30", (28.0, 0.0, -30.0), (0.22, -0.10)),
              _CalloutSpec("31", (-28.0, 0.0, -30.0), (-0.22, -0.10)),
              _CalloutSpec("32", (36.0, 0.0, 108.0), (0.24, 0.02), qty=2),
              _CalloutSpec("33", (-42.0, 0.0, 165.0), (-0.22, 0.10), qty=2),
          ),
          inset_badge=None,
          inset_draw_mode="valve_intake_exhaust",
      ),
      # Step 9 (main): Mount Populated Head (A) + Spark Plug + Intake Carb
      _ManualStepSpec(
          step_num=9,
          target_asm="main",
          view_dir=(-1.10, -1.25, 0.65),
          merge_subasms=(
              _MergedSubAsmSpec("sub_head", (0.0, 0.0, 52.0)),
          ),
          add_parts=(
              _AddedPartSpec("kit_spark_plug", (0.0, -52.0, 74.0)),
              _AddedPartSpec("kit_intake_carb_unit", (64.0, 0.0, 52.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, 48.0), (0.0, 0.0, 6.0), snap_click=True),
              _MotionCue((0.0, -82.0, 96.0), (0.0, -44.0, 76.0), snap_click=True),
              _MotionCue((118.0, 0.0, 86.0), (62.0, 0.0, 86.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("A", (-45.0, 0.0, 96.0), (-0.20, 0.10), is_subasm_badge=True),
              _CalloutSpec("21", (0.0, -96.0, 102.0), (0.24, -0.04)),
              _CalloutSpec("20", (165.0, 0.0, 100.0), (0.20, 0.12)),
          ),
      ),
      # Step 10 (sub_cam = B): Bench Sub-Assembly B — Cam Tower, Camshaft & Lobes
      _ManualStepSpec(
          step_num=10,
          target_asm="sub_cam",
          view_dir=(-0.95, -1.35, 0.68),
          add_parts=(
              _AddedPartSpec("kit_cam_tower", (0.0, 0.0, 0.0)),
              _AddedPartSpec("kit_cam_lobes", (0.0, 0.0, 54.0)),
              _AddedPartSpec("kit_camshaft_core", (0.0, -76.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, 128.0), (0.0, 0.0, 88.0), snap_click=False),
              _MotionCue((0.0, -68.0, 76.5), (0.0, -28.0, 76.5), snap_click=False),
          ),
          callouts=(
              _CalloutSpec("16", (-45.0, 20.0, 78.0), (-0.24, -0.04)),
              _CalloutSpec("27", (0.0, 0.0, 136.0), (0.24, 0.06)),
              _CalloutSpec("26", (0.0, -90.0, 76.5), (0.22, -0.12)),
          ),
      ),
      # Step 11 (sub_cam = B): Bench Sub-Assembly B — Rocker Arms & Shafts
      _ManualStepSpec(
          step_num=11,
          target_asm="sub_cam",
          view_dir=(-0.95, -1.35, 0.68),
          add_parts=(
              _AddedPartSpec("kit_rocker_arm_intake", (0.0, 0.0, 56.0)),
              _AddedPartSpec("kit_rocker_arm_exhaust", (0.0, 0.0, 56.0)),
              _AddedPartSpec("kit_rocker_shaft_intake", (0.0, -64.0, 0.0)),
              _AddedPartSpec("kit_rocker_shaft_exhaust", (0.0, -64.0, 0.0)),
          ),
          cues=(
              _MotionCue((19.5, 0.0, 146.0), (19.5, 0.0, 108.0), snap_click=False),
              _MotionCue((-19.5, 0.0, 146.0), (-19.5, 0.0, 108.0), snap_click=False),
              _MotionCue((19.5, -68.0, 100.0), (19.5, -34.0, 100.0), snap_click=False),
              _MotionCue((-19.5, -68.0, 100.0), (-19.5, -34.0, 100.0), snap_click=False),
          ),
          callouts=(
              _CalloutSpec("29", (20.0, 0.0, 152.0), (0.22, 0.10), qty=2),
              _CalloutSpec("28", (-19.5, -84.0, 100.0), (0.24, -0.06), qty=2),
          ),
      ),
      # Step 12 (main): Mount Populated Cam Tower (B) onto Head
      _ManualStepSpec(
          step_num=12,
          target_asm="main",
          view_dir=(-1.05, -1.30, 0.62),
          merge_subasms=(
              _MergedSubAsmSpec("sub_cam", (0.0, 0.0, 54.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, 102.0), (0.0, 0.0, 56.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("B", (-45.0, 0.0, 138.0), (-0.22, 0.08), is_subasm_badge=True),
          ),
      ),
      # Step 13 (main): 5-Gear 2:1 Timing Train (+Y Tunnel)
      _ManualStepSpec(
          step_num=13,
          target_asm="main",
          view_dir=(0.95, 1.35, 0.52),
          add_parts=(
              _AddedPartSpec("kit_timing_idler_pin_1", (0.0, 44.0, 0.0)),
              _AddedPartSpec("kit_timing_idler_pin_2", (0.0, 44.0, 0.0)),
              _AddedPartSpec("kit_timing_idler_pin_3", (0.0, 44.0, 0.0)),
              _AddedPartSpec("kit_timing_gear_crank_14t", (0.0, 96.0, 0.0)),
              _AddedPartSpec("kit_timing_gear_idler_24t_1", (0.0, 96.0, 0.0)),
              _AddedPartSpec("kit_timing_gear_idler_24t_2", (0.0, 96.0, 0.0)),
              _AddedPartSpec("kit_timing_gear_idler_24t_3", (0.0, 96.0, 0.0)),
              _AddedPartSpec("kit_timing_gear_cam_28t", (0.0, 96.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, 142.0, -159.0), (0.0, 56.0, -159.0), snap_click=False),
              _MotionCue((0.0, 142.0, -50.2), (0.0, 56.0, -50.2), snap_click=False),
              _MotionCue((0.0, 142.0, 76.5), (0.0, 56.0, 76.5), snap_click=False),
          ),
          callouts=(
              _CalloutSpec("24", (0.0, 152.0, 76.5), (0.20, 0.08)),
              _CalloutSpec("23", (0.0, 152.0, -50.2), (0.22, 0.02), qty=3),
              _CalloutSpec("25", (0.0, 100.0, -110.8), (0.22, -0.06), qty=3),
              _CalloutSpec("22", (0.0, 152.0, -159.0), (0.18, -0.14)),
          ),
          inset_badge=None,
          inset_draw_mode="tdc_sync",
          inset_rect=(0.045, 0.10, 0.21, 0.22),
      ),
      # Step 14 (main): Cam Cover & Right Timing Cover
      _ManualStepSpec(
          step_num=14,
          target_asm="main",
          view_dir=(1.00, 1.35, 0.62),
          add_parts=(
              _AddedPartSpec("kit_cam_cover", (0.0, 0.0, 56.0)),
              _AddedPartSpec("kit_right_timing_cover", (0.0, 68.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, 158.0), (0.0, 0.0, 110.0), snap_click=True),
              _MotionCue((0.0, 122.0, -40.0), (0.0, 62.0, -40.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("17", (0.0, 0.0, 175.0), (-0.22, 0.10)),
              _CalloutSpec("18", (0.0, 134.0, -20.0), (0.22, 0.04)),
          ),
      ),
      # Step 15 (main): Fan Shroud, Hand Crank & CW Spin
      _ManualStepSpec(
          step_num=15,
          target_asm="main",
          view_dir=(1.45, -0.25, 0.55),
          add_parts=(
              _AddedPartSpec("kit_fan_shroud", (0.0, -72.0, 0.0)),
              _AddedPartSpec("kit_hand_crank", (0.0, 68.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, -162.0, -159.0), (0.0, -96.0, -159.0), snap_click=True),
              _MotionCue((0.0, 152.0, -159.0), (0.0, 86.0, -159.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("19", (0.0, -172.0, -135.0), (-0.20, 0.06)),
              _CalloutSpec("10", (0.0, 168.0, -185.0), (0.20, -0.06)),
          ),
          extra_rotation_cue=(0.0, 178.0, -159.0),
      ),
  )


def resolve_manual_state_machine(
    expected_asm_keys: Optional[Iterable[str]] = None,
) -> tuple[ResolvedManualStep, ...]:
  """Evaluate and strictly validate the step-by-step assembly state machine.

  Enforces that:
  - Every step's context is the exact accumulated state of its target assembly (nothing disappears).
  - Every part instance is introduced at most once across the entire manual.
  - Every bench sub-assembly is non-empty when merged and cleanly consumed into ``main``.
  - If ``expected_asm_keys`` is provided, the final ``main`` state equals ``expected_asm_keys``.
  """
  steps = _build_manual_steps()
  states: dict[str, list[str]] = {}
  seen_parts: set[str] = set()
  resolved: list[ResolvedManualStep] = []

  for idx, spec in enumerate(steps, start=1):
    if spec.step_num != idx:
      raise ValueError(f"Non-sequential manual step_num {spec.step_num}, expected {idx}")

    context = list(states.get(spec.target_asm, []))
    active_placements: list[tuple[str, tuple[float, float, float]]] = []
    merged_badges: list[str] = []

    for merge in spec.merge_subasms:
      if merge.subasm_name == spec.target_asm:
        raise ValueError(f"Step {spec.step_num} cannot merge {merge.subasm_name!r} into itself")
      sub_keys = states.pop(merge.subasm_name, None)
      if not sub_keys:
        raise ValueError(
            f"Step {spec.step_num} merges unknown or empty sub-assembly {merge.subasm_name!r}"
        )
      for key in sub_keys:
        active_placements.append((key, merge.offset_unscaled))
      merged_badges.append(SUBASSEMBLY_BADGES.get(merge.subasm_name, merge.subasm_name))

    tray_counts: Counter[str] = Counter()
    tray_order: list[str] = []
    for add in spec.add_parts:
      if add.asm_key in seen_parts:
        raise ValueError(f"Part instance {add.asm_key!r} introduced more than once (step {spec.step_num})")
      seen_parts.add(add.asm_key)
      active_placements.append((add.asm_key, add.offset_unscaled))
      bom_key = resolve_bom_part_key(add.asm_key)
      if bom_key not in tray_counts:
        tray_order.append(bom_key)
      tray_counts[bom_key] += 1

    if not active_placements:
      raise ValueError(f"Step {spec.step_num} adds or merges zero parts")

    after = context + [k for k, _ in active_placements]
    states[spec.target_asm] = after

    tray_items = tuple(
        (CANONICAL_PART_IDS[bom_key], bom_key, tray_counts[bom_key])
        for bom_key in tray_order
    )
    resolved.append(
        ResolvedManualStep(
            spec=spec,
            context_keys=tuple(context),
            active_placements=tuple(active_placements),
            after_keys=tuple(after),
            parts_tray_items=tray_items,
            merged_badges=tuple(merged_badges),
        )
    )

  unmerged = [name for name in states if name != "main"]
  if unmerged:
    raise ValueError(f"Unmerged bench sub-assemblies remain at end of manual: {unmerged}")

  if expected_asm_keys is not None:
    expected_set = set(expected_asm_keys)
    final_set = set(states.get("main", []))
    missing = sorted(expected_set - final_set)
    extra = sorted(final_set - expected_set)
    if missing or extra:
      raise ValueError(f"Manual final state mismatch: missing={missing}, extra={extra}")

  return tuple(resolved)


def _render_cover_page(
    pdf: PdfPages,
    cfg: PrintKitConfig,
    asm_parts: Mapping[str, KitPart],
    total_pages: int,
    part_colors: Optional[Mapping[str, str]] = None,
) -> None:
  """Render Page 1: IKEA-style cover with full engine CAD line-art and tool-free icons."""
  fig = plt.figure(figsize=(PAGE_WIDTH_IN, PAGE_HEIGHT_IN), facecolor="white")

  fig.text(0.055, 0.89, "OPENENGINE", fontsize=34, fontweight="bold", color="black", family="sans-serif")
  fig.text(
      0.055,
      0.835,
      f"{cfg.scale:.2f}x  ·  {cfg.filament_profile.name}",
      fontsize=14,
      fontweight="bold",
      color="black",
      family="sans-serif",
  )
  fig.add_artist(plt.Line2D([0.055, 0.42], [0.805, 0.805], color="black", linewidth=2.5, transform=fig.transFigure))

  fig.text(
      0.055,
      0.745,
      "01 – 33   (42x)",
      fontsize=13,
      fontweight="bold",
      color="black",
      family="sans-serif",
      bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="black", linewidth=1.8),
  )

  if part_colors:
    seen_colors: list[str] = []
    for k in CANONICAL_PART_ORDER:
      c = part_colors.get(k)
      if c and c not in seen_colors:
        seen_colors.append(c)
    if seen_colors:
      fig.text(
          0.055,
          0.675,
          "  ·  ".join(seen_colors),
          fontsize=10.5,
          fontweight="bold",
          color="black",
          family="sans-serif",
      )

  ax_eng = fig.add_axes([0.36, 0.06, 0.60, 0.88])
  ax_eng.set_facecolor("white")
  polylines, _, _ = _extract_hlr_polylines(
      [kp.part for kp in asm_parts.values()],
      view_dir=(-1.15, -1.35, 0.65),
      deflection=COVER_HLR_DEFLECTION_MM,
  )
  ax_eng.add_collection(
      LineCollection(polylines, colors="black", linewidths=COVER_LW, capstyle="round", joinstyle="round")
  )
  _fit_axes_to_bounds(ax_eng, _bounds_of_polylines(polylines), pad_frac=0.06)
  ax_eng.axis("off")

  ax_icons = fig.add_axes([0.045, 0.08, 0.34, 0.16])
  _draw_no_tools_icons(ax_icons)

  _draw_page_chrome(fig, page_num=1, total_pages=total_pages, badge_text=None)
  pdf.savefig(fig, facecolor="white")
  plt.close(fig)


def _inventory_view_for_part(part_name: str, part: Part) -> tuple[float, float, float]:
  """Pick an unmistakable monochrome isometric angle for a single inventory part."""
  bb = part.bounding_box()
  sx, sy, sz = float(bb.size.X), float(bb.size.Y), float(bb.size.Z)
  if sz < 0.35 * max(sx, sy):
    return (0.65, -0.85, 1.35)
  if sx < 0.35 * max(sy, sz):
    return (1.45, -0.75, 0.65)
  if sy < 0.35 * max(sx, sz):
    return (0.75, -1.45, 0.65)
  if "timing_cover" in part_name or "cam_tower" in part_name:
    return (0.95, 1.25, 0.70)
  return (-1.05, -1.25, 0.70)


def _render_inventory_pages(
    pdf: PdfPages,
    bom_parts: Mapping[str, KitPart],
    stamped_flags: Optional[Mapping[str, bool]],
    total_pages: int,
    start_page_num: int,
    part_colors: Optional[Mapping[str, str]] = None,
) -> None:
  """Render the pictorial 01-33 parts inventory grid across 2 landscape pages."""
  ordered_keys = [k for k in CANONICAL_PART_ORDER if k in bom_parts]
  chunks = [
      ordered_keys[i : i + INVENTORY_PER_PAGE]
      for i in range(0, len(ordered_keys), INVENTORY_PER_PAGE)
  ]

  for chunk_idx, keys_chunk in enumerate(chunks):
    fig = plt.figure(figsize=(PAGE_WIDTH_IN, PAGE_HEIGHT_IN), facecolor="white")
    page_num = start_page_num + chunk_idx

    _draw_page_chrome(fig, page_num=page_num, total_pages=total_pages, badge_text="01 – 33")

    margin_l, margin_r = 0.045, 0.045
    margin_b, margin_t = 0.08, 0.14
    cell_w = (1.0 - margin_l - margin_r) / INVENTORY_COLS
    cell_h = (1.0 - margin_b - margin_t) / INVENTORY_ROWS
    pad_x, pad_y = 0.008, 0.010

    for local_i, part_key in enumerate(keys_chunk):
      row = local_i // INVENTORY_COLS
      col = local_i % INVENTORY_COLS
      left = margin_l + col * cell_w + pad_x
      bottom = 1.0 - margin_t - (row + 1) * cell_h + pad_y
      w = cell_w - 2.0 * pad_x
      h = cell_h - 2.0 * pad_y

      ax = fig.add_axes([left, bottom, w, h])
      ax.set_facecolor("white")
      for spine in ax.spines.values():
        spine.set_linewidth(1.1)
        spine.set_color("black")
      ax.set_xticks([])
      ax.set_yticks([])

      kp = bom_parts[part_key]
      pid = CANONICAL_PART_IDS[part_key]
      is_stamped = True if stamped_flags is None else stamped_flags.get(part_key, True)
      vdir = _inventory_view_for_part(part_key, kp.part)
      polylines, _, _ = _extract_hlr_polylines([kp.part], view_dir=vdir, deflection=DEFAULT_HLR_DEFLECTION_MM)
      ax.add_collection(
          LineCollection(polylines, colors="black", linewidths=0.85, capstyle="round", joinstyle="round")
      )
      _fit_axes_to_bounds(ax, _bounds_of_polylines(polylines), pad_frac=0.22)

      id_label = pid if is_stamped else f"{pid}*"
      ax.text(
          0.07,
          0.93,
          id_label,
          transform=ax.transAxes,
          ha="left",
          va="top",
          fontsize=9.5,
          fontweight="bold",
          color="black",
          bbox=dict(boxstyle="circle,pad=0.22", facecolor="white", edgecolor="black", linewidth=1.2),
      )
      ax.text(
          0.93,
          0.93,
          f"{kp.quantity}x",
          transform=ax.transAxes,
          ha="right",
          va="top",
          fontsize=10.0,
          fontweight="bold",
          color="black",
      )
      if part_colors is not None:
        color_label = part_colors.get(part_key)
        if color_label:
          ax.text(
              0.93,
              0.06,
              color_label,
              transform=ax.transAxes,
              ha="right",
              va="bottom",
              fontsize=8.0,
              fontweight="bold",
              color="black",
              family="sans-serif",
          )

    if chunk_idx == len(chunks) - 1 and stamped_flags is not None:
      unmarked = [CANONICAL_PART_IDS[k] for k in ordered_keys if not stamped_flags.get(k, True)]
      if unmarked:
        fig.text(
            0.045,
            0.035,
            "* " + ", ".join(unmarked) + " (unmarked)",
            ha="left",
            va="bottom",
            fontsize=8.5,
            color="black",
            family="sans-serif",
        )

    pdf.savefig(fig, facecolor="white")
    plt.close(fig)


def _render_step_page(
    pdf: PdfPages,
    resolved: ResolvedManualStep,
    scale: float,
    asm_parts: Mapping[str, KitPart],
    part_colors: Optional[Mapping[str, str]],
    page_num: int,
    total_pages: int,
) -> None:
  """Render one state-machine IKEA assembly step page with gray context and bold active parts."""
  step = resolved.spec
  fig = plt.figure(figsize=(PAGE_WIDTH_IN, PAGE_HEIGHT_IN), facecolor="white")

  subasm_badge = SUBASSEMBLY_BADGES.get(step.target_asm)
  if subasm_badge is not None:
    # Subtle dashed bench sub-assembly frame signaling an off-engine sub-build.
    fig.add_artist(
        FancyBboxPatch(
            (0.03, 0.078),
            0.94,
            0.88,
            boxstyle="round,pad=0.008",
            facecolor="none",
            edgecolor="black",
            linewidth=1.1,
            linestyle=(0, (6, 4)),
            transform=fig.transFigure,
        )
    )

  # Reserve left strip for the step badge and parts-needed tray so drawings stay centered cleanly.
  ax = fig.add_axes([0.19, 0.06, 0.77, 0.87])
  ax.set_facecolor("white")

  context_shapes = [asm_parts[key].part for key in resolved.context_keys]
  active_shapes: list[Part] = []
  for key, offset_unscaled in resolved.active_placements:
    part = asm_parts[key].part
    ox, oy, oz = (c * scale for c in offset_unscaled)
    if abs(ox) > 1.0e-6 or abs(oy) > 1.0e-6 or abs(oz) > 1.0e-6:
      part = part.translate((ox, oy, oz))
    active_shapes.append(part)

  ctx_lines, act_lines, x_ax, y_ax = _extract_hlr_layered_polylines(
      context_shapes=context_shapes,
      active_shapes=active_shapes,
      view_dir=step.view_dir,
      deflection=DEFAULT_HLR_DEFLECTION_MM,
  )

  if ctx_lines:
    ax.add_collection(
        LineCollection(
            ctx_lines,
            colors=CONTEXT_COLOR,
            linewidths=CONTEXT_LW,
            capstyle="round",
            joinstyle="round",
            zorder=4,
        )
    )
  if act_lines:
    ax.add_collection(
        LineCollection(
            act_lines,
            colors="black",
            linewidths=ACTIVE_LW,
            capstyle="round",
            joinstyle="round",
            zorder=5,
        )
    )

  cue_pts: list[tuple[float, float]] = []
  for cue in step.cues:
    p_from = _project_pt([c * scale for c in cue.from_3d_unscaled], x_ax, y_ax)
    p_to = _project_pt([c * scale for c in cue.to_3d_unscaled], x_ax, y_ax)
    cue_pts.extend([p_from, p_to])

  geom_bounds = _bounds_of_polylines(ctx_lines, act_lines, [cue_pts] if cue_pts else [])
  geom_span = max(1.0, geom_bounds[1] - geom_bounds[0], geom_bounds[3] - geom_bounds[2])
  badge_r = 0.032 * geom_span

  callout_pts: list[tuple[float, float]] = []
  callout_pairs: list[tuple[tuple[float, float], tuple[float, float], _CalloutSpec]] = []
  for callout in step.callouts:
    anchor = _project_pt([c * scale for c in callout.anchor_3d_unscaled], x_ax, y_ax)
    badge_xy = (
        anchor[0] + callout.badge_offset_frac[0] * geom_span,
        anchor[1] + callout.badge_offset_frac[1] * geom_span,
    )
    callout_pairs.append((anchor, badge_xy, callout))
    pad_b = 2.0 * badge_r
    callout_pts.extend([
        (badge_xy[0] - pad_b, badge_xy[1] - pad_b),
        (badge_xy[0] + pad_b + (2.0 * badge_r if callout.qty > 1 else 0.0), badge_xy[1] + pad_b),
    ])

  bounds = _bounds_of_polylines(
      ctx_lines,
      act_lines,
      [cue_pts] if cue_pts else [],
      [callout_pts] if callout_pts else [],
  )
  _fit_axes_to_bounds(ax, bounds, pad_frac=0.14)

  for cue in step.cues:
    p_from = _project_pt([c * scale for c in cue.from_3d_unscaled], x_ax, y_ax)
    p_to = _project_pt([c * scale for c in cue.to_3d_unscaled], x_ax, y_ax)
    if cue.draw_dash:
      ax.plot(
          [p_from[0], p_to[0]],
          [p_from[1], p_to[1]],
          linestyle=(0, (4, 3)),
          color="black",
          linewidth=DASH_LW,
          zorder=6,
      )
    if cue.draw_arrow:
      fx = p_from[0] + 0.15 * (p_to[0] - p_from[0])
      fy = p_from[1] + 0.15 * (p_to[1] - p_from[1])
      tx = p_from[0] + 0.80 * (p_to[0] - p_from[0])
      ty = p_from[1] + 0.80 * (p_to[1] - p_from[1])
      ax.add_patch(
          FancyArrowPatch(
              (fx, fy),
              (tx, ty),
              arrowstyle="-|>,head_width=4.5,head_length=6.5",
              color="black",
              linewidth=ARROW_LW,
              zorder=11,
          )
      )
    if cue.snap_click:
      _draw_snap_starburst(ax, p_to[0], p_to[1], radius=0.028 * geom_span)

  if step.extra_rotation_cue is not None:
    rx, ry = _project_pt([c * scale for c in step.extra_rotation_cue], x_ax, y_ax)
    r_arc = 0.075 * geom_span
    ax.add_patch(
        Arc(
            (rx, ry),
            2.0 * r_arc,
            2.0 * r_arc,
            angle=0,
            theta1=45,
            theta2=315,
            color="black",
            linewidth=1.6,
            clip_on=False,
            zorder=12,
        )
    )
    tip_x = rx + r_arc * np.cos(np.radians(45))
    tip_y = ry + r_arc * np.sin(np.radians(45))
    ax.add_patch(
        FancyArrowPatch(
            (tip_x - 0.015 * geom_span, tip_y + 0.015 * geom_span),
            (tip_x, tip_y),
            arrowstyle="-|>,head_width=4.5,head_length=6.5",
            color="black",
            linewidth=1.6,
            clip_on=False,
            zorder=12,
        )
    )

  for anchor, badge_xy, callout in callout_pairs:
    _draw_callout_badge(
        ax,
        anchor,
        badge_xy,
        callout.label,
        callout.qty,
        radius_data=badge_r,
        is_subasm_badge=callout.is_subasm_badge,
    )

  ax.axis("off")

  if step.inset_draw_mode is not None:
    _draw_inset_box(fig, step.inset_draw_mode, step.inset_badge, rect=step.inset_rect)

  _draw_parts_tray(fig, resolved.parts_tray_items, resolved.merged_badges, part_colors=part_colors)
  _draw_page_chrome(
      fig,
      page_num=page_num,
      total_pages=total_pages,
      badge_text=str(step.step_num),
      subasm_badge=subasm_badge,
  )
  pdf.savefig(fig, facecolor="white")
  plt.close(fig)


def generate_assembly_manual_pdf(
    cfg: PrintKitConfig,
    output_path: Path | str,
    *,
    bom_parts: Optional[Mapping[str, KitPart]] = None,
    asm_parts: Optional[Mapping[str, KitPart]] = None,
    stamped_flags: Optional[Mapping[str, bool]] = None,
    part_colors: Optional[Mapping[str, str]] = None,
) -> Path:
  """Generate the state-machine IKEA-style monochrome CAD line-art PDF manual at ``output_path``."""
  from openengine.printing.kit_assembly import build_full_kit_assembly_parts, build_full_kit_parts

  resolved_bom = bom_parts if bom_parts is not None else build_full_kit_parts(cfg)
  resolved_asm = asm_parts if asm_parts is not None else build_full_kit_assembly_parts(cfg, crank_angle_deg=0.0)
  resolved_steps = resolve_manual_state_machine(expected_asm_keys=resolved_asm.keys())

  ordered_count = sum(1 for k in CANONICAL_PART_ORDER if k in resolved_bom)
  inventory_pages = max(1, (ordered_count + INVENTORY_PER_PAGE - 1) // INVENTORY_PER_PAGE)
  total_pages = 1 + inventory_pages + len(resolved_steps)

  target_path = Path(output_path)
  target_path.parent.mkdir(parents=True, exist_ok=True)

  with PdfPages(target_path) as pdf:
    _render_cover_page(
        pdf,
        cfg=cfg,
        asm_parts=resolved_asm,
        total_pages=total_pages,
        part_colors=part_colors,
    )
    _render_inventory_pages(
        pdf,
        bom_parts=resolved_bom,
        stamped_flags=stamped_flags,
        total_pages=total_pages,
        start_page_num=2,
        part_colors=part_colors,
    )
    for idx, resolved in enumerate(resolved_steps):
      _render_step_page(
          pdf,
          resolved=resolved,
          scale=cfg.scale,
          asm_parts=resolved_asm,
          part_colors=part_colors,
          page_num=2 + inventory_pages + idx,
          total_pages=total_pages,
      )

  return target_path


__all__ = [
    "ResolvedManualStep",
    "generate_assembly_manual_pdf",
    "get_part_id",
    "resolve_manual_state_machine",
]
