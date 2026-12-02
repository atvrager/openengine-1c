"""IKEA-style monochrome CAD line-art PDF assembly manual generator for OpenEngine print kits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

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

from openengine.printing.stamping import CANONICAL_PART_IDS, CANONICAL_PART_ORDER, get_part_id
from openengine.printing.tolerances import KitPart, PrintKitConfig

PAGE_WIDTH_IN: float = 11.0
PAGE_HEIGHT_IN: float = 8.5
DEFAULT_HLR_DEFLECTION_MM: float = 0.08
COVER_HLR_DEFLECTION_MM: float = 0.12
INVENTORY_PER_PAGE: int = 18
INVENTORY_COLS: int = 6
INVENTORY_ROWS: int = 3

PRIMARY_LW: float = 1.05
COVER_LW: float = 0.80
CONTEXT_LW: float = 0.55
DASH_LW: float = 0.85
ARROW_LW: float = 1.60


@dataclass(frozen=True, slots=True)
class _CalloutSpec:
  """Callout badge pointing to a 3D anchor in the current step's exploded frame."""

  part_id: str
  anchor_3d_unscaled: tuple[float, float, float]
  badge_offset_frac: tuple[float, float]
  qty: int = 1


@dataclass(frozen=True, slots=True)
class _MotionCue:
  """Dashed guide line, bold assembly arrow, and optional snap-click glyph."""

  from_3d_unscaled: tuple[float, float, float]
  to_3d_unscaled: tuple[float, float, float]
  snap_click: bool = False
  draw_arrow: bool = True
  draw_dash: bool = True


@dataclass(frozen=True, slots=True)
class _StepPartSpec:
  """One assembly part instance placed (optionally exploded) in a step illustration."""

  asm_key: str
  offset_unscaled: tuple[float, float, float] = (0.0, 0.0, 0.0)
  is_context: bool = False


@dataclass(frozen=True, slots=True)
class _ManualStepSpec:
  """Declarative specification for one pictorial IKEA-style assembly step page."""

  step_num: int
  view_dir: tuple[float, float, float]
  parts: tuple[_StepPartSpec, ...]
  cues: tuple[_MotionCue, ...]
  callouts: tuple[_CalloutSpec, ...]
  inset_badge: Optional[str] = None
  inset_draw_mode: Optional[str] = None
  inset_rect: tuple[float, float, float, float] = (0.74, 0.71, 0.21, 0.22)
  extra_rotation_cue: Optional[tuple[float, float, float]] = None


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
  polylines: list[list[tuple[float, float]]] = []
  for comp in (hlr_shapes.VCompound(), hlr_shapes.OutLineVCompound()):
    if comp is None or comp.IsNull():
      continue
    BRepLib.BuildCurves3d_s(comp)
    exp = TopExp_Explorer(comp, TopAbs_EDGE)
    while exp.More():
      edge = TopoDS.Edge(exp.Current())
      disc = GCPnts_QuasiUniformDeflection(BRepAdaptor_Curve(edge), float(deflection))
      if disc.IsDone() and disc.NbPoints() >= 2:
        pts = [(float(disc.Value(i).X()), float(disc.Value(i).Y())) for i in range(1, disc.NbPoints() + 1)]
        polylines.append(pts)
      exp.Next()
  return polylines, x_ax, y_ax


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
        zorder=12,
    )
  ax.add_patch(Circle((x, y), 0.25 * radius, facecolor="white", edgecolor="black", linewidth=1.1, zorder=13))


def _draw_callout_badge(
    ax: plt.Axes,
    anchor_xy: tuple[float, float],
    badge_xy: tuple[float, float],
    part_id: str,
    qty: int,
    radius_data: float,
) -> None:
  """Draw a leader line + dot and circular monochrome IKEA part-ID callout badge."""
  ax.plot(
      [anchor_xy[0], badge_xy[0]],
      [anchor_xy[1], badge_xy[1]],
      color="black",
      linewidth=0.95,
      clip_on=False,
      zorder=14,
  )
  ax.scatter([anchor_xy[0]], [anchor_xy[1]], s=18, color="black", clip_on=False, zorder=15)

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
  ax.text(
      badge_xy[0],
      badge_xy[1],
      part_id,
      ha="center",
      va="center",
      fontsize=10.5,
      fontweight="bold",
      color="black",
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


def _draw_page_chrome(fig: plt.Figure, page_num: int, total_pages: int, badge_text: Optional[str] = None) -> None:
  """Draw minimalist IKEA-style step badge and page counter in figure coordinates."""
  if badge_text is not None:
    fig.text(
        0.045,
        0.93,
        badge_text,
        ha="left",
        va="top",
        fontsize=24,
        fontweight="bold",
        color="black",
        family="sans-serif",
        bbox=dict(boxstyle="square,pad=0.28", facecolor="white", edgecolor="black", linewidth=2.2),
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


def _draw_no_tools_icons(ax: plt.Axes) -> None:
  """Draw pure pictorial IKEA-style tool-free snap-assembly icon strip."""
  ax.set_xlim(0.0, 10.0)
  ax.set_ylim(0.0, 2.2)
  ax.set_aspect("equal")
  ax.axis("off")

  # Icon 1: Crossed-out screwdriver / wrench
  cx1, cy1, r = 1.4, 1.1, 0.72
  ax.add_patch(Circle((cx1, cy1), r, facecolor="white", edgecolor="black", linewidth=1.8))
  ax.plot([cx1 - 0.35, cx1 + 0.35], [cy1 - 0.35, cy1 + 0.35], color="black", linewidth=2.4)
  ax.add_patch(Rectangle((cx1 + 0.25, cy1 + 0.25), 0.20, 0.20, angle=45, facecolor="black", edgecolor="black"))
  ax.plot([cx1 - 0.52, cx1 + 0.52], [cy1 + 0.52, cy1 - 0.52], color="black", linewidth=2.2)

  # Icon 2: Crossed-out glue bottle
  cx2, cy2 = 3.5, 1.1
  ax.add_patch(Circle((cx2, cy2), r, facecolor="white", edgecolor="black", linewidth=1.8))
  ax.add_patch(Rectangle((cx2 - 0.22, cy2 - 0.40), 0.44, 0.55, facecolor="white", edgecolor="black", linewidth=1.5))
  ax.add_patch(Polygon([(cx2 - 0.10, cy2 + 0.15), (cx2 + 0.10, cy2 + 0.15), (cx2, cy2 + 0.45)], closed=True, facecolor="black"))
  ax.plot([cx2 - 0.52, cx2 + 0.52], [cy2 + 0.52, cy2 - 0.52], color="black", linewidth=2.2)

  # Icon 3: Press + Snap Click glyph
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
    # D-flat cylinder + UP arrow
    iax.add_patch(Circle((5.2, 3.6), 1.85, facecolor="white", edgecolor="black", linewidth=1.6))
    iax.add_patch(Rectangle((3.2, 4.95), 4.0, 0.9, facecolor="white", edgecolor="none"))
    iax.plot([3.85, 6.55], [4.95, 4.95], color="black", linewidth=1.8)
    iax.annotate("", xy=(5.2, 7.1), xytext=(5.2, 5.2), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.35", lw=1.8, color="black"))
  elif mode == "bushing_key_up":
    # Ring with +Z key tab at 12 o'clock
    iax.add_patch(Circle((5.2, 3.4), 1.9, facecolor="white", edgecolor="black", linewidth=1.5))
    iax.add_patch(Circle((5.2, 3.4), 1.05, facecolor="white", edgecolor="black", linewidth=1.5))
    iax.add_patch(Rectangle((4.7, 5.2), 1.0, 0.75, facecolor="white", edgecolor="black", linewidth=1.5))
    iax.annotate("", xy=(5.2, 7.3), xytext=(5.2, 6.0), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.35", lw=1.8, color="black"))
  elif mode == "valve_intake_exhaust":
    # Big circle (>), small circle (<)
    iax.add_patch(Circle((3.2, 3.8), 1.65, facecolor="white", edgecolor="black", linewidth=1.5))
    iax.text(3.2, 3.8, "30", ha="center", va="center", fontsize=9.0, fontweight="bold")
    iax.text(5.2, 3.8, ">", ha="center", va="center", fontsize=14.0, fontweight="bold")
    iax.add_patch(Circle((7.2, 3.8), 1.25, facecolor="white", edgecolor="black", linewidth=1.5))
    iax.text(7.2, 3.8, "31", ha="center", va="center", fontsize=9.0, fontweight="bold")
    iax.text(3.2, 1.3, "+X", ha="center", va="center", fontsize=9.0, fontweight="bold")
    iax.text(7.2, 1.3, "-X", ha="center", va="center", fontsize=9.0, fontweight="bold")
  elif mode == "tdc_sync":
    # Crankpin UP + cam lobes horizontal/down (0 deg TDC)
    iax.add_patch(Circle((3.0, 3.6), 1.4, facecolor="white", edgecolor="black", linewidth=1.4))
    iax.add_patch(Circle((3.0, 4.4), 0.45, facecolor="black", edgecolor="black"))
    iax.annotate("", xy=(3.0, 6.8), xytext=(3.0, 5.1), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.3", lw=1.6, color="black"))
    iax.text(3.0, 1.3, "0°", ha="center", va="center", fontsize=10.5, fontweight="bold")
    # 14T -> 24T -> 28T mesh schematic
    for gy, gr in ((2.0, 0.65), (3.6, 0.95), (5.5, 1.1)):
      iax.add_patch(Circle((7.2, gy), gr, facecolor="white", edgecolor="black", linewidth=1.3))
    iax.text(7.2, 0.7, "2:1", ha="center", va="center", fontsize=9.5, fontweight="bold")


def _build_manual_steps() -> tuple[_ManualStepSpec, ...]:
  """Return the 11 declarative IKEA-style pictorial assembly step specifications."""
  return (
      # Step 1: Conrod + Cap around Crankpin
      _ManualStepSpec(
          step_num=1,
          view_dir=(1.05, -1.25, 0.65),
          parts=(
              _StepPartSpec("kit_crankpin", (0.0, 0.0, 0.0)),
              _StepPartSpec("kit_conrod_beam", (0.0, 0.0, 22.0)),
              _StepPartSpec("kit_conrod_cap", (0.0, 0.0, -34.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, -76.0), (0.0, 0.0, -108.0), snap_click=False),
              _MotionCue((-22.0, 0.0, -162.0), (-22.0, 0.0, -135.0), snap_click=True),
              _MotionCue((22.0, 0.0, -162.0), (22.0, 0.0, -135.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("04", (0.0, 0.0, -25.0), (0.26, 0.10)),
              _CalloutSpec("03", (0.0, -10.0, -132.0), (-0.28, 0.02)),
              _CalloutSpec("05", (0.0, 0.0, -173.0), (0.26, -0.08)),
          ),
          inset_badge="03",
          inset_draw_mode="crankpin_dflat",
      ),
      # Step 2: Crank Webs + Main Bushings + Flywheel
      _ManualStepSpec(
          step_num=2,
          view_dir=(-1.10, -1.30, 0.65),
          parts=(
              _StepPartSpec("kit_crankpin", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_conrod_beam", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_conrod_cap", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crank_left", (0.0, -40.0, 0.0)),
              _StepPartSpec("kit_crank_right", (0.0, 40.0, 0.0)),
              _StepPartSpec("kit_main_bushing_left", (0.0, -82.0, 0.0)),
              _StepPartSpec("kit_main_bushing_right", (0.0, 82.0, 0.0)),
              _StepPartSpec("kit_flywheel", (0.0, -135.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, -68.0, -132.0), (0.0, -28.0, -132.0), snap_click=True),
              _MotionCue((0.0, 68.0, -132.0), (0.0, 28.0, -132.0), snap_click=True),
              _MotionCue((0.0, -116.0, -159.0), (0.0, -86.0, -159.0), snap_click=False),
              _MotionCue((0.0, 116.0, -159.0), (0.0, 86.0, -159.0), snap_click=False),
              _MotionCue((0.0, -180.0, -159.0), (0.0, -124.0, -159.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("02", (0.0, 92.0, -182.0), (-0.16, -0.14)),
              _CalloutSpec("08", (0.0, 116.0, -145.0), (-0.16, 0.18), qty=2),
              _CalloutSpec("01", (0.0, -92.0, -182.0), (0.02, -0.22)),
              _CalloutSpec("09", (0.0, -210.0, -120.0), (0.18, -0.06)),
          ),
          inset_badge="08",
          inset_draw_mode="bushing_key_up",
      ),
      # Step 3: Piston + Wrist Pin
      _ManualStepSpec(
          step_num=3,
          view_dir=(-1.05, -1.25, 0.70),
          parts=(
              _StepPartSpec("kit_crankpin", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_conrod_beam", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_conrod_cap", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crank_left", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crank_right", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_piston", (0.0, 0.0, 56.0)),
              _StepPartSpec("kit_wrist_pin", (0.0, -76.0, 56.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, 28.0), (0.0, 0.0, -12.0), snap_click=False),
              _MotionCue((0.0, -68.0, 32.0), (0.0, -34.0, 32.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("06", (0.0, 0.0, 48.0), (-0.24, 0.12)),
              _CalloutSpec("07", (0.0, -82.0, 32.0), (0.24, 0.06)),
          ),
      ),
      # Step 4: Crankcase Halves + Sump Pan
      _ManualStepSpec(
          step_num=4,
          view_dir=(-1.10, -1.30, 0.65),
          parts=(
              _StepPartSpec("kit_crank_left", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crank_right", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crankpin", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_conrod_beam", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_conrod_cap", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_piston", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_main_bushing_left", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_main_bushing_right", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_flywheel", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crankcase_left", (0.0, -58.0, 0.0)),
              _StepPartSpec("kit_crankcase_right", (0.0, 58.0, 0.0)),
              _StepPartSpec("kit_sump_pan", (0.0, 0.0, -62.0)),
          ),
          cues=(
              _MotionCue((0.0, -72.0, -160.0), (0.0, -28.0, -160.0), snap_click=True),
              _MotionCue((0.0, 72.0, -160.0), (0.0, 28.0, -160.0), snap_click=True),
              _MotionCue((0.0, 0.0, -285.0), (0.0, 0.0, -242.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("12", (40.0, 82.0, -120.0), (-0.22, 0.12)),
              _CalloutSpec("11", (-40.0, -82.0, -120.0), (0.24, 0.12)),
              _CalloutSpec("13", (0.0, 0.0, -315.0), (0.24, -0.08)),
          ),
      ),
      # Step 5: Cylinder Block over Piston
      _ManualStepSpec(
          step_num=5,
          view_dir=(-1.05, -1.30, 0.65),
          parts=(
              _StepPartSpec("kit_crankcase_left", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crankcase_right", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_sump_pan", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_piston", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_flywheel", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cylinder_block", (0.0, 0.0, 68.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, -15.0), (0.0, 0.0, -75.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("14", (-35.0, -20.0, 40.0), (-0.24, 0.12)),
          ),
      ),
      # Step 6: Populate Cylinder Head Valves, Springs & Retainers
      _ManualStepSpec(
          step_num=6,
          view_dir=(1.05, -1.25, 0.72),
          parts=(
              _StepPartSpec("kit_cylinder_head", (0.0, 0.0, 0.0)),
              _StepPartSpec("kit_valve_intake", (14.0, 0.0, -56.0)),
              _StepPartSpec("kit_valve_exhaust", (-14.0, 0.0, -56.0)),
              _StepPartSpec("kit_valve_spring_intake", (14.0, 0.0, 48.0)),
              _StepPartSpec("kit_valve_spring_exhaust", (-14.0, 0.0, 48.0)),
              _StepPartSpec("kit_spring_retainer_intake", (24.0, 0.0, 92.0)),
              _StepPartSpec("kit_spring_retainer_exhaust", (-24.0, 0.0, 92.0)),
          ),
          cues=(
              _MotionCue((26.0, 0.0, -32.0), (26.0, 0.0, 8.0), snap_click=False),
              _MotionCue((-26.0, 0.0, -32.0), (-26.0, 0.0, 8.0), snap_click=False),
              _MotionCue((34.0, 0.0, 128.0), (34.0, 0.0, 68.0), snap_click=True),
              _MotionCue((-34.0, 0.0, 128.0), (-34.0, 0.0, 68.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("15", (0.0, -55.0, 26.0), (-0.26, -0.02)),
              _CalloutSpec("30", (28.0, 0.0, -30.0), (0.24, -0.12)),
              _CalloutSpec("31", (-28.0, 0.0, -30.0), (-0.24, -0.12)),
              _CalloutSpec("32", (36.0, 0.0, 108.0), (0.26, 0.02), qty=2),
              _CalloutSpec("33", (-42.0, 0.0, 165.0), (-0.24, 0.12), qty=2),
          ),
          inset_badge=None,
          inset_draw_mode="valve_intake_exhaust",
      ),
      # Step 7: Mount Head onto Block + Spark Plug + Intake Carb
      _ManualStepSpec(
          step_num=7,
          view_dir=(-1.10, -1.25, 0.65),
          parts=(
              _StepPartSpec("kit_cylinder_block", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crankcase_left", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crankcase_right", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cylinder_head", (0.0, 0.0, 52.0)),
              _StepPartSpec("kit_spark_plug", (0.0, -52.0, 74.0)),
              _StepPartSpec("kit_intake_carb_unit", (64.0, 0.0, 52.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, 48.0), (0.0, 0.0, 6.0), snap_click=True),
              _MotionCue((0.0, -82.0, 96.0), (0.0, -44.0, 76.0), snap_click=True),
              _MotionCue((118.0, 0.0, 86.0), (62.0, 0.0, 86.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("15", (-45.0, 0.0, 86.0), (-0.22, 0.12)),
              _CalloutSpec("21", (0.0, -96.0, 102.0), (0.24, -0.02)),
              _CalloutSpec("20", (165.0, 0.0, 100.0), (0.22, 0.12)),
          ),
      ),
      # Step 8: Cam Tower, Camshaft, Lobes & Rockers
      _ManualStepSpec(
          step_num=8,
          view_dir=(-0.95, -1.35, 0.68),
          parts=(
              _StepPartSpec("kit_cam_tower", (0.0, 0.0, 0.0)),
              _StepPartSpec("kit_camshaft_core", (0.0, -78.0, 0.0)),
              _StepPartSpec("kit_cam_lobes", (0.0, 0.0, 54.0)),
              _StepPartSpec("kit_rocker_arm_intake", (0.0, 0.0, 62.0)),
              _StepPartSpec("kit_rocker_arm_exhaust", (0.0, 0.0, 62.0)),
              _StepPartSpec("kit_rocker_shaft_intake", (0.0, -68.0, 0.0)),
              _StepPartSpec("kit_rocker_shaft_exhaust", (0.0, -68.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, -68.0, 76.5), (0.0, -28.0, 76.5), snap_click=False),
              _MotionCue((0.0, 0.0, 128.0), (0.0, 0.0, 92.0), snap_click=False),
              _MotionCue((19.5, -72.0, 100.0), (19.5, -34.0, 100.0), snap_click=False),
              _MotionCue((-19.5, -72.0, 100.0), (-19.5, -34.0, 100.0), snap_click=False),
          ),
          callouts=(
              _CalloutSpec("16", (-45.0, 20.0, 78.0), (-0.26, -0.04)),
              _CalloutSpec("26", (0.0, -90.0, 76.5), (-0.22, -0.14)),
              _CalloutSpec("27", (0.0, 0.0, 136.0), (0.24, 0.04)),
              _CalloutSpec("29", (20.0, 0.0, 155.0), (0.22, 0.16), qty=2),
              _CalloutSpec("28", (-19.5, -88.0, 100.0), (-0.26, 0.14), qty=2),
          ),
      ),
      # Step 9: Mount Cam Tower + 5-Gear 2:1 Timing Train (+Y Tunnel)
      _ManualStepSpec(
          step_num=9,
          view_dir=(0.95, 1.35, 0.55),
          parts=(
              _StepPartSpec("kit_crankcase_left", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crankcase_right", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cylinder_block", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cylinder_head", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cam_tower", (0.0, 0.0, 38.0)),
              _StepPartSpec("kit_timing_idler_pin_1", (0.0, 42.0, 0.0)),
              _StepPartSpec("kit_timing_idler_pin_2", (0.0, 42.0, 0.0)),
              _StepPartSpec("kit_timing_idler_pin_3", (0.0, 42.0, 0.0)),
              _StepPartSpec("kit_timing_gear_crank_14t", (0.0, 82.0, 0.0)),
              _StepPartSpec("kit_timing_gear_idler_24t_1", (0.0, 82.0, 0.0)),
              _StepPartSpec("kit_timing_gear_idler_24t_2", (0.0, 82.0, 0.0)),
              _StepPartSpec("kit_timing_gear_idler_24t_3", (0.0, 82.0, 0.0)),
              _StepPartSpec("kit_timing_gear_cam_28t", (0.0, 82.0, 38.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, 86.0), (0.0, 0.0, 52.0), snap_click=True),
              _MotionCue((0.0, 128.0, -159.0), (0.0, 56.0, -159.0), snap_click=False),
              _MotionCue((0.0, 128.0, -50.2), (0.0, 56.0, -50.2), snap_click=False),
              _MotionCue((0.0, 128.0, 114.5), (0.0, 56.0, 76.5), snap_click=False),
          ),
          callouts=(
              _CalloutSpec("16", (-45.0, 0.0, 125.0), (-0.26, 0.08)),
              _CalloutSpec("24", (0.0, 138.0, 114.5), (0.24, 0.10)),
              _CalloutSpec("23", (0.0, 138.0, -50.2), (0.26, 0.02), qty=3),
              _CalloutSpec("25", (0.0, 96.0, -110.8), (0.26, -0.06), qty=3),
              _CalloutSpec("22", (0.0, 138.0, -159.0), (0.22, -0.14)),
          ),
          inset_badge=None,
          inset_draw_mode="tdc_sync",
          inset_rect=(0.045, 0.10, 0.21, 0.22),
      ),
      # Step 10: Cam Cover & Right Timing Cover
      _ManualStepSpec(
          step_num=10,
          view_dir=(1.00, 1.35, 0.62),
          parts=(
              _StepPartSpec("kit_crankcase_left", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crankcase_right", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_sump_pan", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cylinder_block", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cylinder_head", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cam_tower", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_timing_gear_crank_14t", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_timing_gear_idler_24t_1", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_timing_gear_idler_24t_2", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_timing_gear_idler_24t_3", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_timing_gear_cam_28t", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cam_cover", (0.0, 0.0, 56.0)),
              _StepPartSpec("kit_right_timing_cover", (0.0, 68.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, 0.0, 158.0), (0.0, 0.0, 110.0), snap_click=True),
              _MotionCue((0.0, 122.0, -40.0), (0.0, 62.0, -40.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("17", (0.0, 0.0, 175.0), (-0.24, 0.12)),
              _CalloutSpec("18", (0.0, 134.0, -20.0), (0.24, 0.04)),
          ),
      ),
      # Step 11: Fan Shroud, Hand Crank & CW Spin
      _ManualStepSpec(
          step_num=11,
          view_dir=(1.45, -0.25, 0.55),
          parts=(
              _StepPartSpec("kit_crankcase_left", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_crankcase_right", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_sump_pan", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_flywheel", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cylinder_block", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cylinder_head", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cam_tower", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_cam_cover", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_right_timing_cover", (0.0, 0.0, 0.0), is_context=True),
              _StepPartSpec("kit_fan_shroud", (0.0, -72.0, 0.0)),
              _StepPartSpec("kit_hand_crank", (0.0, 68.0, 0.0)),
          ),
          cues=(
              _MotionCue((0.0, -162.0, -159.0), (0.0, -96.0, -159.0), snap_click=True),
              _MotionCue((0.0, 152.0, -159.0), (0.0, 86.0, -159.0), snap_click=True),
          ),
          callouts=(
              _CalloutSpec("19", (0.0, -172.0, -135.0), (-0.22, 0.06)),
              _CalloutSpec("10", (0.0, 168.0, -185.0), (0.22, -0.06)),
          ),
          extra_rotation_cue=(0.0, 178.0, -159.0),
      ),
  )


def _render_cover_page(
    pdf: PdfPages,
    cfg: PrintKitConfig,
    asm_parts: Mapping[str, KitPart],
    total_pages: int,
    part_colors: Optional[Mapping[str, str]] = None,
) -> None:
  """Render Page 1: IKEA-style cover with full engine CAD line-art and tool-free icons."""
  fig = plt.figure(figsize=(PAGE_WIDTH_IN, PAGE_HEIGHT_IN), facecolor="white")

  # Title block (top-left)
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

  # Part ID range badge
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

  # Full assembled engine isometric view on right half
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

  # Tool-free icons at bottom-left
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

    # Inventory header icon (3 stacked squares + 01..33)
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

      # ID badge (top-left) and qty badge (top-right)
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
    step: _ManualStepSpec,
    scale: float,
    asm_parts: Mapping[str, KitPart],
    page_num: int,
    total_pages: int,
) -> None:
  """Render one crisp monochrome IKEA-style exploded assembly step page."""
  fig = plt.figure(figsize=(PAGE_WIDTH_IN, PAGE_HEIGHT_IN), facecolor="white")
  ax = fig.add_axes([0.06, 0.06, 0.88, 0.86])
  ax.set_facecolor("white")

  context_shapes: list[Part] = []
  active_shapes: list[Part] = []
  for spec in step.parts:
    part = asm_parts[spec.asm_key].part
    ox, oy, oz = (c * scale for c in spec.offset_unscaled)
    if abs(ox) > 1.0e-6 or abs(oy) > 1.0e-6 or abs(oz) > 1.0e-6:
      part = part.translate((ox, oy, oz))
    if spec.is_context:
      context_shapes.append(part)
    else:
      active_shapes.append(part)

  all_shapes = context_shapes + active_shapes
  all_lines, x_ax, y_ax = _extract_hlr_polylines(all_shapes, view_dir=step.view_dir, deflection=DEFAULT_HLR_DEFLECTION_MM)
  # Separate context vs active line weights cleanly when context parts exist
  if context_shapes:
    ctx_lines, _, _ = _extract_hlr_polylines(context_shapes, view_dir=step.view_dir, deflection=DEFAULT_HLR_DEFLECTION_MM)
    act_lines, _, _ = _extract_hlr_polylines(active_shapes, view_dir=step.view_dir, deflection=DEFAULT_HLR_DEFLECTION_MM)
    ax.add_collection(
        LineCollection(all_lines, colors="black", linewidths=PRIMARY_LW, capstyle="round", joinstyle="round", zorder=4)
    )
    # Faintly soften purely context outlines? Keep pure monochrome: draw context thinner by overlaying white?
    # Actually HLR on all_shapes handles inter-part occlusion accurately, so drawing all_lines at PRIMARY_LW
    # gives exact solid occlusion; draw active-only outlines slightly bolder for visual pop!
    _ = ctx_lines
    ax.add_collection(
        LineCollection(act_lines, colors="black", linewidths=PRIMARY_LW * 1.15, capstyle="round", joinstyle="round", zorder=5)
    )
  else:
    ax.add_collection(
        LineCollection(all_lines, colors="black", linewidths=PRIMARY_LW * 1.1, capstyle="round", joinstyle="round", zorder=5)
    )

  # Project motion cues & callout anchors before fitting bounds so badges never clip
  cue_pts: list[tuple[float, float]] = []
  for cue in step.cues:
    p_from = _project_pt([c * scale for c in cue.from_3d_unscaled], x_ax, y_ax)
    p_to = _project_pt([c * scale for c in cue.to_3d_unscaled], x_ax, y_ax)
    cue_pts.extend([p_from, p_to])

  geom_bounds = _bounds_of_polylines(all_lines, [cue_pts] if cue_pts else [])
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

  bounds = _bounds_of_polylines(all_lines, [cue_pts] if cue_pts else [], [callout_pts] if callout_pts else [])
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
    ax.add_patch(Arc((rx, ry), 2.0 * r_arc, 2.0 * r_arc, angle=0, theta1=45, theta2=315, color="black", linewidth=1.6, clip_on=False, zorder=12))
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
    _draw_callout_badge(ax, anchor, badge_xy, callout.part_id, callout.qty, radius_data=badge_r)

  ax.axis("off")

  if step.inset_draw_mode is not None:
    _draw_inset_box(fig, step.inset_draw_mode, step.inset_badge, rect=step.inset_rect)

  _draw_page_chrome(fig, page_num=page_num, total_pages=total_pages, badge_text=str(step.step_num))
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
  """Generate the IKEA-style monochrome CAD line-art PDF assembly manual at ``output_path``."""
  from openengine.printing.kit_assembly import build_full_kit_assembly_parts, build_full_kit_parts

  resolved_bom = bom_parts if bom_parts is not None else build_full_kit_parts(cfg)
  resolved_asm = asm_parts if asm_parts is not None else build_full_kit_assembly_parts(cfg, crank_angle_deg=0.0)
  steps = _build_manual_steps()
  ordered_count = sum(1 for k in CANONICAL_PART_ORDER if k in resolved_bom)
  inventory_pages = max(1, (ordered_count + INVENTORY_PER_PAGE - 1) // INVENTORY_PER_PAGE)
  total_pages = 1 + inventory_pages + len(steps)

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
    for idx, step in enumerate(steps):
      _render_step_page(
          pdf,
          step=step,
          scale=cfg.scale,
          asm_parts=resolved_asm,
          page_num=2 + inventory_pages + idx,
          total_pages=total_pages,
      )

  return target_path


__all__ = [
    "generate_assembly_manual_pdf",
    "get_part_id",
]
