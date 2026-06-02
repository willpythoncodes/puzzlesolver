"""Jigsaw Cutter: Cut a source image into interlocking jigsaw puzzle pieces.

Uses cubic Bézier curves to generate realistic tab/blank edge shapes
matching the profile of commercial 1000-piece puzzles.

Industry-standard piece anatomy:
  - Tab (knob): convex protrusion with a narrow neck and rounded head
  - Blank (socket): matching concave cavity
  - Flat: straight edge (border pieces only)
  - Each internal edge is randomly assigned tab or blank direction
  - Adjacent pieces always have complementary edges (tab ↔ blank)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
from scipy.interpolate import CubicSpline


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class JigsawPiece:
    """Represents a single cut jigsaw puzzle piece."""
    piece_id: int
    grid_row: int
    grid_col: int
    mask: np.ndarray              # binary mask (piece shape)
    image_bgr: np.ndarray         # BGR pixels (full crop, bg=0 outside mask)
    contour: np.ndarray           # (N,2) boundary points in crop coords
    bbox_in_source: Tuple[int, int, int, int]  # (x, y, w, h) in source image
    edge_types: Dict[str, str]    # {top, right, bottom, left} → 'tab'|'blank'|'flat'
    neighbors: Dict[str, Optional[int]]  # {top, right, bottom, left} → piece_id or None


# ---------------------------------------------------------------------------
# Bézier-curve tab profile generator
# ---------------------------------------------------------------------------

def _generate_tab_profile(
    n_points: int = 80,
    tab_height: float = 0.25,
    head_width: float = 0.50,
    neck_width: float = 0.28,
    asymmetry: float = 0.0,
    rng: Optional[np.random.RandomState] = None,
) -> np.ndarray:
    """Generate a normalized tab profile as (n_points, 2) array.

    The profile goes from (0, 0) to (1, 0) with the tab protruding
    in the +y direction. The caller flips y for blanks.

    The classic jigsaw tab has:
      - Straight approach from start
      - Slight inward dip (neck)
      - Outward bulge (head)
      - Symmetric return

    Args:
        n_points: Number of output points.
        tab_height: How far the tab protrudes (fraction of edge length).
        head_width: Width of the rounded head (fraction of edge length).
        neck_width: Width of the narrow neck (fraction of edge length).
        asymmetry: Lateral offset of tab center from 0.5 (±).
        rng: Random state for slight shape variation.

    Returns:
        (n_points, 2) array of (x, y) points.
    """
    center = 0.5 + asymmetry

    # Key control points defining the tab silhouette.
    # x = position along edge [0, 1], y = perpendicular displacement
    half_neck = neck_width / 2
    half_head = head_width / 2
    neck_depth = tab_height * 0.12  # slight inward dip at neck

    # Add subtle randomness to make each tab unique
    if rng is not None:
        jitter = rng.uniform(-0.01, 0.01, size=6)
    else:
        jitter = np.zeros(6)

    control_x = [
        0.0,
        center - half_head - 0.06 + jitter[0],   # approach end
        center - half_neck - 0.02 + jitter[1],    # neck outer start
        center - half_neck + jitter[2],            # neck inner
        center - half_head * 0.85,                 # head start (wider than neck)
        center - half_head * 0.70,                 # head mid
        center,                                     # head top center
        center + half_head * 0.70,                 # head mid (return)
        center + half_head * 0.85,                 # head end
        center + half_neck + jitter[3],            # neck inner (return)
        center + half_neck + 0.02 + jitter[4],     # neck outer end
        center + half_head + 0.06 + jitter[5],     # departure start
        1.0,
    ]

    control_y = [
        0.0,
        0.0,
        -neck_depth,                                # slight inward dip
        -neck_depth * 0.5,                          # transition
        tab_height * 0.65,                          # head rise
        tab_height * 0.95,                          # approaching top
        tab_height * 1.02,                          # top center (slight overshoot)
        tab_height * 0.95,                          # descending
        tab_height * 0.65,                          # head fall
        -neck_depth * 0.5,                          # transition back
        -neck_depth,                                # neck dip (return)
        0.0,
        0.0,
    ]

    # Clamp x values to [0, 1]
    control_x = np.clip(control_x, 0.0, 1.0)

    # Interpolate with cubic spline for smoothness
    t_control = np.linspace(0, 1, len(control_x))
    t_output = np.linspace(0, 1, n_points)

    cs_x = CubicSpline(t_control, control_x, bc_type='clamped')
    cs_y = CubicSpline(t_control, control_y, bc_type='clamped')

    profile = np.column_stack([cs_x(t_output), cs_y(t_output)])

    # Ensure endpoints are exactly (0,0) and (1,0)
    profile[0] = [0.0, 0.0]
    profile[-1] = [1.0, 0.0]

    return profile


def _randomize_tab_params(
    rng: np.random.RandomState,
) -> Dict[str, float]:
    """Generate random parameters for a tab within realistic ranges."""
    return {
        'tab_height': rng.uniform(0.20, 0.30),
        'head_width': rng.uniform(0.40, 0.55),
        'neck_width': rng.uniform(0.22, 0.35),
        'asymmetry': rng.uniform(-0.03, 0.03),
    }


# ---------------------------------------------------------------------------
# Edge generation for the full grid
# ---------------------------------------------------------------------------

@dataclass
class EdgeInfo:
    """Describes one edge between two adjacent pieces."""
    profile: np.ndarray   # (N, 2) normalized tab profile
    direction: int         # +1 = tab protrudes toward piece with higher index, -1 = opposite


def generate_grid_edges(
    rows: int,
    cols: int,
    seed: int = 42,
    profile_points: int = 80,
) -> Tuple[List[List[Optional[EdgeInfo]]], List[List[Optional[EdgeInfo]]]]:
    """Pre-generate all edge profiles for a rows×cols jigsaw grid.

    Returns:
        h_edges: [rows+1][cols] — horizontal edges. h_edges[r][c] is the
                 edge along the top of piece (r,c) / bottom of piece (r-1,c).
                 Border edges (r=0 and r=rows) are None (flat).
        v_edges: [rows][cols+1] — vertical edges. v_edges[r][c] is the
                 edge along the left of piece (r,c) / right of piece (r,c-1).
                 Border edges (c=0 and c=cols) are None (flat).
    """
    rng = np.random.RandomState(seed)

    # Horizontal edges: rows+1 rows (including top and bottom borders)
    h_edges: List[List[Optional[EdgeInfo]]] = []
    for r in range(rows + 1):
        row_edges = []
        for c in range(cols):
            if r == 0 or r == rows:
                row_edges.append(None)  # flat border
            else:
                params = _randomize_tab_params(rng)
                profile = _generate_tab_profile(
                    n_points=profile_points, rng=rng, **params
                )
                direction = rng.choice([-1, 1])
                row_edges.append(EdgeInfo(profile=profile, direction=direction))
        h_edges.append(row_edges)

    # Vertical edges: rows rows, cols+1 columns
    v_edges: List[List[Optional[EdgeInfo]]] = []
    for r in range(rows):
        col_edges = []
        for c in range(cols + 1):
            if c == 0 or c == cols:
                col_edges.append(None)  # flat border
            else:
                params = _randomize_tab_params(rng)
                profile = _generate_tab_profile(
                    n_points=profile_points, rng=rng, **params
                )
                direction = rng.choice([-1, 1])
                col_edges.append(EdgeInfo(profile=profile, direction=direction))
        v_edges.append(col_edges)

    return h_edges, v_edges


# ---------------------------------------------------------------------------
# Piece boundary construction
# ---------------------------------------------------------------------------

def _edge_to_points(
    edge_info: Optional[EdgeInfo],
    start: np.ndarray,
    end: np.ndarray,
    direction_sign: int,
) -> np.ndarray:
    """Convert an edge profile to actual pixel coordinates.

    Args:
        edge_info: The edge profile, or None for a flat edge.
        start: (x, y) start point in source image coordinates.
        end: (x, y) end point in source image coordinates.
        direction_sign: +1 or -1 to flip the tab direction for the "other"
                        piece sharing this edge.

    Returns:
        (N, 2) array of (x, y) points along this edge.
    """
    if edge_info is None:
        # Flat edge: just a straight line
        return np.array([start, end], dtype=np.float64)

    profile = edge_info.profile.copy()

    # Flip y if needed (blank = negative of tab)
    profile[:, 1] *= edge_info.direction * direction_sign

    # Transform from normalized [0,1]×[-h,+h] to source image coordinates.
    # The edge goes from 'start' to 'end'.
    edge_vec = end - start
    edge_len = np.linalg.norm(edge_vec)

    if edge_len < 1e-6:
        return np.array([start, end], dtype=np.float64)

    # Unit vectors along and perpendicular to the edge
    tangent = edge_vec / edge_len
    normal = np.array([-tangent[1], tangent[0]])

    # Scale profile from normalized to pixel coordinates
    points = np.zeros_like(profile)
    points[:, 0] = start[0] + profile[:, 0] * edge_vec[0] + profile[:, 1] * edge_len * normal[0]
    points[:, 1] = start[1] + profile[:, 0] * edge_vec[1] + profile[:, 1] * edge_len * normal[1]

    return points


def build_piece_boundary(
    row: int,
    col: int,
    piece_w: float,
    piece_h: float,
    h_edges: List[List[Optional[EdgeInfo]]],
    v_edges: List[List[Optional[EdgeInfo]]],
) -> np.ndarray:
    """Construct the closed boundary polygon for piece (row, col).

    The piece occupies the region:
      x: [col*piece_w, (col+1)*piece_w]
      y: [row*piece_h, (row+1)*piece_h]

    Edges are composed in order: top → right → bottom (reversed) → left (reversed).

    Returns:
        (N, 2) array of (x, y) boundary points in source image coordinates.
    """
    x0 = col * piece_w
    y0 = row * piece_h
    x1 = (col + 1) * piece_w
    y1 = (row + 1) * piece_h

    # Top edge: from (x0, y0) to (x1, y0)
    # This is h_edges[row][col]. For the piece below, tab direction is +1;
    # for the piece above, it's -1. Since this is the TOP of piece (row, col),
    # the tab should protrude upward (into the piece above) = direction_sign = +1
    top = _edge_to_points(
        h_edges[row][col],
        np.array([x0, y0]),
        np.array([x1, y0]),
        direction_sign=+1,
    )

    # Right edge: from (x1, y0) to (x1, y1)
    # This is v_edges[row][col+1]. For the piece to the right, direction is -1;
    # for this piece, direction is +1.
    right = _edge_to_points(
        v_edges[row][col + 1],
        np.array([x1, y0]),
        np.array([x1, y1]),
        direction_sign=+1,
    )

    # Bottom edge: from (x1, y1) to (x0, y1) — reversed direction
    # This is h_edges[row+1][col], traversed right-to-left.
    bottom_fwd = _edge_to_points(
        h_edges[row + 1][col],
        np.array([x0, y1]),
        np.array([x1, y1]),
        direction_sign=-1,
    )
    bottom = bottom_fwd[::-1]  # reverse to go right→left

    # Left edge: from (x0, y1) to (x0, y0) — reversed direction
    # This is v_edges[row][col], traversed bottom-to-top.
    left_fwd = _edge_to_points(
        v_edges[row][col],
        np.array([x0, y0]),
        np.array([x0, y1]),
        direction_sign=-1,
    )
    left = left_fwd[::-1]  # reverse to go bottom→top

    # Concatenate, removing duplicate endpoints between segments
    segments = [top, right[1:], bottom[1:], left[1:]]
    boundary = np.vstack(segments)

    return boundary


# ---------------------------------------------------------------------------
# Full puzzle cutting
# ---------------------------------------------------------------------------

def cut_puzzle(
    source_bgr: np.ndarray,
    rows: int = 25,
    cols: int = 40,
    seed: int = 42,
    profile_points: int = 80,
    margin_px: int = 5,
) -> List[JigsawPiece]:
    """Cut a source image into a grid of interlocking jigsaw pieces.

    Args:
        source_bgr: Source image (BGR, any size — will be cropped to fit grid).
        rows: Number of piece rows.
        cols: Number of piece columns.
        seed: Random seed for edge shape generation.
        profile_points: Number of points per edge profile curve.
        margin_px: Extra margin around each piece crop (for tab overhang).

    Returns:
        List of JigsawPiece objects, one per grid cell, ordered row-major.
    """
    img_h, img_w = source_bgr.shape[:2]

    # Compute piece dimensions (integer pixel grid)
    piece_w = img_w / cols
    piece_h = img_h / rows

    # Generate all edge profiles
    h_edges, v_edges = generate_grid_edges(rows, cols, seed=seed,
                                            profile_points=profile_points)

    pieces: List[JigsawPiece] = []

    for r in range(rows):
        for c in range(cols):
            pid = r * cols + c

            # Build boundary polygon in source image coordinates
            boundary = build_piece_boundary(r, c, piece_w, piece_h,
                                             h_edges, v_edges)

            # Compute bounding box of the boundary (with margin)
            bx_min = max(0, int(np.floor(boundary[:, 0].min())) - margin_px)
            by_min = max(0, int(np.floor(boundary[:, 1].min())) - margin_px)
            bx_max = min(img_w, int(np.ceil(boundary[:, 0].max())) + margin_px)
            by_max = min(img_h, int(np.ceil(boundary[:, 1].max())) + margin_px)
            bw = bx_max - bx_min
            bh = by_max - by_min

            if bw <= 0 or bh <= 0:
                continue

            # Shift boundary to crop-local coordinates
            boundary_local = boundary.copy()
            boundary_local[:, 0] -= bx_min
            boundary_local[:, 1] -= by_min

            # Create mask by filling the boundary polygon
            mask = np.zeros((bh, bw), dtype=np.uint8)
            pts = boundary_local.astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 255)

            # Extract crop from source image
            crop = source_bgr[by_min:by_max, bx_min:bx_max].copy()
            # Zero out pixels outside the mask
            crop[mask == 0] = 0

            # Determine edge types
            edge_types = {}
            edge_types['top'] = 'flat' if h_edges[r][c] is None else (
                'tab' if h_edges[r][c].direction > 0 else 'blank'
            )
            edge_types['bottom'] = 'flat' if h_edges[r + 1][c] is None else (
                'blank' if h_edges[r + 1][c].direction > 0 else 'tab'
            )
            edge_types['left'] = 'flat' if v_edges[r][c] is None else (
                'blank' if v_edges[r][c].direction > 0 else 'tab'
            )
            edge_types['right'] = 'flat' if v_edges[r][c + 1] is None else (
                'tab' if v_edges[r][c + 1].direction > 0 else 'blank'
            )

            # Determine neighbors
            neighbors = {
                'top': (r - 1) * cols + c if r > 0 else None,
                'bottom': (r + 1) * cols + c if r < rows - 1 else None,
                'left': r * cols + (c - 1) if c > 0 else None,
                'right': r * cols + (c + 1) if c < cols - 1 else None,
            }

            # Extract contour from the mask
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_NONE)
            if contours:
                contour = max(contours, key=lambda c: len(c)).reshape(-1, 2).astype(np.float64)
            else:
                contour = boundary_local

            pieces.append(JigsawPiece(
                piece_id=pid,
                grid_row=r,
                grid_col=c,
                mask=mask,
                image_bgr=crop,
                contour=contour,
                bbox_in_source=(bx_min, by_min, bw, bh),
                edge_types=edge_types,
                neighbors=neighbors,
            ))

    return pieces


def render_cutting_grid(
    source_bgr: np.ndarray,
    rows: int = 25,
    cols: int = 40,
    seed: int = 42,
    line_color: Tuple[int, int, int] = (0, 255, 0),
    line_thickness: int = 1,
) -> np.ndarray:
    """Render the cutting grid overlaid on the source image for debugging.

    Draws all edge curves on top of the source image.
    """
    canvas = source_bgr.copy()
    img_h, img_w = source_bgr.shape[:2]
    piece_w = img_w / cols
    piece_h = img_h / rows

    h_edges, v_edges = generate_grid_edges(rows, cols, seed=seed)

    # Draw horizontal edges
    for r in range(rows + 1):
        for c in range(cols):
            x0, y0 = c * piece_w, r * piece_h
            x1, y1 = (c + 1) * piece_w, r * piece_h
            points = _edge_to_points(
                h_edges[r][c],
                np.array([x0, y0]),
                np.array([x1, y1]),
                direction_sign=+1,
            )
            pts = points.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=False,
                          color=line_color, thickness=line_thickness)

    # Draw vertical edges
    for r in range(rows):
        for c in range(cols + 1):
            x0, y0 = c * piece_w, r * piece_h
            x1, y1 = c * piece_w, (r + 1) * piece_h
            points = _edge_to_points(
                v_edges[r][c],
                np.array([x0, y0]),
                np.array([x1, y1]),
                direction_sign=+1,
            )
            pts = points.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=False,
                          color=line_color, thickness=line_thickness)

    return canvas
