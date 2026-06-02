"""Core data types shared across all puzzle-solver modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Tuple, Optional

import numpy as np
from shapely.geometry import Polygon


class EdgeType(Enum):
    """Classification of a single edge segment of a puzzle piece."""
    FLAT = "flat"
    INDENT = "indent"      # concave tab (hole)
    OUTDENT = "outdent"    # convex tab (knob)


@dataclass
class EdgeSegment:
    """One classified edge of a puzzle piece (between two consecutive corners)."""
    edge_type: EdgeType
    contour_points: np.ndarray    # Nx2 array of (x, y) points along this edge
    corner_start_idx: int         # index into piece contour for start corner
    corner_end_idx: int           # index into piece contour for end corner
    side_index: int               # 0=top, 1=right, 2=bottom, 3=left (approx)


@dataclass
class Piece:
    """A single segmented puzzle piece with all extracted features."""
    piece_id: int = -1
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h in full image
    mask: np.ndarray = field(default_factory=lambda: np.zeros((1, 1), dtype=np.uint8))
    crop_bgr: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 3), dtype=np.uint8))
    contour_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # Nx2
    polygon: Optional[Polygon] = None
    corners: Optional[np.ndarray] = None  # 4x2 array of corner (x,y) coords
    edges: List[EdgeSegment] = field(default_factory=list)
    # Placement state for assembly
    placed: bool = False
    placement_offset: Tuple[float, float] = (0.0, 0.0)  # global canvas position
    placement_angle: float = 0.0  # rotation in degrees


@dataclass
class MatchCandidate:
    """A scored candidate match between two piece edges."""
    piece_a_id: int
    edge_a_idx: int
    piece_b_id: int
    edge_b_idx: int
    shape_score: float    # lower = better (Hausdorff distance)
    color_score: float    # lower = better (histogram distance)
    combined_score: float # lower = better
