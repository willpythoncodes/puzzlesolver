"""Module 3: Corner detection and edge-segment classification.

Detects the four dominant corners of each puzzle piece and classifies
each edge segment between consecutive corners as flat, indent, or outdent.

Design decision: we use cv2.approxPolyDP to find a polygonal approximation
of the contour, then pick the 4 points with the sharpest angles. Corners
are then sorted by their contour index so that edge segments between
consecutive corners follow the contour traversal order.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .types import Piece, EdgeSegment, EdgeType


def _contour_centroid(contour_xy: np.ndarray) -> Tuple[float, float]:
    """Compute centroid of contour points."""
    return float(np.mean(contour_xy[:, 0])), float(np.mean(contour_xy[:, 1]))


def _angle_at_vertex(p_prev: np.ndarray, p_curr: np.ndarray, p_next: np.ndarray) -> float:
    """Compute the interior angle at p_curr formed by p_prev→p_curr→p_next.
    
    Returns angle in radians [0, π]. Smaller angle = sharper corner.
    """
    v1 = p_prev - p_curr
    v2 = p_next - p_curr
    cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    cos_a = np.clip(cos_a, -1.0, 1.0)
    return float(np.arccos(cos_a))


def detect_corners(piece: Piece, n_corners: int = 4) -> np.ndarray:
    """Detect the four dominant corners of a puzzle piece.

    Strategy:
    1. Use cv2.approxPolyDP with adaptive epsilon to get a simplified polygon
    2. Compute interior angle at each vertex of the approximation
    3. Pick the n_corners vertices with the smallest interior angles (sharpest)
    4. Map back to contour indices and sort by contour index (traversal order)

    Returns an (n_corners, 2) array of (x, y) coordinates in crop space,
    ordered by contour traversal.
    """
    contour = piece.contour_xy.astype(np.float32)
    n = len(contour)
    if n < 4:
        raise ValueError(f"Piece {piece.piece_id}: contour has < 4 points")

    # Convert to OpenCV contour format (N,1,2) for approxPolyDP
    cv_contour = contour.reshape(-1, 1, 2).astype(np.float32)
    perimeter = cv2.arcLength(cv_contour, closed=True)
    
    best_approx = None
    for eps_frac in [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.07, 0.10]:
        approx = cv2.approxPolyDP(cv_contour, eps_frac * perimeter, closed=True)
        n_verts = len(approx)
        if n_verts >= n_corners:
            best_approx = approx
            if n_verts <= 20:
                break
    
    if best_approx is None or len(best_approx) < n_corners:
        indices = [int(i * n / n_corners) for i in range(n_corners)]
        piece.corners = contour[indices].astype(np.float64)
        return piece.corners

    approx_pts = best_approx.reshape(-1, 2)
    n_verts = len(approx_pts)
    
    # Compute interior angle at each vertex
    angles = []
    for i in range(n_verts):
        p_prev = approx_pts[(i - 1) % n_verts]
        p_curr = approx_pts[i]
        p_next = approx_pts[(i + 1) % n_verts]
        angle = _angle_at_vertex(p_prev, p_curr, p_next)
        angles.append(angle)
    
    # Map each approx vertex to its nearest contour index
    approx_contour_indices = []
    for pt in approx_pts:
        dists = np.sqrt(np.sum((contour - pt) ** 2, axis=1))
        approx_contour_indices.append(int(np.argmin(dists)))
    
    # Pick n_corners vertices with smallest angles, with minimum distance constraint
    angle_order = np.argsort(angles)
    min_pixel_dist = perimeter / (n_corners * 3)
    
    selected_approx_indices = []
    for idx in angle_order:
        if len(selected_approx_indices) >= n_corners:
            break
        pt = approx_pts[idx]
        too_close = False
        for sel_idx in selected_approx_indices:
            sel_pt = approx_pts[sel_idx]
            if np.linalg.norm(pt - sel_pt) < min_pixel_dist:
                too_close = True
                break
        if not too_close:
            selected_approx_indices.append(idx)
    
    if len(selected_approx_indices) < n_corners:
        for idx in angle_order:
            if idx not in selected_approx_indices:
                selected_approx_indices.append(idx)
            if len(selected_approx_indices) >= n_corners:
                break

    # KEY FIX: Sort selected corners by their contour index so edge segments
    # follow contour traversal order. This prevents crossing the contour.
    selected_contour_idx = [approx_contour_indices[i] for i in selected_approx_indices[:n_corners]]
    sorted_order = np.argsort(selected_contour_idx)
    
    corners = approx_pts[[selected_approx_indices[i] for i in sorted_order]]
    
    piece.corners = corners.astype(np.float64)
    return piece.corners


def classify_edges(piece: Piece) -> List[EdgeSegment]:
    """Classify each of the 4 edges of a puzzle piece as flat, indent, or outdent.

    Requires that piece.corners has been populated by detect_corners().
    
    Classification method:
    - Extract contour points between consecutive corners (in traversal order)
    - Compute perpendicular deviation from the straight line connecting the corners
    - FLAT: max deviation < threshold (border piece edge)
    - INDENT: deviation toward piece center (concave — hole for a tab)
    - OUTDENT: deviation away from piece center (convex — protruding tab)
    """
    if piece.corners is None:
        raise ValueError(f"Piece {piece.piece_id}: corners not detected yet")

    contour = piece.contour_xy.astype(np.float64)
    n = len(contour)
    corners = piece.corners
    n_corners = len(corners)
    cx, cy = _contour_centroid(contour)

    # Find the closest contour indices for each corner, in contour order
    corner_indices = []
    for corner in corners:
        dists = np.sqrt(np.sum((contour - corner) ** 2, axis=1))
        corner_indices.append(int(np.argmin(dists)))

    # Sort corner indices by contour traversal order
    sorted_order = np.argsort(corner_indices)
    corner_indices = [corner_indices[i] for i in sorted_order]
    corners_sorted = corners[sorted_order]

    edges: List[EdgeSegment] = []

    for i in range(n_corners):
        idx_start = corner_indices[i]
        idx_end = corner_indices[(i + 1) % n_corners]

        # Extract contour segment between these two corners (forward direction)
        if idx_end > idx_start:
            segment = contour[idx_start:idx_end + 1]
        else:
            # Wraps around from end to start of contour
            segment = np.vstack([contour[idx_start:], contour[:idx_end + 1]])

        if len(segment) < 3:
            edges.append(EdgeSegment(
                edge_type=EdgeType.FLAT,
                contour_points=segment,
                corner_start_idx=idx_start,
                corner_end_idx=idx_end,
                side_index=i,
            ))
            continue

        # Compute deviation from the straight line connecting start and end
        p0 = segment[0].astype(np.float64)
        p1 = segment[-1].astype(np.float64)
        line_vec = p1 - p0
        line_len = np.linalg.norm(line_vec)

        if line_len < 1e-6:
            edges.append(EdgeSegment(
                edge_type=EdgeType.FLAT,
                contour_points=segment,
                corner_start_idx=idx_start,
                corner_end_idx=idx_end,
                side_index=i,
            ))
            continue

        line_unit = line_vec / line_len
        normal = np.array([-line_unit[1], line_unit[0]])
        deviations = np.dot(segment - p0, normal)
        max_dev = np.max(np.abs(deviations))
        
        # Flatness threshold: genuinely flat edges deviate by only ~1-2px
        # (pixel staircase). Tabs protrude 10-30px typically.
        flatness_abs = 5.0
        flatness_rel = line_len * 0.08
        flatness_threshold = max(flatness_abs, flatness_rel)

        if max_dev < flatness_threshold:
            edge_type = EdgeType.FLAT
        else:
            # Determine direction of the peak deviation relative to centroid
            midpoint = (p0 + p1) / 2
            centroid_dir = np.array([cx - midpoint[0], cy - midpoint[1]])
            
            max_dev_idx = np.argmax(np.abs(deviations))
            peak_dev = deviations[max_dev_idx]
            centroid_proj = np.dot(centroid_dir, normal)

            if peak_dev * centroid_proj > 0:
                # Deviation toward centroid = indent (hole)
                edge_type = EdgeType.INDENT
            else:
                # Deviation away from centroid = outdent (knob)
                edge_type = EdgeType.OUTDENT

        edges.append(EdgeSegment(
            edge_type=edge_type,
            contour_points=segment,
            corner_start_idx=idx_start,
            corner_end_idx=idx_end,
            side_index=i,
        ))

    piece.edges = edges
    return edges


def analyze_piece(piece: Piece) -> Piece:
    """Run full corner detection and edge classification on a piece."""
    detect_corners(piece)
    classify_edges(piece)
    return piece
