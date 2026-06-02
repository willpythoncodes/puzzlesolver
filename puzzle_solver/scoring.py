"""Module 4: Pairwise compatibility scoring.

Scores how well two piece edges fit together using:
1. Shape compatibility: Hausdorff distance between complementary contour shapes
2. Color compatibility: Histogram comparison of edge neighborhood regions

Lower scores = better match.
"""

from __future__ import annotations

from typing import List, Tuple, Optional

import cv2
import numpy as np
from scipy.spatial.distance import directed_hausdorff

from .types import Piece, EdgeSegment, EdgeType, MatchCandidate


def _flip_contour(points: np.ndarray) -> np.ndarray:
    """Flip a contour segment to create its complement shape.
    
    For two edges to fit together, one should be the mirror/complement
    of the other. We flip the contour along the line connecting its
    start and end points.
    """
    if len(points) < 2:
        return points.copy()
    
    p0 = points[0]
    p1 = points[-1]
    line_vec = p1 - p0
    line_len = np.linalg.norm(line_vec)
    if line_len < 1e-6:
        return points.copy()
    
    line_unit = line_vec / line_len
    normal = np.array([-line_unit[1], line_unit[0]])
    
    # Reflect each point across the line p0→p1
    flipped = points.copy()
    for i in range(len(points)):
        v = points[i] - p0
        proj = np.dot(v, normal)
        flipped[i] = points[i] - 2 * proj * normal
    
    return flipped


def _normalize_edge_contour(points: np.ndarray, n_samples: int = 50) -> np.ndarray:
    """Normalize an edge contour: translate to origin, scale to unit length,
    and resample to a fixed number of points.
    
    This allows shape comparison independent of position, size, and sampling density.
    """
    if len(points) < 2:
        return np.zeros((n_samples, 2))
    
    p0 = points[0]
    p1 = points[-1]
    
    # Translate so start is at origin
    pts = points - p0
    
    # Scale to unit edge length
    edge_len = np.linalg.norm(p1 - p0)
    if edge_len < 1e-6:
        return np.zeros((n_samples, 2))
    pts = pts / edge_len
    
    # Resample to fixed number of points
    cumulative_len = np.zeros(len(pts))
    for i in range(1, len(pts)):
        cumulative_len[i] = cumulative_len[i-1] + np.linalg.norm(pts[i] - pts[i-1])
    
    total_len = cumulative_len[-1]
    if total_len < 1e-9:
        return np.zeros((n_samples, 2))
    
    cumulative_len /= total_len
    
    target_positions = np.linspace(0, 1, n_samples)
    resampled = np.zeros((n_samples, 2))
    resampled[:, 0] = np.interp(target_positions, cumulative_len, pts[:, 0])
    resampled[:, 1] = np.interp(target_positions, cumulative_len, pts[:, 1])
    
    return resampled


def shape_score(edge_a: EdgeSegment, edge_b: EdgeSegment) -> float:
    """Compute shape compatibility between two edges using Hausdorff distance.
    
    One edge is flipped (mirrored) and both are normalized before comparison.
    Lower score = more compatible shapes (indent matches outdent).
    """
    pts_a = _normalize_edge_contour(edge_a.contour_points)
    pts_b_flipped = _flip_contour(edge_b.contour_points)
    pts_b = _normalize_edge_contour(pts_b_flipped)
    
    # Symmetric Hausdorff distance
    d_ab = directed_hausdorff(pts_a, pts_b)[0]
    d_ba = directed_hausdorff(pts_b, pts_a)[0]
    return max(d_ab, d_ba)


def _extract_edge_neighborhood(piece: Piece, edge: EdgeSegment, 
                                width_px: int = 10) -> np.ndarray:
    """Extract the pixel neighborhood along an edge for color comparison.
    
    Returns an Nx3 array of BGR pixel values from the piece's cropped image,
    sampled from a strip along the edge contour on the inside of the piece.
    """
    crop = piece.crop_bgr
    mask = piece.mask
    h, w = crop.shape[:2]
    
    if len(edge.contour_points) < 2:
        return np.zeros((0, 3), dtype=np.uint8)
    
    pixels = []
    pts = edge.contour_points
    
    # Compute inward normal at each point
    cx, cy = np.mean(piece.contour_xy[:, 0]), np.mean(piece.contour_xy[:, 1])
    
    for i in range(0, len(pts), max(1, len(pts) // 30)):
        px, py = int(round(pts[i][0])), int(round(pts[i][1]))
        
        # Sample pixels in a small region around this edge point
        for offset in range(1, width_px + 1):
            # Direction toward centroid
            dx = cx - pts[i][0]
            dy = cy - pts[i][1]
            norm = np.sqrt(dx*dx + dy*dy)
            if norm < 1e-6:
                continue
            sx = int(round(px + offset * dx / norm))
            sy = int(round(py + offset * dy / norm))
            
            if 0 <= sx < w and 0 <= sy < h and mask[sy, sx] > 0:
                pixels.append(crop[sy, sx])
    
    if not pixels:
        return np.zeros((0, 3), dtype=np.uint8)
    
    return np.array(pixels, dtype=np.uint8)


def color_score(piece_a: Piece, edge_a: EdgeSegment,
                piece_b: Piece, edge_b: EdgeSegment) -> float:
    """Compare color histograms of edge neighborhoods.
    
    Uses HSV histograms with chi-squared distance.
    Lower score = more similar colors.
    """
    pixels_a = _extract_edge_neighborhood(piece_a, edge_a)
    pixels_b = _extract_edge_neighborhood(piece_b, edge_b)
    
    if len(pixels_a) < 5 or len(pixels_b) < 5:
        return 1.0  # No data — return moderate score
    
    # Convert to HSV for better color comparison
    # Create small images from pixel arrays for cvtColor
    img_a = pixels_a.reshape(1, -1, 3)
    img_b = pixels_b.reshape(1, -1, 3)
    hsv_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hsv_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    
    # Compute histograms for H and S channels
    h_bins, s_bins = 30, 32
    
    hist_a_h = cv2.calcHist([hsv_a[:, 0].astype(np.uint8)], [0], None, [h_bins], [0, 180])
    hist_b_h = cv2.calcHist([hsv_b[:, 0].astype(np.uint8)], [0], None, [h_bins], [0, 180])
    hist_a_s = cv2.calcHist([hsv_a[:, 1].astype(np.uint8)], [0], None, [s_bins], [0, 256])
    hist_b_s = cv2.calcHist([hsv_b[:, 1].astype(np.uint8)], [0], None, [s_bins], [0, 256])
    
    # Normalize histograms
    cv2.normalize(hist_a_h, hist_a_h)
    cv2.normalize(hist_b_h, hist_b_h)
    cv2.normalize(hist_a_s, hist_a_s)
    cv2.normalize(hist_b_s, hist_b_s)
    
    # Chi-squared distance (HISTCMP_CHISQR): lower = more similar
    dist_h = cv2.compareHist(hist_a_h, hist_b_h, cv2.HISTCMP_CHISQR)
    dist_s = cv2.compareHist(hist_a_s, hist_b_s, cv2.HISTCMP_CHISQR)
    
    return float(dist_h + dist_s)


def compute_pairwise_scores(
    pieces: List[Piece],
    shape_weight: float = 0.6,
    color_weight: float = 0.4,
) -> List[MatchCandidate]:
    """Compute compatibility scores between all compatible edge pairs.
    
    Only scores indent↔outdent pairs (flat edges don't connect to anything).
    
    Returns a list of MatchCandidate sorted by combined_score (ascending = best first).
    """
    candidates: List[MatchCandidate] = []
    
    for i, piece_a in enumerate(pieces):
        if not piece_a.edges:
            continue
        for ei, edge_a in enumerate(piece_a.edges):
            # Skip flat edges — they are border edges
            if edge_a.edge_type == EdgeType.FLAT:
                continue
                
            for j, piece_b in enumerate(pieces):
                if j <= i:
                    continue  # Avoid duplicates
                if not piece_b.edges:
                    continue
                    
                for ej, edge_b in enumerate(piece_b.edges):
                    # Complementary check: indent matches outdent
                    if edge_a.edge_type == EdgeType.INDENT and edge_b.edge_type != EdgeType.OUTDENT:
                        continue
                    if edge_a.edge_type == EdgeType.OUTDENT and edge_b.edge_type != EdgeType.INDENT:
                        continue
                    
                    s_score = shape_score(edge_a, edge_b)
                    c_score = color_score(piece_a, edge_a, piece_b, edge_b)
                    combined = shape_weight * s_score + color_weight * c_score
                    
                    candidates.append(MatchCandidate(
                        piece_a_id=piece_a.piece_id,
                        edge_a_idx=ei,
                        piece_b_id=piece_b.piece_id,
                        edge_b_idx=ej,
                        shape_score=s_score,
                        color_score=c_score,
                        combined_score=combined,
                    ))
    
    candidates.sort(key=lambda m: m.combined_score)
    return candidates
