"""Module 7: Visualization — render assembled puzzle on a canvas.

Draws each piece at its solved position using the mask and crop image data.
"""

from __future__ import annotations

from typing import List, Dict

import cv2
import numpy as np

from .types import Piece
from .assembly import Placement


def render_assembly(
    pieces: List[Piece],
    placements: List[Placement],
    canvas_padding: int = 50,
    bg_color: tuple = (30, 30, 30),
    draw_borders: bool = True,
    border_color: tuple = (0, 255, 0),
    border_thickness: int = 1,
    label_pieces: bool = True,
) -> np.ndarray:
    """Render the assembled puzzle onto a canvas.

    Each piece is drawn at its placement position using the piece mask
    to composite only the piece pixels onto the canvas.

    Args:
        pieces: List of Piece objects with crop images
        placements: List of Placement objects with solved positions
        canvas_padding: Padding around the assembled puzzle
        bg_color: Background color (BGR)
        draw_borders: Whether to draw contour outlines
        border_color: Color for piece borders (BGR)
        border_thickness: Thickness of border lines
        label_pieces: Whether to label pieces with their IDs

    Returns:
        BGR image of the assembled puzzle
    """
    if not pieces or not placements:
        return np.full((200, 200, 3), bg_color[0], dtype=np.uint8)

    piece_map = {p.piece_id: p for p in pieces}
    placement_map = {pl.piece_id: pl for pl in placements}

    # Compute canvas size from placement extents
    min_x = float('inf')
    min_y = float('inf')
    max_x = float('-inf')
    max_y = float('-inf')

    for pl in placements:
        p = piece_map.get(pl.piece_id)
        if p is None:
            continue
        _, _, w, h = p.bbox
        x0 = pl.offset_x
        y0 = pl.offset_y
        min_x = min(min_x, x0)
        min_y = min(min_y, y0)
        max_x = max(max_x, x0 + w)
        max_y = max(max_y, y0 + h)

    # Offset everything so minimum is at (padding, padding)
    shift_x = canvas_padding - min_x
    shift_y = canvas_padding - min_y

    canvas_w = int(max_x - min_x + 2 * canvas_padding)
    canvas_h = int(max_y - min_y + 2 * canvas_padding)

    # Clamp canvas size to prevent memory issues
    canvas_w = min(canvas_w, 4000)
    canvas_h = min(canvas_h, 4000)

    canvas = np.full((canvas_h, canvas_w, 3), bg_color[0], dtype=np.uint8)

    # Draw each piece at its placement position
    for pl in placements:
        p = piece_map.get(pl.piece_id)
        if p is None:
            continue

        _, _, w, h = p.bbox
        dst_x = int(pl.offset_x + shift_x)
        dst_y = int(pl.offset_y + shift_y)

        # Clamp destination region to canvas bounds
        src_x0 = max(0, -dst_x)
        src_y0 = max(0, -dst_y)
        dst_x0 = max(0, dst_x)
        dst_y0 = max(0, dst_y)
        dst_x1 = min(canvas_w, dst_x + w)
        dst_y1 = min(canvas_h, dst_y + h)
        src_x1 = src_x0 + (dst_x1 - dst_x0)
        src_y1 = src_y0 + (dst_y1 - dst_y0)

        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            continue
        if src_x1 > w or src_y1 > h:
            src_x1 = min(src_x1, w)
            src_y1 = min(src_y1, h)
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            dst_y1 = dst_y0 + (src_y1 - src_y0)

        # Composite using mask
        crop_region = p.crop_bgr[src_y0:src_y1, src_x0:src_x1]
        mask_region = p.mask[src_y0:src_y1, src_x0:src_x1]
        
        if crop_region.shape[0] == 0 or crop_region.shape[1] == 0:
            continue

        # Ensure shapes match
        rh = min(dst_y1 - dst_y0, crop_region.shape[0])
        rw = min(dst_x1 - dst_x0, crop_region.shape[1])

        canvas_roi = canvas[dst_y0:dst_y0+rh, dst_x0:dst_x0+rw]
        crop_roi = crop_region[:rh, :rw]
        mask_roi = mask_region[:rh, :rw]

        # Alpha blend using mask
        mask_3ch = np.stack([mask_roi, mask_roi, mask_roi], axis=2)
        canvas_roi[:] = np.where(mask_3ch > 0, crop_roi, canvas_roi)

        # Draw contour border
        if draw_borders and len(p.contour_xy) > 2:
            contour_shifted = p.contour_xy.copy()
            contour_shifted[:, 0] += dst_x
            contour_shifted[:, 1] += dst_y
            pts = contour_shifted.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=True,
                          color=border_color, thickness=border_thickness)

        # Label piece ID
        if label_pieces:
            label_x = dst_x + w // 2 - 5
            label_y = dst_y + h // 2 + 5
            if 0 <= label_x < canvas_w and 0 <= label_y < canvas_h:
                cv2.putText(canvas, str(p.piece_id),
                            (label_x, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1)

    return canvas


def render_segmentation_debug(
    image_bgr: np.ndarray,
    pieces: List[Piece],
) -> np.ndarray:
    """Render debug visualization showing segmented pieces with colored overlays.

    Useful for verifying that segmentation and edge classification work correctly.
    """
    canvas = image_bgr.copy()

    edge_colors = {
        'flat': (200, 200, 200),    # gray
        'indent': (0, 0, 255),      # red
        'outdent': (0, 255, 0),     # green
    }

    for p in pieces:
        x, y, w, h = p.bbox

        # Draw piece contour in global coordinates
        if len(p.contour_xy) > 2:
            contour_global = p.contour_xy.copy()
            contour_global[:, 0] += x
            contour_global[:, 1] += y
            pts = contour_global.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=True,
                          color=(0, 255, 255), thickness=2)

        # Draw edges with type-specific colors
        for edge in p.edges:
            color = edge_colors.get(edge.edge_type.value, (255, 255, 255))
            edge_pts = edge.contour_points.copy()
            edge_pts[:, 0] += x
            edge_pts[:, 1] += y
            pts = edge_pts.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=False,
                          color=color, thickness=3)

        # Draw corners
        if p.corners is not None:
            for ci, corner in enumerate(p.corners):
                cx = int(corner[0] + x)
                cy = int(corner[1] + y)
                cv2.circle(canvas, (cx, cy), 5, (255, 0, 255), -1)
                cv2.putText(canvas, str(ci), (cx + 7, cy - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

        # Label piece ID
        cv2.putText(canvas, f"P{p.piece_id}",
                    (x + 5, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    return canvas
