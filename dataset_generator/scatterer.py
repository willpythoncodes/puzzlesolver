"""Piece Scatterer: Simulate a phone photo of scattered jigsaw pieces.

Takes cut jigsaw pieces and arranges them on a dark background with
random positions and rotations to simulate a real phone camera photo
of puzzle pieces spread on a table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import cv2
import numpy as np

from .jigsaw_cutter import JigsawPiece


@dataclass
class ScatterPlacement:
    """Records where a piece was placed on the canvas."""
    piece_id: int
    center_x: int
    center_y: int
    rotation_deg: float


def scatter_pieces(
    pieces: List[JigsawPiece],
    canvas_w: int = 768,
    canvas_h: int = 1024,
    bg_intensity: int = 30,
    min_gap: int = 5,
    max_attempts: int = 200,
    rng: Optional[np.random.RandomState] = None,
) -> Tuple[np.ndarray, List[Dict]]:
    """Scatter jigsaw pieces onto a dark background.

    Simulates a phone camera photo: dark matte surface, random piece
    positions and rotations, no overlapping.

    Args:
        pieces: List of JigsawPiece objects to scatter.
        canvas_w: Output image width.
        canvas_h: Output image height.
        bg_intensity: Background gray level (0=black, 255=white).
        min_gap: Minimum gap between pieces in pixels.
        max_attempts: Max placement attempts per piece before giving up.
        rng: Random state for reproducibility.

    Returns:
        Tuple of:
          - BGR canvas image with scattered pieces
          - List of placement dicts: {piece_id, center_x, center_y, rotation_deg}
    """
    if rng is None:
        rng = np.random.RandomState()

    # Create dark background with subtle noise (simulates real surface)
    canvas = np.full((canvas_h, canvas_w, 3), bg_intensity, dtype=np.uint8)
    noise = rng.randint(-8, 9, size=(canvas_h, canvas_w, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add subtle gradient (simulates uneven lighting)
    gradient = np.linspace(0.85, 1.15, canvas_h).reshape(-1, 1, 1)
    canvas = np.clip(canvas * gradient, 0, 255).astype(np.uint8)

    # Occupancy mask to prevent overlaps
    occupied = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

    placements = []

    for piece in pieces:
        # Random rotation
        angle = rng.uniform(0, 360)

        # Rotate the piece image and mask
        rot_img, rot_mask = _rotate_piece(piece.image_bgr, piece.mask, angle)
        rh, rw = rot_mask.shape

        # Try random positions until one fits
        placed = False
        for _ in range(max_attempts):
            # Random center position (keep piece fully inside canvas)
            margin = max(rw, rh) // 2 + min_gap
            if margin >= canvas_w // 2 or margin >= canvas_h // 2:
                break

            cx = rng.randint(margin, canvas_w - margin)
            cy = rng.randint(margin, canvas_h - margin)

            x0 = cx - rw // 2
            y0 = cy - rh // 2
            x1 = x0 + rw
            y1 = y0 + rh

            if x0 < 0 or y0 < 0 or x1 > canvas_w or y1 > canvas_h:
                continue

            # Check for overlap (with gap)
            expanded_mask = cv2.dilate(rot_mask, np.ones((min_gap * 2 + 1, min_gap * 2 + 1), np.uint8))
            overlap = cv2.bitwise_and(occupied[y0:y1, x0:x1], expanded_mask)
            if np.any(overlap):
                continue

            # Place the piece
            # Optional: add subtle shadow
            shadow_offset = 3
            sx0 = max(0, x0 + shadow_offset)
            sy0 = max(0, y0 + shadow_offset)
            sx1 = min(canvas_w, x1 + shadow_offset)
            sy1 = min(canvas_h, y1 + shadow_offset)
            shadow_mask = rot_mask[
                max(0, -shadow_offset):rh - max(0, (y1 + shadow_offset) - canvas_h),
                max(0, -shadow_offset):rw - max(0, (x1 + shadow_offset) - canvas_w),
            ]
            if shadow_mask.shape[0] > 0 and shadow_mask.shape[1] > 0:
                shadow_region = canvas[sy0:sy0 + shadow_mask.shape[0],
                                       sx0:sx0 + shadow_mask.shape[1]]
                shadow_blend = shadow_region.astype(np.float32) * 0.6
                np.copyto(
                    shadow_region,
                    shadow_blend.astype(np.uint8),
                    where=(shadow_mask[:shadow_region.shape[0],
                                       :shadow_region.shape[1]] > 0)[..., np.newaxis],
                )

            # Composite piece onto canvas
            mask_3ch = rot_mask[..., np.newaxis].astype(np.float32) / 255.0
            region = canvas[y0:y1, x0:x1].astype(np.float32)
            piece_float = rot_img.astype(np.float32)
            blended = piece_float * mask_3ch + region * (1.0 - mask_3ch)
            canvas[y0:y1, x0:x1] = blended.astype(np.uint8)

            # Update occupancy
            occupied[y0:y1, x0:x1] = cv2.bitwise_or(occupied[y0:y1, x0:x1], rot_mask)

            placements.append({
                "piece_id": piece.piece_id,
                "center_x": int(cx),
                "center_y": int(cy),
                "rotation_deg": float(angle),
            })
            placed = True
            break

        if not placed:
            # Skip pieces that couldn't be placed (canvas too full)
            pass

    return canvas, placements


def _rotate_piece(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    angle_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate a piece image and mask by the given angle.

    Returns the rotated image and mask, expanded to fit without clipping.
    """
    h, w = mask.shape
    center = (w / 2, h / 2)

    # Compute rotation matrix
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    # Compute new bounding box size
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = int(w * cos_a + h * sin_a) + 2
    new_h = int(w * sin_a + h * cos_a) + 2

    # Adjust the translation to keep the piece centered
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2

    rot_img = cv2.warpAffine(image_bgr, M, (new_w, new_h),
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    rot_mask = cv2.warpAffine(mask, M, (new_w, new_h),
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Re-threshold mask to remove interpolation artifacts
    rot_mask = (rot_mask > 127).astype(np.uint8) * 255

    return rot_img, rot_mask
