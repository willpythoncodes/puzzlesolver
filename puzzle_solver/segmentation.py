"""Module 1 & 2: Piece segmentation and contour extraction.

Pipeline: Otsu threshold → morphological opening (split touching) → closing
          (fill holes) → connected-component labeling → region filtering
          → contour extraction → Shapely polygon vectorization.
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import closing, opening, disk
from shapely.geometry import Polygon

from .types import Piece


def segment_pieces(
    image_bgr: np.ndarray,
    invert: bool = False,
    min_area_px: int = 3000,
    max_area_px: int = 0,
    morph_open_radius: int = 2,
    morph_close_radius: int = 3,
) -> List[Piece]:
    """Segment non-overlapping puzzle pieces on a contrasting background.

    Assumptions:
      - camera is roughly top-down
      - pieces do not overlap
      - background color contrasts with the pieces

    Args:
        image_bgr: Input BGR image.
        invert: If True, invert the threshold (for dark pieces on light bg).
        min_area_px: Minimum piece area in pixels.
        max_area_px: Maximum piece area in pixels (0 = auto-compute from image).
        morph_open_radius: Radius for morphological opening to split touching pieces.
        morph_close_radius: Radius for morphological closing to fill holes.

    Returns a list of Piece objects with bbox, mask, crop_bgr, contour_xy,
    and polygon fields populated.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu threshold
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if invert:
        bw = 255 - bw

    # Morphological cleanup
    bw_bool = bw > 0

    # Opening FIRST: erode then dilate — splits thin bridges between touching pieces
    if morph_open_radius > 0:
        bw_bool = opening(bw_bool, disk(morph_open_radius))

    # Closing: dilate then erode — fills small holes inside pieces
    if morph_close_radius > 0:
        bw_bool = closing(bw_bool, disk(morph_close_radius))

    # Auto max_area: reject regions larger than ~10% of image area
    # (background blobs, floor, etc.)
    img_area = image_bgr.shape[0] * image_bgr.shape[1]
    if max_area_px <= 0:
        max_area_px = int(img_area * 0.40)

    # Connected-component labeling
    labels = label(bw_bool)
    pieces: List[Piece] = []

    for region in regionprops(labels):
        if region.area < min_area_px:
            continue
        if region.area > max_area_px:
            continue

        minr, minc, maxr, maxc = region.bbox
        h, w = maxr - minr, maxc - minc

        # Reject regions touching the image border on two or more sides
        # (likely background leaking)
        img_h, img_w = image_bgr.shape[:2]
        border_margin = 3
        touches_border = 0
        if minr <= border_margin:
            touches_border += 1
        if minc <= border_margin:
            touches_border += 1
        if maxr >= img_h - border_margin:
            touches_border += 1
        if maxc >= img_w - border_margin:
            touches_border += 1
        if touches_border >= 2:
            # Likely a background region spanning corner/edge of image
            continue

        crop = image_bgr[minr:maxr, minc:maxc].copy()
        crop_mask = (labels[minr:maxr, minc:maxc] == region.label).astype(np.uint8) * 255

        # Use OpenCV contours — more robust than skimage find_contours for masks.
        # findContours operates on binary images and produces pixel-accurate chains.
        cv_contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cv_contours:
            continue
        # Pick the longest contour
        cv_contour = max(cv_contours, key=lambda c: len(c))
        # Reshape from (N,1,2) to (N,2) — already in (x,y) format
        contour_xy = cv_contour.reshape(-1, 2).astype(np.float64)

        if len(contour_xy) < 4:
            continue

        # Solidity check: real puzzle pieces have solidity ~0.6-0.95
        # (convex hull ratio). Very low solidity = irregular blob / noise.
        if region.solidity < 0.4:
            continue

        # Vectorize and simplify
        try:
            poly = Polygon(contour_xy).buffer(0)
        except Exception:
            continue
        if poly.is_empty:
            continue
        # Handle MultiPolygon from buffer(0) — pick the largest
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        poly = poly.simplify(tolerance=1.5, preserve_topology=True)

        if poly.is_empty or poly.area < min_area_px * 0.5:
            continue

        pieces.append(
            Piece(
                piece_id=len(pieces),
                bbox=(minc, minr, w, h),
                mask=crop_mask,
                crop_bgr=crop,
                contour_xy=contour_xy,
                polygon=poly,
            )
        )

    return pieces
