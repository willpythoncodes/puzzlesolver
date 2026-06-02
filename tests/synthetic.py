"""Utilities for generating synthetic puzzle images for testing."""

from __future__ import annotations

import cv2
import numpy as np


def make_synthetic_puzzle_image(
    n_pieces: int = 4,
    piece_size: int = 100,
    gap: int = 40,
    bg_color: int = 30,
    piece_colors: list | None = None,
    add_tabs: bool = False,
) -> np.ndarray:
    """Create a synthetic image with rectangular 'puzzle pieces' on a dark background.

    Pieces are arranged in a grid with gaps between them.
    If add_tabs is True, pieces get small tab protrusions to simulate
    real jigsaw piece shapes.

    Returns a BGR image.
    """
    cols = int(np.ceil(np.sqrt(n_pieces)))
    rows = int(np.ceil(n_pieces / cols))

    img_h = rows * (piece_size + gap) + gap
    img_w = cols * (piece_size + gap) + gap
    img = np.full((img_h, img_w, 3), bg_color, dtype=np.uint8)

    if piece_colors is None:
        # Generate distinct colors for each piece
        rng = np.random.RandomState(42)
        piece_colors = []
        for _ in range(n_pieces):
            piece_colors.append(
                (rng.randint(100, 255), rng.randint(100, 255), rng.randint(100, 255))
            )

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= n_pieces:
                break
            y = gap + r * (piece_size + gap)
            x = gap + c * (piece_size + gap)
            color = piece_colors[idx]
            cv2.rectangle(img, (x, y), (x + piece_size, y + piece_size), color, -1)

            if add_tabs:
                # Add a small tab on the right side (outdent)
                tab_w, tab_h = 15, 30
                tab_x = x + piece_size
                tab_y = y + piece_size // 2 - tab_h // 2
                cv2.rectangle(img, (tab_x, tab_y), (tab_x + tab_w, tab_y + tab_h), color, -1)

                # Add a small indent on the bottom side (cut into the piece)
                indent_w, indent_h = 30, 15
                indent_x = x + piece_size // 2 - indent_w // 2
                indent_y = y + piece_size - indent_h
                # Draw background color to create a notch
                cv2.rectangle(img, (indent_x, indent_y),
                              (indent_x + indent_w, indent_y + indent_h + 1),
                              (bg_color, bg_color, bg_color), -1)

            idx += 1

    return img


def make_grid_puzzle_image(
    rows: int = 2,
    cols: int = 2,
    piece_w: int = 100,
    piece_h: int = 100,
    gap: int = 30,
    bg_color: int = 20,
    tab_size: int = 15,
) -> tuple[np.ndarray, dict]:
    """Create a synthetic grid puzzle with interlocking tabs AND indents.

    Returns (image_bgr, metadata) where metadata contains ground-truth
    neighbor relationships.

    Each piece has:
    - A tab (outdent) on the right and bottom if there's a neighbor
    - An indent (notch cut into the piece) on the left and top if there's a neighbor
    This simulates real puzzle piece interlocking.
    """
    rng = np.random.RandomState(123)

    img_h = rows * (piece_h + gap) + gap + tab_size * 2
    img_w = cols * (piece_w + gap) + gap + tab_size * 2
    img = np.full((img_h, img_w, 3), bg_color, dtype=np.uint8)

    # Ground truth: which pieces are neighbors
    neighbors = {}  # (piece_id_a, edge_idx_a) -> (piece_id_b, edge_idx_b)
    piece_positions = {}

    for r in range(rows):
        for c in range(cols):
            pid = r * cols + c
            # Use distinct colors per piece for color matching.
            # Base starts at 130 to stay well above bg (20) and Otsu threshold.
            base_color = (
                130 + (c * 40) % 126,
                130 + (r * 35) % 126,
                130 + ((r + c) * 30) % 126,
            )

            x0 = gap + c * (piece_w + gap) + tab_size
            y0 = gap + r * (piece_h + gap) + tab_size
            piece_positions[pid] = (x0, y0)

            # Draw base rectangle
            cv2.rectangle(img, (x0, y0), (x0 + piece_w, y0 + piece_h), base_color, -1)

            # Add gradient/texture for color matching
            for dy in range(piece_h):
                shade = int(base_color[0] * (1 - dy / piece_h * 0.3))
                cv2.line(img, (x0, y0 + dy), (x0 + piece_w, y0 + dy),
                         (shade, base_color[1], base_color[2]), 1)

            # Right tab (OUTDENT) — if there is a right neighbor
            if c < cols - 1:
                tw, th = tab_size, piece_h // 3
                tx = x0 + piece_w
                ty = y0 + piece_h // 2 - th // 2
                cv2.rectangle(img, (tx, ty), (tx + tw, ty + th), base_color, -1)
                neighbors[(pid, 1)] = (pid + 1, 3)
                neighbors[(pid + 1, 3)] = (pid, 1)

            # Left indent (INDENT / notch) — if there is a left neighbor
            if c > 0:
                tw, th = tab_size, piece_h // 3
                tx = x0
                ty = y0 + piece_h // 2 - th // 2
                # Cut a notch by drawing background color
                cv2.rectangle(img, (tx, ty), (tx + tw, ty + th),
                              (bg_color, bg_color, bg_color), -1)

            # Bottom tab (OUTDENT) — if there is a bottom neighbor
            if r < rows - 1:
                tw, th = piece_w // 3, tab_size
                tx = x0 + piece_w // 2 - tw // 2
                ty = y0 + piece_h
                cv2.rectangle(img, (tx, ty), (tx + tw, ty + th), base_color, -1)
                neighbors[(pid, 2)] = (pid + cols, 0)
                neighbors[(pid + cols, 0)] = (pid, 2)

            # Top indent (INDENT / notch) — if there is a top neighbor
            if r > 0:
                tw, th = piece_w // 3, tab_size
                tx = x0 + piece_w // 2 - tw // 2
                ty = y0
                cv2.rectangle(img, (tx, ty), (tx + tw, ty + th),
                              (bg_color, bg_color, bg_color), -1)

    metadata = {
        "n_pieces": rows * cols,
        "rows": rows,
        "cols": cols,
        "neighbors": neighbors,
        "piece_positions": piece_positions,
    }
    return img, metadata
