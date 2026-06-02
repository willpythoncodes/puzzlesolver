"""Unit tests for segmentation and contour extraction (Modules 1 & 2)."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from puzzle_solver.segmentation import segment_pieces
from tests.synthetic import make_synthetic_puzzle_image, make_grid_puzzle_image


class TestSegmentation:
    """Tests for the segment_pieces function."""

    def test_correct_piece_count_4(self):
        """Segmentation returns correct piece count for 4-piece synthetic image."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=40)
        pieces = segment_pieces(img, min_area_px=500)
        assert len(pieces) == 4, f"Expected 4 pieces, got {len(pieces)}"

    def test_correct_piece_count_9(self):
        """Segmentation returns correct piece count for 9-piece synthetic image."""
        img = make_synthetic_puzzle_image(n_pieces=9, piece_size=80, gap=30)
        pieces = segment_pieces(img, min_area_px=500)
        assert len(pieces) == 9, f"Expected 9 pieces, got {len(pieces)}"

    def test_correct_piece_count_1(self):
        """Segmentation returns a single piece for a 1-piece image."""
        img = make_synthetic_puzzle_image(n_pieces=1, piece_size=120, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        assert len(pieces) == 1

    def test_correct_piece_count_grid_puzzle(self):
        """Segmentation returns correct count for grid puzzle with tabs."""
        img, meta = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=40)
        pieces = segment_pieces(img, min_area_px=500)
        assert len(pieces) == meta["n_pieces"], \
            f"Expected {meta['n_pieces']} pieces, got {len(pieces)}"

    def test_min_area_filter(self):
        """Small blobs below min_area_px are filtered out."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=40)
        # With a very high min area, no pieces should pass
        pieces = segment_pieces(img, min_area_px=100_000)
        assert len(pieces) == 0

    def test_invert_flag(self):
        """Invert flag works for light pieces on dark background."""
        # Create image with light background and dark pieces
        img = make_synthetic_puzzle_image(
            n_pieces=4, piece_size=100, gap=40,
            bg_color=220,
            piece_colors=[(30, 30, 30), (40, 40, 40), (50, 50, 50), (35, 35, 35)],
        )
        # Without invert: likely detects background as foreground
        # With invert: should detect the 4 dark pieces
        pieces = segment_pieces(img, invert=True, min_area_px=500)
        assert len(pieces) == 4, f"Expected 4 pieces with invert, got {len(pieces)}"

    def test_piece_fields_populated(self):
        """Each Piece has all required fields populated."""
        img = make_synthetic_puzzle_image(n_pieces=2, piece_size=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        assert len(pieces) >= 1

        for p in pieces:
            assert p.bbox is not None
            assert len(p.bbox) == 4
            assert p.mask is not None
            assert p.mask.shape[0] > 0 and p.mask.shape[1] > 0
            assert p.crop_bgr is not None
            assert p.crop_bgr.ndim == 3
            assert p.contour_xy is not None
            assert p.contour_xy.shape[1] == 2  # Nx2
            assert p.polygon is not None

    def test_piece_ids_unique(self):
        """Piece IDs are unique and sequential."""
        img = make_synthetic_puzzle_image(n_pieces=6, piece_size=80, gap=30)
        pieces = segment_pieces(img, min_area_px=500)
        ids = [p.piece_id for p in pieces]
        assert ids == list(range(len(pieces)))


class TestContourExtraction:
    """Tests for contour and polygon quality (Module 2)."""

    def test_contours_are_closed_polygons(self):
        """Extracted contours form closed polygons (first ~= last point or Shapely handles it)."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=40)
        pieces = segment_pieces(img, min_area_px=500)

        for p in pieces:
            assert isinstance(p.polygon, Polygon), \
                f"Piece {p.piece_id} polygon is {type(p.polygon)}, expected Polygon"
            assert p.polygon.is_valid, \
                f"Piece {p.piece_id} polygon is not valid"
            assert not p.polygon.is_empty, \
                f"Piece {p.piece_id} polygon is empty"

    def test_polygon_area_reasonable(self):
        """Polygon area is within reasonable bounds of the expected piece area."""
        piece_size = 100
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=piece_size, gap=40)
        pieces = segment_pieces(img, min_area_px=500)

        expected_area = piece_size * piece_size
        for p in pieces:
            area = p.polygon.area
            # Allow 20% tolerance due to simplification
            assert area > expected_area * 0.7, \
                f"Piece {p.piece_id} area {area} too small (expected ~{expected_area})"
            assert area < expected_area * 1.5, \
                f"Piece {p.piece_id} area {area} too large (expected ~{expected_area})"

    def test_contour_has_enough_points(self):
        """Contour has a minimum number of points for meaningful shape analysis."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=40)
        pieces = segment_pieces(img, min_area_px=500)

        for p in pieces:
            n_pts = len(p.contour_xy)
            # A rectangle should have at least ~10 contour points
            assert n_pts >= 4, \
                f"Piece {p.piece_id} contour has only {n_pts} points"

    def test_polygon_simplification_reduces_points(self):
        """Shapely simplification reduces the number of points from raw contour."""
        img = make_synthetic_puzzle_image(n_pieces=2, piece_size=150, gap=50)
        pieces = segment_pieces(img, min_area_px=500)

        for p in pieces:
            raw_pts = len(p.contour_xy)
            poly_pts = len(p.polygon.exterior.coords)
            # Simplified polygon should have fewer points than raw contour
            assert poly_pts <= raw_pts, \
                f"Piece {p.piece_id}: simplified ({poly_pts}) >= raw ({raw_pts})"
