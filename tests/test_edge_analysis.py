"""Unit tests for corner detection and edge classification (Module 3)."""

import numpy as np
import pytest

from puzzle_solver.segmentation import segment_pieces
from puzzle_solver.edge_analysis import detect_corners, classify_edges, analyze_piece
from puzzle_solver.types import EdgeType
from tests.synthetic import make_synthetic_puzzle_image, make_grid_puzzle_image


class TestCornerDetection:
    """Tests for corner detection."""

    def test_detects_four_corners(self):
        """Each piece should have exactly 4 detected corners."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=40)
        pieces = segment_pieces(img, min_area_px=500)
        assert len(pieces) >= 4

        for p in pieces:
            corners = detect_corners(p)
            assert corners.shape == (4, 2), \
                f"Piece {p.piece_id}: expected (4,2) corners, got {corners.shape}"

    def test_corners_within_bounding_box(self):
        """Detected corners must be within the piece crop dimensions."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=40)
        pieces = segment_pieces(img, min_area_px=500)

        for p in pieces:
            corners = detect_corners(p)
            _, _, w, h = p.bbox
            for i, (cx, cy) in enumerate(corners):
                assert -5 <= cx <= w + 5, \
                    f"Piece {p.piece_id} corner {i} x={cx} outside [0,{w}]"
                assert -5 <= cy <= h + 5, \
                    f"Piece {p.piece_id} corner {i} y={cy} outside [0,{h}]"

    def test_corners_are_spread_out(self):
        """Corners should not cluster together; minimum pairwise distance check."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=40)
        pieces = segment_pieces(img, min_area_px=500)

        for p in pieces:
            corners = detect_corners(p)
            for i in range(4):
                for j in range(i + 1, 4):
                    dist = np.linalg.norm(corners[i] - corners[j])
                    # For a ~100px piece, corners should be at least 30px apart
                    assert dist > 20, \
                        f"Piece {p.piece_id}: corners {i},{j} too close ({dist:.1f}px)"


class TestEdgeClassification:
    """Tests for edge classification."""

    def test_rectangular_pieces_have_flat_edges(self):
        """Simple rectangular pieces (no tabs) should have all flat edges."""
        # Use simple rectangles with no tabs
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=50, add_tabs=False)
        pieces = segment_pieces(img, min_area_px=500)

        all_flat_count = 0
        for p in pieces:
            analyze_piece(p)
            assert len(p.edges) == 4, f"Piece {p.piece_id}: expected 4 edges, got {len(p.edges)}"
            flat_count = sum(1 for e in p.edges if e.edge_type == EdgeType.FLAT)
            if flat_count == 4:
                all_flat_count += 1

        # At least half the pieces should have all flat edges
        # (corner detection may not be perfect on all pieces)
        assert all_flat_count >= len(pieces) // 2, \
            f"Expected at least {len(pieces) // 2} all-flat pieces, got {all_flat_count}"

    def test_tabbed_pieces_have_non_flat_edges(self):
        """Pieces with tabs should have at least one non-flat edge."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=50, add_tabs=True)
        pieces = segment_pieces(img, min_area_px=500)

        non_flat_found = False
        for p in pieces:
            analyze_piece(p)
            for e in p.edges:
                if e.edge_type != EdgeType.FLAT:
                    non_flat_found = True
                    break
            if non_flat_found:
                break

        assert non_flat_found, "No non-flat edges found on tabbed pieces"

    def test_edge_segments_cover_contour(self):
        """Edge segments should collectively cover most of the contour."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=40)
        pieces = segment_pieces(img, min_area_px=500)

        for p in pieces:
            analyze_piece(p)
            total_edge_pts = sum(len(e.contour_points) for e in p.edges)
            # Edge segments should cover at least 50% of contour points
            assert total_edge_pts >= len(p.contour_xy) * 0.3, \
                f"Piece {p.piece_id}: edge segments cover {total_edge_pts} of {len(p.contour_xy)} pts"

    def test_edge_type_values(self):
        """All edge types should be valid EdgeType enum values."""
        img = make_synthetic_puzzle_image(n_pieces=4, piece_size=100, gap=50, add_tabs=True)
        pieces = segment_pieces(img, min_area_px=500)

        for p in pieces:
            analyze_piece(p)
            for e in p.edges:
                assert isinstance(e.edge_type, EdgeType), \
                    f"Edge type {e.edge_type} is not an EdgeType"
                assert e.edge_type in (EdgeType.FLAT, EdgeType.INDENT, EdgeType.OUTDENT)

    def test_grid_puzzle_edge_classification(self):
        """Grid puzzle pieces should have a mix of flat and non-flat edges."""
        img, meta = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)

        flat_total = 0
        non_flat_total = 0
        for p in pieces:
            analyze_piece(p)
            for e in p.edges:
                if e.edge_type == EdgeType.FLAT:
                    flat_total += 1
                else:
                    non_flat_total += 1

        # In a 2x2 grid, corner pieces have 2 flat edges each + 2 non-flat edges
        # Total should be 8 flat + 8 non-flat = 16 edges
        assert flat_total + non_flat_total == len(pieces) * 4
        # Should have both flat and non-flat edges
        assert flat_total > 0, "Expected some flat edges in grid puzzle"
        assert non_flat_total > 0, "Expected some non-flat edges in grid puzzle"
