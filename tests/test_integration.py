"""Integration test: full pipeline on a synthetic puzzle image.

Asserts largest-component metric > 0.7.
"""

import os
import cv2
import pytest
import numpy as np

from puzzle_solver.segmentation import segment_pieces
from puzzle_solver.edge_analysis import analyze_piece
from puzzle_solver.scoring import compute_pairwise_scores
from puzzle_solver.assembly import (
    build_candidate_graph, greedy_assemble, compute_assembly_metrics,
)
from puzzle_solver.visualization import render_assembly, render_segmentation_debug
from tests.synthetic import make_grid_puzzle_image


class TestIntegration:
    """End-to-end integration tests."""

    def test_full_pipeline_2x2(self):
        """Full pipeline on a 2x2 synthetic puzzle: largest component > 0.7."""
        img, meta = make_grid_puzzle_image(
            rows=2, cols=2, piece_w=100, piece_h=100, gap=50, tab_size=18,
        )

        # Step 1: Segment
        pieces = segment_pieces(img, min_area_px=500)
        assert len(pieces) == 4, f"Expected 4 pieces, got {len(pieces)}"

        # Step 2: Analyze edges
        for p in pieces:
            analyze_piece(p)

        # Step 3: Score
        candidates = compute_pairwise_scores(pieces)
        assert len(candidates) > 0, "No match candidates"

        # Step 4: Build graph
        graph = build_candidate_graph(pieces, candidates)
        assert graph.number_of_nodes() == 4

        # Step 5: Assemble
        placements = greedy_assemble(pieces, graph)
        assert len(placements) == 4

        # Step 6: Metrics
        metrics = compute_assembly_metrics(pieces, placements, graph)
        assert metrics['largest_component'] > 0.7, \
            f"Largest component {metrics['largest_component']:.2%} < 0.7"

    def test_full_pipeline_2x3(self):
        """Full pipeline on a 2x3 synthetic puzzle: largest component > 0.7."""
        img, meta = make_grid_puzzle_image(
            rows=2, cols=3, piece_w=90, piece_h=90, gap=45, tab_size=16,
        )

        pieces = segment_pieces(img, min_area_px=500)
        assert len(pieces) == 6, f"Expected 6 pieces, got {len(pieces)}"

        for p in pieces:
            analyze_piece(p)

        candidates = compute_pairwise_scores(pieces)
        assert len(candidates) > 0

        graph = build_candidate_graph(pieces, candidates)
        placements = greedy_assemble(pieces, graph)
        metrics = compute_assembly_metrics(pieces, placements, graph)

        assert metrics['largest_component'] > 0.7, \
            f"Largest component {metrics['largest_component']:.2%} < 0.7"

    def test_full_pipeline_3x3(self):
        """Full pipeline on a 3x3 synthetic puzzle: largest component > 0.7."""
        img, meta = make_grid_puzzle_image(
            rows=3, cols=3, piece_w=80, piece_h=80, gap=40, tab_size=14,
        )

        pieces = segment_pieces(img, min_area_px=500)
        assert len(pieces) == 9, f"Expected 9 pieces, got {len(pieces)}"

        for p in pieces:
            analyze_piece(p)

        candidates = compute_pairwise_scores(pieces)
        graph = build_candidate_graph(pieces, candidates)
        placements = greedy_assemble(pieces, graph)
        metrics = compute_assembly_metrics(pieces, placements, graph)

        assert metrics['largest_component'] > 0.7, \
            f"Largest component {metrics['largest_component']:.2%} < 0.7"

    def test_visualization_output(self):
        """Visualization produces a valid image."""
        img, meta = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        for p in pieces:
            analyze_piece(p)

        candidates = compute_pairwise_scores(pieces)
        graph = build_candidate_graph(pieces, candidates)
        placements = greedy_assemble(pieces, graph)

        result = render_assembly(pieces, placements)
        assert result is not None
        assert result.ndim == 3
        assert result.shape[2] == 3
        assert result.shape[0] > 0 and result.shape[1] > 0

    def test_debug_visualization(self):
        """Debug visualization produces a valid image."""
        img, meta = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        for p in pieces:
            analyze_piece(p)

        debug_img = render_segmentation_debug(img, pieces)
        assert debug_img is not None
        assert debug_img.shape == img.shape

    def test_cli_generates_output_file(self, tmp_path):
        """CLI entrypoint should generate an output file."""
        # Create synthetic image and save to disk
        img, _ = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=50)
        input_path = str(tmp_path / "test_puzzle.png")
        output_path = str(tmp_path / "test_result.png")
        cv2.imwrite(input_path, img)

        # Run solve.py via import
        import sys
        old_argv = sys.argv
        sys.argv = ["solve.py", "--image", input_path, "--output", output_path, "--min-area", "500"]
        
        try:
            from solve import main
            metrics = main()
        finally:
            sys.argv = old_argv

        assert os.path.exists(output_path), f"Output file not created: {output_path}"
        result = cv2.imread(output_path)
        assert result is not None, "Could not read output image"
        assert result.shape[0] > 0 and result.shape[1] > 0
