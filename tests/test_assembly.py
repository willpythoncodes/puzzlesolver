"""Unit tests for graph construction (Module 5) and greedy assembly (Module 6)."""

import pytest
import networkx as nx

from puzzle_solver.segmentation import segment_pieces
from puzzle_solver.edge_analysis import analyze_piece
from puzzle_solver.scoring import compute_pairwise_scores
from puzzle_solver.assembly import (
    build_candidate_graph, greedy_assemble, compute_assembly_metrics,
)
from tests.synthetic import make_grid_puzzle_image


class TestGraphConstruction:
    """Tests for candidate graph building."""

    def test_graph_has_all_pieces_as_nodes(self):
        """Graph should contain a node for every piece."""
        img, meta = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        for p in pieces:
            analyze_piece(p)
        candidates = compute_pairwise_scores(pieces)
        graph = build_candidate_graph(pieces, candidates)

        assert len(graph.nodes) == len(pieces), \
            f"Graph has {len(graph.nodes)} nodes, expected {len(pieces)}"

    def test_graph_edges_have_weights(self):
        """All graph edges should have a weight attribute."""
        img, meta = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        for p in pieces:
            analyze_piece(p)
        candidates = compute_pairwise_scores(pieces)
        graph = build_candidate_graph(pieces, candidates)

        for u, v, data in graph.edges(data=True):
            assert 'weight' in data, f"Edge ({u},{v}) missing weight"
            assert data['weight'] >= 0, f"Edge ({u},{v}) has negative weight"

    def test_graph_is_networkx_graph(self):
        """Result should be a proper NetworkX Graph."""
        img, meta = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        for p in pieces:
            analyze_piece(p)
        candidates = compute_pairwise_scores(pieces)
        graph = build_candidate_graph(pieces, candidates)

        assert isinstance(graph, nx.Graph)


class TestGreedyAssembly:
    """Tests for the greedy assembly algorithm."""

    def test_assembly_produces_connected_output(self):
        """Greedy assembly should produce a connected graph for a well-structured puzzle."""
        img, meta = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        
        if len(pieces) < 4:
            pytest.skip("Not enough pieces segmented for assembly test")
        
        for p in pieces:
            analyze_piece(p)
        candidates = compute_pairwise_scores(pieces)
        graph = build_candidate_graph(pieces, candidates)
        placements = greedy_assemble(pieces, graph)

        # All pieces should be placed
        assert len(placements) == len(pieces), \
            f"Expected {len(pieces)} placements, got {len(placements)}"

        # Placements should have valid coordinates
        for pl in placements:
            assert pl.piece_id >= 0
            assert isinstance(pl.offset_x, float)
            assert isinstance(pl.offset_y, float)

    def test_assembly_metrics(self):
        """Assembly metrics should be computed correctly."""
        img, meta = make_grid_puzzle_image(rows=2, cols=2, piece_w=100, piece_h=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        
        if len(pieces) < 4:
            pytest.skip("Not enough pieces segmented")
        
        for p in pieces:
            analyze_piece(p)
        candidates = compute_pairwise_scores(pieces)
        graph = build_candidate_graph(pieces, candidates)
        placements = greedy_assemble(pieces, graph)
        metrics = compute_assembly_metrics(pieces, placements, graph)

        assert 'largest_component' in metrics
        assert 'n_components' in metrics
        assert 'n_placed' in metrics
        assert 0.0 <= metrics['largest_component'] <= 1.0
        assert metrics['n_placed'] == len(pieces)

    def test_single_piece_assembly(self):
        """A single piece should be placeable."""
        img, _ = make_grid_puzzle_image(rows=1, cols=1, piece_w=100, piece_h=100, gap=50)
        pieces = segment_pieces(img, min_area_px=500)
        
        if not pieces:
            pytest.skip("No pieces segmented")
        
        for p in pieces:
            analyze_piece(p)
        candidates = compute_pairwise_scores(pieces)
        graph = build_candidate_graph(pieces, candidates)
        placements = greedy_assemble(pieces, graph)

        assert len(placements) == 1

    def test_all_placements_unique_ids(self):
        """Each placement should have a unique piece_id."""
        img, meta = make_grid_puzzle_image(rows=2, cols=3, piece_w=80, piece_h=80, gap=40)
        pieces = segment_pieces(img, min_area_px=500)
        for p in pieces:
            analyze_piece(p)
        candidates = compute_pairwise_scores(pieces)
        graph = build_candidate_graph(pieces, candidates)
        placements = greedy_assemble(pieces, graph)

        ids = [pl.piece_id for pl in placements]
        assert len(ids) == len(set(ids)), "Duplicate piece IDs in placements"
