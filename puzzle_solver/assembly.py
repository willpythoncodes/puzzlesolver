"""Module 5 & 6: Graph construction and greedy assembly.

Module 5: Build a NetworkX graph where nodes are pieces and edges are
weighted by compatibility score between their edge pairs.

Module 6: Greedy assembly — place the highest-confidence pair first,
then grow islands by attaching pieces with the best available score.
"""

from __future__ import annotations

from typing import List, Dict, Tuple, Set, Optional
from dataclasses import dataclass

import numpy as np
import networkx as nx

from .types import Piece, MatchCandidate, EdgeType


@dataclass
class Placement:
    """Stores the solved placement for a piece on the assembly canvas."""
    piece_id: int
    offset_x: float
    offset_y: float
    rotation_deg: float = 0.0


def build_candidate_graph(
    pieces: List[Piece],
    candidates: List[MatchCandidate],
    max_candidates_per_edge: int = 5,
) -> nx.Graph:
    """Build a weighted candidate graph from pairwise match scores.
    
    Nodes represent pieces (with piece_id as the node identifier).
    Edges represent potential matches, with attributes:
      - weight: combined compatibility score (lower = better)
      - edge_a_idx, edge_b_idx: which edges connect
      - shape_score, color_score: component scores
    
    To keep the graph manageable, only the top-k candidates per edge are kept.
    """
    G = nx.Graph()
    
    # Add all pieces as nodes
    for p in pieces:
        G.add_node(p.piece_id, piece=p)
    
    # Track how many candidates each edge has
    edge_candidate_count: Dict[Tuple[int, int], int] = {}
    
    for cand in candidates:
        key_a = (cand.piece_a_id, cand.edge_a_idx)
        key_b = (cand.piece_b_id, cand.edge_b_idx)
        
        count_a = edge_candidate_count.get(key_a, 0)
        count_b = edge_candidate_count.get(key_b, 0)
        
        if count_a >= max_candidates_per_edge or count_b >= max_candidates_per_edge:
            continue
        
        # Use a unique edge key since multiple edges can connect same pair of pieces
        edge_key = (cand.piece_a_id, cand.edge_a_idx, cand.piece_b_id, cand.edge_b_idx)
        
        # NetworkX multigraph would be more correct, but for simplicity we'll
        # keep the best match between any pair of pieces
        if G.has_edge(cand.piece_a_id, cand.piece_b_id):
            existing = G[cand.piece_a_id][cand.piece_b_id]
            if cand.combined_score < existing['weight']:
                G[cand.piece_a_id][cand.piece_b_id].update({
                    'weight': cand.combined_score,
                    'edge_a_idx': cand.edge_a_idx,
                    'edge_b_idx': cand.edge_b_idx,
                    'shape_score': cand.shape_score,
                    'color_score': cand.color_score,
                    'all_candidates': existing.get('all_candidates', []) + [cand],
                })
        else:
            G.add_edge(
                cand.piece_a_id, cand.piece_b_id,
                weight=cand.combined_score,
                edge_a_idx=cand.edge_a_idx,
                edge_b_idx=cand.edge_b_idx,
                shape_score=cand.shape_score,
                color_score=cand.color_score,
                all_candidates=[cand],
            )
        
        edge_candidate_count[key_a] = count_a + 1
        edge_candidate_count[key_b] = count_b + 1
    
    return G


def greedy_assemble(
    pieces: List[Piece],
    graph: nx.Graph,
) -> List[Placement]:
    """Greedy assembly: place pieces by best compatibility score.
    
    Algorithm:
    1. Sort all graph edges by weight (ascending — best first)
    2. Place the best-matching pair as the seed
    3. For each remaining piece, find the best available edge that connects
       it to an already-placed piece, and place it adjacent
    4. Continue until no more placements are possible
    
    Returns a list of Placement objects with (piece_id, offset_x, offset_y).
    Pieces that couldn't be placed are omitted.
    """
    if not pieces:
        return []
    
    piece_map = {p.piece_id: p for p in pieces}
    
    # Sort edges by weight (best match first)
    edges_sorted = sorted(
        graph.edges(data=True),
        key=lambda e: e[2].get('weight', float('inf'))
    )
    
    if not edges_sorted:
        # No candidates — place pieces independently in a row
        placements = []
        x_offset = 0.0
        for p in pieces:
            placements.append(Placement(
                piece_id=p.piece_id,
                offset_x=x_offset,
                offset_y=0.0,
            ))
            _, _, w, h = p.bbox
            x_offset += w + 20
        return placements
    
    placed: Dict[int, Placement] = {}
    # Track which edges on each piece are already used
    used_edges: Dict[int, Set[int]] = {p.piece_id: set() for p in pieces}
    
    def _get_edge_vector(piece: Piece, edge_idx: int) -> Tuple[float, float]:
        """Get the direction vector of an edge (start corner → end corner)."""
        if not piece.edges or edge_idx >= len(piece.edges):
            return (1.0, 0.0)
        edge = piece.edges[edge_idx]
        pts = edge.contour_points
        if len(pts) < 2:
            return (1.0, 0.0)
        dx = float(pts[-1][0] - pts[0][0])
        dy = float(pts[-1][1] - pts[0][1])
        length = np.sqrt(dx*dx + dy*dy)
        if length < 1e-6:
            return (1.0, 0.0)
        return (dx / length, dy / length)
    
    def _get_edge_midpoint(piece: Piece, edge_idx: int) -> Tuple[float, float]:
        """Get the midpoint of an edge in piece crop coordinates."""
        if not piece.edges or edge_idx >= len(piece.edges):
            _, _, w, h = piece.bbox
            return (w / 2, h / 2)
        edge = piece.edges[edge_idx]
        pts = edge.contour_points
        mid_idx = len(pts) // 2
        return (float(pts[mid_idx][0]), float(pts[mid_idx][1]))
    
    def _get_edge_normal_outward(piece: Piece, edge_idx: int) -> Tuple[float, float]:
        """Get outward-facing normal of an edge."""
        if not piece.edges or edge_idx >= len(piece.edges):
            return (0.0, -1.0)
        edge = piece.edges[edge_idx]
        pts = edge.contour_points
        if len(pts) < 2:
            return (0.0, -1.0)
        
        # Edge direction
        dx = float(pts[-1][0] - pts[0][0])
        dy = float(pts[-1][1] - pts[0][1])
        length = np.sqrt(dx*dx + dy*dy)
        if length < 1e-6:
            return (0.0, -1.0)
        
        # Normal (perpendicular to edge, pointing outward from centroid)
        nx_val = -dy / length
        ny_val = dx / length
        
        # Check if it points outward (away from piece centroid)
        cx = np.mean(piece.contour_xy[:, 0])
        cy = np.mean(piece.contour_xy[:, 1])
        mid = _get_edge_midpoint(piece, edge_idx)
        to_center_x = cx - mid[0]
        to_center_y = cy - mid[1]
        
        if nx_val * to_center_x + ny_val * to_center_y > 0:
            nx_val = -nx_val
            ny_val = -ny_val
        
        return (nx_val, ny_val)

    def place_adjacent(existing_pid: int, new_pid: int, 
                       edge_existing_idx: int, edge_new_idx: int):
        """Place new_pid adjacent to existing_pid along their matched edges."""
        existing = piece_map[existing_pid]
        new_piece = piece_map[new_pid]
        existing_placement = placed[existing_pid]
        
        # Get edge midpoint and outward normal for existing piece
        mid_exist = _get_edge_midpoint(existing, edge_existing_idx)
        normal_exist = _get_edge_normal_outward(existing, edge_existing_idx)
        
        # Get edge midpoint of new piece
        mid_new = _get_edge_midpoint(new_piece, edge_new_idx)
        
        # The new piece should be placed so its matching edge faces the existing edge
        # Offset: start from existing piece's edge midpoint (in global coords),
        # then shift outward by a small gap
        _, _, w_new, h_new = new_piece.bbox
        
        global_mid_x = existing_placement.offset_x + mid_exist[0]
        global_mid_y = existing_placement.offset_y + mid_exist[1]
        
        # Place new piece so its matching edge midpoint aligns with existing edge
        # and offset outward along the normal
        gap = 2.0  # small gap between pieces for visualization clarity
        new_offset_x = global_mid_x + normal_exist[0] * (w_new * 0.5 + gap) - mid_new[0]
        new_offset_y = global_mid_y + normal_exist[1] * (h_new * 0.5 + gap) - mid_new[1]
        
        placed[new_pid] = Placement(
            piece_id=new_pid,
            offset_x=new_offset_x,
            offset_y=new_offset_y,
        )
        used_edges[existing_pid].add(edge_existing_idx)
        used_edges[new_pid].add(edge_new_idx)
    
    # Step 1: Place the seed pair (best match)
    best_edge = edges_sorted[0]
    pid_a, pid_b = best_edge[0], best_edge[1]
    data = best_edge[2]
    
    # Place piece A at origin
    placed[pid_a] = Placement(piece_id=pid_a, offset_x=0.0, offset_y=0.0)
    
    # Place piece B adjacent to A
    place_adjacent(pid_a, pid_b, data['edge_a_idx'], data['edge_b_idx'])
    
    # Step 2: Iteratively attach best-matching unplaced pieces
    max_iterations = len(pieces) * 2  # Safety limit
    iteration = 0
    
    while len(placed) < len(pieces) and iteration < max_iterations:
        iteration += 1
        best_candidate = None
        best_score = float('inf')
        
        for u, v, edata in edges_sorted:
            # One must be placed and the other not
            u_placed = u in placed
            v_placed = v in placed
            
            if u_placed == v_placed:
                continue  # Both placed or both unplaced
            
            placed_pid = u if u_placed else v
            unplaced_pid = v if u_placed else u
            edge_placed = edata['edge_a_idx'] if u_placed and u == edata.get('_orig_u', u) else edata['edge_b_idx']
            edge_unplaced = edata['edge_b_idx'] if u_placed else edata['edge_a_idx']
            
            # Correctly get edge indices based on which piece is which
            if placed_pid == u:
                # u is the first piece in the edge data
                edge_placed_idx = edata['edge_a_idx']
                edge_unplaced_idx = edata['edge_b_idx']
            else:
                edge_placed_idx = edata['edge_b_idx']
                edge_unplaced_idx = edata['edge_a_idx']
            
            # Check if edges are already used
            if edge_placed_idx in used_edges.get(placed_pid, set()):
                continue
            if edge_unplaced_idx in used_edges.get(unplaced_pid, set()):
                continue
            
            score = edata.get('weight', float('inf'))
            if score < best_score:
                best_score = score
                best_candidate = (placed_pid, unplaced_pid, edge_placed_idx, edge_unplaced_idx)
        
        if best_candidate is None:
            break  # No more valid placements
        
        placed_pid, unplaced_pid, e_placed, e_unplaced = best_candidate
        place_adjacent(placed_pid, unplaced_pid, e_placed, e_unplaced)
    
    # If any pieces remain unplaced, add them in a row below
    unplaced_pids = [p.piece_id for p in pieces if p.piece_id not in placed]
    if unplaced_pids:
        # Find the bounding box of placed pieces
        max_y = 0.0
        for pl in placed.values():
            p = piece_map[pl.piece_id]
            _, _, _, h = p.bbox
            max_y = max(max_y, pl.offset_y + h)
        
        x_offset = 0.0
        for pid in unplaced_pids:
            p = piece_map[pid]
            _, _, w, h = p.bbox
            placed[pid] = Placement(
                piece_id=pid,
                offset_x=x_offset,
                offset_y=max_y + 50,
            )
            x_offset += w + 20
    
    return list(placed.values())


def compute_assembly_metrics(
    pieces: List[Piece],
    placements: List[Placement],
    graph: nx.Graph,
) -> Dict[str, float]:
    """Compute assembly quality metrics.
    
    Returns:
      - largest_component: fraction of pieces in the largest connected component
      - n_components: number of connected components
      - n_placed: number of pieces that were placed with a connection
    """
    if not pieces:
        return {'largest_component': 0.0, 'n_components': 0, 'n_placed': 0}
    
    placed_ids = {pl.piece_id for pl in placements}
    
    # Build a subgraph of actually-used connections
    assembly_graph = nx.Graph()
    for pid in placed_ids:
        assembly_graph.add_node(pid)
    
    # Add edges for pieces that were placed adjacently
    for u, v, data in graph.edges(data=True):
        if u in placed_ids and v in placed_ids:
            assembly_graph.add_edge(u, v)
    
    if len(assembly_graph) == 0:
        return {'largest_component': 0.0, 'n_components': 0, 'n_placed': 0}
    
    components = list(nx.connected_components(assembly_graph))
    largest = max(len(c) for c in components) if components else 0
    
    return {
        'largest_component': largest / len(pieces),
        'n_components': len(components),
        'n_placed': len(placed_ids),
    }
