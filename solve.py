#!/usr/bin/env python3
"""CLI entrypoint for the jigsaw puzzle solver.

Usage:
    python solve.py --image <path> [--invert] [--min-area 3000] [--output result.png]
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from puzzle_solver.segmentation import segment_pieces
from puzzle_solver.edge_analysis import analyze_piece
from puzzle_solver.scoring import compute_pairwise_scores
from puzzle_solver.assembly import (
    build_candidate_graph, greedy_assemble, compute_assembly_metrics,
)
from puzzle_solver.visualization import render_assembly, render_segmentation_debug


def main():
    parser = argparse.ArgumentParser(
        description="Solve a physical jigsaw puzzle from a top-down image.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python solve.py --image puzzle.jpg
  python solve.py --image puzzle.png --invert --min-area 5000
  python solve.py --image puzzle.jpg --output solved.png --debug
        """,
    )
    parser.add_argument(
        "--image", required=True,
        help="Path to the input puzzle image (top-down, non-overlapping pieces)",
    )
    parser.add_argument(
        "--invert", action="store_true", default=False,
        help="Invert the binary threshold (use for dark pieces on light background)",
    )
    parser.add_argument(
        "--min-area", type=int, default=3000,
        help="Minimum piece area in pixels (default: 3000)",
    )
    parser.add_argument(
        "--output", type=str, default="result.png",
        help="Output path for the solved puzzle image (default: result.png)",
    )
    parser.add_argument(
        "--debug", action="store_true", default=False,
        help="Save debug visualization showing segmentation and edge classification",
    )
    parser.add_argument(
        "--shape-weight", type=float, default=0.6,
        help="Weight for shape compatibility score (default: 0.6)",
    )
    parser.add_argument(
        "--color-weight", type=float, default=0.4,
        help="Weight for color compatibility score (default: 0.4)",
    )

    args = parser.parse_args()

    # Load image
    print(f"[1/6] Loading image: {args.image}")
    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: Could not load image '{args.image}'", file=sys.stderr)
        sys.exit(1)
    print(f"      Image size: {image.shape[1]}x{image.shape[0]}")

    # Step 1: Segment pieces
    t0 = time.time()
    print(f"[2/6] Segmenting pieces (min_area={args.min_area}, invert={args.invert})...")
    pieces = segment_pieces(image, invert=args.invert, min_area_px=args.min_area)
    print(f"      Found {len(pieces)} pieces ({time.time()-t0:.2f}s)")

    if not pieces:
        print("Error: No pieces detected. Try adjusting --min-area or --invert.", file=sys.stderr)
        sys.exit(1)

    # Step 2: Corner detection and edge classification
    t0 = time.time()
    print(f"[3/6] Analyzing edges and corners...")
    for p in pieces:
        analyze_piece(p)
    
    edge_counts = {'flat': 0, 'indent': 0, 'outdent': 0}
    for p in pieces:
        for e in p.edges:
            edge_counts[e.edge_type.value] += 1
    print(f"      Edge types: {edge_counts} ({time.time()-t0:.2f}s)")

    # Save debug visualization if requested
    if args.debug:
        debug_path = args.output.rsplit('.', 1)[0] + '_debug.' + args.output.rsplit('.', 1)[-1]
        debug_img = render_segmentation_debug(image, pieces)
        cv2.imwrite(debug_path, debug_img)
        print(f"      Debug image saved to: {debug_path}")

    # Step 3: Pairwise scoring
    t0 = time.time()
    print(f"[4/6] Computing pairwise compatibility scores...")
    candidates = compute_pairwise_scores(
        pieces,
        shape_weight=args.shape_weight,
        color_weight=args.color_weight,
    )
    print(f"      Generated {len(candidates)} match candidates ({time.time()-t0:.2f}s)")
    if candidates:
        print(f"      Best score: {candidates[0].combined_score:.4f}")
        print(f"      Worst score: {candidates[-1].combined_score:.4f}")

    # Step 4: Build candidate graph
    t0 = time.time()
    print(f"[5/6] Building candidate graph and assembling...")
    graph = build_candidate_graph(pieces, candidates)
    print(f"      Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    # Step 5: Greedy assembly
    placements = greedy_assemble(pieces, graph)

    # Compute metrics
    metrics = compute_assembly_metrics(pieces, placements, graph)
    print(f"      Largest component: {metrics['largest_component']:.2%}")
    print(f"      Components: {metrics['n_components']}")
    print(f"      Placed: {metrics['n_placed']}/{len(pieces)} ({time.time()-t0:.2f}s)")

    # Step 6: Render result
    t0 = time.time()
    print(f"[6/6] Rendering result...")
    result = render_assembly(pieces, placements)
    cv2.imwrite(args.output, result)
    print(f"      Result saved to: {args.output} ({time.time()-t0:.2f}s)")
    print(f"\nDone! Largest component metric: {metrics['largest_component']:.2%}")

    return metrics


if __name__ == "__main__":
    main()
