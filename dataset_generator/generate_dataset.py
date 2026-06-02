"""Main dataset generator: generates jigsaw puzzle test images.

Workflow per puzzle:
  1. Call ComfyUI to generate a source image (cycling categories)
  2. Cut the image into 1000-piece jigsaw grid with Bézier-curve edges
  3. Select a random subset of pieces and scatter them on a dark background
  4. Save source image, scattered photo, cutting grid overlay, and ground truth JSON
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .comfyui_client import ComfyUIClient
from .jigsaw_cutter import cut_puzzle, render_cutting_grid
from .prompts import get_prompt_sequence
from .scatterer import scatter_pieces


def generate_single_puzzle(
    puzzle_idx: int,
    prompt: str,
    negative_prompt: str,
    category: str,
    client: ComfyUIClient,
    output_dir: Path,
    rows: int,
    cols: int,
    pieces_per_photo: int,
    gen_width: int,
    gen_height: int,
    seed: int,
) -> dict:
    """Generate a single puzzle dataset entry.

    Returns metadata dict for this puzzle.
    """
    puzzle_dir = output_dir / f"puzzle_{puzzle_idx:03d}"
    puzzle_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Generate source image via ComfyUI
    print(f"  [1/4] Generating source image ({category})...", end="", flush=True)
    t0 = time.time()
    source_bgr = client.generate_image(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=gen_width,
        height=gen_height,
        seed=seed,
    )
    elapsed = time.time() - t0
    print(f" done ({elapsed:.1f}s, {source_bgr.shape[1]}x{source_bgr.shape[0]})")

    cv2.imwrite(str(puzzle_dir / "source.png"), source_bgr)

    # Step 2: Cut into jigsaw pieces
    print(f"  [2/4] Cutting into {rows}×{cols} = {rows * cols} pieces...", end="", flush=True)
    t0 = time.time()
    all_pieces = cut_puzzle(source_bgr, rows=rows, cols=cols, seed=seed)
    elapsed = time.time() - t0
    print(f" done ({elapsed:.1f}s)")

    # Save cutting grid overlay
    grid_overlay = render_cutting_grid(source_bgr, rows=rows, cols=cols, seed=seed)
    cv2.imwrite(str(puzzle_dir / "debug_grid.png"), grid_overlay)

    # Step 3: Select random subset and scatter
    rng = np.random.RandomState(seed + puzzle_idx)
    n_scatter = min(pieces_per_photo, len(all_pieces))
    subset_indices = rng.choice(len(all_pieces), size=n_scatter, replace=False)
    subset = [all_pieces[i] for i in subset_indices]

    print(f"  [3/4] Scattering {n_scatter} pieces...", end="", flush=True)
    t0 = time.time()
    scattered_img, placements = scatter_pieces(
        subset, canvas_w=768, canvas_h=1024, rng=rng,
    )
    elapsed = time.time() - t0
    print(f" done ({elapsed:.1f}s, placed {len(placements)}/{n_scatter})")

    cv2.imwrite(str(puzzle_dir / "scattered.png"), scattered_img)

    # Step 4: Save ground truth
    ground_truth = {
        "puzzle_id": puzzle_idx,
        "source_prompt": prompt,
        "category": category,
        "grid": {"rows": rows, "cols": cols},
        "total_pieces": rows * cols,
        "seed": seed,
        "scattered_piece_ids": [int(p.piece_id) for p in subset],
        "placements": placements,
        "pieces": {},
    }

    for p in all_pieces:
        ground_truth["pieces"][str(p.piece_id)] = {
            "grid_pos": [p.grid_row, p.grid_col],
            "edge_types": p.edge_types,
            "neighbors": {k: v for k, v in p.neighbors.items()},
        }

    with open(puzzle_dir / "ground_truth.json", "w") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"  [4/4] Saved to {puzzle_dir}")
    return ground_truth


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic jigsaw puzzle dataset using ComfyUI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python -m dataset_generator.generate_dataset --n-puzzles 150 --rerun 8
  python -m dataset_generator.generate_dataset --n-puzzles 100 --rows 25 --cols 40
  python -m dataset_generator.generate_dataset --n-puzzles 150 --rerun 5 --pieces-per-photo 40
        """,
    )
    parser.add_argument(
        "--output-dir", type=str, default="./dataset",
        help="Output directory for generated dataset (default: ./dataset)",
    )
    parser.add_argument(
        "--n-puzzles", type=int, default=150,
        help="Number of puzzles per run variant (default: 150)",
    )
    parser.add_argument(
        "--rerun", type=int, default=1,
        help="Number of dataset variants to generate with different seeds & piece counts (default: 1). "
             "Example: --rerun 8 generates 8 variants, each with auto-incremented seed and varied pieces-per-photo",
    )
    parser.add_argument(
        "--rows", type=int, default=25,
        help="Number of piece rows (default: 25 for ~1000 pieces)",
    )
    parser.add_argument(
        "--cols", type=int, default=40,
        help="Number of piece columns (default: 40 for ~1000 pieces)",
    )
    parser.add_argument(
        "--pieces-per-photo", type=int, default=None,
        help="Number of pieces to scatter per photo (default: auto-vary 30-50 across reruns)",
    )
    parser.add_argument(
        "--comfyui-url", type=str, default="http://localhost:8188",
        help="ComfyUI server URL (default: http://localhost:8188)",
    )
    parser.add_argument(
        "--gen-width", type=int, default=768,
        help="Generated image width (default: 768)",
    )
    parser.add_argument(
        "--gen-height", type=int, default=560,
        help="Generated image height, matching 26.5:19 ratio (default: 560)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Base random seed (default: random). With --rerun, each variant gets seed + (run_idx * 1000)",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip puzzles whose output directory already exists",
    )

    args = parser.parse_args()

    # Initialize seed if not provided
    if args.seed is None:
        args.seed = random.randint(0, 999999)
        print(f"No seed provided. Generated random base seed: {args.seed}")

    # Validate rerun parameter
    if args.rerun < 1:
        print("ERROR: --rerun must be >= 1")
        sys.exit(1)

    # Test ComfyUI connection (once, at startup)
    client = ComfyUIClient(base_url=args.comfyui_url)
    print("Connecting to ComfyUI...", end="", flush=True)
    try:
        stats = client.test_connection()
        version = stats["system"]["comfyui_version"]
        device = stats["devices"][0]["name"]
        print(f" connected (v{version}, device={device})")
    except Exception as e:
        print(f"\nERROR: Cannot connect to ComfyUI at {args.comfyui_url}: {e}")
        sys.exit(1)

    # Create base output directory
    base_output_dir = Path(args.output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)

    # Summary stats across all reruns
    all_variants = []
    t_total_all = time.time()

    # Generate multiple variants
    for run_idx in range(args.rerun):
        # Auto-vary pieces-per-photo across runs if not specified
        if args.pieces_per_photo is None:
            # Distribute 30-50 across reruns
            min_pieces, max_pieces = 30, 50
            pieces_per_photo = min_pieces + int((max_pieces - min_pieces) * (run_idx / max(args.rerun - 1, 1)))
        else:
            pieces_per_photo = args.pieces_per_photo

        # Auto-increment seed for each variant
        variant_seed = args.seed + (run_idx * 1000)

        # Create variant-specific output directory
        variant_dir = base_output_dir / f"dataset_seed_{variant_seed:05d}_pieces_{pieces_per_photo:02d}"
        variant_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*70}")
        print(f"VARIANT {run_idx + 1}/{args.rerun}")
        print(f"  Seed: {variant_seed}")
        print(f"  Pieces per photo: {pieces_per_photo}")
        print(f"  Output: {variant_dir.resolve()}")
        print(f"{'='*70}\n")

        # Generate prompt sequence for this variant
        prompts = get_prompt_sequence(args.n_puzzles, seed=variant_seed)

        print(f"Generating {args.n_puzzles} puzzles "
              f"({args.rows}×{args.cols} = {args.rows * args.cols} pieces each)")
        print(f"Scattering {pieces_per_photo} pieces per photo\n")

        manifest = []
        t_variant = time.time()

        for i, (pos_prompt, neg_prompt, category) in enumerate(prompts):
            puzzle_idx = i + 1
            puzzle_dir = variant_dir / f"puzzle_{puzzle_idx:03d}"

            if args.skip_existing and puzzle_dir.exists():
                print(f"[{puzzle_idx}/{args.n_puzzles}] Skipping (exists)")
                continue

            print(f"[{puzzle_idx}/{args.n_puzzles}] Puzzle #{puzzle_idx} ({category})", end="", flush=True)
            try:
                meta = generate_single_puzzle(
                    puzzle_idx=puzzle_idx,
                    prompt=pos_prompt,
                    negative_prompt=neg_prompt,
                    category=category,
                    client=client,
                    output_dir=variant_dir,
                    rows=args.rows,
                    cols=args.cols,
                    pieces_per_photo=pieces_per_photo,
                    gen_width=args.gen_width,
                    gen_height=args.gen_height,
                    seed=variant_seed + i,
                )
                print(" ✓")
                manifest.append({
                    "puzzle_id": puzzle_idx,
                    "category": category,
                    "dir": f"puzzle_{puzzle_idx:03d}",
                    "total_pieces": args.rows * args.cols,
                    "scattered_count": len(meta["placements"]),
                })
            except Exception as e:
                print(f" ✗ ERROR: {e}")
                manifest.append({
                    "puzzle_id": puzzle_idx,
                    "category": category,
                    "dir": f"puzzle_{puzzle_idx:03d}",
                    "error": str(e),
                })

        elapsed_variant = time.time() - t_variant

        # Save variant manifest
        with open(variant_dir / "manifest.json", "w") as f:
            json.dump({
                "variant_run": run_idx + 1,
                "total_variants": args.rerun,
                "total_puzzles": args.n_puzzles,
                "grid": {"rows": args.rows, "cols": args.cols},
                "pieces_per_photo": pieces_per_photo,
                "seed": variant_seed,
                "puzzles": manifest,
                "elapsed_seconds": elapsed_variant,
            }, f, indent=2)

        print(f"\n✓ Variant {run_idx + 1} complete: {len(manifest)} puzzles in {elapsed_variant:.0f}s")

        all_variants.append({
            "variant_run": run_idx + 1,
            "seed": variant_seed,
            "pieces_per_photo": pieces_per_photo,
            "output_dir": str(variant_dir.relative_to(base_output_dir)),
            "total_puzzles": len(manifest),
            "elapsed_seconds": elapsed_variant,
        })

    # Save master manifest (across all variants)
    elapsed_total_all = time.time() - t_total_all
    master_manifest = {
        "description": "Multi-variant jigsaw puzzle dataset",
        "total_variants": args.rerun,
        "total_puzzles_all_variants": args.n_puzzles * args.rerun,
        "grid": {"rows": args.rows, "cols": args.cols},
        "base_seed": args.seed,
        "variants": all_variants,
        "elapsed_seconds_total": elapsed_total_all,
    }

    with open(base_output_dir / "MASTER_MANIFEST.json", "w") as f:
        json.dump(master_manifest, f, indent=2)

    print(f"\n{'='*70}")
    print(f"✓ ALL VARIANTS COMPLETE")
    print(f"{'='*70}")
    print(f"Total variants: {args.rerun}")
    print(f"Total puzzles: {args.n_puzzles * args.rerun}")
    print(f"Total time: {elapsed_total_all:.0f}s ({elapsed_total_all/60:.1f} minutes)")
    print(f"\nMaster manifest: {base_output_dir / 'MASTER_MANIFEST.json'}")
    print(f"Base output: {base_output_dir.resolve()}\n")

    print("Variant summary:")
    for variant in all_variants:
        print(f"  Variant {variant['variant_run']}: seed={variant['seed']}, pieces={variant['pieces_per_photo']}, "
              f"puzzles={variant['total_puzzles']}, time={variant['elapsed_seconds']:.0f}s")


if __name__ == "__main__":
    main()
