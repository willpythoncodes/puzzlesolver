import os
import json
import time
import glob
from dataclasses import dataclass
from typing import List, Dict, Any

try:
    from solve import (
        segment_pieces, 
        analyze_piece, 
        compute_pairwise_scores, 
        build_candidate_graph, 
        greedy_assemble, 
        compute_assembly_metrics
    )
except ImportError:
    import solve as solver_mod
    segment_pieces = solver_mod.segment_pieces
    analyze_piece = solver_mod.analyze_piece
    compute_pairwise_scores = solver_mod.compute_pairwise_scores
    build_candidate_graph = solver_mod.build_candidate_graph
    greedy_assemble = solver_mod.greedy_assemble
    compute_assembly_metrics = solver_mod.compute_assembly_metrics

@dataclass
class BenchmarkResult:
    dataset_id: str
    file_name: str
    execution_time: float
    expected_pieces: int
    expected_scattered: int
    detected_pieces: int
    largest_component_fraction: float
    status: str  # "Success" or "Failed"

def run_solver_pipeline(image_path: str) -> Dict[str, Any]:
    import cv2
    img = cv2.imread(image_path)
    if img is None:
        raise IOError(f"Could not read image at {image_path}")

    pieces = segment_pieces(img, min_area_px=800)
    analyzed_pieces = [analyze_piece(p) for p in pieces]
    candidates = compute_pairwise_scores(analyzed_pieces)
    graph = build_candidate_graph(analyzed_pieces, candidates)
    placements = greedy_assemble(analyzed_pieces, graph)
    metrics = compute_assembly_metrics(analyzed_pieces, placements, graph)
    
    return {
        "detected_count": len(pieces),
        "component_fraction": metrics.get('largest_component', 0.0)
    }

def evaluate():
    # Dynamically discover dataset directories matching the pattern 'dataset_run*'
    datasets = [d for d in sorted(glob.glob('dataset_run*')) if os.path.isdir(d)]
    all_results: List[BenchmarkResult] = []

    print("Starting Solver Evaluation...")
    print("-" * 60)

    for ds_id in datasets:
        if not os.path.exists(ds_id):
            print(f"Warning: Directory {ds_id} not found. Skipping.")
            continue

        image_paths = glob.glob(os.path.join(ds_id, "**", "scattered.png"), recursive=True)
        for img_path in image_paths:
            json_path = img_path.replace("scattered.png", "ground_truth.json")
            file_name = os.path.basename(os.path.dirname(img_path)) if os.path.dirname(img_path) else "root"

            if not os.path.exists(json_path):
                print(f"Warning: Ground truth missing for {img_path}. Skipping.")
                continue

            try:
                with open(json_path, 'r') as f:
                    gt = json.load(f)
                
                exp_pieces = len(gt.get('pieces', {}))
                exp_scattered = len(gt.get('scattered_piece_ids', []))

                start_time = time.perf_counter()
                solver_output = run_solver_pipeline(img_path)
                end_time = time.perf_counter()

                all_results.append(BenchmarkResult(
                    dataset_id=ds_id,
                    file_name=file_name,
                    execution_time=end_time - start_time,
                    expected_pieces=exp_pieces,
                    expected_scattered=exp_scattered,
                    detected_pieces=solver_output["detected_count"],
                    largest_component_fraction=solver_output["component_fraction"],
                    status="Success"
                ))
                print(f"Processed {ds_id}/{file_name}: OK")

            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                all_results.append(BenchmarkResult(
                    dataset_id=ds_id,
                    file_name=file_name,
                    execution_time=0.0,
                    expected_pieces=0,
                    expected_scattered=0,
                    detected_pieces=0,
                    largest_component_fraction=0.0,
                    status=f"Failed: {str(e)}"
                ))

    # --- Reporting ---
    header = "| Dataset | File | Time (s) | Exp/Det | Scat. Exp | Comp. Fraction | Status |\n"
    separator = "|---|---|---|---|---|---|---|\n"
    rows = ""
    
    total_time = 0.0
    success_count = 0
    sum_fraction = 0.0

    for r in all_results:
        row = f"| {r.dataset_id} | {r.file_name} | {r.execution_time:.3f} | {r.expected_pieces}/{r.detected_pieces} | {r.expected_scattered} | {r.largest_component_fraction:.4f} | {r.status} |\n"
        rows += row
        if r.status == "Success":
            success_count += 1
            total_time += r.execution_time
            sum_fraction += r.largest_component_fraction

    table = header + separator + rows
    
    num_success = max(1, success_count)
    avg_time = total_time / num_success
    avg_fraction = sum_fraction / num_success
    success_rate = (success_count / len(all_results)) * 100 if all_results else 0

    summary = (
        f"\n## Evaluation Summary\n\n"
        f"- **Total Files Processed:** {len(all_results)}\n"
        f"- **Success Rate:** {success_rate:.2f}%\n"
        f"- **Average Execution Time:** {avg_time:.3f}s\n"
        f"- **Global Mean Component Fraction:** {avg_fraction:.4f}\n"
    )

    full_report = f"# Puzzle Solver Evaluation Report\n\n{table}\n{summary}"
    
    print("\n" + full_report)
    
    with open("evaluation_report.md", "w") as f:
        f.write(full_report)
    print(f"\nReport saved to evaluation_report.md")

if __name__ == "__main__":
    evaluate()