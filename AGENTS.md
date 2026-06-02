# Developer Instruction: Local Agent (PI) Configuration

This file provides system instructions for the local `pi` agent.

## Local LM Studio Backend Configuration
LM Studio is running locally on the system.
- **API Endpoint**: `http://127.0.0.1:1234/v1`
- **Principal Orchestrator / Architect Model**: `lmstudio/gemma-4-26b-a4b-it-mlx`
- **Senior Coding Worker Model**: `lmstudio/gemma-4-31b-dense-platinum`

## Mission
1. Modify `evaluate_solver.py` to dynamically discover all directories matching the pattern `dataset_run*` instead of hardcoding `["dataset_run1", "dataset_run2", "dataset_run3"]`.
2. Do the least work possible: make minimal robust changes and keep modifications scoped strictly to `evaluate_solver.py`.

## Execution Guidance
- Use `glob.glob("dataset_run*")` or a similar directory listing method to dynamically populate the list of datasets to evaluate.
- Sort the discovered directories (e.g., alphabetically or numerically) so the report outputs them in order.
