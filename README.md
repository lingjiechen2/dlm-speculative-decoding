# DLM Speculative Decoding

Speculative decoding with Diffusion Language Model (DLM) drafters. This project explores using masked diffusion models (Dream-7B, open-dcoder) as draft models for accelerating autoregressive target models (Qwen2.5 family).

## Key Ideas

- **POCS (Joint L,D Pareto Scheduling)**: Find optimal (draft_length L, denoising_steps D) configurations via grid search and Pareto analysis.
- **RGFCD (Residual-Guided Few-step Conditional Drafting)**: Distill multi-step DLM into fewer steps with residual guidance.
- **SED (Speculative Entropy-based Drafting)**: Adaptive denoising steps based on entropy of intermediate predictions.
- **STB (Speculative Tree Branching)**: Multi-trajectory DLM drafting with tree verification.
- **DBC (Draft Budget Control)**: Dynamic budget allocation across speculative decoding rounds.

## Installation

```bash
pip install -e .
```

## Project Structure

```
src/
  models/          - DLM drafter and AR verifier wrappers
  speculative_decoding/  - Core SD engine, verification strategies, metrics
  utils/           - CUDA timing, data loading
experiments/
  pocs/            - (L,D) grid search and Pareto analysis
configs/
  default.yaml     - Default hyperparameters
```

## Usage

```bash
# Run POCS grid search
python experiments/pocs/grid_search.py --config configs/default.yaml

# Analyze Pareto frontier
python experiments/pocs/pareto_analysis.py --results results/grid_search.json

# Run baselines
python experiments/pocs/run_baselines.py --config configs/default.yaml
```
