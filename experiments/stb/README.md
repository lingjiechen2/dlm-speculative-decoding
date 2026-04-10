# STB: Stochastic Trajectory Branching

Tree-structured speculative decoding with Diffusion Language Model (DLM) drafters.

## Overview

STB exploits the inherent stochasticity of DLM denoising to produce **tree-structured draft candidates** for autoregressive (AR) speculative decoding — entirely **training-free**.

**Key idea**: K independent denoising trajectories from a shared intermediate state yield diverse yet coherent token sequences. These are organized into a prefix-sharing tree and verified against the AR target in a single batched forward pass with a tree attention mask.

## Architecture

```
src/tree/
├── prefix_tree.py       # Trie-based prefix tree from K token sequences
├── tree_attention.py    # Tree attention mask generation for AR verification
└── stb_drafter.py       # STB: shared-then-branch denoising + tree construction
```

## Experiments

| Script | Description |
|--------|-------------|
| `diversity_analysis.py` | Run K trajectories, measure pairwise overlap and prefix sharing |
| `branching_ablation.py` | Vary branching point (0%, 25%, 50%, 75% shared steps) |
| `k_ablation.py` | Vary K in {2, 4, 8, 16}, measure MAT vs cost |
| `run_stb.py` | Main STB experiment with full tree verification |

## Quick Start

```bash
# Diversity analysis (no AR model needed)
python experiments/stb/diversity_analysis.py \
    --model_path Dream-org/Dream-v0-Base-7B \
    --K 16 --temperatures 0.0 0.3 0.6 0.9 1.0

# Branching point ablation
python experiments/stb/branching_ablation.py \
    --drafter_path Dream-org/Dream-v0-Base-7B \
    --target_path Qwen/Qwen2.5-32B \
    --branching_points 0.0 0.25 0.5 0.75

# K ablation
python experiments/stb/k_ablation.py \
    --drafter_path Dream-org/Dream-v0-Base-7B \
    --target_path Qwen/Qwen2.5-32B \
    --k_values 1 2 4 8 16

# Full STB generation
python experiments/stb/run_stb.py \
    --drafter_path Dream-org/Dream-v0-Base-7B \
    --target_path Qwen/Qwen2.5-32B \
    --K 8 --branching_point 0.5 --temperature 0.6
```

## Key Parameters

| Parameter | Description | Recommended |
|-----------|-------------|-------------|
| `K` | Number of branches | 4-8 |
| `branching_point` (beta) | Fraction of shared denoising steps | 0.25-0.50 |
| `branch_temperature` | Sampling temperature in independent phase | 0.6 |
| `draft_length` | Number of new tokens per round | 16 |
| `total_denoising_steps` | Total DLM denoising steps | 16 |

## Model Requirements

- **DLM drafter**: Must support masked-diffusion denoising (e.g., Dream-7B, Fast-dLLM v2 1.5B)
- **AR target**: Must support custom 2D attention masks (`attn_implementation="eager"` or `"sdpa"`, NOT Flash Attention 2)
- **Tokenizer compatibility**: Drafter and target must share the same tokenizer/vocabulary

## Metrics

- **MAT** (Mean Accepted Tokens): Average tokens accepted per verification round
- **PSR** (Prefix Sharing Ratio): `1 - num_tree_nodes / (K * draft_length)`
- **PTO** (Pairwise Token Overlap): Position-wise agreement between trajectory pairs
- **Speedup**: Wall-clock time ratio vs vanilla AR generation
