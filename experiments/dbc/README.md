# DBC: Draft by Committee

Parallel short-trajectory ensemble speculative decoding with diffusion language model drafters.

## Overview

DBC generates N independent DLM denoising trajectories in a **single batched forward pass**, ranks them using a lightweight scoring function, and selects the best draft for **linear** AR verification. Verification cost is O(K), identical to single-trajectory speculative decoding.

### Core Theoretical Result

```
E[MAT_N] = sum_{k=1}^{K} [1 - (1 - p^k)^N]
```

The MAT gain from best-of-N scales **logarithmically** with N:

```
E[MAT_N] ~ E[MAT_1] + log(N) / log(1/p)
```

## Experiments

| Script | Description |
|--------|-------------|
| `n_trajectory_sweep.py` | Sweep N in {1,2,4,8,16}, measure MAT improvement |
| `ranker_comparison.py` | Compare 5 ranker strategies (denoising loss, convergence, entropy, majority vote, oracle) |
| `analytical_model.py` | E[MAT_N] derivation, validation, and plotting |
| `run_dbc.py` | Full end-to-end DBC speculative decoding loop |

## Rankers

1. **DenoisingLossRanker** -- Re-mask and measure DLM reconstruction confidence (1 forward pass)
2. **ConvergenceRanker** -- How quickly tokens stabilized during denoising (free)
3. **EntropyRanker** -- Average token-level entropy from final-step logits (free)
4. **MajorityVoteRanker** -- Agreement with positional consensus across N trajectories (free)
5. **OracleRanker** -- AR model verifies all N (upper bound, N forward passes)

## Quick Start

```bash
# Analytical model (no GPU needed)
python experiments/dbc/analytical_model.py --action all --p_values 0.6 0.7 0.8 --K 16

# Full DBC experiment (requires GPU + models)
python experiments/dbc/run_dbc.py \
    --dlm_model Dream-org/Dream-v0-Base-7B \
    --ar_model Qwen/Qwen2.5-32B \
    --ranker majority_vote \
    --N 4 --K 16 --T 8

# N-trajectory sweep
python experiments/dbc/n_trajectory_sweep.py \
    --N_values 1 2 4 8 16 \
    --K 16 --T 8

# Ranker comparison
python experiments/dbc/ranker_comparison.py \
    --N 8 --K 16 --T 8 --num_prompts 200
```
