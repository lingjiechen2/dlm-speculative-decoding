# RGFCD: Roofline-Guided Free-Compute DLM Drafting — Experiments

Profiling and analysis experiments to validate that DLM denoising compute can be hidden within the idle compute budget of memory-bound AR decode.

## Overview

| Script | Purpose |
|--------|---------|
| `profile_ar_decode.py` | Profile AR model decode: SM utilization, HBM bandwidth, arithmetic intensity |
| `profile_dlm_denoise.py` | Profile DLM denoising: compute intensity per step, per K |
| `coexecution_test.py` | Test co-execution of DLM + AR on same GPU, measure real overhead |
| `free_compute_envelope.py` | Compute max DLM budget for <X% overhead at each (target, batch, ctx_len) |
| `roofline_plot.py` | Generate roofline diagrams |

## Prerequisites

```bash
pip install torch transformers matplotlib numpy
```

Models used:
- **AR targets**: `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-14B`, `Qwen/Qwen2.5-32B`
- **DLM drafters**: `Dream-org/Dream-v0-Base-7B`, `open-dcoder-0.5B`

## Quick Start

### 1. Profile AR Decode

```bash
python experiments/rgfcd/profile_ar_decode.py \
    --model Qwen/Qwen2.5-7B \
    --batch_sizes 1 2 4 8 16 \
    --ctx_lengths 256 1024 4096 16384 \
    --num_decode_tokens 100 \
    --output results/ar_decode_profile.json
```

### 2. Profile DLM Denoising

```bash
python experiments/rgfcd/profile_dlm_denoise.py \
    --model Dream-org/Dream-v0-Base-7B \
    --draft_lengths 8 16 32 64 \
    --denoise_steps 1 5 10 20 \
    --ctx_lengths 256 1024 4096 \
    --output results/dlm_denoise_profile.json
```

### 3. Co-Execution Test

```bash
python experiments/rgfcd/coexecution_test.py \
    --ar_model Qwen/Qwen2.5-7B \
    --dlm_model Dream-org/Dream-v0-Base-7B \
    --batch_sizes 1 4 8 \
    --ctx_lengths 1024 \
    --draft_lengths 16 32 64 \
    --denoise_steps 10 20 \
    --num_ar_tokens 64 \
    --output results/coexecution_results.json
```

### 4. Compute Free-Compute Envelope

From profiling data:
```bash
python experiments/rgfcd/free_compute_envelope.py \
    --mode profile \
    --ar_profile results/ar_decode_profile.json \
    --dlm_profile results/dlm_denoise_profile.json \
    --overhead_threshold 0.05 \
    --output results/free_compute_envelope.json
```

Or via live binary search with synthetic load:
```bash
python experiments/rgfcd/free_compute_envelope.py \
    --mode live \
    --ar_model Qwen/Qwen2.5-7B \
    --batch_sizes 1 2 4 8 \
    --ctx_lengths 256 1024 4096 \
    --overhead_threshold 0.05 \
    --output results/free_compute_envelope.json
```

### 5. Generate Roofline Plots

Theoretical estimates (no GPU required):
```bash
python experiments/rgfcd/roofline_plot.py \
    --mode theoretical \
    --gpu H100 \
    --output figures/roofline_theoretical.pdf
```

From profiling data:
```bash
python experiments/rgfcd/roofline_plot.py \
    --mode profile \
    --ar_profile results/ar_decode_profile.json \
    --dlm_profile results/dlm_denoise_profile.json \
    --envelope results/free_compute_envelope.json \
    --gpu H100 \
    --output figures/roofline.pdf
```

## Output Formats

### AR Decode Profile (JSON)
```json
[
  {
    "model": "Qwen2.5-7B",
    "batch_size": 1,
    "ctx_len": 1024,
    "flops": 14000000000.0,
    "bytes": 14058585088.0,
    "AI": 0.996,
    "latency_ms": 5.2,
    "sm_utilization": 0.027,
    "compute_utilization": 0.027,
    "hbm_bw_utilization": 0.62,
    "gpu": "H100"
  }
]
```

### DLM Denoise Profile (JSON)
```json
[
  {
    "model": "Dream-7B",
    "ctx_len": 1024,
    "draft_len_K": 32,
    "denoise_steps_T": 10,
    "seq_len": 1056,
    "flops_per_step": 14784000000000.0,
    "AI": 32.5,
    "per_step_latency_ms": 15.0,
    "total_latency_ms": 150.0,
    "gpu": "H100"
  }
]
```

### Free Compute Envelope (JSON)
```json
{
  "envelope": [...],
  "heatmap": {
    "Qwen2.5-7B": {
      "1": {"256": 5e11, "1024": 6e11},
      "4": {"256": 2e11, "1024": 3e11}
    }
  }
}
```

## Key Concepts

- **Arithmetic Intensity (AI)**: FLOPs / bytes transferred. AR decode at bs=1 has AI ~ 1 (severely memory-bound). DLM denoising has AI ~ K (draft length), 30-60x higher.
- **Roofline Crossover**: A100 = 156 FLOPs/byte, H100 = 295 FLOPs/byte. Operations below this are memory-bound.
- **Free Compute**: The gap between AR decode's actual compute utilization (<5% at bs=1) and peak GPU FLOPS. DLM denoising can run in this gap.
- **Overhead Threshold**: Maximum acceptable wall-clock overhead from co-execution (default: 5%).

## Timing Methodology

All timing uses `torch.cuda.Event` for accurate GPU timing (not `time.perf_counter()`). Profiling uses `torch.profiler` with proper warm-up phases.

FLOPs estimation:
- AR decode: `2 * num_params * batch_size` per token
- DLM denoise: `2 * num_params * seq_len * batch_size` per step

HBM bytes estimation:
- Weights: `2 * num_params` (BF16)
- KV cache: `2 * num_layers * 2 * d_model * ctx_len * batch_size * 2` bytes
