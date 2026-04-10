#!/usr/bin/env python3
"""Profile DLM denoising for roofline analysis.

Measures per-step compute for Dream-7B and open-dcoder-0.5B denoising,
varying draft length K and denoising steps T.  Computes FLOPs per
denoising step (bidirectional attention over prompt + K tokens) and
saves results as JSON.

Usage:
    python profile_dlm_denoise.py \
        --model Dream-org/Dream-v0-Base-7B \
        --draft_lengths 8 16 32 64 \
        --denoise_steps 1 5 10 20 \
        --ctx_lengths 256 1024 4096 \
        --output results/dlm_denoise_profile.json
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, schedule

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GPU hardware specs
# ---------------------------------------------------------------------------
GPU_SPECS: dict[str, dict[str, float]] = {
    "A100": {
        "peak_tflops_bf16": 312.0,
        "hbm_bandwidth_tb_s": 2.0,
        "roofline_crossover": 312.0 / 2.0,
    },
    "H100": {
        "peak_tflops_bf16": 989.0,
        "hbm_bandwidth_tb_s": 3.35,
        "roofline_crossover": 989.0 / 3.35,
    },
}


@dataclass
class DLMModelConfig:
    """Essential architectural parameters for DLM FLOP/byte estimation."""
    name: str
    num_params: int
    num_layers: int
    d_model: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    mask_token_id: int


# Known DLM model configs
DLM_CONFIGS: dict[str, DLMModelConfig] = {
    "Dream-org/Dream-v0-Base-7B": DLMModelConfig(
        name="Dream-7B",
        num_params=7_000_000_000,
        num_layers=28,
        d_model=3584,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=152064,
        mask_token_id=151666,
    ),
    "open-dcoder-0.5B": DLMModelConfig(
        name="open-dcoder-0.5B",
        num_params=500_000_000,
        num_layers=24,
        d_model=896,
        num_kv_heads=2,
        head_dim=64,
        vocab_size=152064,
        mask_token_id=151666,
    ),
}


def detect_gpu() -> str:
    """Return the GPU family string ('A100' or 'H100') or a fallback."""
    if not torch.cuda.is_available():
        return "unknown"
    name = torch.cuda.get_device_name(0).upper()
    if "A100" in name:
        return "A100"
    if "H100" in name:
        return "H100"
    return "unknown"


def estimate_denoise_step_flops(
    cfg: DLMModelConfig, seq_len: int, batch_size: int = 1
) -> float:
    """Estimate FLOPs for one DLM denoising step.

    DLM denoising uses bidirectional attention over the full sequence
    (prompt + K draft tokens).  Unlike AR decode which processes one
    new token, each denoising step processes ALL tokens in the sequence.

    FLOPs_per_step ~= 2 * num_params * seq_len * batch_size
    (each param used for seq_len token positions, each a multiply-add)
    """
    return 2.0 * cfg.num_params * seq_len * batch_size


def estimate_denoise_step_bytes(
    cfg: DLMModelConfig, seq_len: int, batch_size: int = 1
) -> float:
    """Estimate HBM bytes read for one DLM denoising step.

    DLM does NOT use KV cache (bidirectional attention, recomputed each
    step).  Main cost is loading model weights.

    Bytes = weights (2 * num_params for BF16)
          + activations (estimated as 2 * batch * seq_len * d_model * 2)
    """
    weight_bytes = 2.0 * cfg.num_params
    # Activation reads/writes (rough estimate: each layer reads/writes
    # hidden states + attention intermediates)
    activation_bytes = (
        2.0 * batch_size * seq_len * cfg.d_model * 2.0  # BF16
        * cfg.num_layers  # per layer
    )
    return weight_bytes + activation_bytes


def simulate_denoising(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    num_steps: int,
) -> None:
    """Run T denoising forward passes (simplified, no actual unmasking logic).

    We only need to measure compute cost, so we run T forward passes over
    the same input.  In real DLM denoising, tokens would be progressively
    unmasked between steps.
    """
    for _ in range(num_steps):
        _ = model(input_ids, attention_mask=attention_mask)


@torch.no_grad()
def measure_denoise_latency(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    num_steps: int,
    num_repeats: int = 5,
    warmup_repeats: int = 2,
) -> tuple[float, float, float]:
    """Measure denoising latency using CUDA events.

    Returns:
        (total_latency_ms, per_step_latency_ms, median_total_ms)
    """
    device = input_ids.device

    # Warmup
    for _ in range(warmup_repeats):
        simulate_denoising(model, input_ids, attention_mask, mask_token_id, num_steps)
    torch.cuda.synchronize()

    # Measure per-step latencies
    step_latencies: list[float] = []
    total_latencies: list[float] = []

    for _ in range(num_repeats):
        total_start = torch.cuda.Event(enable_timing=True)
        total_end = torch.cuda.Event(enable_timing=True)

        total_start.record()
        for step_idx in range(num_steps):
            step_start = torch.cuda.Event(enable_timing=True)
            step_end = torch.cuda.Event(enable_timing=True)

            step_start.record()
            _ = model(input_ids, attention_mask=attention_mask)
            step_end.record()

            torch.cuda.synchronize()
            step_latencies.append(step_start.elapsed_time(step_end))
        total_end.record()
        torch.cuda.synchronize()
        total_latencies.append(total_start.elapsed_time(total_end))

    step_latencies.sort()
    total_latencies.sort()
    median_per_step = step_latencies[len(step_latencies) // 2]
    median_total = total_latencies[len(total_latencies) // 2]

    return median_total, median_per_step, median_total


def build_masked_input(
    ctx_len: int,
    draft_len: int,
    batch_size: int,
    vocab_size: int,
    mask_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a synthetic input with context tokens + masked draft tokens.

    Returns (input_ids, attention_mask) with shape [batch_size, ctx_len + draft_len].
    """
    seq_len = ctx_len + draft_len
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    # Mask the last draft_len positions
    input_ids[:, ctx_len:] = mask_token_id
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long, device=device)
    return input_ids, attention_mask


def run_single_config(
    model: torch.nn.Module,
    model_cfg: DLMModelConfig,
    ctx_len: int,
    draft_len: int,
    num_steps: int,
    batch_size: int,
    device: torch.device,
    gpu_name: str,
    num_repeats: int = 5,
) -> dict:
    """Profile a single (model, ctx_len, K, T) configuration."""
    logger.info(
        "Profiling %s  ctx=%d  K=%d  T=%d  bs=%d",
        model_cfg.name, ctx_len, draft_len, num_steps, batch_size,
    )

    seq_len = ctx_len + draft_len
    input_ids, attention_mask = build_masked_input(
        ctx_len, draft_len, batch_size, model_cfg.vocab_size,
        model_cfg.mask_token_id, device,
    )

    # Latency measurement
    total_ms, per_step_ms, _ = measure_denoise_latency(
        model, input_ids, attention_mask, model_cfg.mask_token_id,
        num_steps, num_repeats=num_repeats,
    )

    # FLOP and byte estimates
    flops_per_step = estimate_denoise_step_flops(model_cfg, seq_len, batch_size)
    bytes_per_step = estimate_denoise_step_bytes(model_cfg, seq_len, batch_size)
    total_flops = flops_per_step * num_steps
    total_bytes = bytes_per_step * num_steps
    arithmetic_intensity = flops_per_step / bytes_per_step

    # Utilization estimates
    gpu_spec = GPU_SPECS.get(gpu_name, GPU_SPECS["A100"])
    peak_flops_per_ms = gpu_spec["peak_tflops_bf16"] * 1e9
    compute_utilization = flops_per_step / (peak_flops_per_ms * per_step_ms)
    sm_utilization_est = min(compute_utilization, 1.0)

    peak_bw_bytes_per_ms = gpu_spec["hbm_bandwidth_tb_s"] * 1e9
    measured_bw = bytes_per_step / per_step_ms
    hbm_bw_utilization = measured_bw / peak_bw_bytes_per_ms

    result = {
        "model": model_cfg.name,
        "ctx_len": ctx_len,
        "draft_len_K": draft_len,
        "denoise_steps_T": num_steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "flops_per_step": flops_per_step,
        "bytes_per_step": bytes_per_step,
        "total_flops": total_flops,
        "total_bytes": total_bytes,
        "AI": arithmetic_intensity,
        "per_step_latency_ms": per_step_ms,
        "total_latency_ms": total_ms,
        "sm_utilization": sm_utilization_est,
        "compute_utilization": compute_utilization,
        "hbm_bw_utilization": hbm_bw_utilization,
        "gpu": gpu_name,
    }
    logger.info(
        "  -> total=%.1fms  per_step=%.2fms  AI=%.2f  SM_util=%.4f  HBM_bw=%.4f",
        total_ms, per_step_ms, arithmetic_intensity,
        sm_utilization_est, hbm_bw_utilization,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile DLM denoising for roofline analysis."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Dream-org/Dream-v0-Base-7B",
        help="DLM model identifier.",
    )
    parser.add_argument(
        "--draft_lengths",
        type=int,
        nargs="+",
        default=[8, 16, 32, 64],
        help="Draft block lengths (K) to profile.",
    )
    parser.add_argument(
        "--denoise_steps",
        type=int,
        nargs="+",
        default=[1, 5, 10, 20],
        help="Number of denoising steps (T) to profile.",
    )
    parser.add_argument(
        "--ctx_lengths",
        type=int,
        nargs="+",
        default=[256, 1024, 4096],
        help="Context lengths to profile.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for denoising.",
    )
    parser.add_argument(
        "--num_repeats",
        type=int,
        default=5,
        help="Measurement repeats for median computation.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/dlm_denoise_profile.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16"],
        help="Model dtype.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = detect_gpu()
    logger.info("Detected GPU: %s", gpu_name)

    # Resolve model config
    if args.model not in DLM_CONFIGS:
        raise ValueError(
            f"Unknown model {args.model}. Supported: {list(DLM_CONFIGS.keys())}"
        )
    model_cfg = DLM_CONFIGS[args.model]

    # Load model
    logger.info("Loading DLM model %s ...", args.model)
    from transformers import AutoModelForMaskedLM, AutoModelForCausalLM

    dtype = getattr(torch, args.dtype)

    # Dream models use a custom architecture; try AutoModel with trust_remote_code
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception:
        logger.info("Falling back to AutoModelForMaskedLM...")
        model = AutoModelForMaskedLM.from_pretrained(
            args.model,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
    model.eval()

    # Run profiling grid
    results: list[dict] = []
    for ctx_len in args.ctx_lengths:
        for K in args.draft_lengths:
            for T in args.denoise_steps:
                try:
                    result = run_single_config(
                        model=model,
                        model_cfg=model_cfg,
                        ctx_len=ctx_len,
                        draft_len=K,
                        num_steps=T,
                        batch_size=args.batch_size,
                        device=device,
                        gpu_name=gpu_name,
                        num_repeats=args.num_repeats,
                    )
                    results.append(result)
                except torch.cuda.OutOfMemoryError:
                    logger.warning(
                        "OOM for ctx=%d K=%d T=%d — skipping.", ctx_len, K, T
                    )
                    torch.cuda.empty_cache()
                except Exception as exc:
                    logger.error(
                        "Error profiling ctx=%d K=%d T=%d: %s",
                        ctx_len, K, T, exc,
                    )

    # Save results
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s (%d configs)", out_path, len(results))


if __name__ == "__main__":
    main()
