#!/usr/bin/env python3
"""Profile autoregressive LLM decode phase for roofline analysis.

Measures per-step FLOPs (estimated from model config), HBM bytes read
(weights + KV cache), latency, arithmetic intensity, and SM utilization
for Qwen2.5-{7B, 14B, 32B} across a grid of batch sizes and context
lengths.  Results are saved as JSON for downstream roofline plotting
and free-compute-envelope computation.

Usage:
    python profile_ar_decode.py \
        --model Qwen/Qwen2.5-7B \
        --batch_sizes 1 2 4 8 16 \
        --ctx_lengths 256 1024 4096 16384 \
        --num_decode_tokens 100 \
        --warmup_tokens 20 \
        --output results/ar_decode_profile.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, schedule

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GPU hardware specs for roofline reference
# ---------------------------------------------------------------------------
GPU_SPECS: dict[str, dict[str, float]] = {
    "A100": {
        "peak_tflops_bf16": 312.0,
        "hbm_bandwidth_tb_s": 2.0,
        "roofline_crossover": 312.0 / 2.0,  # 156 FLOPs/byte
    },
    "H100": {
        "peak_tflops_bf16": 989.0,
        "hbm_bandwidth_tb_s": 3.35,
        "roofline_crossover": 989.0 / 3.35,  # ~295.2 FLOPs/byte
    },
}


@dataclass
class ModelConfig:
    """Essential architectural parameters for FLOP / byte estimation."""
    name: str
    num_params: int
    num_layers: int
    d_model: int  # hidden size
    num_kv_heads: int
    head_dim: int
    vocab_size: int


# Qwen2.5 family configs (BF16)
QWEN_CONFIGS: dict[str, ModelConfig] = {
    "Qwen/Qwen2.5-7B": ModelConfig(
        name="Qwen2.5-7B",
        num_params=7_000_000_000,
        num_layers=28,
        d_model=3584,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=152064,
    ),
    "Qwen/Qwen2.5-14B": ModelConfig(
        name="Qwen2.5-14B",
        num_params=14_000_000_000,
        num_layers=48,
        d_model=5120,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=152064,
    ),
    "Qwen/Qwen2.5-32B": ModelConfig(
        name="Qwen2.5-32B",
        num_params=32_000_000_000,
        num_layers=64,
        d_model=5120,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=152064,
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


def estimate_decode_flops(cfg: ModelConfig, batch_size: int) -> float:
    """Estimate FLOPs for a single AR decode step (one new token per sequence).

    For transformer decode, FLOPs ~= 2 * num_params * batch_size.
    Each parameter participates in one multiply-add per token.
    """
    return 2.0 * cfg.num_params * batch_size


def estimate_decode_bytes(cfg: ModelConfig, batch_size: int, ctx_len: int) -> float:
    """Estimate HBM bytes read during a single decode step.

    Two main components:
    1. Model weights: 2 * num_params bytes (BF16 = 2 bytes per param)
    2. KV cache read: 2 (K+V) * num_layers * num_kv_heads * head_dim * ctx_len
       * batch_size * 2 bytes
    """
    weight_bytes = 2.0 * cfg.num_params
    kv_bytes = (
        2.0  # K and V
        * cfg.num_layers
        * cfg.num_kv_heads
        * cfg.head_dim
        * ctx_len
        * batch_size
        * 2.0  # BF16
    )
    return weight_bytes + kv_bytes


def build_kv_cache_via_prefill(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
) -> tuple[torch.Tensor, object]:
    """Run a prefill pass to populate the KV cache.

    Returns (last_token_ids, past_key_values).
    """
    with torch.no_grad():
        outputs = model(input_ids, use_cache=True)
    past_kv = outputs.past_key_values
    last_token = outputs.logits[:, -1:, :].argmax(dim=-1)
    return last_token, past_kv


@torch.no_grad()
def measure_decode_latency(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    past_key_values: object,
    num_decode_tokens: int,
    warmup_tokens: int,
) -> tuple[float, float]:
    """Measure median per-token decode latency using CUDA events.

    Returns:
        (median_latency_ms, total_time_ms) over the measured tokens.
    """
    device = input_ids.device
    token_ids = input_ids  # shape [B, 1]
    pkv = past_key_values

    # Warm-up phase
    for _ in range(warmup_tokens):
        outputs = model(token_ids, past_key_values=pkv, use_cache=True)
        pkv = outputs.past_key_values
        token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    # Measurement phase
    latencies: list[float] = []
    for _ in range(num_decode_tokens):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        outputs = model(token_ids, past_key_values=pkv, use_cache=True)
        pkv = outputs.past_key_values
        token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)
        end_event.record()

        torch.cuda.synchronize()
        latencies.append(start_event.elapsed_time(end_event))

    latencies.sort()
    median_lat = latencies[len(latencies) // 2]
    total_time = sum(latencies)
    return median_lat, total_time


@torch.no_grad()
def profile_with_torch_profiler(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    past_key_values: object,
    num_steps: int = 10,
    warmup_steps: int = 3,
) -> dict:
    """Run torch.profiler to get operator-level CUDA stats.

    Returns a dict with aggregated CUDA time and estimated SM utilization.
    """
    token_ids = input_ids
    pkv = past_key_values

    total_cuda_time_us = 0.0
    kernel_count = 0

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(
            wait=1, warmup=warmup_steps, active=num_steps, repeat=1
        ),
        record_shapes=True,
        with_flops=True,
    ) as prof:
        for step_idx in range(1 + warmup_steps + num_steps):
            outputs = model(token_ids, past_key_values=pkv, use_cache=True)
            pkv = outputs.past_key_values
            token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)
            prof.step()

    # Aggregate CUDA kernel stats
    for evt in prof.key_averages():
        if evt.device_type == torch.autograd.DeviceType.CUDA:  # type: ignore[attr-defined]
            total_cuda_time_us += evt.cuda_time_total
            kernel_count += evt.count

    return {
        "total_cuda_time_us": total_cuda_time_us,
        "kernel_count": kernel_count,
    }


def run_single_config(
    model: torch.nn.Module,
    model_cfg: ModelConfig,
    batch_size: int,
    ctx_len: int,
    num_decode_tokens: int,
    warmup_tokens: int,
    device: torch.device,
    gpu_name: str,
) -> dict:
    """Profile a single (model, batch_size, ctx_len) configuration."""
    logger.info(
        "Profiling %s  bs=%d  ctx=%d", model_cfg.name, batch_size, ctx_len
    )

    # Build random input prompt
    input_ids = torch.randint(
        0, model_cfg.vocab_size, (batch_size, ctx_len), device=device
    )

    # Prefill to populate KV cache
    last_token, past_kv = build_kv_cache_via_prefill(model, input_ids)

    # Latency measurement
    median_lat_ms, total_time_ms = measure_decode_latency(
        model, last_token, past_kv, num_decode_tokens, warmup_tokens
    )

    # FLOP and byte estimates
    flops_per_step = estimate_decode_flops(model_cfg, batch_size)
    bytes_per_step = estimate_decode_bytes(model_cfg, batch_size, ctx_len)
    arithmetic_intensity = flops_per_step / bytes_per_step

    # Compute utilization estimate (based on median latency)
    gpu_spec = GPU_SPECS.get(gpu_name, GPU_SPECS["A100"])
    peak_flops_per_ms = gpu_spec["peak_tflops_bf16"] * 1e9  # TFLOPS -> FLOPs/ms
    compute_utilization = flops_per_step / (peak_flops_per_ms * median_lat_ms)
    sm_utilization_est = min(compute_utilization, 1.0)

    # HBM bandwidth utilization
    peak_bw_bytes_per_ms = gpu_spec["hbm_bandwidth_tb_s"] * 1e9  # TB/s -> bytes/ms
    measured_bw = bytes_per_step / median_lat_ms  # bytes/ms
    hbm_bw_utilization = measured_bw / peak_bw_bytes_per_ms

    result = {
        "model": model_cfg.name,
        "batch_size": batch_size,
        "ctx_len": ctx_len,
        "flops": flops_per_step,
        "bytes": bytes_per_step,
        "AI": arithmetic_intensity,
        "latency_ms": median_lat_ms,
        "total_time_ms": total_time_ms,
        "sm_utilization": sm_utilization_est,
        "compute_utilization": compute_utilization,
        "hbm_bw_utilization": hbm_bw_utilization,
        "gpu": gpu_name,
        "num_decode_tokens": num_decode_tokens,
    }
    logger.info(
        "  -> latency=%.2fms  AI=%.2f  SM_util=%.4f  HBM_bw_util=%.4f",
        median_lat_ms,
        arithmetic_intensity,
        sm_utilization_est,
        hbm_bw_utilization,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile AR decode for roofline analysis."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B",
        help="HuggingFace model ID (must be a Qwen2.5 model).",
    )
    parser.add_argument(
        "--batch_sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16],
        help="Batch sizes to profile.",
    )
    parser.add_argument(
        "--ctx_lengths",
        type=int,
        nargs="+",
        default=[256, 1024, 4096, 16384],
        help="Context lengths to profile.",
    )
    parser.add_argument(
        "--num_decode_tokens",
        type=int,
        default=100,
        help="Number of decode tokens to measure per config.",
    )
    parser.add_argument(
        "--warmup_tokens",
        type=int,
        default=20,
        help="Number of warmup decode tokens before measurement.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/ar_decode_profile.json",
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
    if args.model not in QWEN_CONFIGS:
        raise ValueError(
            f"Unknown model {args.model}. Supported: {list(QWEN_CONFIGS.keys())}"
        )
    model_cfg = QWEN_CONFIGS[args.model]

    # Load model
    logger.info("Loading model %s ...", args.model)
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Run profiling grid
    results: list[dict] = []
    for bs in args.batch_sizes:
        for ctx in args.ctx_lengths:
            try:
                result = run_single_config(
                    model=model,
                    model_cfg=model_cfg,
                    batch_size=bs,
                    ctx_len=ctx,
                    num_decode_tokens=args.num_decode_tokens,
                    warmup_tokens=args.warmup_tokens,
                    device=device,
                    gpu_name=gpu_name,
                )
                results.append(result)
            except torch.cuda.OutOfMemoryError:
                logger.warning(
                    "OOM for bs=%d ctx=%d — skipping.", bs, ctx
                )
                torch.cuda.empty_cache()
            except Exception as exc:
                logger.error(
                    "Error profiling bs=%d ctx=%d: %s", bs, ctx, exc
                )

    # Save results
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s (%d configs)", out_path, len(results))


if __name__ == "__main__":
    main()
