#!/usr/bin/env python3
"""Compute the free-compute envelope for DLM drafting.

For each (target model, batch_size, ctx_len) configuration, determines
the maximum DLM compute budget (model_size x T x K) that adds less
than a given overhead threshold to AR decode wall-clock time.

Uses profiling data from profile_ar_decode.py and profile_dlm_denoise.py,
or runs synthetic compute loads via CUBLAS GEMMs to perform binary search
for the envelope boundary.

Output: heatmap data as JSON mapping each config to its max free budget
in FLOPs.

Usage:
    # From profiling data:
    python free_compute_envelope.py \
        --ar_profile results/ar_decode_profile.json \
        --dlm_profile results/dlm_denoise_profile.json \
        --overhead_threshold 0.05 \
        --output results/free_compute_envelope.json

    # With live measurement (binary search using synthetic load):
    python free_compute_envelope.py \
        --mode live \
        --ar_model Qwen/Qwen2.5-7B \
        --batch_sizes 1 2 4 8 \
        --ctx_lengths 256 1024 4096 \
        --overhead_threshold 0.05 \
        --output results/free_compute_envelope.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GPU specs
# ---------------------------------------------------------------------------
GPU_SPECS: dict[str, dict[str, float]] = {
    "A100": {"peak_tflops_bf16": 312.0, "hbm_bandwidth_tb_s": 2.0},
    "H100": {"peak_tflops_bf16": 989.0, "hbm_bandwidth_tb_s": 3.35},
}

# DLM model references for budget-to-config mapping
DLM_MODELS: dict[str, int] = {
    "Dream-7B": 7_000_000_000,
    "open-dcoder-0.5B": 500_000_000,
    "Fast-dLLM-1.5B": 1_500_000_000,
}


def detect_gpu() -> str:
    """Detect GPU family."""
    if not torch.cuda.is_available():
        return "unknown"
    name = torch.cuda.get_device_name(0).upper()
    if "A100" in name:
        return "A100"
    if "H100" in name:
        return "H100"
    return "unknown"


# ---------------------------------------------------------------------------
# Analytical envelope computation (from profiling data)
# ---------------------------------------------------------------------------

def compute_envelope_from_profiles(
    ar_profile_path: str,
    dlm_profile_path: str,
    overhead_threshold: float = 0.05,
) -> list[dict]:
    """Compute the free-compute envelope analytically from profiling data.

    For each AR config, we know:
    - t_ar: decode latency per token
    - compute_utilization: fraction of peak FLOPS used by AR

    The free compute per AR token is:
        free_flops = peak_flops * t_ar * (1 - compute_utilization) * overhead_threshold_factor

    We allow DLM compute up to overhead_threshold of extra latency:
        max_dlm_flops = overhead_threshold * peak_flops * t_ar
    (i.e., if DLM adds at most 5% overhead, it can use up to 5% of peak
    compute for the duration of AR decode — but since AR is memory-bound,
    the actual free compute is MUCH larger than this conservative estimate.)

    More precise: since AR uses <5% compute, the free compute is ~95% of
    peak.  DLM running at, say, 30% utilization can fit entirely in the gap
    as long as total compute stays below ~100%.
    """
    with open(ar_profile_path) as f:
        ar_data = json.load(f)
    with open(dlm_profile_path) as f:
        dlm_data = json.load(f)

    gpu_name = ar_data[0].get("gpu", "A100") if ar_data else "A100"
    gpu_spec = GPU_SPECS.get(gpu_name, GPU_SPECS["A100"])
    peak_flops_per_ms = gpu_spec["peak_tflops_bf16"] * 1e9  # FLOPs/ms

    results: list[dict] = []

    for ar_entry in ar_data:
        model = ar_entry["model"]
        bs = ar_entry["batch_size"]
        ctx_len = ar_entry["ctx_len"]
        t_ar_ms = ar_entry["latency_ms"]
        ar_compute_util = ar_entry.get("compute_utilization", 0.03)

        # Available free compute fraction
        free_compute_fraction = 1.0 - ar_compute_util

        # Method 1: Conservative — DLM budget = overhead_threshold * peak * t_ar
        # This assumes DLM compute directly adds to wall-clock if it
        # exceeds the free fraction.
        max_dlm_flops_conservative = (
            overhead_threshold * peak_flops_per_ms * t_ar_ms
        )

        # Method 2: Roofline-aware — DLM can use up to free_compute_fraction
        # of peak without ANY overhead.  Beyond that, it adds overhead.
        # Total "free" budget = free_compute_fraction * peak * t_ar * num_ar_tokens
        # For a single AR step:
        free_flops_per_ar_step = free_compute_fraction * peak_flops_per_ms * t_ar_ms

        # Method 3: With bandwidth contention factor
        # HBM bandwidth may be shared, so we apply a derating factor
        ar_hbm_util = ar_entry.get("hbm_bw_utilization", 0.6)
        bw_derating = max(0.1, 1.0 - ar_hbm_util)  # remaining BW fraction
        free_flops_bw_aware = free_flops_per_ar_step * min(1.0, bw_derating / 0.3)

        # Map budget to DLM configurations
        dlm_configs: list[dict] = []
        for dlm_name, dlm_params in DLM_MODELS.items():
            for K in [8, 16, 32, 64]:
                seq_len = ctx_len + K
                flops_per_step = 2.0 * dlm_params * seq_len
                max_steps_conservative = max(
                    0, int(max_dlm_flops_conservative / flops_per_step)
                )
                max_steps_roofline = max(
                    0, int(free_flops_per_ar_step / flops_per_step)
                )
                max_steps_bw_aware = max(
                    0, int(free_flops_bw_aware / flops_per_step)
                )
                dlm_configs.append({
                    "dlm_model": dlm_name,
                    "draft_len_K": K,
                    "flops_per_step": flops_per_step,
                    "max_T_conservative": max_steps_conservative,
                    "max_T_roofline": max_steps_roofline,
                    "max_T_bw_aware": max_steps_bw_aware,
                })

        results.append({
            "ar_model": model,
            "batch_size": bs,
            "ctx_len": ctx_len,
            "ar_latency_ms": t_ar_ms,
            "ar_compute_util": ar_compute_util,
            "ar_hbm_bw_util": ar_hbm_util,
            "free_compute_fraction": free_compute_fraction,
            "max_free_flops_conservative": max_dlm_flops_conservative,
            "max_free_flops_roofline": free_flops_per_ar_step,
            "max_free_flops_bw_aware": free_flops_bw_aware,
            "overhead_threshold": overhead_threshold,
            "gpu": gpu_name,
            "dlm_configurations": dlm_configs,
        })

    return results


# ---------------------------------------------------------------------------
# Live binary search envelope (using synthetic GEMM load)
# ---------------------------------------------------------------------------

@torch.no_grad()
def synthetic_compute_load(
    target_flops: float,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Generate a synthetic compute load via matrix multiplication.

    Creates GEMM operations totaling approximately target_flops.
    FLOPs for (M, K) @ (K, N) = 2 * M * K * N.
    """
    # Choose matrix dimensions to achieve target FLOPs
    # Use square matrices for simplicity: FLOPs = 2 * N^3
    # N = (target_flops / 2) ^ (1/3)
    if target_flops <= 0:
        return
    n = int(math.pow(target_flops / 2.0, 1.0 / 3.0))
    n = max(n, 64)  # minimum size for GPU efficiency
    n = min(n, 16384)  # cap to avoid OOM

    # Adjust number of iterations if one GEMM isn't enough
    flops_per_gemm = 2.0 * n * n * n
    num_iters = max(1, int(target_flops / flops_per_gemm))

    a = torch.randn(n, n, dtype=dtype, device=device)
    b = torch.randn(n, n, dtype=dtype, device=device)
    for _ in range(num_iters):
        _ = torch.mm(a, b)


@torch.no_grad()
def measure_ar_with_synthetic_load(
    ar_model: torch.nn.Module,
    input_ids: torch.Tensor,
    num_tokens: int,
    synthetic_flops: float,
    device: torch.device,
    warmup_tokens: int = 10,
) -> float:
    """Measure AR decode time with a concurrent synthetic compute load.

    Returns wall-clock time in ms.
    """
    stream_ar = torch.cuda.Stream(device=device)
    stream_synth = torch.cuda.Stream(device=device)

    # Prefill + warmup
    outputs = ar_model(input_ids, use_cache=True)
    past_kv = outputs.past_key_values
    token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    for _ in range(warmup_tokens):
        outputs = ar_model(token_ids, past_key_values=past_kv, use_cache=True)
        past_kv = outputs.past_key_values
        token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()

    with torch.cuda.stream(stream_ar):
        for _ in range(num_tokens):
            outputs = ar_model(token_ids, past_key_values=past_kv, use_cache=True)
            past_kv = outputs.past_key_values
            token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    with torch.cuda.stream(stream_synth):
        synthetic_compute_load(synthetic_flops, device)

    end_event.record()
    torch.cuda.synchronize()

    return start_event.elapsed_time(end_event)


@torch.no_grad()
def binary_search_envelope(
    ar_model: torch.nn.Module,
    input_ids: torch.Tensor,
    num_tokens: int,
    t_ar_baseline: float,
    overhead_threshold: float,
    device: torch.device,
    lo_flops: float = 1e9,
    hi_flops: float = 1e15,
    tolerance: float = 1e10,
    max_iters: int = 30,
) -> float:
    """Binary search for max synthetic FLOPs with < threshold overhead.

    Returns the maximum FLOPs budget.
    """
    for i in range(max_iters):
        if hi_flops - lo_flops < tolerance:
            break
        mid = (lo_flops + hi_flops) / 2.0

        # Measure 3 times and take median
        times = []
        for _ in range(3):
            t = measure_ar_with_synthetic_load(
                ar_model, input_ids, num_tokens, mid, device
            )
            times.append(t)
        times.sort()
        t_coexec = times[1]

        overhead = (t_coexec - t_ar_baseline) / t_ar_baseline
        logger.debug(
            "  iter=%d  budget=%.2e  coexec=%.1fms  overhead=%.3f",
            i, mid, t_coexec, overhead,
        )

        if overhead < overhead_threshold:
            lo_flops = mid
        else:
            hi_flops = mid

    return lo_flops


def compute_envelope_live(
    ar_model_name: str,
    batch_sizes: list[int],
    ctx_lengths: list[int],
    overhead_threshold: float,
    num_ar_tokens: int,
    dtype_str: str,
) -> list[dict]:
    """Compute the envelope via live binary search with synthetic loads."""
    device = torch.device("cuda")
    dtype = getattr(torch, dtype_str)

    from transformers import AutoModelForCausalLM

    logger.info("Loading AR model: %s", ar_model_name)
    ar_model = AutoModelForCausalLM.from_pretrained(
        ar_model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    ar_model.eval()

    results: list[dict] = []

    for bs in batch_sizes:
        for ctx_len in ctx_lengths:
            logger.info(
                "Binary search envelope: %s bs=%d ctx=%d", ar_model_name, bs, ctx_len
            )
            input_ids = torch.randint(0, 152064, (bs, ctx_len), device=device)

            # Measure AR baseline
            from experiments.rgfcd.profile_ar_decode import measure_ar_only  # type: ignore
            # Inline baseline measurement
            outputs = ar_model(input_ids, use_cache=True)
            past_kv = outputs.past_key_values
            token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

            # Warmup
            for _ in range(10):
                outputs = ar_model(token_ids, past_key_values=past_kv, use_cache=True)
                past_kv = outputs.past_key_values
                token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

            # Baseline timing (3 runs, take median)
            baselines = []
            for _ in range(3):
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                pkv = past_kv
                tids = token_ids

                torch.cuda.synchronize()
                start_ev.record()
                for _ in range(num_ar_tokens):
                    out = ar_model(tids, past_key_values=pkv, use_cache=True)
                    pkv = out.past_key_values
                    tids = out.logits[:, -1:, :].argmax(dim=-1)
                end_ev.record()
                torch.cuda.synchronize()
                baselines.append(start_ev.elapsed_time(end_ev))

            baselines.sort()
            t_ar_baseline = baselines[1]

            # Binary search
            max_free_flops = binary_search_envelope(
                ar_model, input_ids, num_ar_tokens,
                t_ar_baseline, overhead_threshold, device,
            )

            # Map to DLM configs
            dlm_configs: list[dict] = []
            for dlm_name, dlm_params in DLM_MODELS.items():
                for K in [8, 16, 32, 64]:
                    seq_len = ctx_len + K
                    flops_per_step = 2.0 * dlm_params * seq_len
                    max_T = max(0, int(max_free_flops / flops_per_step))
                    dlm_configs.append({
                        "dlm_model": dlm_name,
                        "draft_len_K": K,
                        "max_T": max_T,
                        "flops_per_step": flops_per_step,
                    })

            results.append({
                "ar_model": ar_model_name,
                "batch_size": bs,
                "ctx_len": ctx_len,
                "t_ar_baseline_ms": t_ar_baseline,
                "max_free_flops": max_free_flops,
                "overhead_threshold": overhead_threshold,
                "num_ar_tokens": num_ar_tokens,
                "gpu": detect_gpu(),
                "dlm_configurations": dlm_configs,
            })

            logger.info(
                "  -> AR=%.1fms  MaxFreeFlops=%.2e", t_ar_baseline, max_free_flops
            )

    return results


# ---------------------------------------------------------------------------
# Heatmap formatting
# ---------------------------------------------------------------------------

def format_as_heatmap(envelope_data: list[dict]) -> dict:
    """Restructure envelope data as a nested dict for heatmap visualization.

    Returns: {ar_model: {batch_size: {ctx_len: max_free_flops}}}
    """
    heatmap: dict = {}
    for entry in envelope_data:
        model = entry["ar_model"]
        bs = str(entry["batch_size"])
        ctx = str(entry["ctx_len"])
        budget_key = "max_free_flops" if "max_free_flops" in entry else "max_free_flops_roofline"
        budget = entry.get(budget_key, entry.get("max_free_flops_conservative", 0))

        heatmap.setdefault(model, {})
        heatmap[model].setdefault(bs, {})
        heatmap[model][bs][ctx] = budget

    return heatmap


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute free-compute envelope for DLM drafting."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="profile",
        choices=["profile", "live"],
        help="'profile': from saved profiling data; 'live': binary search with synthetic load.",
    )
    # Profile mode arguments
    parser.add_argument(
        "--ar_profile",
        type=str,
        default="results/ar_decode_profile.json",
        help="Path to AR profiling JSON (profile mode).",
    )
    parser.add_argument(
        "--dlm_profile",
        type=str,
        default="results/dlm_denoise_profile.json",
        help="Path to DLM profiling JSON (profile mode).",
    )
    # Live mode arguments
    parser.add_argument(
        "--ar_model",
        type=str,
        default="Qwen/Qwen2.5-7B",
        help="AR model (live mode).",
    )
    parser.add_argument(
        "--batch_sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Batch sizes (live mode).",
    )
    parser.add_argument(
        "--ctx_lengths",
        type=int,
        nargs="+",
        default=[256, 1024, 4096],
        help="Context lengths (live mode).",
    )
    parser.add_argument(
        "--num_ar_tokens",
        type=int,
        default=64,
        help="AR decode tokens for live measurement.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16"],
    )
    # Common
    parser.add_argument(
        "--overhead_threshold",
        type=float,
        default=0.05,
        help="Max allowed overhead fraction (e.g., 0.05 = 5%%).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/free_compute_envelope.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    if args.mode == "profile":
        logger.info("Computing envelope from profiling data...")
        envelope = compute_envelope_from_profiles(
            args.ar_profile, args.dlm_profile, args.overhead_threshold
        )
    else:
        logger.info("Computing envelope via live binary search...")
        envelope = compute_envelope_live(
            ar_model_name=args.ar_model,
            batch_sizes=args.batch_sizes,
            ctx_lengths=args.ctx_lengths,
            overhead_threshold=args.overhead_threshold,
            num_ar_tokens=args.num_ar_tokens,
            dtype_str=args.dtype,
        )

    # Build heatmap view
    heatmap = format_as_heatmap(envelope)

    output_data = {
        "envelope": envelope,
        "heatmap": heatmap,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output_data, f, indent=2)
    logger.info("Envelope saved to %s (%d configs)", out_path, len(envelope))

    # Print summary
    logger.info("=== Free Compute Envelope Summary ===")
    for entry in envelope:
        budget_key = "max_free_flops" if "max_free_flops" in entry else "max_free_flops_roofline"
        budget = entry.get(budget_key, 0)
        logger.info(
            "  %s bs=%d ctx=%d  -> MaxFree=%.2e FLOPs (%.1f GFLOP)",
            entry["ar_model"], entry["batch_size"], entry["ctx_len"],
            budget, budget / 1e9,
        )


if __name__ == "__main__":
    main()
