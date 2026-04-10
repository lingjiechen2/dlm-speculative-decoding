#!/usr/bin/env python3
"""Profile GPU to build T*(ctx_len, batch_size) lookup table for SED.

This script performs offline calibration by:
  1. Profiling AR target decode latency at various context lengths and batch sizes.
  2. Profiling DLM drafter denoising latency per step.
  3. Computing the free compute envelope and optimal T* for each configuration.
  4. Saving the calibrated lookup table to a JSON file.

Usage:
    python experiments/sed/calibrate_performance_model.py \
        --target_model Qwen/Qwen2.5-7B \
        --drafter_model Dream-org/Dream-v0-Base-7B \
        --gpu_type a100 \
        --output calibration/sed_lookup.json

    # Quick mode with analytical model (no GPU required):
    python experiments/sed/calibrate_performance_model.py \
        --analytical --gpu_type h100 \
        --output calibration/sed_lookup_analytical.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.adaptive.performance_model import FreeComputeEstimator


def profile_ar_decode_latency(
    target_model_name: str,
    ctx_lens: list[int],
    batch_sizes: list[int],
    num_warmup: int = 50,
    num_trials: int = 200,
    dtype: str = "float16",
    device: str = "cuda:0",
) -> dict[tuple[int, int], float]:
    """Profile AR target decode latency (single-token generation) using CUDA events.

    Parameters
    ----------
    target_model_name : str
        HuggingFace model name or local path for the AR target model.
    ctx_lens : list[int]
        Context lengths to profile.
    batch_sizes : list[int]
        Batch sizes to profile.
    num_warmup : int
        Number of warmup iterations to skip.
    num_trials : int
        Number of timed iterations.
    dtype : str
        Model precision ("float16", "bfloat16", "float32").
    device : str
        CUDA device.

    Returns
    -------
    dict
        Mapping (ctx_len, batch_size) -> mean latency in milliseconds.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map.get(dtype, torch.float16)

    print(f"Loading target model: {target_model_name} ({dtype}) on {device}")
    model = AutoModelForCausalLM.from_pretrained(
        target_model_name,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(target_model_name, trust_remote_code=True)
    vocab_size = tokenizer.vocab_size or model.config.vocab_size

    results: dict[tuple[int, int], float] = {}

    for bs in batch_sizes:
        for ctx_len in ctx_lens:
            print(f"  Profiling AR decode: ctx_len={ctx_len}, batch_size={bs} ...", end=" ", flush=True)

            try:
                # Build KV cache from dummy input
                dummy_ids = torch.randint(0, vocab_size, (bs, ctx_len), device=device)
                with torch.no_grad():
                    outputs = model(dummy_ids, use_cache=True)
                    past_kv = outputs.past_key_values

                # Profile single-token decode
                next_token = torch.randint(0, vocab_size, (bs, 1), device=device)
                torch.cuda.synchronize()

                timings = []
                for trial in range(num_warmup + num_trials):
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)

                    start_event.record()
                    with torch.no_grad():
                        model(next_token, past_key_values=past_kv, use_cache=True)
                    end_event.record()
                    torch.cuda.synchronize()

                    if trial >= num_warmup:
                        timings.append(start_event.elapsed_time(end_event))

                mean_ms = np.mean(timings)
                p50_ms = np.median(timings)
                results[(ctx_len, bs)] = float(mean_ms)
                print(f"mean={mean_ms:.3f}ms, p50={p50_ms:.3f}ms")

                # Free KV cache memory
                del past_kv, outputs
                torch.cuda.empty_cache()

            except torch.cuda.OutOfMemoryError:
                print(f"OOM! Skipping ctx_len={ctx_len}, bs={bs}")
                results[(ctx_len, bs)] = float("inf")
                torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    return results


def profile_dlm_denoise_latency(
    drafter_model_name: str,
    T_values: list[int],
    block_len: int = 32,
    prefix_len: int = 1024,
    num_warmup: int = 20,
    num_trials: int = 100,
    dtype: str = "float16",
    device: str = "cuda:0",
) -> dict[int, dict[str, float]]:
    """Profile DLM denoising latency for various step counts.

    Parameters
    ----------
    drafter_model_name : str
        HuggingFace model name or local path for the DLM drafter.
    T_values : list[int]
        Denoising step counts to profile.
    block_len : int
        Draft block length (number of masked tokens).
    prefix_len : int
        Length of the context prefix fed to the drafter.
    num_warmup : int
        Warmup iterations.
    num_trials : int
        Timed iterations.

    Returns
    -------
    dict
        Mapping T -> {"mean_ms": float, "per_step_ms": float}.
    """
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map.get(dtype, torch.float16)

    print(f"Loading drafter model: {drafter_model_name} ({dtype}) on {device}")
    model = AutoModelForMaskedLM.from_pretrained(
        drafter_model_name,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(drafter_model_name, trust_remote_code=True)
    mask_token_id = tokenizer.mask_token_id
    vocab_size = tokenizer.vocab_size or model.config.vocab_size

    results: dict[int, dict[str, float]] = {}

    for T in T_values:
        print(f"  Profiling DLM denoise: T={T}, block_len={block_len} ...", end=" ", flush=True)

        # Build input: prefix + masked block
        prefix = torch.randint(0, vocab_size, (1, prefix_len), device=device)
        masked_block = torch.full((1, block_len), mask_token_id, device=device, dtype=torch.long)
        input_ids = torch.cat([prefix, masked_block], dim=-1)
        attention_mask = torch.ones_like(input_ids)

        torch.cuda.synchronize()
        timings = []

        for trial in range(num_warmup + num_trials):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            # Simulate T denoising steps (each is a full forward pass)
            start_event.record()
            with torch.no_grad():
                for _step in range(T):
                    model(input_ids, attention_mask=attention_mask)
            end_event.record()
            torch.cuda.synchronize()

            if trial >= num_warmup:
                timings.append(start_event.elapsed_time(end_event))

        mean_ms = np.mean(timings)
        per_step_ms = mean_ms / T if T > 0 else 0.0
        results[T] = {"mean_ms": float(mean_ms), "per_step_ms": float(per_step_ms)}
        print(f"total={mean_ms:.2f}ms, per_step={per_step_ms:.2f}ms")

    del model
    torch.cuda.empty_cache()
    return results


def compute_T_star_table(
    ar_latency: dict[tuple[int, int], float],
    dlm_profile: dict[int, dict[str, float]],
    overhead_tolerance: float = 0.05,
    T_min: int = 5,
    T_max: int = 50,
) -> dict[tuple[int, int], int]:
    """Compute T* lookup table from profiling data.

    For each (ctx_len, batch_size), find the largest T such that the DLM
    denoising time fits within the AR decode latency (plus overhead tolerance).

    Returns
    -------
    dict
        Mapping (ctx_len, batch_size) -> optimal T*.
    """
    # Use median T for per-step cost estimate
    reference_T = 10
    if reference_T in dlm_profile:
        per_step_ms = dlm_profile[reference_T]["per_step_ms"]
    else:
        # Average across all profiled T values
        per_step_ms = np.mean([v["per_step_ms"] for v in dlm_profile.values()])

    T_star_table: dict[tuple[int, int], int] = {}

    for (ctx_len, bs), lat_ms in ar_latency.items():
        if lat_ms == float("inf"):
            T_star_table[(ctx_len, bs)] = T_min
            continue

        # Free time ~ full AR decode latency (DLM uses compute while AR uses memory BW)
        budget_ms = lat_ms * (1.0 + overhead_tolerance)
        T_star = min(T_max, max(T_min, int(budget_ms / per_step_ms)))
        T_star_table[(ctx_len, bs)] = T_star

    return T_star_table


def build_and_save_estimator(
    ar_latency: dict[tuple[int, int], float],
    dlm_profile: dict[int, dict[str, float]],
    gpu_type: str,
    output_path: str,
    overhead_tolerance: float = 0.05,
) -> FreeComputeEstimator:
    """Build a FreeComputeEstimator from profiling data and save it."""
    estimator = FreeComputeEstimator.from_measurements(
        gpu_type=gpu_type,
        ar_latency_ms=ar_latency,
        dlm_flops_per_step=0.0,  # Not used for table construction
    )
    estimator.save(output_path)

    # Also save the raw profiling data and T* table
    T_star_table = compute_T_star_table(
        ar_latency, dlm_profile, overhead_tolerance=overhead_tolerance,
    )
    raw_path = Path(output_path).with_suffix(".raw.json")
    raw_data = {
        "gpu_type": gpu_type,
        "ar_latency_ms": {f"{k[0]},{k[1]}": v for k, v in ar_latency.items()},
        "dlm_profile": {str(k): v for k, v in dlm_profile.items()},
        "T_star_table": {f"{k[0]},{k[1]}": v for k, v in T_star_table.items()},
    }
    with open(raw_path, "w") as f:
        json.dump(raw_data, f, indent=2)
    print(f"Raw profiling data saved to: {raw_path}")

    # Print summary
    print("\n=== T* Lookup Table ===")
    for (ctx_len, bs), T_star in sorted(T_star_table.items()):
        ar_ms = ar_latency.get((ctx_len, bs), float("nan"))
        print(f"  ctx={ctx_len:>6d}, bs={bs}: AR={ar_ms:>8.2f}ms -> T*={T_star}")

    return estimator


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate SED performance model by profiling GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--target_model", type=str, default="Qwen/Qwen2.5-7B",
        help="AR target model name or path.",
    )
    parser.add_argument(
        "--drafter_model", type=str, default="Dream-org/Dream-v0-Base-7B",
        help="DLM drafter model name or path.",
    )
    parser.add_argument(
        "--gpu_type", type=str, default="a100", choices=["a100", "h100", "a6000"],
        help="GPU type for hardware specs.",
    )
    parser.add_argument(
        "--ctx_lens", type=int, nargs="+",
        default=[256, 512, 1024, 2048, 4096, 8192, 16384, 32768],
        help="Context lengths to profile.",
    )
    parser.add_argument(
        "--batch_sizes", type=int, nargs="+", default=[1, 2, 4, 8],
        help="Batch sizes to profile.",
    )
    parser.add_argument(
        "--T_values", type=int, nargs="+",
        default=[1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50],
        help="Denoising step counts to profile for DLM drafter.",
    )
    parser.add_argument(
        "--block_len", type=int, default=32,
        help="Draft block length for DLM profiling.",
    )
    parser.add_argument(
        "--num_warmup", type=int, default=50,
        help="Warmup iterations before timing.",
    )
    parser.add_argument(
        "--num_trials", type=int, default=200,
        help="Number of timed iterations.",
    )
    parser.add_argument(
        "--overhead_tolerance", type=float, default=0.05,
        help="Fraction of extra latency tolerated (5%% = 0.05).",
    )
    parser.add_argument(
        "--dtype", type=str, default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Model precision.",
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="CUDA device.",
    )
    parser.add_argument(
        "--output", type=str, default="calibration/sed_lookup.json",
        help="Output path for the calibrated lookup table.",
    )
    parser.add_argument(
        "--analytical", action="store_true",
        help="Use analytical roofline model instead of GPU profiling.",
    )
    parser.add_argument(
        "--target_params_b", type=float, default=7.0,
        help="Target model parameter count in billions (for analytical mode).",
    )
    parser.add_argument(
        "--target_num_layers", type=int, default=32,
        help="Number of transformer layers in target (for analytical mode).",
    )
    parser.add_argument(
        "--target_d_model", type=int, default=4096,
        help="Hidden dimension of target model (for analytical mode).",
    )

    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.analytical:
        print("=== Analytical Calibration (no GPU required) ===")
        estimator = FreeComputeEstimator.from_analytical(
            gpu_type=args.gpu_type,
            target_params_b=args.target_params_b,
            target_num_layers=args.target_num_layers,
            target_d_model=args.target_d_model,
            batch_sizes=tuple(args.batch_sizes),
            ctx_lens=tuple(args.ctx_lens),
        )
        estimator.save(str(output_path))
        print(f"Analytical lookup table saved to: {output_path}")

        # Print summary
        print("\n=== Analytical Free Compute Estimates ===")
        for bs in args.batch_sizes:
            for ctx_len in args.ctx_lens:
                ff = estimator.estimate_free_compute(ctx_len, bs)
                print(f"  ctx={ctx_len:>6d}, bs={bs}: free_flops={ff:.2e}")
    else:
        print("=== GPU Profiling Calibration ===")
        print(f"Target: {args.target_model}")
        print(f"Drafter: {args.drafter_model}")
        print(f"GPU: {args.gpu_type}, Device: {args.device}")
        print()

        # Phase 1: Profile AR target decode
        print("Phase 1: Profiling AR target decode latency...")
        ar_latency = profile_ar_decode_latency(
            target_model_name=args.target_model,
            ctx_lens=args.ctx_lens,
            batch_sizes=args.batch_sizes,
            num_warmup=args.num_warmup,
            num_trials=args.num_trials,
            dtype=args.dtype,
            device=args.device,
        )

        # Phase 2: Profile DLM drafter denoising
        print("\nPhase 2: Profiling DLM drafter denoising latency...")
        dlm_profile = profile_dlm_denoise_latency(
            drafter_model_name=args.drafter_model,
            T_values=args.T_values,
            block_len=args.block_len,
            num_warmup=args.num_warmup // 2,
            num_trials=args.num_trials // 2,
            dtype=args.dtype,
            device=args.device,
        )

        # Phase 3: Build and save estimator
        print("\nPhase 3: Building performance model...")
        estimator = build_and_save_estimator(
            ar_latency=ar_latency,
            dlm_profile=dlm_profile,
            gpu_type=args.gpu_type,
            output_path=str(output_path),
            overhead_tolerance=args.overhead_tolerance,
        )
        print(f"\nCalibrated lookup table saved to: {output_path}")

    print("\n=== Calibration Complete ===")


if __name__ == "__main__":
    main()
