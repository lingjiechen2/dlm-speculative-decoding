"""
POCS Baseline Runner: Run baseline configurations for comparison.

Runs three baselines:
1. Vanilla AR decoding (no speculative decoding)
2. Fixed (L=16, D=10) speculative decoding baseline
3. Adaptive-L baseline (mimic FailFast: confidence-based draft length)

Usage:
    python experiments/pocs/run_baselines.py --config configs/default.yaml
    python experiments/pocs/run_baselines.py \
        --drafter_model Dream-org/Dream-v0-Base-7B \
        --verifier_model Qwen/Qwen2.5-7B \
        --output results/pocs/baselines.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.dlm_drafter import DLMDrafter
from src.models.ar_verifier import ARVerifier
from src.speculative_decoding.engine import SpeculativeDecodingEngine, GenerationOutput
from src.speculative_decoding.metrics import MetricsCollector, compute_speedup
from src.utils.data import load_benchmark_prompts
from src.utils.timing import CUDATimer


def run_vanilla_ar(
    verifier: ARVerifier,
    prompts: list[dict],
    max_new_tokens: int = 256,
    warmup_runs: int = 3,
) -> dict:
    """
    Run vanilla AR decoding baseline.

    Args:
        verifier: AR model.
        prompts: List of prompt dicts.
        max_new_tokens: Max tokens to generate.
        warmup_runs: Warmup iterations.

    Returns:
        Dict with baseline metrics.
    """
    timer = CUDATimer()

    # Warmup
    if warmup_runs > 0 and len(prompts) > 0:
        for _ in range(warmup_runs):
            verifier.generate_greedy(prompts[0]["input_ids"], max_new_tokens=32)
        torch.cuda.synchronize()

    total_tokens = 0
    total_time_ms = 0.0
    per_prompt_results = []

    for prompt in tqdm(prompts, desc="Vanilla AR"):
        prefix_len = prompt["input_ids"].shape[0]

        timer.start("ar")
        output = verifier.generate_greedy(prompt["input_ids"], max_new_tokens=max_new_tokens)
        elapsed = timer.stop("ar")

        num_generated = output.shape[0] - prefix_len
        total_tokens += num_generated
        total_time_ms += elapsed

        tps = num_generated / (elapsed / 1000.0) if elapsed > 0 else 0.0
        per_prompt_results.append({
            "prompt_id": prompt["id"],
            "num_generated": num_generated,
            "time_ms": elapsed,
            "tokens_per_second": tps,
        })

    overall_tps = total_tokens / (total_time_ms / 1000.0) if total_time_ms > 0 else 0.0

    return {
        "name": "vanilla_ar",
        "total_tokens": total_tokens,
        "total_time_ms": total_time_ms,
        "tokens_per_second": overall_tps,
        "num_prompts": len(prompts),
        "per_prompt": per_prompt_results,
    }


def run_fixed_sd(
    drafter: DLMDrafter,
    verifier: ARVerifier,
    prompts: list[dict],
    draft_length: int = 16,
    denoising_steps: int = 10,
    max_new_tokens: int = 256,
    warmup_runs: int = 3,
) -> dict:
    """
    Run fixed (L, D) speculative decoding baseline.

    Args:
        drafter: DLM drafter.
        verifier: AR verifier.
        prompts: List of prompt dicts.
        draft_length: Fixed draft length L.
        denoising_steps: Fixed denoising steps D.
        max_new_tokens: Max tokens to generate.
        warmup_runs: Warmup iterations.

    Returns:
        Dict with baseline metrics.
    """
    engine = SpeculativeDecodingEngine(
        drafter=drafter,
        verifier=verifier,
        verification_strategy="greedy",
    )
    collector = MetricsCollector()

    # Warmup
    if warmup_runs > 0 and len(prompts) > 0:
        for _ in range(warmup_runs):
            try:
                engine.generate(
                    prefix_ids=prompts[0]["input_ids"],
                    max_new_tokens=min(32, max_new_tokens),
                    draft_length=draft_length,
                    denoising_steps=denoising_steps,
                )
            except Exception:
                break
        torch.cuda.synchronize()

    for prompt in tqdm(prompts, desc=f"Fixed SD (L={draft_length}, D={denoising_steps})"):
        try:
            output = engine.generate(
                prefix_ids=prompt["input_ids"],
                max_new_tokens=max_new_tokens,
                draft_length=draft_length,
                denoising_steps=denoising_steps,
            )
            collector.record_run(prompt["id"], output, draft_length, denoising_steps)
        except Exception as e:
            print(f"  Error on prompt {prompt['id']}: {e}")
            continue

    try:
        agg = collector.aggregate(draft_length, denoising_steps)
        return {
            "name": f"fixed_sd_L{draft_length}_D{denoising_steps}",
            "draft_length": draft_length,
            "denoising_steps": denoising_steps,
            "mat_mean": agg.mat_mean,
            "mat_std": agg.mat_std,
            "acceptance_rate_mean": agg.acceptance_rate_mean,
            "acceptance_rate_std": agg.acceptance_rate_std,
            "tokens_per_second_mean": agg.tokens_per_second_mean,
            "tokens_per_second_std": agg.tokens_per_second_std,
            "total_time_mean_ms": agg.total_time_mean_ms,
            "num_runs": agg.num_runs,
        }
    except ValueError:
        return {
            "name": f"fixed_sd_L{draft_length}_D{denoising_steps}",
            "error": "No successful runs",
        }


def run_adaptive_l(
    drafter: DLMDrafter,
    verifier: ARVerifier,
    prompts: list[dict],
    initial_draft_length: int = 16,
    min_draft_length: int = 4,
    max_draft_length: int = 64,
    denoising_steps: int = 10,
    max_new_tokens: int = 256,
    acceptance_threshold: float = 0.5,
    increase_factor: float = 1.5,
    decrease_factor: float = 0.5,
    warmup_runs: int = 3,
) -> dict:
    """
    Run adaptive-L baseline (FailFast-style confidence-based draft length).

    Adjusts draft length based on recent acceptance rate:
    - If acceptance rate > threshold: increase L (model agrees well)
    - If acceptance rate < threshold: decrease L (too many rejections)

    This mimics the FailFast approach but with a fixed D.

    Args:
        drafter: DLM drafter.
        verifier: AR verifier.
        prompts: List of prompt dicts.
        initial_draft_length: Starting draft length.
        min_draft_length: Minimum draft length.
        max_draft_length: Maximum draft length.
        denoising_steps: Fixed denoising steps.
        max_new_tokens: Max tokens to generate.
        acceptance_threshold: Threshold for L adjustment.
        increase_factor: Factor to increase L.
        decrease_factor: Factor to decrease L.
        warmup_runs: Warmup iterations.

    Returns:
        Dict with baseline metrics.
    """
    engine = SpeculativeDecodingEngine(
        drafter=drafter,
        verifier=verifier,
        verification_strategy="greedy",
    )
    timer = CUDATimer()

    # Warmup
    if warmup_runs > 0 and len(prompts) > 0:
        for _ in range(warmup_runs):
            try:
                engine.generate(
                    prefix_ids=prompts[0]["input_ids"],
                    max_new_tokens=min(32, max_new_tokens),
                    draft_length=initial_draft_length,
                    denoising_steps=denoising_steps,
                )
            except Exception:
                break
        torch.cuda.synchronize()

    per_prompt_results = []
    all_accepted = []
    all_drafted = []
    total_tokens = 0
    total_time_ms = 0.0

    for prompt in tqdm(prompts, desc="Adaptive-L SD"):
        prefix_ids = prompt["input_ids"].clone()
        current_L = initial_draft_length
        prompt_tokens = 0
        prompt_accepted = 0
        prompt_drafted = 0

        verifier._clear_cache()

        timer.start("adaptive")
        tokens_generated = 0

        while tokens_generated < max_new_tokens:
            remaining = max_new_tokens - tokens_generated
            current_draft_len = min(current_L, remaining)
            if current_draft_len <= 0:
                break

            try:
                output = engine.generate(
                    prefix_ids=prefix_ids,
                    max_new_tokens=current_draft_len + 1,  # +1 for bonus
                    draft_length=current_draft_len,
                    denoising_steps=denoising_steps,
                )

                # Count tokens from this round
                round_generated = output.num_generated_tokens
                tokens_generated += round_generated

                # Track acceptance for L adjustment
                if output.round_metrics:
                    round_acceptance = output.round_metrics[0].acceptance_rate
                    prompt_accepted += output.round_metrics[0].num_accepted
                    prompt_drafted += output.round_metrics[0].total_drafted

                    # Adapt L based on acceptance rate
                    if round_acceptance > acceptance_threshold:
                        current_L = min(
                            max_draft_length,
                            max(min_draft_length, int(current_L * increase_factor))
                        )
                    else:
                        current_L = max(
                            min_draft_length,
                            int(current_L * decrease_factor)
                        )

                # Update prefix for next round
                prefix_ids = output.sequences

                # Check EOS
                eos_id = verifier.tokenizer.eos_token_id
                if eos_id is not None and prefix_ids[-1].item() == eos_id:
                    break

            except Exception as e:
                print(f"  Error in adaptive round: {e}")
                break

        elapsed = timer.stop("adaptive")

        tps = tokens_generated / (elapsed / 1000.0) if elapsed > 0 else 0.0
        acc_rate = prompt_accepted / prompt_drafted if prompt_drafted > 0 else 0.0

        total_tokens += tokens_generated
        total_time_ms += elapsed
        all_accepted.append(prompt_accepted)
        all_drafted.append(prompt_drafted)

        per_prompt_results.append({
            "prompt_id": prompt["id"],
            "num_generated": tokens_generated,
            "time_ms": elapsed,
            "tokens_per_second": tps,
            "acceptance_rate": acc_rate,
            "final_draft_length": current_L,
        })

    overall_tps = total_tokens / (total_time_ms / 1000.0) if total_time_ms > 0 else 0.0
    overall_acc = sum(all_accepted) / sum(all_drafted) if sum(all_drafted) > 0 else 0.0

    return {
        "name": "adaptive_l",
        "denoising_steps": denoising_steps,
        "initial_draft_length": initial_draft_length,
        "acceptance_threshold": acceptance_threshold,
        "total_tokens": total_tokens,
        "total_time_ms": total_time_ms,
        "tokens_per_second": overall_tps,
        "acceptance_rate": overall_acc,
        "num_prompts": len(prompts),
        "per_prompt": per_prompt_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="POCS Baseline Runner"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file"
    )
    parser.add_argument(
        "--drafter_model", type=str, default="Dream-org/Dream-v0-Base-7B",
        help="DLM drafter model name"
    )
    parser.add_argument(
        "--verifier_model", type=str, default="Qwen/Qwen2.5-7B",
        help="AR verifier model name"
    )
    parser.add_argument(
        "--num_prompts", type=int, default=50,
        help="Number of prompts"
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=256,
        help="Maximum new tokens per prompt"
    )
    parser.add_argument(
        "--benchmark", type=str, default="mt_bench",
        help="Benchmark to use"
    )
    parser.add_argument(
        "--warmup_runs", type=int, default=3,
        help="Warmup iterations"
    )
    parser.add_argument(
        "--output", type=str, default="results/pocs/baselines.json",
        help="Output path for results"
    )
    parser.add_argument(
        "--dtype", type=str, default="float16",
        choices=["float16", "bfloat16", "float32"],
        help="Model dtype"
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
        help="Device"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    # Load config if provided
    if args.config:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
        models_cfg = config.get("models", {})
        if args.drafter_model == "Dream-org/Dream-v0-Base-7B":
            args.drafter_model = models_cfg.get("drafter", {}).get("name", args.drafter_model)
        if args.verifier_model == "Qwen/Qwen2.5-7B":
            args.verifier_model = models_cfg.get("verifier", {}).get("name", args.verifier_model)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 60)
    print("POCS Baseline Runner")
    print("=" * 60)
    print(f"Drafter:    {args.drafter_model}")
    print(f"Verifier:   {args.verifier_model}")
    print(f"Benchmark:  {args.benchmark}")
    print(f"Num prompts: {args.num_prompts}")
    print("=" * 60)

    # Load models
    print("\nLoading models...")
    drafter = DLMDrafter(
        model_name=args.drafter_model,
        device=args.device,
        dtype=args.dtype,
    )
    verifier = ARVerifier(
        model_name=args.verifier_model,
        device=args.device,
        dtype=args.dtype,
    )

    # Load prompts
    print(f"Loading {args.benchmark} prompts...")
    prompts = load_benchmark_prompts(
        benchmark=args.benchmark,
        tokenizer=verifier.tokenizer,
        num_samples=args.num_prompts,
        seed=args.seed,
    )
    print(f"Loaded {len(prompts)} prompts")

    results = {}

    # Baseline 1: Vanilla AR
    print("\n--- Baseline 1: Vanilla AR ---")
    ar_result = run_vanilla_ar(
        verifier=verifier,
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        warmup_runs=args.warmup_runs,
    )
    results["vanilla_ar"] = ar_result
    ar_tps = ar_result["tokens_per_second"]
    print(f"AR Baseline: {ar_tps:.1f} tokens/sec")

    # Baseline 2: Fixed SD (L=16, D=10)
    print("\n--- Baseline 2: Fixed SD (L=16, D=10) ---")
    fixed_result = run_fixed_sd(
        drafter=drafter,
        verifier=verifier,
        prompts=prompts,
        draft_length=16,
        denoising_steps=10,
        max_new_tokens=args.max_new_tokens,
        warmup_runs=args.warmup_runs,
    )
    results["fixed_sd"] = fixed_result
    if "tokens_per_second_mean" in fixed_result:
        sd_tps = fixed_result["tokens_per_second_mean"]
        speedup = compute_speedup(sd_tps, ar_tps)
        fixed_result["speedup_vs_ar"] = speedup
        print(f"Fixed SD: {sd_tps:.1f} tokens/sec ({speedup:.2f}x speedup)")
        print(f"  MAT={fixed_result['mat_mean']:.2f}, AccRate={fixed_result['acceptance_rate_mean']:.3f}")

    # Baseline 3: Adaptive-L (FailFast-style)
    print("\n--- Baseline 3: Adaptive-L (FailFast-style) ---")
    adaptive_result = run_adaptive_l(
        drafter=drafter,
        verifier=verifier,
        prompts=prompts,
        initial_draft_length=16,
        denoising_steps=10,
        max_new_tokens=args.max_new_tokens,
        warmup_runs=args.warmup_runs,
    )
    results["adaptive_l"] = adaptive_result
    adaptive_tps = adaptive_result["tokens_per_second"]
    adaptive_speedup = compute_speedup(adaptive_tps, ar_tps)
    adaptive_result["speedup_vs_ar"] = adaptive_speedup
    print(f"Adaptive-L: {adaptive_tps:.1f} tokens/sec ({adaptive_speedup:.2f}x speedup)")
    print(f"  AccRate={adaptive_result['acceptance_rate']:.3f}")

    # Save all results
    output = {
        "metadata": {
            "drafter_model": args.drafter_model,
            "verifier_model": args.verifier_model,
            "benchmark": args.benchmark,
            "num_prompts": args.num_prompts,
            "max_new_tokens": args.max_new_tokens,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "baselines": results,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved to {args.output}")

    # Print summary table
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"{'Baseline':<30} {'TPS':>10} {'Speedup':>8}")
    print("-" * 50)
    print(f"{'Vanilla AR':<30} {ar_tps:10.1f} {'1.00x':>8}")
    if "tokens_per_second_mean" in fixed_result:
        sd_tps = fixed_result["tokens_per_second_mean"]
        print(f"{'Fixed SD (L=16, D=10)':<30} {sd_tps:10.1f} {fixed_result.get('speedup_vs_ar', 0):.2f}x")
    print(f"{'Adaptive-L (D=10)':<30} {adaptive_tps:10.1f} {adaptive_speedup:.2f}x")


if __name__ == "__main__":
    main()
