"""
POCS Grid Search: Sweep (L, D) configurations for speculative decoding.

Runs speculative decoding with all combinations of draft_length L and
denoising_steps D, recording MAT, throughput, and acceptance rate for
each configuration across N prompts.

Usage:
    python experiments/pocs/grid_search.py --config configs/default.yaml
    python experiments/pocs/grid_search.py \
        --drafter_model Dream-org/Dream-v0-Base-7B \
        --verifier_model Qwen/Qwen2.5-7B \
        --num_prompts 50 \
        --output results/grid_search.json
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

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.dlm_drafter import DLMDrafter
from src.models.ar_verifier import ARVerifier
from src.speculative_decoding.engine import SpeculativeDecodingEngine
from src.speculative_decoding.metrics import MetricsCollector
from src.utils.data import load_benchmark_prompts
from src.utils.timing import CUDATimer, warmup_cuda


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_grid_search(
    drafter: DLMDrafter,
    verifier: ARVerifier,
    prompts: list[dict],
    draft_lengths: list[int],
    denoising_steps_list: list[int],
    max_new_tokens: int = 256,
    verification_strategy: str = "greedy",
    warmup_runs: int = 3,
) -> MetricsCollector:
    """
    Run the (L, D) grid search over all configurations.

    Args:
        drafter: DLM drafter model.
        verifier: AR verifier model.
        prompts: List of prompt dicts with "input_ids" field.
        draft_lengths: List of L values to sweep.
        denoising_steps_list: List of D values to sweep.
        max_new_tokens: Maximum tokens to generate per prompt.
        verification_strategy: "greedy" or "stochastic".
        warmup_runs: Number of warmup runs before measurement.

    Returns:
        MetricsCollector with all results.
    """
    engine = SpeculativeDecodingEngine(
        drafter=drafter,
        verifier=verifier,
        verification_strategy=verification_strategy,
    )
    collector = MetricsCollector()

    total_configs = len(draft_lengths) * len(denoising_steps_list)
    config_idx = 0

    for L in draft_lengths:
        for D in denoising_steps_list:
            config_idx += 1
            print(f"\n[{config_idx}/{total_configs}] Running L={L}, D={D}")

            # Warmup with first prompt
            if warmup_runs > 0 and len(prompts) > 0:
                print(f"  Warming up ({warmup_runs} runs)...")
                for _ in range(warmup_runs):
                    try:
                        engine.generate(
                            prefix_ids=prompts[0]["input_ids"],
                            max_new_tokens=min(32, max_new_tokens),
                            draft_length=L,
                            denoising_steps=D,
                        )
                    except Exception as e:
                        print(f"  Warmup failed: {e}")
                        break
                torch.cuda.synchronize()

            # Run on all prompts
            for prompt in tqdm(prompts, desc=f"  L={L}, D={D}"):
                try:
                    output = engine.generate(
                        prefix_ids=prompt["input_ids"],
                        max_new_tokens=max_new_tokens,
                        draft_length=L,
                        denoising_steps=D,
                    )

                    collector.record_run(
                        prompt_id=prompt["id"],
                        generation_output=output,
                        draft_length=L,
                        denoising_steps=D,
                    )
                except Exception as e:
                    print(f"  Error on prompt {prompt['id']}: {e}")
                    continue

            # Print intermediate results
            try:
                agg = collector.aggregate(L, D)
                print(f"  Results: MAT={agg.mat_mean:.2f} +/- {agg.mat_std:.2f}, "
                      f"AccRate={agg.acceptance_rate_mean:.3f}, "
                      f"TPS={agg.tokens_per_second_mean:.1f}")
            except ValueError:
                print("  No successful runs for this configuration.")

    return collector


def run_ar_baseline(
    verifier: ARVerifier,
    prompts: list[dict],
    max_new_tokens: int = 256,
    warmup_runs: int = 3,
) -> float:
    """
    Run vanilla AR decoding baseline and return tokens per second.

    Args:
        verifier: AR verifier model (used as the AR generator).
        prompts: List of prompt dicts.
        max_new_tokens: Maximum tokens to generate.
        warmup_runs: Number of warmup runs.

    Returns:
        Average tokens per second for vanilla AR decoding.
    """
    timer = CUDATimer()

    # Warmup
    if warmup_runs > 0 and len(prompts) > 0:
        print("Warming up AR baseline...")
        for _ in range(warmup_runs):
            verifier.generate_greedy(prompts[0]["input_ids"], max_new_tokens=32)
        torch.cuda.synchronize()

    total_tokens = 0
    total_time_ms = 0.0

    for prompt in tqdm(prompts, desc="AR baseline"):
        prefix_len = prompt["input_ids"].shape[0]

        timer.start("ar_gen")
        output = verifier.generate_greedy(prompt["input_ids"], max_new_tokens=max_new_tokens)
        elapsed = timer.stop("ar_gen")

        num_generated = output.shape[0] - prefix_len
        total_tokens += num_generated
        total_time_ms += elapsed

    if total_time_ms > 0:
        tps = total_tokens / (total_time_ms / 1000.0)
    else:
        tps = 0.0

    print(f"AR Baseline: {tps:.1f} tokens/sec "
          f"({total_tokens} tokens in {total_time_ms:.1f} ms)")

    return tps


def save_results(
    collector: MetricsCollector,
    output_path: str,
    ar_baseline_tps: float = 0.0,
    extra_metadata: dict = None,
) -> None:
    """
    Save grid search results to JSON.

    Args:
        collector: MetricsCollector with all results.
        output_path: Path to save JSON results.
        ar_baseline_tps: AR baseline tokens/second (for speedup computation).
        extra_metadata: Additional metadata to include.
    """
    if ar_baseline_tps > 0:
        collector.set_baseline_throughput(ar_baseline_tps)

    records = collector.to_records()

    output = {
        "metadata": {
            "ar_baseline_tokens_per_second": ar_baseline_tps,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **(extra_metadata or {}),
        },
        "results": records,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="POCS Grid Search: Sweep (L, D) configurations"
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
        "--draft_lengths", type=int, nargs="+", default=[4, 8, 16, 32, 64],
        help="Draft lengths to sweep"
    )
    parser.add_argument(
        "--denoising_steps", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50],
        help="Denoising steps to sweep"
    )
    parser.add_argument(
        "--num_prompts", type=int, default=50,
        help="Number of prompts to evaluate"
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=256,
        help="Maximum new tokens per prompt"
    )
    parser.add_argument(
        "--benchmark", type=str, default="mt_bench",
        help="Benchmark to use (mt_bench, humaneval, gsm8k, or path)"
    )
    parser.add_argument(
        "--verification_strategy", type=str, default="greedy",
        choices=["greedy", "stochastic"],
        help="Verification strategy"
    )
    parser.add_argument(
        "--warmup_runs", type=int, default=3,
        help="Number of warmup runs before measurement"
    )
    parser.add_argument(
        "--output", type=str, default="results/pocs/grid_search.json",
        help="Output path for results JSON"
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
        "--skip_ar_baseline", action="store_true",
        help="Skip AR baseline measurement"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    # Load config if provided (CLI args override config)
    if args.config:
        config = load_config(args.config)
        # Apply config defaults where CLI args are not set
        models_cfg = config.get("models", {})
        pocs_cfg = config.get("pocs", {})
        if args.drafter_model == parser.get_default("drafter_model"):
            args.drafter_model = models_cfg.get("drafter", {}).get("name", args.drafter_model)
        if args.verifier_model == parser.get_default("verifier_model"):
            args.verifier_model = models_cfg.get("verifier", {}).get("name", args.verifier_model)
        if args.draft_lengths == parser.get_default("draft_lengths"):
            args.draft_lengths = pocs_cfg.get("draft_lengths", args.draft_lengths)
        if args.denoising_steps == parser.get_default("denoising_steps"):
            args.denoising_steps = pocs_cfg.get("denoising_steps", args.denoising_steps)
        if args.num_prompts == parser.get_default("num_prompts"):
            args.num_prompts = pocs_cfg.get("num_prompts", args.num_prompts)

    # Set seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 60)
    print("POCS Grid Search: (L, D) Configuration Sweep")
    print("=" * 60)
    print(f"Drafter model:   {args.drafter_model}")
    print(f"Verifier model:  {args.verifier_model}")
    print(f"Draft lengths:   {args.draft_lengths}")
    print(f"Denoising steps: {args.denoising_steps}")
    print(f"Num prompts:     {args.num_prompts}")
    print(f"Max new tokens:  {args.max_new_tokens}")
    print(f"Benchmark:       {args.benchmark}")
    print(f"Strategy:        {args.verification_strategy}")
    print(f"Device:          {args.device}")
    print(f"Dtype:           {args.dtype}")
    print("=" * 60)

    # Load models
    print("\nLoading drafter model...")
    drafter = DLMDrafter(
        model_name=args.drafter_model,
        device=args.device,
        dtype=args.dtype,
    )

    print("Loading verifier model...")
    verifier = ARVerifier(
        model_name=args.verifier_model,
        device=args.device,
        dtype=args.dtype,
    )

    # Load prompts
    print(f"\nLoading {args.benchmark} prompts...")
    prompts = load_benchmark_prompts(
        benchmark=args.benchmark,
        tokenizer=verifier.tokenizer,
        num_samples=args.num_prompts,
        seed=args.seed,
    )
    print(f"Loaded {len(prompts)} prompts")

    # Run AR baseline
    ar_baseline_tps = 0.0
    if not args.skip_ar_baseline:
        print("\nRunning AR baseline...")
        ar_baseline_tps = run_ar_baseline(
            verifier=verifier,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            warmup_runs=args.warmup_runs,
        )

    # Run grid search
    print("\nStarting grid search...")
    collector = run_grid_search(
        drafter=drafter,
        verifier=verifier,
        prompts=prompts,
        draft_lengths=args.draft_lengths,
        denoising_steps_list=args.denoising_steps,
        max_new_tokens=args.max_new_tokens,
        verification_strategy=args.verification_strategy,
        warmup_runs=args.warmup_runs,
    )

    # Save results
    save_results(
        collector=collector,
        output_path=args.output,
        ar_baseline_tps=ar_baseline_tps,
        extra_metadata={
            "drafter_model": args.drafter_model,
            "verifier_model": args.verifier_model,
            "draft_lengths": args.draft_lengths,
            "denoising_steps": args.denoising_steps,
            "num_prompts": args.num_prompts,
            "benchmark": args.benchmark,
            "verification_strategy": args.verification_strategy,
        },
    )

    # Print summary
    print("\n" + "=" * 60)
    print("Grid Search Summary")
    print("=" * 60)
    if ar_baseline_tps > 0:
        print(f"AR Baseline: {ar_baseline_tps:.1f} tokens/sec")
        collector.set_baseline_throughput(ar_baseline_tps)

    print(f"\n{'L':>4} {'D':>4} {'MAT':>8} {'AccRate':>8} {'TPS':>10} {'Speedup':>8}")
    print("-" * 50)
    for L, D in collector.all_configs():
        try:
            agg = collector.aggregate(L, D)
            speedup_str = f"{agg.speedup_vs_ar:.2f}x" if agg.speedup_vs_ar else "N/A"
            print(f"{L:4d} {D:4d} {agg.mat_mean:8.2f} {agg.acceptance_rate_mean:8.3f} "
                  f"{agg.tokens_per_second_mean:10.1f} {speedup_str:>8}")
        except ValueError:
            print(f"{L:4d} {D:4d} {'ERROR':>8}")


if __name__ == "__main__":
    main()
