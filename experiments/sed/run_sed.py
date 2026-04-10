#!/usr/bin/env python3
"""Main SED experiment: adaptive-T speculative decoding vs fixed-T baselines.

Runs the Step-Elastic Denoising (SED) controller alongside fixed-T baselines
and compares MAT, throughput, speedup, and T* trajectory over time.

Modes:
  - ``--simulated``: fast mode using analytical models (no GPU required).
  - Without ``--simulated``: full GPU-based experiment.

Usage:
    # Simulated (development / CI):
    python experiments/sed/run_sed.py \
        --simulated \
        --prompt_lens 256 1024 4096 \
        --max_new_tokens 512 \
        --output results/sed/run_sed_sim.json

    # Full experiment:
    python experiments/sed/run_sed.py \
        --target_model Qwen/Qwen2.5-7B \
        --drafter_model Dream-org/Dream-v0-Base-7B \
        --calibration calibration/sed_lookup.json \
        --prompt_lens 256 1024 4096 16384 \
        --max_new_tokens 1024 \
        --output results/sed/run_sed.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.adaptive.performance_model import FreeComputeEstimator
from src.adaptive.step_elastic import StepElasticController
from experiments.sed.trajectory_tracker import TrajectoryTracker


# ---------------------------------------------------------------------------
# Simulated SED inference loop (no GPU)
# ---------------------------------------------------------------------------

def simulated_alpha(T: int, ctx_len: int) -> float:
    """Parametric acceptance rate model: alpha(T, ctx) ~ alpha_max * (1 - e^{-T/tau})."""
    alpha_max = 0.65 + 0.20 * max(0.0, 1.0 - 256.0 / max(ctx_len, 256))
    tau = 10.0
    alpha = alpha_max * (1.0 - math.exp(-T / tau))
    # Add small noise
    rng = np.random.default_rng(seed=T * 1000 + ctx_len % 10000)
    alpha += rng.normal(0, 0.015)
    return max(0.01, min(0.99, alpha))


def simulated_sd_round(T: int, ctx_len: int, block_len: int = 32) -> dict:
    """Simulate one speculative decoding round.

    Returns metrics: accepted count, acceptance rate, MAT, round latency.
    """
    alpha = simulated_alpha(T, ctx_len)

    # Sample accepted tokens (geometric distribution, left-to-right)
    rng = np.random.default_rng(seed=hash((T, ctx_len, block_len)) % (2**31))
    accepted = 0
    for _ in range(block_len):
        if rng.random() < alpha:
            accepted += 1
        else:
            break

    mat = accepted + 1  # +1 bonus token
    acc_rate = accepted / block_len

    # Simulated latency: AR decode ~ proportional to ctx_len, DLM ~ proportional to T
    ar_decode_ms = 0.5 + ctx_len * 0.001  # Grows with context
    dlm_denoise_ms = T * 0.3  # ~0.3ms per step
    # SED insight: DLM runs during AR memory stalls, so overlap most of it
    overhead_ms = max(0.0, dlm_denoise_ms - ar_decode_ms * 0.95)
    round_latency_ms = ar_decode_ms + overhead_ms

    return {
        "accepted": accepted,
        "acceptance_rate": acc_rate,
        "mat": mat,
        "latency_ms": round_latency_ms,
    }


def run_simulated_generation(
    method_name: str,
    get_T_fn,  # callable(ctx_len) -> int
    prompt_len: int,
    max_new_tokens: int,
    block_len: int = 32,
) -> TrajectoryTracker:
    """Run a simulated generation with the given T-selection strategy."""
    tracker = TrajectoryTracker(name=method_name)

    ctx_len = prompt_len
    generated = 0
    round_idx = 0

    while generated < max_new_tokens:
        T = get_T_fn(ctx_len)
        result = simulated_sd_round(T, ctx_len, block_len)

        tracker.record(
            round_idx=round_idx,
            ctx_len=ctx_len,
            T=T,
            accepted=result["accepted"],
            acceptance_rate=result["acceptance_rate"],
            mat=result["mat"],
            latency_ms=result["latency_ms"],
        )

        ctx_len += result["mat"]
        generated += result["mat"]
        round_idx += 1

    return tracker


# ---------------------------------------------------------------------------
# GPU-based SED inference loop
# ---------------------------------------------------------------------------

def run_gpu_generation(
    target_model_name: str,
    drafter_model_name: str,
    method_name: str,
    get_T_fn,
    prompt_ids,
    max_new_tokens: int,
    block_len: int = 32,
    scheduler_name: str = "linear",
    temperature: float = 0.0,
    dtype: str = "float16",
    device: str = "cuda:0",
) -> TrajectoryTracker:
    """Run actual GPU-based speculative decoding with adaptive or fixed T.

    Parameters
    ----------
    target_model_name : str
        AR target model.
    drafter_model_name : str
        DLM drafter model.
    method_name : str
        Name for this run (e.g., "SED", "Fixed-T=10").
    get_T_fn : callable
        Function(ctx_len) -> T for this round.
    prompt_ids : torch.Tensor
        Input prompt token IDs, shape (1, prompt_len).
    max_new_tokens : int
        Maximum tokens to generate.
    block_len : int
        Draft block length.

    Returns
    -------
    TrajectoryTracker
        Recorded trajectory for this generation.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    from dllm.core.schedulers.alpha import make_alpha_scheduler
    from dllm.core.samplers.utils import get_num_transfer_tokens

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map.get(dtype, torch.float16)

    # Load models (caller should cache these in practice)
    target = AutoModelForCausalLM.from_pretrained(
        target_model_name, torch_dtype=torch_dtype, device_map=device, trust_remote_code=True
    )
    target.eval()

    drafter = AutoModelForMaskedLM.from_pretrained(
        drafter_model_name, torch_dtype=torch_dtype, device_map=device, trust_remote_code=True
    )
    drafter.eval()

    tokenizer = AutoTokenizer.from_pretrained(drafter_model_name, trust_remote_code=True)
    mask_token_id = tokenizer.mask_token_id
    eos_token_id = tokenizer.eos_token_id

    scheduler = make_alpha_scheduler(
        "LinearAlphaScheduler" if scheduler_name == "linear" else "CosineAlphaScheduler"
    )

    tracker = TrajectoryTracker(name=method_name)
    context = prompt_ids.clone().to(device)
    generated = 0
    round_idx = 0

    while generated < max_new_tokens:
        current_ctx_len = context.shape[-1]
        T = get_T_fn(current_ctx_len)

        # --- Timed round ---
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()

        # Step 1: DLM drafting with T steps
        masked_block = torch.full(
            (1, block_len), mask_token_id, device=device, dtype=torch.long
        )
        drafter_input = torch.cat([context, masked_block], dim=-1)
        drafter_attn = torch.ones_like(drafter_input)

        x = drafter_input.clone()
        mask_index = x == mask_token_id
        num_transfer = get_num_transfer_tokens(
            mask_index=mask_index, steps=T, scheduler=scheduler, stochastic=False
        )
        effective_steps = num_transfer.size(1)

        with torch.no_grad():
            for step_i in range(effective_steps):
                step_mask = x == mask_token_id
                if not step_mask.any():
                    break
                logits = drafter(x, attention_mask=drafter_attn).logits
                logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

                mask_logits = logits[step_mask]
                if temperature > 0:
                    probs = torch.softmax(mask_logits / temperature, dim=-1)
                    confidence = probs.max(dim=-1).values
                    x0 = torch.multinomial(probs, 1).squeeze(-1)
                else:
                    confidence, x0 = mask_logits.max(dim=-1)

                full_conf = torch.full_like(x, -float("inf"), dtype=logits.dtype)
                full_conf[step_mask] = confidence

                n_transfer = num_transfer[0, step_i].item()
                if n_transfer > 0 and step_mask.any():
                    k = min(n_transfer, step_mask[0].sum().item())
                    _, top_idx = torch.topk(full_conf[0], k)
                    x_cand = torch.full_like(x, mask_token_id)
                    x_cand[step_mask] = x0
                    x[0, top_idx] = x_cand[0, top_idx]

        draft_tokens = x[0, current_ctx_len:]

        # Step 2: AR verification
        verify_input = torch.cat([context, draft_tokens.unsqueeze(0)], dim=-1)
        with torch.no_grad():
            target_logits = target(verify_input).logits

        accepted = 0
        for pos in range(block_len):
            target_pos = current_ctx_len + pos - 1
            if target_pos < 0:
                target_pos = 0
            predicted = target_logits[0, target_pos].argmax(dim=-1)
            if predicted == draft_tokens[pos]:
                accepted += 1
            else:
                break

        # Bonus token
        bonus_pos = current_ctx_len + accepted - 1
        if bonus_pos < 0:
            bonus_pos = 0
        bonus_token = target_logits[0, bonus_pos].argmax(dim=-1, keepdim=True).unsqueeze(0)

        # Update context
        new_tokens = torch.cat([
            draft_tokens[:accepted].unsqueeze(0),
            bonus_token,
        ], dim=-1)
        context = torch.cat([context, new_tokens], dim=-1)
        mat = accepted + 1
        generated += mat

        end_event.record()
        torch.cuda.synchronize()
        round_latency_ms = start_event.elapsed_time(end_event)

        acc_rate = accepted / block_len
        tracker.record(
            round_idx=round_idx,
            ctx_len=current_ctx_len,
            T=T,
            accepted=accepted,
            acceptance_rate=acc_rate,
            mat=mat,
            latency_ms=round_latency_ms,
        )
        round_idx += 1

        # Check EOS
        if bonus_token.item() == eos_token_id:
            break

    del target, drafter
    torch.cuda.empty_cache()

    return tracker


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(args) -> dict:
    """Run the full SED experiment: SED + fixed-T baselines."""
    results = {"config": vars(args), "experiments": []}

    # Set up the SED controller
    if args.calibration and Path(args.calibration).exists():
        estimator = FreeComputeEstimator.load(args.calibration)
    else:
        estimator = FreeComputeEstimator.from_analytical(
            gpu_type=args.gpu_type,
            target_params_b=args.target_params_b,
            target_num_layers=args.target_num_layers,
            target_d_model=args.target_d_model,
        )

    # Estimate flops per DLM step (analytical)
    # Dream-7B: ~7B params, each step is one forward pass on (prefix+block) tokens
    # FLOPs ~ 2 * params * seq_len, but for block_len=32 the dominant cost is ~2*7e9*32 ~ 4.5e11
    flops_per_step = args.flops_per_step

    sed_controller = StepElasticController(
        estimator=estimator,
        flops_per_step=flops_per_step,
        T_min=args.T_min,
        T_max=args.T_max,
        overhead_tolerance=args.overhead_tolerance,
    )

    # Define methods to compare
    methods = {
        "SED": lambda ctx_len: sed_controller.get_T(ctx_len, batch_size=1),
    }
    for fixed_T in args.fixed_T_baselines:
        methods[f"Fixed-T={fixed_T}"] = lambda ctx_len, t=fixed_T: t

    # Run experiments for each prompt length
    for prompt_len in args.prompt_lens:
        print(f"\n{'='*60}")
        print(f"Prompt length: {prompt_len}, Max new tokens: {args.max_new_tokens}")
        print(f"{'='*60}")

        prompt_results = {
            "prompt_len": prompt_len,
            "max_new_tokens": args.max_new_tokens,
            "methods": {},
        }

        trackers = {}

        for method_name, get_T_fn in methods.items():
            print(f"\n--- {method_name} ---")

            if args.simulated:
                tracker = run_simulated_generation(
                    method_name=method_name,
                    get_T_fn=get_T_fn,
                    prompt_len=prompt_len,
                    max_new_tokens=args.max_new_tokens,
                    block_len=args.block_len,
                )
            else:
                import torch
                # Generate dummy prompt (or load from dataset)
                prompt_ids = torch.randint(
                    1, 1000, (1, prompt_len), dtype=torch.long
                )
                tracker = run_gpu_generation(
                    target_model_name=args.target_model,
                    drafter_model_name=args.drafter_model,
                    method_name=method_name,
                    get_T_fn=get_T_fn,
                    prompt_ids=prompt_ids,
                    max_new_tokens=args.max_new_tokens,
                    block_len=args.block_len,
                    scheduler_name=args.scheduler,
                    temperature=args.temperature,
                    dtype=args.dtype,
                    device=args.device,
                )

            summary = tracker.summary()
            trackers[method_name] = tracker
            prompt_results["methods"][method_name] = summary

            print(f"  Rounds: {summary['num_rounds']}")
            print(f"  T mean: {summary.get('T_mean', 0):.1f} (range: {summary.get('T_range', 'N/A')})")
            print(f"  Alpha mean: {summary.get('alpha_mean', 0):.3f}")
            print(f"  MAT mean: {summary.get('mat_mean', 0):.1f}")
            print(f"  Total tokens: {summary.get('mat_total', 0):.0f}")
            if "tokens_per_sec" in summary:
                print(f"  Tokens/sec: {summary['tokens_per_sec']:.1f}")

            # Record SED controller history
            if method_name == "SED":
                for entry in tracker.entries:
                    sed_controller.record(
                        round_idx=entry["round"],
                        ctx_len=entry["ctx_len"],
                        T=entry["T"],
                        acceptance_rate=entry["acceptance_rate"],
                        mat=entry["mat"],
                        latency_ms=entry["latency_ms"],
                    )

        # Compute speedup relative to slowest fixed-T baseline
        baseline_key = f"Fixed-T={args.fixed_T_baselines[0]}" if args.fixed_T_baselines else None
        if baseline_key and baseline_key in prompt_results["methods"]:
            baseline_total_time = prompt_results["methods"][baseline_key].get("total_time_ms", 0)
            if baseline_total_time > 0:
                for method_name, summary in prompt_results["methods"].items():
                    method_time = summary.get("total_time_ms", 0)
                    if method_time > 0:
                        summary["speedup_vs_baseline"] = baseline_total_time / method_time

        # Save individual trajectories
        traj_dir = Path(args.trajectory_dir) / f"prompt_{prompt_len}"
        for method_name, tracker in trackers.items():
            safe_name = method_name.replace("=", "").replace(" ", "_")
            tracker.save(traj_dir / f"{safe_name}.json")

        # Generate trajectory comparison plots
        sed_tracker = trackers.get("SED")
        if sed_tracker:
            baselines = [t for name, t in trackers.items() if name != "SED"]
            sed_tracker.plot(
                output_dir=traj_dir / "plots",
                baselines=baselines,
            )

        results["experiments"].append(prompt_results)

    # Save SED controller trajectory
    if sed_controller.history:
        sed_controller.save_trajectory(
            Path(args.trajectory_dir) / "sed_controller_trajectory.json"
        )
        gain = sed_controller.compute_feedback_gain()
        if gain is not None:
            results["feedback_gain_G"] = gain
            print(f"\nFeedback gain G = {gain:.4f}")

    # Print comparison table
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    for exp in results["experiments"]:
        print(f"\nPrompt length: {exp['prompt_len']}")
        header = f"  {'Method':<20} {'Rounds':<8} {'T_mean':<8} {'Alpha':<8} {'MAT':<8} {'Speedup':<10}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for method_name, summary in exp["methods"].items():
            speedup = summary.get("speedup_vs_baseline", "N/A")
            if isinstance(speedup, float):
                speedup_str = f"{speedup:.2f}x"
            else:
                speedup_str = str(speedup)
            print(
                f"  {method_name:<20} "
                f"{summary['num_rounds']:<8} "
                f"{summary.get('T_mean', 0):<8.1f} "
                f"{summary.get('alpha_mean', 0):<8.3f} "
                f"{summary.get('mat_mean', 0):<8.1f} "
                f"{speedup_str:<10}"
            )

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run SED experiment: adaptive-T SD vs fixed-T baselines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model args
    parser.add_argument("--target_model", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--drafter_model", type=str, default="Dream-org/Dream-v0-Base-7B")

    # Calibration
    parser.add_argument("--calibration", type=str, default=None,
                       help="Path to calibrated lookup table JSON.")
    parser.add_argument("--gpu_type", type=str, default="a100", choices=["a100", "h100", "a6000"])
    parser.add_argument("--target_params_b", type=float, default=7.0)
    parser.add_argument("--target_num_layers", type=int, default=32)
    parser.add_argument("--target_d_model", type=int, default=4096)

    # SED controller params
    parser.add_argument("--T_min", type=int, default=5)
    parser.add_argument("--T_max", type=int, default=50)
    parser.add_argument("--overhead_tolerance", type=float, default=0.05)
    parser.add_argument("--flops_per_step", type=float, default=4.5e11,
                       help="FLOPs per DLM denoising step (Dream-7B on block_len=32).")

    # Experiment params
    parser.add_argument("--prompt_lens", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--block_len", type=int, default=32)
    parser.add_argument("--fixed_T_baselines", type=int, nargs="+", default=[5, 10, 20])

    # Sampling
    parser.add_argument("--scheduler", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", type=str, default="float16",
                       choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device", type=str, default="cuda:0")

    # Output
    parser.add_argument("--output", type=str, default="results/sed/run_sed.json")
    parser.add_argument("--trajectory_dir", type=str, default="results/sed/trajectories")

    # Mode
    parser.add_argument("--simulated", action="store_true",
                       help="Use simulated models (no GPU required).")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    np.random.seed(args.seed)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.trajectory_dir).mkdir(parents=True, exist_ok=True)

    results = run_experiment(args)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
