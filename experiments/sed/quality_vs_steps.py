#!/usr/bin/env python3
"""Measure acceptance rate vs denoising steps T for Dream-7B at various context lengths.

This experiment characterizes the empirical relationship between DLM denoising
steps T and per-token acceptance rate for a given (drafter, target) pair. The
result is alpha(T, ctx_len) -- a fundamental input to the SED controller.

Key measurements:
  - Per-token acceptance rate alpha(T) at each T value
  - Mean accepted tokens (MAT) per drafting round
  - Block acceptance probability (entire block accepted)
  - Parametric fit: alpha(T) ~ alpha_max * (1 - exp(-T / tau))

Usage:
    python experiments/sed/quality_vs_steps.py \
        --target_model Qwen/Qwen2.5-7B \
        --drafter_model Dream-org/Dream-v0-Base-7B \
        --T_values 1 2 3 5 8 10 15 20 30 40 50 \
        --ctx_lens 256 1024 4096 16384 \
        --num_prompts 50 \
        --output results/sed/quality_vs_steps.json

    # Quick test mode:
    python experiments/sed/quality_vs_steps.py \
        --simulated --num_prompts 10 \
        --output results/sed/quality_vs_steps_sim.json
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


# ---------------------------------------------------------------------------
# Simulated acceptance model (for development/testing without GPUs)
# ---------------------------------------------------------------------------

def simulated_acceptance_rate(T: int, ctx_len: int, block_len: int = 32) -> dict[str, float]:
    """Simulate acceptance rate using the parametric model from the sketch.

    alpha(T, ctx) ~ alpha_max(ctx) * (1 - exp(-T / tau))
    alpha_max(ctx) ~ 0.65 + 0.20 * (1 - 256/ctx) for ctx >= 256
    tau ~ 10
    """
    # Context-dependent alpha ceiling
    alpha_max = 0.65 + 0.20 * max(0.0, 1.0 - 256.0 / max(ctx_len, 256))
    tau = 10.0

    alpha = alpha_max * (1.0 - math.exp(-T / tau))

    # Add small noise for realism
    rng = np.random.default_rng(seed=T * 1000 + ctx_len)
    alpha += rng.normal(0, 0.02)
    alpha = max(0.0, min(1.0, alpha))

    # Compute MAT: expected accepted tokens using geometric model
    # P(accept at position i) = alpha^i for left-to-right verification
    # E[accepted] = sum_{i=0}^{K-1} alpha^i * prod_{j<i} alpha = sum alpha^i
    # More precisely: E[MAT] = (1 - alpha^K) / (1 - alpha) if alpha < 1
    if alpha > 0.01:
        mat = (1.0 - alpha**block_len) / (1.0 - alpha)
    else:
        mat = 1.0

    # Block acceptance = alpha^K
    block_accept = alpha**block_len

    return {
        "acceptance_rate": float(alpha),
        "mat": float(mat + 1),  # +1 for bonus token
        "block_acceptance": float(block_accept),
    }


# ---------------------------------------------------------------------------
# Real measurement (requires GPU + models)
# ---------------------------------------------------------------------------

def measure_acceptance_vs_T(
    target_model_name: str,
    drafter_model_name: str,
    T_values: list[int],
    ctx_lens: list[int],
    block_len: int = 32,
    num_prompts: int = 50,
    scheduler_name: str = "linear",
    alg: str = "maskgit_plus",
    temperature: float = 0.0,
    dtype: str = "float16",
    device: str = "cuda:0",
) -> dict[str, list[dict]]:
    """Measure acceptance rate as a function of T and context length.

    For each (T, ctx_len) pair, runs num_prompts drafting + verification
    rounds and reports average acceptance metrics.

    Returns
    -------
    dict
        {"results": [...], "config": {...}} with per-configuration results.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    from dllm.core.schedulers.alpha import make_alpha_scheduler
    from dllm.core.samplers.utils import get_num_transfer_tokens

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map.get(dtype, torch.float16)

    # Load models
    print(f"Loading target model: {target_model_name}")
    target = AutoModelForCausalLM.from_pretrained(
        target_model_name, torch_dtype=torch_dtype, device_map=device, trust_remote_code=True
    )
    target.eval()

    print(f"Loading drafter model: {drafter_model_name}")
    drafter = AutoModelForMaskedLM.from_pretrained(
        drafter_model_name, torch_dtype=torch_dtype, device_map=device, trust_remote_code=True
    )
    drafter.eval()

    tokenizer = AutoTokenizer.from_pretrained(drafter_model_name, trust_remote_code=True)
    mask_token_id = tokenizer.mask_token_id
    eos_token_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size or drafter.config.vocab_size

    scheduler = make_alpha_scheduler(
        "LinearAlphaScheduler" if scheduler_name == "linear" else "CosineAlphaScheduler"
    )

    all_results = []

    for ctx_len in ctx_lens:
        for T in T_values:
            print(f"  Measuring: ctx_len={ctx_len}, T={T} ...", end=" ", flush=True)

            round_alphas = []
            round_mats = []
            round_block_accepts = []
            round_latencies = []

            for prompt_idx in range(num_prompts):
                # Generate a random prompt of appropriate length
                prompt_ids = torch.randint(
                    1, vocab_size, (1, ctx_len), device=device, dtype=torch.long
                )

                # Create fully masked draft block
                masked_block = torch.full(
                    (1, block_len), mask_token_id, device=device, dtype=torch.long
                )
                drafter_input = torch.cat([prompt_ids, masked_block], dim=-1)
                drafter_attn = torch.ones_like(drafter_input)

                # Denoise with T steps (simplified: iterative forward passes)
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)

                start_event.record()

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
                        # AR-shift logits (right shift by 1)
                        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

                        mask_logits = logits[step_mask]
                        if temperature > 0:
                            probs = torch.softmax(mask_logits / temperature, dim=-1)
                            confidence = probs.max(dim=-1).values
                            x0 = torch.multinomial(probs, 1).squeeze(-1)
                        else:
                            confidence, x0 = mask_logits.max(dim=-1)

                        full_conf = torch.full_like(
                            x, -float("inf"), dtype=logits.dtype
                        )
                        full_conf[step_mask] = confidence

                        n_transfer = num_transfer[0, step_i].item()
                        if n_transfer > 0 and step_mask.any():
                            _, top_idx = torch.topk(full_conf[0], min(n_transfer, step_mask[0].sum().item()))
                            x_cand = torch.full_like(x, mask_token_id)
                            x_cand[step_mask] = x0
                            x[0, top_idx] = x_cand[0, top_idx]

                draft_tokens = x[0, ctx_len:]  # Extract drafted block

                end_event.record()
                torch.cuda.synchronize()
                draft_latency = start_event.elapsed_time(end_event)

                # Verify with AR target (greedy left-to-right)
                verify_input = torch.cat([prompt_ids, draft_tokens.unsqueeze(0)], dim=-1)
                with torch.no_grad():
                    target_logits = target(verify_input).logits

                accepted = 0
                for pos in range(block_len):
                    target_pos = ctx_len + pos - 1  # logits at position i predict token i+1
                    if target_pos < 0:
                        target_pos = 0
                    predicted = target_logits[0, target_pos].argmax(dim=-1)
                    if predicted == draft_tokens[pos]:
                        accepted += 1
                    else:
                        break

                alpha = accepted / block_len
                mat = accepted + 1  # +1 bonus token
                block_accept = 1 if accepted == block_len else 0

                round_alphas.append(alpha)
                round_mats.append(mat)
                round_block_accepts.append(block_accept)
                round_latencies.append(draft_latency)

            result = {
                "ctx_len": ctx_len,
                "T": T,
                "block_len": block_len,
                "num_prompts": num_prompts,
                "acceptance_rate_mean": float(np.mean(round_alphas)),
                "acceptance_rate_std": float(np.std(round_alphas)),
                "mat_mean": float(np.mean(round_mats)),
                "mat_std": float(np.std(round_mats)),
                "block_acceptance_rate": float(np.mean(round_block_accepts)),
                "draft_latency_ms_mean": float(np.mean(round_latencies)),
            }
            all_results.append(result)
            print(
                f"alpha={result['acceptance_rate_mean']:.3f} +/- {result['acceptance_rate_std']:.3f}, "
                f"MAT={result['mat_mean']:.1f}, "
                f"latency={result['draft_latency_ms_mean']:.1f}ms"
            )

    del target, drafter
    torch.cuda.empty_cache()

    return {"results": all_results}


def fit_parametric_model(results: list[dict]) -> dict[str, Any]:
    """Fit alpha(T) ~ alpha_max * (1 - exp(-T/tau)) per context length.

    Returns fitted parameters and goodness of fit.
    """
    from scipy.optimize import curve_fit

    def alpha_model(T, alpha_max, tau):
        return alpha_max * (1.0 - np.exp(-np.array(T) / tau))

    fits = {}
    ctx_lens = sorted(set(r["ctx_len"] for r in results))

    for ctx_len in ctx_lens:
        subset = [r for r in results if r["ctx_len"] == ctx_len]
        T_vals = np.array([r["T"] for r in subset], dtype=float)
        alpha_vals = np.array([r["acceptance_rate_mean"] for r in subset], dtype=float)

        try:
            popt, pcov = curve_fit(
                alpha_model, T_vals, alpha_vals,
                p0=[0.8, 10.0],
                bounds=([0.0, 1.0], [1.0, 100.0]),
                maxfev=5000,
            )
            alpha_max_fit, tau_fit = popt
            alpha_pred = alpha_model(T_vals, *popt)
            rmse = float(np.sqrt(np.mean((alpha_vals - alpha_pred) ** 2)))

            fits[ctx_len] = {
                "alpha_max": float(alpha_max_fit),
                "tau": float(tau_fit),
                "rmse": rmse,
            }
        except Exception as e:
            fits[ctx_len] = {"error": str(e)}

    return fits


def generate_plots(results: list[dict], output_dir: str) -> None:
    """Generate quality-vs-steps plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plots.")
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ctx_lens = sorted(set(r["ctx_len"] for r in results))
    colors = plt.cm.viridis(np.linspace(0, 1, len(ctx_lens)))

    # Plot 1: Acceptance rate vs T
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, ctx_len in enumerate(ctx_lens):
        subset = sorted(
            [r for r in results if r["ctx_len"] == ctx_len],
            key=lambda r: r["T"],
        )
        T_vals = [r["T"] for r in subset]
        alpha_vals = [r["acceptance_rate_mean"] for r in subset]
        alpha_stds = [r["acceptance_rate_std"] for r in subset]

        ax.errorbar(
            T_vals, alpha_vals, yerr=alpha_stds,
            label=f"ctx={ctx_len}", color=colors[i],
            marker="o", capsize=3, linewidth=2,
        )

    ax.set_xlabel("Denoising Steps (T)", fontsize=14)
    ax.set_ylabel("Acceptance Rate (alpha)", fontsize=14)
    ax.set_title("Draft Quality vs Denoising Steps", fontsize=16)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(output_dir / "acceptance_vs_T.png", dpi=150)
    plt.close(fig)

    # Plot 2: MAT vs T
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, ctx_len in enumerate(ctx_lens):
        subset = sorted(
            [r for r in results if r["ctx_len"] == ctx_len],
            key=lambda r: r["T"],
        )
        T_vals = [r["T"] for r in subset]
        mat_vals = [r["mat_mean"] for r in subset]

        ax.plot(
            T_vals, mat_vals,
            label=f"ctx={ctx_len}", color=colors[i],
            marker="s", linewidth=2,
        )

    ax.set_xlabel("Denoising Steps (T)", fontsize=14)
    ax.set_ylabel("Mean Accepted Tokens (MAT)", fontsize=14)
    ax.set_title("MAT vs Denoising Steps", fontsize=16)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "mat_vs_T.png", dpi=150)
    plt.close(fig)

    print(f"Plots saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Measure acceptance rate vs denoising steps T.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--target_model", type=str, default="Qwen/Qwen2.5-7B",
        help="AR target model.",
    )
    parser.add_argument(
        "--drafter_model", type=str, default="Dream-org/Dream-v0-Base-7B",
        help="DLM drafter model.",
    )
    parser.add_argument(
        "--T_values", type=int, nargs="+",
        default=[1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50],
        help="Denoising step counts to evaluate.",
    )
    parser.add_argument(
        "--ctx_lens", type=int, nargs="+",
        default=[256, 1024, 4096, 16384],
        help="Context lengths to evaluate.",
    )
    parser.add_argument(
        "--block_len", type=int, default=32,
        help="Draft block length (K).",
    )
    parser.add_argument(
        "--num_prompts", type=int, default=50,
        help="Number of prompts per (T, ctx_len) configuration.",
    )
    parser.add_argument(
        "--scheduler", type=str, default="linear", choices=["linear", "cosine"],
        help="Alpha scheduler for DLM denoising.",
    )
    parser.add_argument(
        "--alg", type=str, default="maskgit_plus",
        choices=["maskgit_plus", "topk_margin", "entropy"],
        help="Confidence algorithm for position selection.",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Sampling temperature (0 = greedy).",
    )
    parser.add_argument(
        "--dtype", type=str, default="float16",
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument(
        "--device", type=str, default="cuda:0",
    )
    parser.add_argument(
        "--output", type=str, default="results/sed/quality_vs_steps.json",
        help="Output path for results.",
    )
    parser.add_argument(
        "--plot_dir", type=str, default="results/sed/plots",
        help="Directory for output plots.",
    )
    parser.add_argument(
        "--simulated", action="store_true",
        help="Use simulated acceptance model (no GPU needed).",
    )

    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.simulated:
        print("=== Simulated Quality vs Steps ===")
        all_results = []
        for ctx_len in args.ctx_lens:
            for T in args.T_values:
                metrics = simulated_acceptance_rate(T, ctx_len, args.block_len)
                result = {
                    "ctx_len": ctx_len,
                    "T": T,
                    "block_len": args.block_len,
                    "num_prompts": args.num_prompts,
                    "acceptance_rate_mean": metrics["acceptance_rate"],
                    "acceptance_rate_std": 0.02,  # Simulated noise
                    "mat_mean": metrics["mat"],
                    "mat_std": 0.5,
                    "block_acceptance_rate": metrics["block_acceptance"],
                    "draft_latency_ms_mean": T * 5.0,  # ~5ms per step placeholder
                }
                all_results.append(result)
                print(
                    f"  ctx={ctx_len:>6d}, T={T:>3d}: "
                    f"alpha={result['acceptance_rate_mean']:.3f}, "
                    f"MAT={result['mat_mean']:.1f}"
                )
        data = {"results": all_results}
    else:
        print("=== GPU-Based Quality vs Steps Measurement ===")
        data = measure_acceptance_vs_T(
            target_model_name=args.target_model,
            drafter_model_name=args.drafter_model,
            T_values=args.T_values,
            ctx_lens=args.ctx_lens,
            block_len=args.block_len,
            num_prompts=args.num_prompts,
            scheduler_name=args.scheduler,
            alg=args.alg,
            temperature=args.temperature,
            dtype=args.dtype,
            device=args.device,
        )

    # Fit parametric model
    print("\n=== Fitting Parametric Model: alpha(T) ~ alpha_max * (1 - exp(-T/tau)) ===")
    try:
        fits = fit_parametric_model(data["results"])
        data["parametric_fits"] = fits
        for ctx_len, fit_params in fits.items():
            if "error" not in fit_params:
                print(
                    f"  ctx={ctx_len}: alpha_max={fit_params['alpha_max']:.3f}, "
                    f"tau={fit_params['tau']:.1f}, RMSE={fit_params['rmse']:.4f}"
                )
            else:
                print(f"  ctx={ctx_len}: fit failed: {fit_params['error']}")
    except ImportError:
        print("  scipy not available, skipping parametric fit.")

    # Save config
    data["config"] = {
        "target_model": args.target_model,
        "drafter_model": args.drafter_model,
        "T_values": args.T_values,
        "ctx_lens": args.ctx_lens,
        "block_len": args.block_len,
        "num_prompts": args.num_prompts,
        "simulated": args.simulated,
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    # Generate plots
    generate_plots(data["results"], args.plot_dir)


if __name__ == "__main__":
    main()
