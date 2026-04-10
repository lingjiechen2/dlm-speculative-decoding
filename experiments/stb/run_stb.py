"""Main STB experiment: tree-structured speculative decoding with DLM drafters.

This script implements the full STB pipeline:
  1. Load DLM drafter and AR target model.
  2. For each prompt: draft a tree, verify with AR model, accept tokens.
  3. Continue generating until completion (autoregressive with speculative rounds).
  4. Report MAT, speedup, tokens/sec, and latency breakdown.

Supports multi-round generation where each round:
  - Uses the accepted prefix from the previous round.
  - Drafts a new tree conditioned on the updated prefix.
  - Verifies and extends the accepted sequence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tree.stb_drafter import STBDrafter, STBDrafterConfig
from src.tree.prefix_tree import PrefixTree
from src.tree.tree_attention import (
    build_tree_attention_mask,
    extract_accepted_tokens,
    mask_to_4d,
)
from experiments.stb.k_ablation import CUDATimer


# ------------------------------------------------------------------
# Single verification round
# ------------------------------------------------------------------

def verify_tree(
    ar_model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    tree: PrefixTree,
    device: str = "cuda",
) -> tuple[list[int], int, float]:
    """Verify a prefix tree against the AR target model.

    Args:
        ar_model: AR target model.
        prefix_ids: [prefix_len] or [1, prefix_len] prefix token IDs.
        tree: PrefixTree with draft tokens.
        device: Compute device.

    Returns:
        accepted_tokens: List of accepted token IDs (including bonus token).
        n_accepted_draft: Number of draft tokens accepted.
        verify_time_ms: Verification latency in milliseconds.
    """
    if prefix_ids.dim() == 1:
        prefix_ids = prefix_ids.unsqueeze(0)
    prefix_len = prefix_ids.size(1)

    draft_tokens = tree.to_token_list()
    parent_indices = tree.to_parent_indices()
    depth_indices = tree.to_depth_indices()
    N = len(draft_tokens)

    if N == 0:
        return [], 0, 0.0

    # Build attention mask.
    mask, position_ids = build_tree_attention_mask(
        parent_indices=parent_indices,
        prefix_len=prefix_len,
        depth_indices=depth_indices,
    )
    mask_4d = mask_to_4d(mask, dtype=torch.bfloat16).to(device)
    pos_ids = position_ids.unsqueeze(0).to(device)

    tree_token_tensor = torch.tensor(draft_tokens, dtype=torch.long, device=device)
    input_ids = torch.cat([prefix_ids.squeeze(0).to(device), tree_token_tensor]).unsqueeze(0)

    with CUDATimer(device) as timer:
        with torch.no_grad():
            outputs = ar_model(
                input_ids=input_ids,
                attention_mask=mask_4d,
                position_ids=pos_ids,
            )
        logits = outputs.logits

        accepted_tokens, n_accepted = extract_accepted_tokens(
            tree=tree,
            ar_logits=logits,
            draft_tokens=draft_tokens,
            prefix_len=prefix_len,
            verification_mode="greedy",
        )

    return accepted_tokens, n_accepted, timer.elapsed_ms


# ------------------------------------------------------------------
# Multi-round generation
# ------------------------------------------------------------------

def generate_with_stb(
    drafter: STBDrafter,
    ar_model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 128,
    config: STBDrafterConfig | None = None,
    device: str = "cuda",
    eos_token_id: int | None = None,
) -> dict:
    """Generate tokens using STB speculative decoding.

    Repeatedly drafts trees and verifies them until max_new_tokens is reached
    or an EOS token is generated.

    Args:
        drafter: STBDrafter instance.
        ar_model: AR target model.
        prompt_ids: [prompt_len] token IDs of the prompt.
        max_new_tokens: Maximum number of new tokens to generate.
        config: STB drafter configuration.
        device: Compute device.
        eos_token_id: EOS token ID (generation stops on this token).

    Returns:
        Dictionary with generated tokens, timing breakdown, and statistics.
    """
    if config is None:
        config = STBDrafterConfig()

    if prompt_ids.dim() == 1:
        prompt_ids = prompt_ids.to(device)
    else:
        prompt_ids = prompt_ids.squeeze(0).to(device)

    generated_ids = prompt_ids.clone()
    prompt_len = prompt_ids.size(0)
    total_generated = 0

    round_stats = []
    total_draft_time = 0.0
    total_verify_time = 0.0
    total_tree_time = 0.0
    num_rounds = 0

    start_time = time.perf_counter()

    while total_generated < max_new_tokens:
        num_rounds += 1
        prefix = generated_ids.unsqueeze(0)

        # --- Draft ---
        with CUDATimer(device) as draft_timer:
            tree = drafter.draft_tree(prefix, config=config)
        total_draft_time += draft_timer.elapsed_ms

        # --- Tree stats ---
        stats = tree.get_stats()
        with CUDATimer(device) as tree_timer:
            _ = tree.to_token_list()  # Force serialization timing
        total_tree_time += tree_timer.elapsed_ms

        # --- Verify ---
        accepted_tokens, n_accepted, verify_ms = verify_tree(
            ar_model=ar_model,
            prefix_ids=prefix,
            tree=tree,
            device=device,
        )
        total_verify_time += verify_ms

        # --- Extend generated sequence ---
        if accepted_tokens:
            new_tokens = torch.tensor(accepted_tokens, dtype=torch.long, device=device)
            generated_ids = torch.cat([generated_ids, new_tokens])
            total_generated += len(accepted_tokens)
        else:
            # If nothing accepted, generate one token with AR model directly.
            with torch.no_grad():
                outputs = ar_model(prefix)
                next_token = outputs.logits[0, -1].argmax().unsqueeze(0)
            generated_ids = torch.cat([generated_ids, next_token])
            total_generated += 1

        round_stats.append({
            "round": num_rounds,
            "n_accepted": n_accepted,
            "n_accepted_with_bonus": len(accepted_tokens) if accepted_tokens else 1,
            "tree_nodes": stats["total_nodes"],
            "psr": stats["prefix_sharing_ratio"],
            "draft_ms": draft_timer.elapsed_ms,
            "verify_ms": verify_ms,
        })

        # Check for EOS.
        if eos_token_id is not None and eos_token_id in generated_ids[prompt_len:].tolist():
            break

    end_time = time.perf_counter()
    wall_clock_ms = (end_time - start_time) * 1000.0

    # Compute aggregate metrics.
    mats = [r["n_accepted_with_bonus"] for r in round_stats]
    mean_mat = float(np.mean(mats)) if mats else 0.0

    return {
        "generated_ids": generated_ids.tolist(),
        "new_tokens": generated_ids[prompt_len:].tolist(),
        "total_generated": total_generated,
        "num_rounds": num_rounds,
        "mean_accepted_tokens": mean_mat,
        "wall_clock_ms": wall_clock_ms,
        "total_draft_ms": total_draft_time,
        "total_verify_ms": total_verify_time,
        "total_tree_ms": total_tree_time,
        "tokens_per_second": total_generated / (wall_clock_ms / 1000.0) if wall_clock_ms > 0 else 0.0,
        "round_stats": round_stats,
    }


# ------------------------------------------------------------------
# Baseline: vanilla AR generation
# ------------------------------------------------------------------

@torch.no_grad()
def generate_vanilla_ar(
    ar_model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 128,
    device: str = "cuda",
    eos_token_id: int | None = None,
) -> dict:
    """Generate tokens with standard autoregressive decoding (baseline)."""
    if prompt_ids.dim() == 1:
        prompt_ids = prompt_ids.to(device)
    else:
        prompt_ids = prompt_ids.squeeze(0).to(device)

    generated_ids = prompt_ids.clone()
    prompt_len = prompt_ids.size(0)

    start_time = time.perf_counter()

    for _ in range(max_new_tokens):
        outputs = ar_model(generated_ids.unsqueeze(0))
        next_token = outputs.logits[0, -1].argmax().unsqueeze(0)
        generated_ids = torch.cat([generated_ids, next_token])

        if eos_token_id is not None and next_token.item() == eos_token_id:
            break

    end_time = time.perf_counter()
    wall_clock_ms = (end_time - start_time) * 1000.0
    total_generated = generated_ids.size(0) - prompt_len

    return {
        "generated_ids": generated_ids.tolist(),
        "new_tokens": generated_ids[prompt_len:].tolist(),
        "total_generated": total_generated,
        "wall_clock_ms": wall_clock_ms,
        "tokens_per_second": total_generated / (wall_clock_ms / 1000.0) if wall_clock_ms > 0 else 0.0,
    }


# ------------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------------

def run_stb_experiment(
    drafter: STBDrafter,
    ar_model: torch.nn.Module,
    prompts: list[torch.Tensor],
    config: STBDrafterConfig,
    max_new_tokens: int = 128,
    device: str = "cuda",
    run_baseline: bool = True,
    eos_token_id: int | None = None,
    output_dir: str = "results/stb",
) -> dict:
    """Run the full STB experiment.

    Args:
        drafter: STBDrafter instance.
        ar_model: AR target model.
        prompts: List of prompt token tensors.
        config: STB configuration.
        max_new_tokens: Max tokens to generate per prompt.
        device: Compute device.
        run_baseline: Whether to also run vanilla AR as baseline.
        eos_token_id: EOS token ID.
        output_dir: Output directory.

    Returns:
        Dictionary with STB results and optional baseline comparison.
    """
    os.makedirs(output_dir, exist_ok=True)

    stb_results = []
    baseline_results = []

    print(f"\nRunning STB generation (K={config.num_branches}, "
          f"beta={config.branching_point}, temp={config.branch_temperature})...")
    for idx, prompt in enumerate(tqdm(prompts, desc="STB")):
        result = generate_with_stb(
            drafter=drafter,
            ar_model=ar_model,
            prompt_ids=prompt,
            max_new_tokens=max_new_tokens,
            config=config,
            device=device,
            eos_token_id=eos_token_id,
        )
        result["prompt_idx"] = idx
        stb_results.append(result)

    if run_baseline:
        print("\nRunning vanilla AR baseline...")
        for idx, prompt in enumerate(tqdm(prompts, desc="Baseline")):
            result = generate_vanilla_ar(
                ar_model=ar_model,
                prompt_ids=prompt,
                max_new_tokens=max_new_tokens,
                device=device,
                eos_token_id=eos_token_id,
            )
            result["prompt_idx"] = idx
            baseline_results.append(result)

    # Aggregate STB metrics.
    stb_mats = [r["mean_accepted_tokens"] for r in stb_results]
    stb_tps = [r["tokens_per_second"] for r in stb_results]
    stb_times = [r["wall_clock_ms"] for r in stb_results]

    summary = {
        "config": {
            "num_branches": config.num_branches,
            "branching_point": config.branching_point,
            "draft_length": config.draft_length,
            "total_denoising_steps": config.total_denoising_steps,
            "branch_temperature": config.branch_temperature,
        },
        "stb": {
            "mat_mean": float(np.mean(stb_mats)),
            "mat_std": float(np.std(stb_mats)),
            "tps_mean": float(np.mean(stb_tps)),
            "wall_clock_mean_ms": float(np.mean(stb_times)),
        },
    }

    if baseline_results:
        baseline_tps = [r["tokens_per_second"] for r in baseline_results]
        baseline_times = [r["wall_clock_ms"] for r in baseline_results]
        summary["baseline"] = {
            "tps_mean": float(np.mean(baseline_tps)),
            "wall_clock_mean_ms": float(np.mean(baseline_times)),
        }
        summary["speedup"] = float(np.mean(baseline_times)) / float(np.mean(stb_times)) if np.mean(stb_times) > 0 else 0.0

    # Print summary.
    print(f"\n{'='*60}")
    print("STB Results Summary")
    print(f"{'='*60}")
    print(f"  MAT: {summary['stb']['mat_mean']:.2f} +/- {summary['stb']['mat_std']:.2f}")
    print(f"  TPS: {summary['stb']['tps_mean']:.1f}")
    if "speedup" in summary:
        print(f"  Speedup: {summary['speedup']:.2f}x")
    print(f"{'='*60}")

    # Save.
    output_path = os.path.join(output_dir, "stb_results.json")
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {output_path}")

    # Save detailed results.
    detail_path = os.path.join(output_dir, "stb_detailed.json")
    detailed = {"stb": stb_results, "baseline": baseline_results}
    with open(detail_path, "w") as f:
        json.dump(detailed, f, indent=2, default=str)
    print(f"Detailed results saved to {detail_path}")

    return summary


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="STB Main Experiment")
    parser.add_argument("--drafter_path", type=str, required=True)
    parser.add_argument("--target_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--num_prompts", type=int, default=100)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--K", type=int, default=8)
    parser.add_argument("--draft_length", type=int, default=16)
    parser.add_argument("--total_steps", type=int, default=16)
    parser.add_argument("--branching_point", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--no_baseline", action="store_true",
                        help="Skip vanilla AR baseline")
    parser.add_argument("--output_dir", type=str, default="results/stb")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()

    from transformers import AutoModelForMaskedLM, AutoModelForCausalLM, AutoTokenizer

    print("Loading models...")
    tokenizer_path = args.tokenizer_path or args.drafter_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    drafter_model = AutoModelForMaskedLM.from_pretrained(
        args.drafter_path,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
        attn_implementation="eager",
    )
    drafter_model.eval()
    drafter = STBDrafter(dlm_model=drafter_model, tokenizer=tokenizer)

    ar_model = AutoModelForCausalLM.from_pretrained(
        args.target_path,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
        attn_implementation="eager",
    )
    ar_model.eval()

    config = STBDrafterConfig(
        draft_length=args.draft_length,
        num_branches=args.K,
        branching_point=args.branching_point,
        total_denoising_steps=args.total_steps,
        shared_temperature=0.0,
        branch_temperature=args.temperature,
    )

    # Load prompts (placeholder).
    print(f"Preparing {args.num_prompts} prompts...")
    prompts = []
    dummy_text = "The quick brown fox jumps over the lazy dog."
    for _ in range(args.num_prompts):
        encoded = tokenizer.encode(dummy_text, return_tensors="pt").squeeze(0)
        prompts.append(encoded.to(args.device))

    eos_token_id = tokenizer.eos_token_id

    run_stb_experiment(
        drafter=drafter,
        ar_model=ar_model,
        prompts=prompts,
        config=config,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        run_baseline=not args.no_baseline,
        eos_token_id=eos_token_id,
        output_dir=args.output_dir,
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
