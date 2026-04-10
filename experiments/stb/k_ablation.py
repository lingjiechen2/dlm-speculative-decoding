"""Experiment 5: K Ablation (Number of Branches).

Vary K in {1, 2, 4, 8, 16} and measure:
  - Mean Accepted Tokens (MAT)
  - Prefix Sharing Ratio (PSR)
  - Total tree nodes N
  - Drafting latency t_d
  - Verification latency t_v
  - Tree construction latency t_c
  - Wall-clock speedup S
  - Tokens per second

This finds the optimal K that maximizes MAT while keeping cost reasonable (RQ3, RQ4).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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


# ------------------------------------------------------------------
# Timing utilities
# ------------------------------------------------------------------

class CUDATimer:
    """Context manager for CUDA-synchronized timing."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.elapsed_ms: float = 0.0

    def __enter__(self):
        if self.device == "cuda" and torch.cuda.is_available():
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
            self.start_event.record()
        else:
            self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        if self.device == "cuda" and torch.cuda.is_available():
            self.end_event.record()
            torch.cuda.synchronize()
            self.elapsed_ms = self.start_event.elapsed_time(self.end_event)
        else:
            self.elapsed_ms = (time.perf_counter() - self.start_time) * 1000.0


# ------------------------------------------------------------------
# Single-round STB with timing
# ------------------------------------------------------------------

def timed_stb_round(
    drafter: STBDrafter,
    ar_model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    config: STBDrafterConfig,
    device: str = "cuda",
) -> dict:
    """Run one STB round (draft + tree build + verify) with timing.

    Returns:
        Dictionary with timing and acceptance results.
    """
    prefix_len = prefix_ids.size(1) if prefix_ids.dim() == 2 else prefix_ids.size(0)
    if prefix_ids.dim() == 1:
        prefix_ids = prefix_ids.unsqueeze(0)

    # --- Drafting phase ---
    with CUDATimer(device) as draft_timer:
        tree = drafter.draft_tree(prefix_ids, config=config)

    # --- Tree construction timing (already done in draft_tree, measure separately) ---
    draft_tokens = tree.to_token_list()
    parent_indices = tree.to_parent_indices()
    depth_indices = tree.to_depth_indices()
    N = len(draft_tokens)

    with CUDATimer(device) as tree_timer:
        mask, position_ids = build_tree_attention_mask(
            parent_indices=parent_indices,
            prefix_len=prefix_len,
            depth_indices=depth_indices,
        )

    if N == 0:
        return {
            "t_d_ms": draft_timer.elapsed_ms,
            "t_c_ms": tree_timer.elapsed_ms,
            "t_v_ms": 0.0,
            "t_total_ms": draft_timer.elapsed_ms + tree_timer.elapsed_ms,
            "mat": 0,
            "n_nodes": 0,
            "psr": 0.0,
        }

    # --- Verification phase ---
    mask_4d = mask_to_4d(mask, dtype=torch.bfloat16).to(device)
    pos_ids = position_ids.unsqueeze(0).to(device)
    tree_token_tensor = torch.tensor(draft_tokens, dtype=torch.long, device=device)
    input_ids = torch.cat([prefix_ids.squeeze(0).to(device), tree_token_tensor]).unsqueeze(0)

    with CUDATimer(device) as verify_timer:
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

    stats = tree.get_stats()
    t_total = draft_timer.elapsed_ms + tree_timer.elapsed_ms + verify_timer.elapsed_ms

    return {
        "t_d_ms": draft_timer.elapsed_ms,
        "t_c_ms": tree_timer.elapsed_ms,
        "t_v_ms": verify_timer.elapsed_ms,
        "t_total_ms": t_total,
        "mat": n_accepted,
        "n_nodes": N,
        "psr": stats["prefix_sharing_ratio"],
        "max_depth": stats["max_depth"],
        "max_width": stats["max_width"],
        "num_leaves": stats["num_leaves"],
        "accepted_tokens": accepted_tokens,
    }


# ------------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------------

def run_k_ablation(
    drafter: STBDrafter,
    ar_model: torch.nn.Module,
    prompts: list[torch.Tensor],
    k_values: list[int],
    draft_length: int = 16,
    total_steps: int = 16,
    branching_point: float = 0.5,
    temperature: float = 0.6,
    output_dir: str = "results/k_ablation",
    device: str = "cuda",
    warmup_rounds: int = 3,
) -> dict:
    """Sweep K and measure MAT and latency.

    Args:
        drafter: STBDrafter instance.
        ar_model: AR target model.
        prompts: List of prefix token tensors.
        k_values: List of K values to sweep.
        draft_length: Draft sequence length.
        total_steps: Total denoising steps.
        branching_point: Fraction of shared steps.
        temperature: Branch temperature.
        output_dir: Output directory.
        device: Compute device.
        warmup_rounds: Number of warmup rounds before timing.

    Returns:
        Dict: K -> aggregated results.
    """
    os.makedirs(output_dir, exist_ok=True)
    all_results: dict[str, dict] = {}

    for K in k_values:
        print(f"\n{'='*60}")
        print(f"K = {K} branches")
        print(f"{'='*60}")

        config = STBDrafterConfig(
            draft_length=draft_length,
            num_branches=K,
            branching_point=branching_point,
            total_denoising_steps=total_steps,
            shared_temperature=0.0,
            branch_temperature=temperature,
        )

        # Warmup.
        if prompts and warmup_rounds > 0:
            print(f"  Warming up ({warmup_rounds} rounds)...")
            for _ in range(warmup_rounds):
                prefix = prompts[0].unsqueeze(0) if prompts[0].dim() == 1 else prompts[0]
                timed_stb_round(drafter, ar_model, prefix, config, device)

        # Main evaluation.
        round_results = []
        for idx, prefix in enumerate(tqdm(prompts, desc=f"K={K}")):
            prefix_2d = prefix.unsqueeze(0) if prefix.dim() == 1 else prefix
            result = timed_stb_round(drafter, ar_model, prefix_2d, config, device)
            result["prompt_idx"] = idx
            round_results.append(result)

        # Aggregate.
        mats = [r["mat"] for r in round_results]
        t_ds = [r["t_d_ms"] for r in round_results]
        t_vs = [r["t_v_ms"] for r in round_results]
        t_cs = [r["t_c_ms"] for r in round_results]
        t_totals = [r["t_total_ms"] for r in round_results]
        nodes = [r["n_nodes"] for r in round_results]
        psrs = [r["psr"] for r in round_results]

        summary = {
            "K": K,
            "mat_mean": float(np.mean(mats)),
            "mat_std": float(np.std(mats)),
            "t_d_mean_ms": float(np.mean(t_ds)),
            "t_v_mean_ms": float(np.mean(t_vs)),
            "t_c_mean_ms": float(np.mean(t_cs)),
            "t_total_mean_ms": float(np.mean(t_totals)),
            "n_nodes_mean": float(np.mean(nodes)),
            "psr_mean": float(np.mean(psrs)),
            "tokens_per_second": float(np.mean(mats)) / (float(np.mean(t_totals)) / 1000.0) if np.mean(t_totals) > 0 else 0.0,
            "per_prompt_results": round_results,
        }

        all_results[str(K)] = summary

        print(f"  MAT: {summary['mat_mean']:.2f} +/- {summary['mat_std']:.2f}")
        print(f"  Nodes: {summary['n_nodes_mean']:.1f}")
        print(f"  PSR: {summary['psr_mean']:.4f}")
        print(f"  t_d: {summary['t_d_mean_ms']:.1f}ms, t_v: {summary['t_v_mean_ms']:.1f}ms, t_total: {summary['t_total_mean_ms']:.1f}ms")
        print(f"  TPS: {summary['tokens_per_second']:.1f}")

    # Save results.
    output_path = os.path.join(output_dir, "k_ablation_results.json")
    # Remove per-prompt results for the summary file (save separately).
    summary_results = {k: {kk: vv for kk, vv in v.items() if kk != "per_prompt_results"}
                       for k, v in all_results.items()}
    with open(output_path, "w") as f:
        json.dump(summary_results, f, indent=2)

    detail_path = os.path.join(output_dir, "k_ablation_detailed.json")
    with open(detail_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nSummary saved to {output_path}")
    print(f"Detailed results saved to {detail_path}")

    return all_results


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="STB K Ablation")
    parser.add_argument("--drafter_path", type=str, required=True)
    parser.add_argument("--target_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--num_prompts", type=int, default=500)
    parser.add_argument("--k_values", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--draft_length", type=int, default=16)
    parser.add_argument("--total_steps", type=int, default=16)
    parser.add_argument("--branching_point", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--output_dir", type=str, default="results/k_ablation")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--warmup", type=int, default=3)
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

    # Load prompts (placeholder).
    print(f"Preparing {args.num_prompts} prompts...")
    prompts = []
    dummy_text = "The quick brown fox jumps over the lazy dog."
    for _ in range(args.num_prompts):
        encoded = tokenizer.encode(dummy_text, return_tensors="pt").squeeze(0)
        prompts.append(encoded.to(args.device))

    run_k_ablation(
        drafter=drafter,
        ar_model=ar_model,
        prompts=prompts,
        k_values=args.k_values,
        draft_length=args.draft_length,
        total_steps=args.total_steps,
        branching_point=args.branching_point,
        temperature=args.temperature,
        output_dir=args.output_dir,
        device=args.device,
        warmup_rounds=args.warmup,
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
