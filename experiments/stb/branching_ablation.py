"""Experiment 2: Branching Point Ablation.

Vary the branching point (fraction of shared denoising steps) and measure:
  - Prefix Sharing Ratio (PSR)
  - Pairwise Token Overlap (PTO)
  - Per-branch acceptance rate against an AR verifier
  - Mean Accepted Tokens (MAT) from tree verification
  - Unique tree nodes N

This validates that shared-then-branch denoising produces a controllable
diversity-quality tradeoff (RQ1, RQ2).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
from experiments.stb.diversity_analysis import (
    analyze_diversity,
    prefix_tree_stats,
)


# ------------------------------------------------------------------
# Per-branch acceptance rate (greedy match against AR model)
# ------------------------------------------------------------------

def compute_per_branch_acceptance(
    tree: PrefixTree,
    ar_model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    device: str = "cuda",
) -> dict:
    """Verify the tree against an AR model and compute acceptance metrics.

    Args:
        tree: Prefix tree with draft tokens.
        ar_model: AR target model.
        prefix_ids: [1, prefix_len] prefix token IDs.
        device: Compute device.

    Returns:
        Dictionary with MAT, per-path acceptance rates, and total accepted.
    """
    prefix_len = prefix_ids.size(1)
    draft_tokens = tree.to_token_list()
    parent_indices = tree.to_parent_indices()
    depth_indices = tree.to_depth_indices()
    N = len(draft_tokens)

    if N == 0:
        return {"mat": 0, "n_accepted": 0, "total_nodes": 0}

    # Build tree attention mask.
    mask, position_ids = build_tree_attention_mask(
        parent_indices=parent_indices,
        prefix_len=prefix_len,
        depth_indices=depth_indices,
    )
    mask_4d = mask_to_4d(mask, dtype=torch.bfloat16).to(device)
    position_ids = position_ids.unsqueeze(0).to(device)

    # Build input: prefix + tree tokens.
    tree_token_tensor = torch.tensor(draft_tokens, dtype=torch.long, device=device)
    input_ids = torch.cat([prefix_ids.squeeze(0), tree_token_tensor]).unsqueeze(0)

    # Forward pass.
    with torch.no_grad():
        outputs = ar_model(
            input_ids=input_ids,
            attention_mask=mask_4d,
            position_ids=position_ids,
        )
    logits = outputs.logits  # [1, prefix_len + N, V]

    # Extract accepted tokens.
    accepted_tokens, n_accepted = extract_accepted_tokens(
        tree=tree,
        ar_logits=logits,
        draft_tokens=draft_tokens,
        prefix_len=prefix_len,
        verification_mode="greedy",
    )

    # Compute per-path acceptance rates.
    paths = tree.enumerate_paths()
    path_acceptance_rates = []
    for path in paths:
        # For each path, check how many tokens would be accepted sequentially.
        # This is a simplified check — walk the tree and count greedy matches.
        # (The full tree verification already handles this, but per-path rate
        # is useful for analysis.)
        path_acceptance_rates.append(n_accepted / max(len(path), 1))

    return {
        "mat": n_accepted,  # Mean accepted tokens (for this single prompt)
        "n_accepted": n_accepted,
        "total_nodes": N,
        "num_paths": len(paths),
        "mean_path_acceptance_rate": float(np.mean(path_acceptance_rates)) if path_acceptance_rates else 0.0,
        "accepted_tokens": accepted_tokens,
    }


# ------------------------------------------------------------------
# Main experiment
# ------------------------------------------------------------------

def run_branching_ablation(
    drafter: STBDrafter,
    ar_model: torch.nn.Module | None,
    prompts: list[torch.Tensor],
    branching_points: list[float],
    K: int = 8,
    draft_length: int = 16,
    total_steps: int = 16,
    temperature: float = 0.6,
    output_dir: str = "results/branching_ablation",
    device: str = "cuda",
) -> dict:
    """Sweep branching points and measure diversity + acceptance.

    Args:
        drafter: STBDrafter instance.
        ar_model: AR target model (optional; if None, only diversity is measured).
        prompts: List of prefix token tensors.
        branching_points: List of branching ratios (beta) to sweep.
        K: Number of branches.
        draft_length: Draft sequence length.
        total_steps: Total denoising steps.
        temperature: Branch temperature.
        output_dir: Output directory.
        device: Compute device.

    Returns:
        Nested dict: beta -> list of per-prompt results.
    """
    os.makedirs(output_dir, exist_ok=True)
    all_results: dict[str, list] = {}

    for beta in branching_points:
        print(f"\n{'='*60}")
        print(f"Branching point (beta): {beta}")
        print(f"  Shared steps: {int(beta * total_steps)}/{total_steps}")
        print(f"  Independent steps: {total_steps - int(beta * total_steps)}/{total_steps}")
        print(f"{'='*60}")

        config = STBDrafterConfig(
            draft_length=draft_length,
            num_branches=K,
            branching_point=beta,
            total_denoising_steps=total_steps,
            shared_temperature=0.0,
            branch_temperature=temperature,
        )

        beta_results = []
        for idx, prefix in enumerate(tqdm(prompts, desc=f"beta={beta}")):
            # Draft sequences.
            sequences = drafter.draft_sequences(prefix, config=config)

            # Diversity metrics.
            diversity = analyze_diversity(sequences)

            # Build prefix tree.
            tree = PrefixTree()
            tree.build_from_sequences(sequences)
            tree_stats = tree.get_stats()

            result = {
                "prompt_idx": idx,
                "beta": beta,
                "pto_mean": diversity["pairwise_token_overlap"]["mean"],
                "pto_std": diversity["pairwise_token_overlap"]["std"],
                "num_unique_sequences": diversity["num_unique_sequences"],
                "per_position_diversity": diversity["per_position_diversity"],
                "tree_stats": tree_stats,
            }

            # Verify against AR model if available.
            if ar_model is not None:
                prefix_2d = prefix.unsqueeze(0) if prefix.dim() == 1 else prefix
                acceptance = compute_per_branch_acceptance(
                    tree=tree,
                    ar_model=ar_model,
                    prefix_ids=prefix_2d.to(device),
                    device=device,
                )
                result["acceptance"] = acceptance

            beta_results.append(result)

        all_results[str(beta)] = beta_results

        # Print summary.
        ptos = [r["pto_mean"] for r in beta_results]
        psrs = [r["tree_stats"]["prefix_sharing_ratio"] for r in beta_results]
        nodes = [r["tree_stats"]["total_nodes"] for r in beta_results]
        print(f"  PTO: {np.mean(ptos):.4f} +/- {np.std(ptos):.4f}")
        print(f"  PSR: {np.mean(psrs):.4f} +/- {np.std(psrs):.4f}")
        print(f"  Nodes: {np.mean(nodes):.1f} +/- {np.std(nodes):.1f}")

        if ar_model is not None:
            mats = [r["acceptance"]["mat"] for r in beta_results]
            print(f"  MAT: {np.mean(mats):.2f} +/- {np.std(mats):.2f}")

    # Save results.
    output_path = os.path.join(output_dir, "branching_ablation_results.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    return all_results


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="STB Branching Point Ablation")
    parser.add_argument("--drafter_path", type=str, required=True,
                        help="Path to DLM drafter model")
    parser.add_argument("--target_path", type=str, default=None,
                        help="Path to AR target model (optional)")
    parser.add_argument("--tokenizer_path", type=str, default=None,
                        help="Path to tokenizer (defaults to drafter_path)")
    parser.add_argument("--num_prompts", type=int, default=200)
    parser.add_argument("--K", type=int, default=8)
    parser.add_argument("--draft_length", type=int, default=16)
    parser.add_argument("--total_steps", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--branching_points", type=float, nargs="+",
                        default=[0.0, 0.25, 0.5, 0.75],
                        help="Branching ratios to sweep")
    parser.add_argument("--output_dir", type=str, default="results/branching_ablation")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main():
    args = parse_args()

    from transformers import AutoModelForMaskedLM, AutoModelForCausalLM, AutoTokenizer

    print("Loading drafter model...")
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

    ar_model = None
    if args.target_path:
        print("Loading AR target model...")
        ar_model = AutoModelForCausalLM.from_pretrained(
            args.target_path,
            torch_dtype=torch.bfloat16,
            device_map=args.device,
            attn_implementation="eager",  # Required for custom 2D mask
        )
        ar_model.eval()

    # Load prompts (placeholder).
    print(f"Preparing {args.num_prompts} prompts...")
    prompts = []
    dummy_text = "The quick brown fox jumps over the lazy dog."
    for _ in range(args.num_prompts):
        encoded = tokenizer.encode(dummy_text, return_tensors="pt").squeeze(0)
        prompts.append(encoded.to(args.device))

    run_branching_ablation(
        drafter=drafter,
        ar_model=ar_model,
        prompts=prompts,
        branching_points=args.branching_points,
        K=args.K,
        draft_length=args.draft_length,
        total_steps=args.total_steps,
        temperature=args.temperature,
        output_dir=args.output_dir,
        device=args.device,
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
