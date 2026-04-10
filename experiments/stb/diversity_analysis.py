"""Experiment 1: Diversity Analysis of Parallel Denoising Trajectories.

Run K trajectories from a shared intermediate state and measure:
  - Pairwise Token Overlap (PTO)
  - Number of unique sequences
  - Per-position diversity (unique tokens at each position across K trajectories)
  - Prefix length distribution (longest common prefix between each pair)

This validates RQ1: do K independent denoising trajectories produce meaningfully
diverse token sequences?
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tree.stb_drafter import STBDrafter, STBDrafterConfig
from src.tree.prefix_tree import PrefixTree


# ------------------------------------------------------------------
# Diversity metrics
# ------------------------------------------------------------------

def pairwise_token_overlap(sequences: torch.Tensor) -> dict:
    """Compute pairwise position-wise agreement rate across K sequences.

    Args:
        sequences: [K, L] tensor of token IDs.

    Returns:
        Dictionary with mean, std, min, max PTO and full pairwise matrix.
    """
    K, L = sequences.shape
    overlaps = []
    pairwise_matrix = torch.zeros(K, K)

    for i in range(K):
        for j in range(i + 1, K):
            agreement = (sequences[i] == sequences[j]).float().mean().item()
            overlaps.append(agreement)
            pairwise_matrix[i, j] = agreement
            pairwise_matrix[j, i] = agreement

    # Fill diagonal with 1.0
    for i in range(K):
        pairwise_matrix[i, i] = 1.0

    return {
        "mean": float(np.mean(overlaps)) if overlaps else 1.0,
        "std": float(np.std(overlaps)) if overlaps else 0.0,
        "min": float(np.min(overlaps)) if overlaps else 1.0,
        "max": float(np.max(overlaps)) if overlaps else 1.0,
        "pairwise_matrix": pairwise_matrix.tolist(),
    }


def count_unique_sequences(sequences: torch.Tensor) -> int:
    """Count number of distinct sequences among K trajectories."""
    K, L = sequences.shape
    unique_set = set()
    for i in range(K):
        unique_set.add(tuple(sequences[i].tolist()))
    return len(unique_set)


def per_position_diversity(sequences: torch.Tensor) -> list[int]:
    """At each position p, count how many unique tokens appear across K trajectories.

    Returns:
        List of length L with unique token count at each position.
    """
    K, L = sequences.shape
    diversity = []
    for pos in range(L):
        unique_tokens = len(set(sequences[:, pos].tolist()))
        diversity.append(unique_tokens)
    return diversity


def prefix_length_distribution(sequences: torch.Tensor) -> dict:
    """For each pair of trajectories, compute length of longest common prefix.

    Returns:
        Dictionary with mean, std, and histogram of prefix lengths.
    """
    K, L = sequences.shape
    prefix_lengths = []

    for i in range(K):
        for j in range(i + 1, K):
            # Find first disagreement position
            match = (sequences[i] == sequences[j])
            if match.all():
                prefix_lengths.append(L)
            else:
                first_diff = (~match).nonzero(as_tuple=True)[0][0].item()
                prefix_lengths.append(first_diff)

    return {
        "mean": float(np.mean(prefix_lengths)) if prefix_lengths else 0.0,
        "std": float(np.std(prefix_lengths)) if prefix_lengths else 0.0,
        "min": int(np.min(prefix_lengths)) if prefix_lengths else 0,
        "max": int(np.max(prefix_lengths)) if prefix_lengths else 0,
        "histogram": prefix_lengths,
    }


def analyze_diversity(sequences: torch.Tensor) -> dict:
    """Run all diversity analyses on K sequences.

    Args:
        sequences: [K, L] token IDs.

    Returns:
        Dictionary with all diversity metrics.
    """
    K, L = sequences.shape
    return {
        "K": K,
        "L": L,
        "pairwise_token_overlap": pairwise_token_overlap(sequences),
        "num_unique_sequences": count_unique_sequences(sequences),
        "per_position_diversity": per_position_diversity(sequences),
        "prefix_length_distribution": prefix_length_distribution(sequences),
    }


# ------------------------------------------------------------------
# Prefix tree statistics from sequences
# ------------------------------------------------------------------

def prefix_tree_stats(sequences: torch.Tensor) -> dict:
    """Build a prefix tree from sequences and return statistics."""
    tree = PrefixTree()
    tree.build_from_sequences(sequences)
    return tree.get_stats()


# ------------------------------------------------------------------
# Main experiment loop
# ------------------------------------------------------------------

def run_diversity_experiment(
    drafter: STBDrafter,
    prompts: list[torch.Tensor],
    temperatures: list[float],
    K: int = 16,
    draft_length: int = 16,
    total_steps: int = 16,
    branching_point: float = 0.0,
    output_dir: str = "results/diversity",
) -> dict:
    """Run the full diversity analysis across temperatures.

    Args:
        drafter: STBDrafter instance.
        prompts: List of prefix token tensors.
        temperatures: List of temperatures to evaluate.
        K: Number of parallel trajectories.
        draft_length: Length of draft sequences.
        total_steps: Total denoising steps.
        branching_point: Fraction of shared steps (0.0 = fully independent).
        output_dir: Directory to save results.

    Returns:
        Nested dict: temperature -> prompt_idx -> metrics.
    """
    os.makedirs(output_dir, exist_ok=True)
    all_results: dict[str, list] = {}

    for temp in temperatures:
        print(f"\n{'='*60}")
        print(f"Temperature: {temp}")
        print(f"{'='*60}")

        temp_results = []
        config = STBDrafterConfig(
            draft_length=draft_length,
            num_branches=K,
            branching_point=branching_point,
            total_denoising_steps=total_steps,
            shared_temperature=0.0,  # Shared phase is deterministic
            branch_temperature=temp,
        )

        for idx, prefix in enumerate(tqdm(prompts, desc=f"temp={temp}")):
            sequences = drafter.draft_sequences(prefix, config=config)
            metrics = analyze_diversity(sequences)
            metrics["tree_stats"] = prefix_tree_stats(sequences)
            metrics["prompt_idx"] = idx
            metrics["temperature"] = temp
            temp_results.append(metrics)

        all_results[str(temp)] = temp_results

        # Print summary for this temperature.
        ptos = [r["pairwise_token_overlap"]["mean"] for r in temp_results]
        unique_counts = [r["num_unique_sequences"] for r in temp_results]
        psrs = [r["tree_stats"]["prefix_sharing_ratio"] for r in temp_results]

        print(f"  PTO mean: {np.mean(ptos):.4f} +/- {np.std(ptos):.4f}")
        print(f"  Unique seqs: {np.mean(unique_counts):.1f} / {K}")
        print(f"  PSR mean: {np.mean(psrs):.4f}")

    # Save results.
    output_path = os.path.join(output_dir, "diversity_results.json")
    # Convert to JSON-serializable format (exclude pairwise_matrix for space).
    save_results = {}
    for temp_key, temp_data in all_results.items():
        save_results[temp_key] = []
        for entry in temp_data:
            entry_copy = {k: v for k, v in entry.items() if k != "pairwise_token_overlap"}
            entry_copy["pto_mean"] = entry["pairwise_token_overlap"]["mean"]
            entry_copy["pto_std"] = entry["pairwise_token_overlap"]["std"]
            save_results[temp_key].append(entry_copy)

    with open(output_path, "w") as f:
        json.dump(save_results, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")

    return all_results


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="STB Diversity Analysis")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to DLM model (e.g., Dream-7B)")
    parser.add_argument("--tokenizer_path", type=str, default=None,
                        help="Path to tokenizer (defaults to model_path)")
    parser.add_argument("--dataset", type=str, default="spec-bench",
                        choices=["spec-bench", "mt-bench", "humaneval"],
                        help="Benchmark dataset to use for prompts")
    parser.add_argument("--num_prompts", type=int, default=200,
                        help="Number of prompts to evaluate")
    parser.add_argument("--K", type=int, default=16,
                        help="Number of parallel trajectories")
    parser.add_argument("--draft_length", type=int, default=16,
                        help="Draft sequence length")
    parser.add_argument("--total_steps", type=int, default=16,
                        help="Total denoising steps")
    parser.add_argument("--branching_point", type=float, default=0.0,
                        help="Fraction of shared steps (0.0 = fully independent)")
    parser.add_argument("--temperatures", type=float, nargs="+",
                        default=[0.0, 0.3, 0.6, 0.9, 1.0],
                        help="Temperatures to evaluate")
    parser.add_argument("--output_dir", type=str, default="results/diversity",
                        help="Output directory")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run on")
    return parser.parse_args()


def main():
    args = parse_args()

    # Lazy imports for model loading (heavy dependencies).
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    print("Loading model and tokenizer...")
    tokenizer_path = args.tokenizer_path or args.model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = AutoModelForMaskedLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
        attn_implementation="eager",
    )
    model.eval()

    drafter = STBDrafter(dlm_model=model, tokenizer=tokenizer)

    # Load prompts (placeholder — real implementation would load from dataset).
    print(f"Preparing {args.num_prompts} prompts from {args.dataset}...")
    # For now, create dummy prompts. Replace with actual dataset loading.
    prompts = []
    dummy_text = "The quick brown fox jumps over the lazy dog."
    for _ in range(args.num_prompts):
        encoded = tokenizer.encode(dummy_text, return_tensors="pt").squeeze(0)
        prompts.append(encoded.to(args.device))

    results = run_diversity_experiment(
        drafter=drafter,
        prompts=prompts,
        temperatures=args.temperatures,
        K=args.K,
        draft_length=args.draft_length,
        total_steps=args.total_steps,
        branching_point=args.branching_point,
        output_dir=args.output_dir,
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
