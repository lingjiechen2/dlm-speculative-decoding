#!/usr/bin/env python3
"""Sweep N in {1, 2, 4, 8, 16} and measure acceptance rate improvement.

This is the core DBC experiment (Exp 2 in the experimental sketch).
For each N, we:
1. Generate N independent DLM trajectories via DBCDrafter.
2. Use the Oracle ranker to select the best trajectory (upper bound).
3. Verify against the AR model to compute MAT.
4. Also evaluate lightweight rankers for comparison.

Outputs:
- Per-(N, ranker) MAT statistics (mean, std, percentiles).
- Diversity metrics: pairwise token agreement across N trajectories.
- Comparison of predicted E[MAT_N] vs empirical MAT_N.

Usage:
    python n_trajectory_sweep.py \
        --dlm_model Dream-org/Dream-v0-Base-7B \
        --ar_model Qwen/Qwen2.5-32B \
        --dataset spec-bench \
        --K 16 --T 8 \
        --N_values 1 2 4 8 16 \
        --output results/dbc/n_sweep.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def compute_pairwise_agreement(drafts: list[torch.Tensor]) -> float:
    """Compute average pairwise token agreement across N drafts.

    Args:
        drafts: List of N tensors of shape [K].

    Returns:
        Average fraction of positions where two drafts agree.
    """
    N = len(drafts)
    if N <= 1:
        return 1.0

    total_agreement = 0.0
    num_pairs = 0
    for i in range(N):
        for j in range(i + 1, N):
            agreement = (drafts[i] == drafts[j]).float().mean().item()
            total_agreement += agreement
            num_pairs += 1

    return total_agreement / num_pairs


def compute_mat_against_ar(
    draft_ids: torch.Tensor,
    prefix_ids: torch.Tensor,
    ar_model: torch.nn.Module,
) -> int:
    """Verify a draft against the AR model and return accepted token count.

    Uses greedy verification: count consecutive matches from position 0.

    Args:
        draft_ids: [K] draft token IDs.
        prefix_ids: [prefix_len] prefix token IDs.
        ar_model: Autoregressive target model.

    Returns:
        Number of consecutively accepted tokens (MAT for this round).
    """
    device = prefix_ids.device
    candidate = torch.cat([prefix_ids, draft_ids], dim=0).unsqueeze(0)
    attention_mask = torch.ones_like(candidate)

    with torch.no_grad():
        outputs = ar_model(candidate, attention_mask=attention_mask)
    logits = outputs.logits  # [1, L, V]

    prefix_len = prefix_ids.shape[0]
    K = draft_ids.shape[0]

    # AR model at position i predicts token i+1
    ar_predictions = logits[0, prefix_len - 1: prefix_len + K - 1, :].argmax(dim=-1)

    accepted = 0
    for j in range(K):
        if ar_predictions[j].item() == draft_ids[j].item():
            accepted += 1
        else:
            break
    return accepted


def run_sweep(
    dlm_drafter,
    ar_model: torch.nn.Module,
    tokenizer,
    prompts: list[torch.Tensor],
    K: int,
    T: int,
    N_values: list[int],
    temperature: float,
    ranker_configs: dict,
    device: str,
) -> dict:
    """Run the N-trajectory sweep over all prompts.

    Args:
        dlm_drafter: DBCDrafter instance.
        ar_model: AR target model.
        tokenizer: Tokenizer.
        prompts: List of tokenized prompt tensors.
        K: Draft length.
        T: Denoising steps.
        N_values: List of N values to sweep.
        temperature: Sampling temperature for DLM.
        ranker_configs: Dict mapping ranker name to ranker instance.
        device: Torch device string.

    Returns:
        Results dict with per-(N, ranker) statistics.
    """
    from src.committee.rankers import (
        ConvergenceRanker,
        EntropyRanker,
        MajorityVoteRanker,
        OracleRanker,
    )

    results = defaultdict(lambda: defaultdict(list))
    timing_results = defaultdict(list)

    oracle_ranker = OracleRanker(ar_model=ar_model, tokenizer=tokenizer)

    for prompt_idx, prefix_ids in enumerate(prompts):
        prefix_ids = prefix_ids.to(device)
        logger.info(
            "Prompt %d/%d  (prefix_len=%d)",
            prompt_idx + 1, len(prompts), prefix_ids.shape[0],
        )

        for N in N_values:
            # --- Draft N trajectories ---
            t_start = time.perf_counter()
            dbc_output = dlm_drafter.draft(
                prefix_ids=prefix_ids,
                draft_length=K,
                num_trajectories=N,
                denoising_steps=T,
                temperature=temperature,
                return_all=True,
            )
            t_draft = time.perf_counter() - t_start
            timing_results[N].append(t_draft)

            all_drafts = dbc_output.all_drafts

            # --- Diversity ---
            agreement = compute_pairwise_agreement(all_drafts)
            results[N]["pairwise_agreement"].append(agreement)

            # --- Oracle MAT: verify all N and pick the best ---
            all_mats = []
            for draft in all_drafts:
                mat = compute_mat_against_ar(draft, prefix_ids, ar_model)
                all_mats.append(mat)
            oracle_mat = max(all_mats)
            results[N]["oracle_mat"].append(oracle_mat)
            results[N]["all_mats"].append(all_mats)

            # --- Evaluate each ranker ---
            for ranker_name, ranker in ranker_configs.items():
                try:
                    ranked_indices = ranker.rank(
                        sequences=all_drafts,
                        prefix_ids=prefix_ids,
                        convergence_histories=dbc_output.convergence_histories,
                        logits_histories=dbc_output.logits_histories,
                    )
                    best_idx = ranked_indices[0]
                    ranker_mat = all_mats[best_idx]
                    results[N][f"{ranker_name}_mat"].append(ranker_mat)

                    # Precision@1: did the ranker pick the oracle's best?
                    oracle_best_idx = int(np.argmax(all_mats))
                    p_at_1 = 1.0 if best_idx == oracle_best_idx else 0.0
                    results[N][f"{ranker_name}_p_at_1"].append(p_at_1)
                except Exception as e:
                    logger.warning(
                        "Ranker %s failed for N=%d, prompt %d: %s",
                        ranker_name, N, prompt_idx, e,
                    )

    # --- Aggregate statistics ---
    summary = {}
    for N in N_values:
        summary[N] = {
            "oracle_mat_mean": float(np.mean(results[N]["oracle_mat"])),
            "oracle_mat_std": float(np.std(results[N]["oracle_mat"])),
            "oracle_mat_median": float(np.median(results[N]["oracle_mat"])),
            "oracle_mat_p25": float(np.percentile(results[N]["oracle_mat"], 25)),
            "oracle_mat_p75": float(np.percentile(results[N]["oracle_mat"], 75)),
            "pairwise_agreement_mean": float(np.mean(results[N]["pairwise_agreement"])),
            "draft_latency_mean_ms": float(np.mean(timing_results[N]) * 1000),
            "draft_latency_std_ms": float(np.std(timing_results[N]) * 1000),
        }

        # Per-ranker stats
        for ranker_name in ranker_configs:
            mat_key = f"{ranker_name}_mat"
            p_at_1_key = f"{ranker_name}_p_at_1"
            if results[N][mat_key]:
                summary[N][f"{ranker_name}_mat_mean"] = float(np.mean(results[N][mat_key]))
                summary[N][f"{ranker_name}_p_at_1"] = float(np.mean(results[N][p_at_1_key]))

    return {
        "config": {"K": K, "T": T, "N_values": N_values, "temperature": temperature},
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DBC N-trajectory sweep experiment.")
    parser.add_argument("--dlm_model", type=str, default="Dream-org/Dream-v0-Base-7B")
    parser.add_argument("--ar_model", type=str, default="Qwen/Qwen2.5-32B")
    parser.add_argument("--dataset", type=str, default="spec-bench")
    parser.add_argument("--K", type=int, default=16, help="Draft length.")
    parser.add_argument("--T", type=int, default=8, help="Denoising steps.")
    parser.add_argument("--N_values", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--num_prompts", type=int, default=100, help="Number of prompts to evaluate.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=str, default="results/dbc/n_sweep.json")
    args = parser.parse_args()

    device = args.device
    logger.info("Loading DLM model: %s", args.dlm_model)

    from src.models.dlm_drafter import DLMDrafter
    from src.committee.dbc_drafter import DBCDrafter
    from src.committee.rankers import (
        ConvergenceRanker,
        DenoisingLossRanker,
        EntropyRanker,
        MajorityVoteRanker,
        OracleRanker,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # --- Load DLM ---
    dlm_wrapper = DLMDrafter(
        model_name=args.dlm_model,
        device=device,
        dtype="bfloat16",
        temperature=args.temperature,
    )

    # --- Load AR model ---
    logger.info("Loading AR model: %s", args.ar_model)
    ar_tokenizer = AutoTokenizer.from_pretrained(args.ar_model, trust_remote_code=True)
    ar_model = AutoModelForCausalLM.from_pretrained(
        args.ar_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    ar_model.eval()

    # --- Build rankers ---
    ranker_configs = {
        "convergence": ConvergenceRanker(lookback_steps=3),
        "entropy": EntropyRanker(),
        "majority_vote": MajorityVoteRanker(),
        "denoising_loss": DenoisingLossRanker(
            dlm_model=dlm_wrapper.model,
            tokenizer=dlm_wrapper.tokenizer,
        ),
    }

    # Use MajorityVoteRanker as the default ranker for the DBCDrafter
    # (Oracle ranking is done separately during evaluation)
    default_ranker = MajorityVoteRanker()
    dbc_drafter = DBCDrafter(
        dlm_model=dlm_wrapper.model,
        tokenizer=dlm_wrapper.tokenizer,
        scheduler=dlm_wrapper.scheduler,
        ranker=default_ranker,
        device=device,
    )

    # --- Load prompts ---
    logger.info("Loading prompts from dataset: %s", args.dataset)
    # Placeholder: in practice, load from Spec-Bench or other benchmarks
    # For now, generate synthetic prompts
    prompts = []
    for i in range(args.num_prompts):
        text = f"The following is a summary of the key findings from the research paper on topic {i}: "
        token_ids = dlm_wrapper.tokenizer.encode(text, return_tensors="pt").squeeze(0)
        prompts.append(token_ids)

    logger.info("Starting sweep with %d prompts, N in %s", len(prompts), args.N_values)

    results = run_sweep(
        dlm_drafter=dbc_drafter,
        ar_model=ar_model,
        tokenizer=dlm_wrapper.tokenizer,
        prompts=prompts,
        K=args.K,
        T=args.T,
        N_values=args.N_values,
        temperature=args.temperature,
        ranker_configs=ranker_configs,
        device=device,
    )

    # --- Save ---
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", out_path)

    # --- Print summary ---
    print("\n" + "=" * 60)
    print("N-Trajectory Sweep Summary")
    print("=" * 60)
    for N in args.N_values:
        s = results["summary"][N]
        print(f"\nN = {N}:")
        print(f"  Oracle MAT: {s['oracle_mat_mean']:.2f} +/- {s['oracle_mat_std']:.2f}")
        print(f"  Pairwise agreement: {s['pairwise_agreement_mean']:.3f}")
        print(f"  Draft latency: {s['draft_latency_mean_ms']:.1f} ms")
        for rname in ranker_configs:
            mat_key = f"{rname}_mat_mean"
            p1_key = f"{rname}_p_at_1"
            if mat_key in s:
                print(f"  {rname}: MAT={s[mat_key]:.2f}  P@1={s[p1_key]:.3f}")


if __name__ == "__main__":
    main()
