#!/usr/bin/env python3
"""Compare 5 DBC ranker strategies across prompts and domains.

Evaluates each ranker's ability to approximate oracle selection:
- Spearman rho between ranker score and oracle MAT
- Precision@1: fraction of prompts where ranker picks the oracle's best
- Ranker efficiency: MAT_ranker / MAT_oracle
- Computation cost (ms per N trajectories)

Rankers evaluated:
1. DenoisingLossRanker -- DLM reconstruction score (1 batched forward pass)
2. ConvergenceRanker   -- trajectory stability in late steps (free)
3. EntropyRanker       -- per-token entropy from final-step logits (free)
4. MajorityVoteRanker  -- agreement with positional consensus (free)
5. OracleRanker        -- AR model verification (upper bound, N forward passes)

Usage:
    python ranker_comparison.py \
        --dlm_model Dream-org/Dream-v0-Base-7B \
        --ar_model Qwen/Qwen2.5-32B \
        --N 8 --K 16 --T 8 \
        --num_prompts 200 \
        --output results/dbc/ranker_comparison.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def spearman_rho(x: list[float], y: list[float]) -> float:
    """Compute Spearman rank correlation between two lists."""
    from scipy.stats import spearmanr
    if len(x) < 2:
        return 0.0
    rho, _ = spearmanr(x, y)
    return float(rho) if not np.isnan(rho) else 0.0


def compute_mat_all_drafts(
    drafts: list[torch.Tensor],
    prefix_ids: torch.Tensor,
    ar_model: torch.nn.Module,
) -> list[int]:
    """Compute MAT for every draft in the list against the AR model."""
    device = prefix_ids.device
    prefix_len = prefix_ids.shape[0]
    mats = []

    for draft in drafts:
        candidate = torch.cat([prefix_ids, draft], dim=0).unsqueeze(0)
        attention_mask = torch.ones_like(candidate)

        with torch.no_grad():
            outputs = ar_model(candidate, attention_mask=attention_mask)
        logits = outputs.logits
        K = draft.shape[0]
        ar_preds = logits[0, prefix_len - 1: prefix_len + K - 1, :].argmax(dim=-1)

        accepted = 0
        for j in range(K):
            if ar_preds[j].item() == draft[j].item():
                accepted += 1
            else:
                break
        mats.append(accepted)

    return mats


def evaluate_ranker(
    ranker,
    ranker_name: str,
    all_drafts: list[torch.Tensor],
    prefix_ids: torch.Tensor,
    oracle_mats: list[int],
    convergence_histories=None,
    logits_histories=None,
) -> dict:
    """Evaluate a single ranker on one prompt's set of drafts.

    Returns dict with: ranked_indices, ranker_mat, p_at_1, timing_ms.
    """
    t_start = time.perf_counter()
    try:
        ranked_indices = ranker.rank(
            sequences=all_drafts,
            prefix_ids=prefix_ids,
            convergence_histories=convergence_histories,
            logits_histories=logits_histories,
        )
    except Exception as e:
        logger.warning("Ranker %s failed: %s", ranker_name, e)
        return {
            "ranked_indices": list(range(len(all_drafts))),
            "ranker_mat": oracle_mats[0] if oracle_mats else 0,
            "p_at_1": 0.0,
            "timing_ms": 0.0,
        }
    t_rank = (time.perf_counter() - t_start) * 1000.0

    best_idx = ranked_indices[0]
    ranker_mat = oracle_mats[best_idx]

    oracle_best_idx = int(np.argmax(oracle_mats))
    p_at_1 = 1.0 if best_idx == oracle_best_idx else 0.0

    return {
        "ranked_indices": ranked_indices,
        "ranker_mat": ranker_mat,
        "p_at_1": p_at_1,
        "timing_ms": t_rank,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DBC ranker comparison experiment.")
    parser.add_argument("--dlm_model", type=str, default="Dream-org/Dream-v0-Base-7B")
    parser.add_argument("--ar_model", type=str, default="Qwen/Qwen2.5-32B")
    parser.add_argument("--N", type=int, default=8, help="Number of trajectories.")
    parser.add_argument("--K", type=int, default=16, help="Draft length.")
    parser.add_argument("--T", type=int, default=8, help="Denoising steps.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--num_prompts", type=int, default=200)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=str, default="results/dbc/ranker_comparison.json")
    args = parser.parse_args()

    device = args.device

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

    # --- Load models ---
    logger.info("Loading DLM: %s", args.dlm_model)
    dlm_wrapper = DLMDrafter(
        model_name=args.dlm_model,
        device=device,
        dtype="bfloat16",
        temperature=args.temperature,
    )

    logger.info("Loading AR: %s", args.ar_model)
    ar_model = AutoModelForCausalLM.from_pretrained(
        args.ar_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    ar_model.eval()

    # --- Build rankers ---
    rankers = {
        "denoising_loss": DenoisingLossRanker(
            dlm_model=dlm_wrapper.model,
            tokenizer=dlm_wrapper.tokenizer,
        ),
        "convergence": ConvergenceRanker(lookback_steps=3),
        "entropy": EntropyRanker(),
        "majority_vote": MajorityVoteRanker(),
        "oracle": OracleRanker(ar_model=ar_model, tokenizer=dlm_wrapper.tokenizer),
    }

    # Use a simple ranker for the DBCDrafter (ranking is done externally here)
    dbc_drafter = DBCDrafter(
        dlm_model=dlm_wrapper.model,
        tokenizer=dlm_wrapper.tokenizer,
        scheduler=dlm_wrapper.scheduler,
        ranker=MajorityVoteRanker(),
        device=device,
    )

    # --- Load prompts ---
    prompts = []
    for i in range(args.num_prompts):
        text = f"Explain the concept of {['machine learning', 'quantum computing', 'neural networks', 'optimization', 'distributed systems'][i % 5]} in simple terms: "
        token_ids = dlm_wrapper.tokenizer.encode(text, return_tensors="pt").squeeze(0)
        prompts.append(token_ids)

    # --- Run comparison ---
    per_ranker_results = defaultdict(lambda: defaultdict(list))

    for prompt_idx, prefix_ids in enumerate(prompts):
        prefix_ids = prefix_ids.to(device)
        if (prompt_idx + 1) % 20 == 0:
            logger.info("Prompt %d/%d", prompt_idx + 1, len(prompts))

        # Generate N trajectories
        dbc_output = dbc_drafter.draft(
            prefix_ids=prefix_ids,
            draft_length=args.K,
            num_trajectories=args.N,
            denoising_steps=args.T,
            temperature=args.temperature,
            return_all=True,
        )

        all_drafts = dbc_output.all_drafts

        # Oracle MATs for all drafts
        oracle_mats = compute_mat_all_drafts(all_drafts, prefix_ids, ar_model)

        # Evaluate each ranker
        for rname, ranker in rankers.items():
            result = evaluate_ranker(
                ranker=ranker,
                ranker_name=rname,
                all_drafts=all_drafts,
                prefix_ids=prefix_ids,
                oracle_mats=oracle_mats,
                convergence_histories=dbc_output.convergence_histories,
                logits_histories=dbc_output.logits_histories,
            )
            per_ranker_results[rname]["mat"].append(result["ranker_mat"])
            per_ranker_results[rname]["p_at_1"].append(result["p_at_1"])
            per_ranker_results[rname]["timing_ms"].append(result["timing_ms"])

            # For Spearman rho: store the ranker's ordering vs oracle MATs
            ranked_mats = [oracle_mats[idx] for idx in result["ranked_indices"]]
            rho = spearman_rho(
                list(range(len(ranked_mats))),
                [-m for m in ranked_mats],  # negate because rank 0 = best
            )
            per_ranker_results[rname]["spearman_rho"].append(rho)

        # Also store the oracle MAT as the ceiling
        per_ranker_results["oracle_ceiling"]["mat"].append(max(oracle_mats))

    # --- Aggregate ---
    summary = {}
    for rname in rankers:
        summary[rname] = {
            "mat_mean": float(np.mean(per_ranker_results[rname]["mat"])),
            "mat_std": float(np.std(per_ranker_results[rname]["mat"])),
            "p_at_1": float(np.mean(per_ranker_results[rname]["p_at_1"])),
            "spearman_rho_mean": float(np.mean(per_ranker_results[rname]["spearman_rho"])),
            "timing_ms_mean": float(np.mean(per_ranker_results[rname]["timing_ms"])),
        }

    oracle_ceiling_mat = float(np.mean(per_ranker_results["oracle_ceiling"]["mat"]))
    for rname in summary:
        summary[rname]["efficiency"] = (
            summary[rname]["mat_mean"] / oracle_ceiling_mat
            if oracle_ceiling_mat > 0 else 0.0
        )

    output = {
        "config": {
            "N": args.N,
            "K": args.K,
            "T": args.T,
            "temperature": args.temperature,
            "num_prompts": args.num_prompts,
        },
        "oracle_ceiling_mat": oracle_ceiling_mat,
        "summary": summary,
    }

    # --- Save ---
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info("Results saved to %s", out_path)

    # --- Print ---
    print("\n" + "=" * 70)
    print(f"Ranker Comparison  (N={args.N}, K={args.K}, T={args.T})")
    print(f"Oracle ceiling MAT: {oracle_ceiling_mat:.2f}")
    print("=" * 70)
    print(f"{'Ranker':<20} {'MAT':>6} {'P@1':>6} {'rho':>6} {'Eff.':>6} {'Time(ms)':>9}")
    print("-" * 70)
    for rname in ["denoising_loss", "convergence", "entropy", "majority_vote", "oracle"]:
        s = summary[rname]
        print(
            f"{rname:<20} {s['mat_mean']:>6.2f} {s['p_at_1']:>6.3f} "
            f"{s['spearman_rho_mean']:>6.3f} {s['efficiency']:>6.3f} "
            f"{s['timing_ms_mean']:>9.2f}"
        )


if __name__ == "__main__":
    main()
