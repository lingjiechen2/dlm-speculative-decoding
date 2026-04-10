#!/usr/bin/env python3
"""Main DBC experiment: end-to-end speculative decoding with Draft-by-Committee.

Runs the full speculative decoding loop:
1. Generate N parallel DLM drafts (single batched pass).
2. Rank drafts with a configurable ranker.
3. Verify the best draft against the AR model (linear verification).
4. Accept tokens, update prefix, repeat.

Measures wall-clock speedup over vanilla AR decoding and compares with
single-trajectory DLM speculative decoding.

Usage:
    python run_dbc.py \
        --dlm_model Dream-org/Dream-v0-Base-7B \
        --ar_model Qwen/Qwen2.5-32B \
        --ranker majority_vote \
        --N 4 --K 16 --T 8 \
        --max_new_tokens 128 \
        --output results/dbc/run_dbc.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def vanilla_ar_generate(
    ar_model: torch.nn.Module,
    tokenizer,
    prefix_ids: torch.Tensor,
    max_new_tokens: int,
) -> tuple[torch.Tensor, float]:
    """Baseline: vanilla autoregressive generation.

    Returns:
        (generated_ids, wall_clock_time_seconds)
    """
    device = prefix_ids.device
    input_ids = prefix_ids.unsqueeze(0)  # [1, prefix_len]

    t_start = time.perf_counter()
    with torch.no_grad():
        outputs = ar_model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Greedy
        )
    t_elapsed = time.perf_counter() - t_start

    generated = outputs[0, prefix_ids.shape[0]:]
    return generated, t_elapsed


def dbc_speculative_decode(
    dbc_drafter,
    ar_model: torch.nn.Module,
    tokenizer,
    prefix_ids: torch.Tensor,
    max_new_tokens: int,
    K: int,
    N: int,
    T: int,
    temperature: float,
) -> dict:
    """Full DBC speculative decoding loop.

    Args:
        dbc_drafter: DBCDrafter instance.
        ar_model: AR target model.
        tokenizer: Tokenizer.
        prefix_ids: 1-D tensor of prompt token IDs.
        max_new_tokens: Maximum number of tokens to generate.
        K: Draft length per round.
        N: Number of parallel trajectories.
        T: Denoising steps.
        temperature: DLM sampling temperature.

    Returns:
        Dict with generated tokens, timing breakdown, and statistics.
    """
    device = prefix_ids.device
    current_prefix = prefix_ids.clone()
    generated_tokens = []

    total_draft_time = 0.0
    total_verify_time = 0.0
    total_rounds = 0
    mats_per_round = []

    t_start = time.perf_counter()

    while len(generated_tokens) < max_new_tokens:
        # --- Draft ---
        t_draft_start = time.perf_counter()
        dbc_output = dbc_drafter.draft(
            prefix_ids=current_prefix,
            draft_length=K,
            num_trajectories=N,
            denoising_steps=T,
            temperature=temperature,
        )
        t_draft = time.perf_counter() - t_draft_start
        total_draft_time += t_draft

        best_draft = dbc_output.best_draft  # [K]

        # --- Verify (linear: only the best draft) ---
        t_verify_start = time.perf_counter()
        candidate = torch.cat([current_prefix, best_draft], dim=0).unsqueeze(0)
        attention_mask = torch.ones_like(candidate)

        with torch.no_grad():
            outputs = ar_model(candidate, attention_mask=attention_mask)
        logits = outputs.logits  # [1, L, V]

        prefix_len = current_prefix.shape[0]
        # AR model predicts token at position i+1 from position i
        # Compare predictions at [prefix_len-1, ..., prefix_len+K-2] with draft [0, ..., K-1]
        ar_predictions = logits[0, prefix_len - 1: prefix_len + K, :].argmax(dim=-1)
        # ar_predictions[j] should match best_draft[j] for j in [0, K-1]
        # ar_predictions[K] is the bonus token if all K are accepted

        accepted = 0
        for j in range(K):
            if ar_predictions[j].item() == best_draft[j].item():
                accepted += 1
            else:
                break

        t_verify = time.perf_counter() - t_verify_start
        total_verify_time += t_verify

        # Accept tokens
        if accepted > 0:
            accepted_tokens = best_draft[:accepted]
            generated_tokens.extend(accepted_tokens.tolist())
            current_prefix = torch.cat([current_prefix, accepted_tokens], dim=0)

        # Always accept the bonus token (AR model's own prediction at the rejection point)
        if accepted < K:
            bonus_token = ar_predictions[accepted]
            generated_tokens.append(bonus_token.item())
            current_prefix = torch.cat(
                [current_prefix, bonus_token.unsqueeze(0)], dim=0
            )
        elif accepted == K:
            # All K accepted; add the bonus token after the last draft position
            bonus_token = ar_predictions[K]
            generated_tokens.append(bonus_token.item())
            current_prefix = torch.cat(
                [current_prefix, bonus_token.unsqueeze(0)], dim=0
            )

        mats_per_round.append(accepted)
        total_rounds += 1

        # Check for EOS
        if tokenizer.eos_token_id is not None and generated_tokens[-1] == tokenizer.eos_token_id:
            break

    t_total = time.perf_counter() - t_start

    generated_tensor = torch.tensor(
        generated_tokens[:max_new_tokens], dtype=torch.long, device=device
    )

    return {
        "generated_ids": generated_tensor,
        "num_generated": len(generated_tensor),
        "total_time_s": t_total,
        "draft_time_s": total_draft_time,
        "verify_time_s": total_verify_time,
        "num_rounds": total_rounds,
        "mats": mats_per_round,
        "mean_mat": float(np.mean(mats_per_round)) if mats_per_round else 0.0,
        "tokens_per_second": len(generated_tensor) / t_total if t_total > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DBC speculative decoding.")
    parser.add_argument("--dlm_model", type=str, default="Dream-org/Dream-v0-Base-7B")
    parser.add_argument("--ar_model", type=str, default="Qwen/Qwen2.5-32B")
    parser.add_argument(
        "--ranker", type=str, default="majority_vote",
        choices=["denoising_loss", "convergence", "entropy", "majority_vote", "oracle"],
    )
    parser.add_argument("--N", type=int, default=4, help="Number of trajectories.")
    parser.add_argument("--K", type=int, default=16, help="Draft length.")
    parser.add_argument("--T", type=int, default=8, help="Denoising steps.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=str, default="results/dbc/run_dbc.json")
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

    # --- Load DLM ---
    logger.info("Loading DLM: %s", args.dlm_model)
    dlm_wrapper = DLMDrafter(
        model_name=args.dlm_model,
        device=device,
        dtype="bfloat16",
        temperature=args.temperature,
    )

    # --- Load AR model ---
    logger.info("Loading AR: %s", args.ar_model)
    ar_model = AutoModelForCausalLM.from_pretrained(
        args.ar_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    ar_model.eval()

    # --- Build ranker ---
    if args.ranker == "denoising_loss":
        ranker = DenoisingLossRanker(
            dlm_model=dlm_wrapper.model, tokenizer=dlm_wrapper.tokenizer
        )
    elif args.ranker == "convergence":
        ranker = ConvergenceRanker(lookback_steps=3)
    elif args.ranker == "entropy":
        ranker = EntropyRanker()
    elif args.ranker == "majority_vote":
        ranker = MajorityVoteRanker()
    elif args.ranker == "oracle":
        ranker = OracleRanker(ar_model=ar_model, tokenizer=dlm_wrapper.tokenizer)
    else:
        raise ValueError(f"Unknown ranker: {args.ranker}")

    dbc_drafter = DBCDrafter(
        dlm_model=dlm_wrapper.model,
        tokenizer=dlm_wrapper.tokenizer,
        scheduler=dlm_wrapper.scheduler,
        ranker=ranker,
        device=device,
    )

    # --- Load prompts ---
    prompts = []
    prompt_texts = [
        "The theory of relativity states that ",
        "In computer science, a hash table is ",
        "The process of photosynthesis involves ",
        "Machine learning algorithms can be broadly categorized into ",
        "The first law of thermodynamics states that ",
    ]
    for i in range(args.num_prompts):
        text = prompt_texts[i % len(prompt_texts)]
        token_ids = dlm_wrapper.tokenizer.encode(text, return_tensors="pt").squeeze(0)
        prompts.append(token_ids.to(device))

    # --- Run DBC ---
    logger.info(
        "Running DBC: N=%d, K=%d, T=%d, ranker=%s, %d prompts",
        args.N, args.K, args.T, args.ranker, len(prompts),
    )
    dbc_results = []
    for i, prefix_ids in enumerate(prompts):
        if (i + 1) % 10 == 0:
            logger.info("DBC prompt %d/%d", i + 1, len(prompts))
        result = dbc_speculative_decode(
            dbc_drafter=dbc_drafter,
            ar_model=ar_model,
            tokenizer=dlm_wrapper.tokenizer,
            prefix_ids=prefix_ids,
            max_new_tokens=args.max_new_tokens,
            K=args.K,
            N=args.N,
            T=args.T,
            temperature=args.temperature,
        )
        dbc_results.append({
            "num_generated": result["num_generated"],
            "total_time_s": result["total_time_s"],
            "draft_time_s": result["draft_time_s"],
            "verify_time_s": result["verify_time_s"],
            "num_rounds": result["num_rounds"],
            "mean_mat": result["mean_mat"],
            "tokens_per_second": result["tokens_per_second"],
        })

    # --- Run vanilla AR baseline ---
    logger.info("Running vanilla AR baseline...")
    ar_results = []
    for i, prefix_ids in enumerate(prompts):
        if (i + 1) % 10 == 0:
            logger.info("AR prompt %d/%d", i + 1, len(prompts))
        generated, t_elapsed = vanilla_ar_generate(
            ar_model=ar_model,
            tokenizer=dlm_wrapper.tokenizer,
            prefix_ids=prefix_ids,
            max_new_tokens=args.max_new_tokens,
        )
        ar_results.append({
            "num_generated": generated.shape[0],
            "total_time_s": t_elapsed,
            "tokens_per_second": generated.shape[0] / t_elapsed if t_elapsed > 0 else 0.0,
        })

    # --- Aggregate ---
    dbc_tps = [r["tokens_per_second"] for r in dbc_results]
    ar_tps = [r["tokens_per_second"] for r in ar_results]
    dbc_mats = [r["mean_mat"] for r in dbc_results]

    mean_speedup = np.mean(dbc_tps) / np.mean(ar_tps) if np.mean(ar_tps) > 0 else 0.0

    output = {
        "config": {
            "dlm_model": args.dlm_model,
            "ar_model": args.ar_model,
            "ranker": args.ranker,
            "N": args.N,
            "K": args.K,
            "T": args.T,
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "num_prompts": args.num_prompts,
        },
        "dbc": {
            "mean_tps": float(np.mean(dbc_tps)),
            "std_tps": float(np.std(dbc_tps)),
            "mean_mat": float(np.mean(dbc_mats)),
            "mean_draft_time_s": float(np.mean([r["draft_time_s"] for r in dbc_results])),
            "mean_verify_time_s": float(np.mean([r["verify_time_s"] for r in dbc_results])),
            "mean_rounds": float(np.mean([r["num_rounds"] for r in dbc_results])),
        },
        "vanilla_ar": {
            "mean_tps": float(np.mean(ar_tps)),
            "std_tps": float(np.std(ar_tps)),
        },
        "speedup": float(mean_speedup),
    }

    # --- Save ---
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info("Results saved to %s", out_path)

    # --- Print ---
    print("\n" + "=" * 60)
    print(f"DBC Speculative Decoding  (N={args.N}, K={args.K}, T={args.T})")
    print(f"Ranker: {args.ranker}")
    print("=" * 60)
    print(f"DBC throughput:     {output['dbc']['mean_tps']:.1f} tokens/s")
    print(f"Vanilla AR:         {output['vanilla_ar']['mean_tps']:.1f} tokens/s")
    print(f"Speedup:            {output['speedup']:.2f}x")
    print(f"Mean MAT:           {output['dbc']['mean_mat']:.2f}")
    print(f"Mean rounds:        {output['dbc']['mean_rounds']:.1f}")
    print(f"Draft time:         {output['dbc']['mean_draft_time_s']*1000:.1f} ms/round")
    print(f"Verify time:        {output['dbc']['mean_verify_time_s']*1000:.1f} ms/round")


if __name__ == "__main__":
    main()
