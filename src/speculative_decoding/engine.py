"""
Speculative Decoding Engine: Core draft -> verify -> accept/reject loop.

This is the shared engine used by all five research ideas. It supports
configurable draft_length (L) and denoising_steps (D) at runtime, and
returns detailed per-round metrics for analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from src.models.dlm_drafter import DLMDrafter, DraftOutput
from src.models.ar_verifier import ARVerifier, VerificationOutput
from src.utils.timing import CUDATimer


@dataclass
class RoundMetrics:
    """Metrics from a single draft-verify round."""

    round_idx: int
    draft_length: int            # L used this round
    denoising_steps: int         # D used this round
    num_accepted: int            # Number of draft tokens accepted
    total_drafted: int           # Total tokens drafted (= draft_length)
    acceptance_rate: float       # num_accepted / total_drafted
    draft_time_ms: float         # GPU time for drafting (ms)
    verify_time_ms: float        # GPU time for verification (ms)
    round_time_ms: float         # Total GPU time for this round (ms)
    tokens_generated: int        # Tokens added this round (accepted + bonus)
    has_bonus_token: bool        # Whether a bonus token was generated


@dataclass
class GenerationOutput:
    """Output from the full speculative decoding generation."""

    sequences: torch.Tensor           # Generated token IDs (including prefix)
    num_generated_tokens: int         # Total new tokens generated
    round_metrics: list[RoundMetrics] # Per-round detailed metrics
    total_time_ms: float              # Total GPU time (ms)
    total_rounds: int                 # Number of draft-verify rounds
    mean_accepted_tokens: float       # MAT: average accepted tokens per round
    tokens_per_second: float          # Throughput: tokens / second
    total_acceptance_rate: float      # Overall acceptance rate


class SpeculativeDecodingEngine:
    """
    Core speculative decoding engine: draft -> verify -> accept -> repeat.

    Orchestrates the DLM drafter and AR verifier in a loop, generating tokens
    until max_new_tokens is reached or EOS is produced. Both L (draft_length)
    and D (denoising_steps) are configurable per-call, enabling POCS grid
    search and adaptive scheduling strategies.

    Args:
        drafter: DLM drafter model wrapper.
        verifier: AR verifier model wrapper.
        verification_strategy: "greedy" or "stochastic".
    """

    def __init__(
        self,
        drafter: DLMDrafter,
        verifier: ARVerifier,
        verification_strategy: str = "greedy",
    ):
        self.drafter = drafter
        self.verifier = verifier
        self.verification_strategy = verification_strategy
        self.timer = CUDATimer()

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: torch.Tensor,
        max_new_tokens: int = 256,
        draft_length: int = 16,
        denoising_steps: int = 10,
        verification_strategy: Optional[str] = None,
        num_trajectories: int = 1,
        early_stop_on_eos: bool = True,
        eos_token_id: Optional[int] = None,
    ) -> GenerationOutput:
        """
        Generate tokens using speculative decoding.

        Core loop:
        1. DLM drafter generates L draft tokens using D denoising steps.
        2. AR verifier checks draft tokens against target distribution.
        3. Accept matching prefix of draft tokens + sample bonus token.
        4. Extend the context and repeat.

        Args:
            prefix_ids: 1D tensor of prefix token IDs.
            max_new_tokens: Maximum new tokens to generate.
            draft_length: L -- number of tokens to draft each round.
            denoising_steps: D -- number of DLM denoising steps.
            verification_strategy: Override the default strategy.
            num_trajectories: Number of parallel draft trajectories.
            early_stop_on_eos: Stop if EOS token is generated.
            eos_token_id: EOS token ID (auto-detected from verifier tokenizer if None).

        Returns:
            GenerationOutput with generated sequence and detailed metrics.
        """
        strategy = verification_strategy or self.verification_strategy

        if eos_token_id is None:
            eos_token_id = self.verifier.tokenizer.eos_token_id

        if prefix_ids.dim() == 2:
            prefix_ids = prefix_ids.squeeze(0)

        # Clear verifier KV cache for a fresh generation
        self.verifier._clear_cache()

        current_ids = prefix_ids.clone()
        initial_len = prefix_ids.shape[0]
        round_metrics: list[RoundMetrics] = []
        total_generated = 0

        # Measure total time
        self.timer.start("total")

        round_idx = 0
        while total_generated < max_new_tokens:
            remaining = max_new_tokens - total_generated
            current_draft_len = min(draft_length, remaining)

            if current_draft_len <= 0:
                break

            # --- Draft Phase ---
            self.timer.start("draft")
            need_logprobs = (strategy == "stochastic")

            if num_trajectories > 1:
                draft_output = self.drafter.draft(
                    prefix_ids=current_ids,
                    draft_length=current_draft_len,
                    denoising_steps=denoising_steps,
                    num_trajectories=num_trajectories,
                    return_logits=need_logprobs,
                )
                # For multi-trajectory: pick the first trajectory for now
                # (STB/DBC will override this with tree verification)
                draft_ids = draft_output.draft_ids[0] if draft_output.draft_ids.dim() == 2 else draft_output.draft_ids
            else:
                draft_output = self.drafter.draft(
                    prefix_ids=current_ids,
                    draft_length=current_draft_len,
                    denoising_steps=denoising_steps,
                    num_trajectories=1,
                    return_logits=need_logprobs,
                )
                draft_ids = draft_output.draft_ids

            draft_time = self.timer.stop("draft")

            # --- Verify Phase ---
            self.timer.start("verify")

            draft_logprobs = None
            if strategy == "stochastic":
                # Get draft model log-probs for stochastic verification
                draft_logprobs = self.drafter.get_draft_logprobs(
                    draft_ids=draft_ids,
                    prefix_ids=current_ids,
                )

            verify_output = self.verifier.verify(
                prefix_ids=current_ids,
                draft_ids=draft_ids,
                strategy=strategy,
                draft_logprobs=draft_logprobs,
                use_cache=False,  # Simpler to not use cache across rounds for correctness
            )

            verify_time = self.timer.stop("verify")

            # --- Update State ---
            num_accepted = verify_output.num_accepted
            has_bonus = verify_output.bonus_token is not None
            tokens_this_round = num_accepted + (1 if has_bonus else 0)

            # Update current_ids to include accepted tokens (and bonus)
            current_ids = verify_output.accepted_ids

            total_generated += tokens_this_round

            # Record per-round metrics
            round_time = draft_time + verify_time
            acceptance_rate = num_accepted / current_draft_len if current_draft_len > 0 else 0.0

            round_metrics.append(RoundMetrics(
                round_idx=round_idx,
                draft_length=current_draft_len,
                denoising_steps=denoising_steps,
                num_accepted=num_accepted,
                total_drafted=current_draft_len,
                acceptance_rate=acceptance_rate,
                draft_time_ms=draft_time,
                verify_time_ms=verify_time,
                round_time_ms=round_time,
                tokens_generated=tokens_this_round,
                has_bonus_token=has_bonus,
            ))

            round_idx += 1

            # Check for EOS
            if early_stop_on_eos and eos_token_id is not None:
                if current_ids[-1].item() == eos_token_id:
                    break

        total_time = self.timer.stop("total")

        # Compute aggregate metrics
        total_accepted = sum(rm.num_accepted for rm in round_metrics)
        total_drafted = sum(rm.total_drafted for rm in round_metrics)
        total_rounds = len(round_metrics)

        mean_accepted = total_accepted / total_rounds if total_rounds > 0 else 0.0
        overall_acceptance = total_accepted / total_drafted if total_drafted > 0 else 0.0
        tokens_per_sec = (total_generated / (total_time / 1000.0)) if total_time > 0 else 0.0

        return GenerationOutput(
            sequences=current_ids,
            num_generated_tokens=total_generated,
            round_metrics=round_metrics,
            total_time_ms=total_time,
            total_rounds=total_rounds,
            mean_accepted_tokens=mean_accepted,
            tokens_per_second=tokens_per_sec,
            total_acceptance_rate=overall_acceptance,
        )
