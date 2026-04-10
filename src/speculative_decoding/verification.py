"""
Verification strategies for speculative decoding.

Provides standalone verifier classes that can be used independently of the
AR model wrapper, useful for:
- Implementing custom verification strategies per idea
- Unit testing verification logic
- Mixing strategies within a single generation run
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class TokenVerificationResult:
    """Result of verifying a single draft token."""

    accepted: bool
    target_logprob: float
    draft_logprob: Optional[float] = None
    acceptance_probability: Optional[float] = None


@dataclass
class SequenceVerificationResult:
    """Result of verifying a sequence of draft tokens."""

    num_accepted: int                 # Number of contiguously accepted tokens
    total_drafted: int                # Total draft tokens presented
    acceptance_mask: torch.Tensor     # Boolean mask per draft position
    per_token_results: list[TokenVerificationResult]
    rejection_position: Optional[int] = None  # Position of first rejection (None if all accepted)


class BaseVerifier(ABC):
    """Abstract base class for verification strategies."""

    @abstractmethod
    def verify_sequence(
        self,
        target_logits: torch.Tensor,
        draft_ids: torch.Tensor,
        draft_logprobs: Optional[torch.Tensor] = None,
    ) -> SequenceVerificationResult:
        """
        Verify a sequence of draft tokens against target model logits.

        Args:
            target_logits: Target model logits at draft positions, [draft_len, vocab_size].
            draft_ids: Draft token IDs, [draft_len].
            draft_logprobs: Draft model log-probs (for stochastic only), [draft_len].

        Returns:
            SequenceVerificationResult with acceptance information.
        """
        raise NotImplementedError


class GreedyVerifier(BaseVerifier):
    """
    Greedy verification strategy: accept if draft token matches target argmax.

    This is valid when both the draft and target models use temperature=0
    (greedy decoding). Tokens are accepted left-to-right until the first
    mismatch, at which point all subsequent tokens are rejected.

    This is the simplest and most commonly used verification strategy.
    """

    def verify_sequence(
        self,
        target_logits: torch.Tensor,
        draft_ids: torch.Tensor,
        draft_logprobs: Optional[torch.Tensor] = None,
    ) -> SequenceVerificationResult:
        """Verify using argmax comparison."""
        draft_len = draft_ids.shape[0]
        target_tokens = torch.argmax(target_logits, dim=-1)
        target_logprobs_all = F.log_softmax(target_logits, dim=-1)

        acceptance_mask = torch.zeros(draft_len, dtype=torch.bool, device=draft_ids.device)
        per_token_results = []
        num_accepted = 0
        rejection_position = None

        for i in range(draft_len):
            target_lp = target_logprobs_all[i, draft_ids[i]].item()
            accepted = (target_tokens[i] == draft_ids[i]).item()

            per_token_results.append(TokenVerificationResult(
                accepted=accepted,
                target_logprob=target_lp,
            ))

            if accepted and rejection_position is None:
                acceptance_mask[i] = True
                num_accepted += 1
            elif rejection_position is None:
                rejection_position = i

        return SequenceVerificationResult(
            num_accepted=num_accepted,
            total_drafted=draft_len,
            acceptance_mask=acceptance_mask,
            per_token_results=per_token_results,
            rejection_position=rejection_position,
        )


class StochasticVerifier(BaseVerifier):
    """
    Stochastic verification strategy: accept with probability min(1, p_target/q_draft).

    This preserves the target distribution exactly, even when using non-zero
    temperature sampling. It is the theoretically correct approach for
    speculative decoding with sampling.

    The acceptance probability at each position is:
        P(accept) = min(1, p_target(x_i | x_{<i}) / q_draft(x_i | x_{<i}))

    where p_target is the target model probability and q_draft is the draft
    model probability for the proposed token.
    """

    def verify_sequence(
        self,
        target_logits: torch.Tensor,
        draft_ids: torch.Tensor,
        draft_logprobs: Optional[torch.Tensor] = None,
    ) -> SequenceVerificationResult:
        """Verify using stochastic acceptance."""
        if draft_logprobs is None:
            raise ValueError("draft_logprobs required for stochastic verification")

        draft_len = draft_ids.shape[0]
        target_logprobs_all = F.log_softmax(target_logits, dim=-1)

        acceptance_mask = torch.zeros(draft_len, dtype=torch.bool, device=draft_ids.device)
        per_token_results = []
        num_accepted = 0
        rejection_position = None

        for i in range(draft_len):
            target_lp = target_logprobs_all[i, draft_ids[i]].item()
            draft_lp = draft_logprobs[i].item()

            # Acceptance probability: min(1, p_target / q_draft)
            log_ratio = target_lp - draft_lp
            accept_prob = min(1.0, torch.exp(torch.tensor(log_ratio)).item())

            # Sample acceptance
            accepted = (torch.rand(1).item() < accept_prob)

            per_token_results.append(TokenVerificationResult(
                accepted=accepted,
                target_logprob=target_lp,
                draft_logprob=draft_lp,
                acceptance_probability=accept_prob,
            ))

            if accepted and rejection_position is None:
                acceptance_mask[i] = True
                num_accepted += 1
            elif rejection_position is None:
                rejection_position = i

        return SequenceVerificationResult(
            num_accepted=num_accepted,
            total_drafted=draft_len,
            acceptance_mask=acceptance_mask,
            per_token_results=per_token_results,
            rejection_position=rejection_position,
        )


def get_verifier(strategy: str) -> BaseVerifier:
    """
    Factory function to create a verifier by strategy name.

    Args:
        strategy: "greedy" or "stochastic".

    Returns:
        BaseVerifier instance.
    """
    if strategy == "greedy":
        return GreedyVerifier()
    elif strategy == "stochastic":
        return StochasticVerifier()
    else:
        raise ValueError(f"Unknown verification strategy: {strategy}. Use 'greedy' or 'stochastic'.")
