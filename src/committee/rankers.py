"""Draft ranking strategies for Draft-by-Committee (DBC).

Each ranker scores N candidate draft sequences produced by independent DLM
denoising trajectories and returns indices sorted by estimated quality (best
first). All rankers except OracleRanker are lightweight -- they do NOT invoke
the AR verifier and rely only on information available from the DLM drafting
process itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn.functional as F


class BaseRanker(ABC):
    """Base class for draft sequence rankers."""

    @abstractmethod
    def rank(self, sequences: list[torch.Tensor], **kwargs) -> list[int]:
        """Return indices sorted by estimated quality (best first).

        Args:
            sequences: List of N draft token ID tensors, each of shape [K].

        Returns:
            List of N indices into ``sequences``, ordered best-first.
        """
        raise NotImplementedError

    def _argsort_scores(self, scores: list[float], descending: bool = True) -> list[int]:
        """Helper: return indices that sort *scores* (best first)."""
        indexed = sorted(enumerate(scores), key=lambda t: t[1], reverse=descending)
        return [idx for idx, _ in indexed]


class DenoisingLossRanker(BaseRanker):
    """Rank by DLM's own denoising loss (lower loss = model more confident).

    Re-masks a random fraction of draft tokens and measures the DLM's
    reconstruction log-probability. A trajectory whose tokens are "easy"
    for the DLM to recover is likely a higher-quality draft.

    Cost: 1 batched DLM forward pass over N trajectories.
    """

    def __init__(
        self,
        dlm_model: torch.nn.Module,
        tokenizer,
        mask_fraction: float = 0.15,
    ):
        self.dlm_model = dlm_model
        self.tokenizer = tokenizer
        self.mask_fraction = mask_fraction

    @torch.no_grad()
    def rank(
        self,
        sequences: list[torch.Tensor],
        prefix_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> list[int]:
        """Rank sequences by DLM denoising reconstruction score.

        Args:
            sequences: List of N tensors each of shape [K] (draft token IDs).
            prefix_ids: 1-D tensor of prefix/prompt token IDs.

        Returns:
            Indices sorted best-first (highest reconstruction log-prob first).
        """
        if prefix_ids is None:
            raise ValueError("DenoisingLossRanker requires prefix_ids")

        mask_token_id = self.tokenizer.mask_token_id
        device = sequences[0].device
        N = len(sequences)
        K = sequences[0].shape[0]
        num_to_mask = max(1, int(self.mask_fraction * K))

        # Build batched input: [N, prefix_len + K]
        batch_inputs = []
        # Store which positions (relative to draft start) are masked per sample
        mask_positions_list = []

        for seq in sequences:
            # Randomly select positions in the draft region to mask
            perm = torch.randperm(K, device=device)[:num_to_mask]
            mask_positions_list.append(perm)

            masked_draft = seq.clone()
            masked_draft[perm] = mask_token_id
            full_input = torch.cat([prefix_ids, masked_draft], dim=0)
            batch_inputs.append(full_input)

        # Stack into batch (all same length since prefix and K are shared)
        batch = torch.stack(batch_inputs, dim=0)  # [N, prefix_len + K]
        attention_mask = torch.ones_like(batch)

        # Forward pass through DLM
        logits = self.dlm_model(batch, attention_mask).logits  # [N, L, V]

        # Right-shift logits (Dream convention: predict token at position i from logits at i-1)
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

        prefix_len = prefix_ids.shape[0]
        scores: list[float] = []

        for i in range(N):
            draft_logits = logits[i, prefix_len: prefix_len + K, :]  # [K, V]
            log_probs = F.log_softmax(draft_logits, dim=-1)

            # Gather log-probs only at the masked positions
            masked_pos = mask_positions_list[i]
            target_tokens = sequences[i][masked_pos]  # [num_to_mask]
            pos_log_probs = log_probs[masked_pos]  # [num_to_mask, V]
            token_scores = pos_log_probs.gather(
                dim=-1, index=target_tokens.unsqueeze(-1)
            ).squeeze(-1)

            # Mean log-prob across masked positions (higher = better)
            scores.append(token_scores.mean().item())

        return self._argsort_scores(scores, descending=True)


class ConvergenceRanker(BaseRanker):
    """Rank by how quickly the trajectory converged during denoising.

    A trajectory that stabilizes early (few token changes in later denoising
    steps) indicates the DLM is confident in those tokens. This ranker is
    *free* -- it only uses the intermediate states already recorded during
    denoising.

    Cost: Zero additional compute.
    """

    def __init__(self, lookback_steps: int = 3):
        self.lookback_steps = lookback_steps

    def rank(
        self,
        sequences: list[torch.Tensor],
        convergence_histories: Optional[list[list[torch.Tensor]]] = None,
        **kwargs,
    ) -> list[int]:
        """Rank sequences by convergence speed.

        Args:
            sequences: List of N tensors each of shape [K] (draft token IDs).
            convergence_histories: List of N trajectory histories. Each history
                is a list of T tensors of shape [K] representing the draft
                region at each denoising step.

        Returns:
            Indices sorted best-first (most converged first).
        """
        if convergence_histories is None:
            raise ValueError("ConvergenceRanker requires convergence_histories")

        scores: list[float] = []
        for i, history in enumerate(convergence_histories):
            T = len(history)
            K = sequences[i].shape[0]
            lookback = min(self.lookback_steps, T - 1)

            if lookback <= 0 or T < 2:
                # Cannot assess convergence with fewer than 2 steps
                scores.append(0.0)
                continue

            final_tokens = history[-1]  # [K]

            # Count how many positions are stable across the last `lookback` steps
            stable_count = 0
            for pos in range(K):
                is_stable = True
                for step_idx in range(T - lookback, T):
                    if history[step_idx][pos].item() != final_tokens[pos].item():
                        is_stable = False
                        break
                if is_stable:
                    stable_count += 1

            scores.append(stable_count / K)

        return self._argsort_scores(scores, descending=True)


class EntropyRanker(BaseRanker):
    """Rank by average token-level entropy (lower entropy = more confident).

    Uses the DLM's output distribution at the final denoising step. This
    ranker is *free* if final-step logits are retained during drafting.

    Cost: Zero additional compute (uses already-computed final-step logits).
    """

    def rank(
        self,
        sequences: list[torch.Tensor],
        logits_histories: Optional[list[torch.Tensor]] = None,
        **kwargs,
    ) -> list[int]:
        """Rank sequences by average token entropy.

        Args:
            sequences: List of N tensors each of shape [K] (draft token IDs).
            logits_histories: List of N tensors, each of shape [K, V]
                representing the DLM logits at the final denoising step for
                the draft positions of that trajectory.

        Returns:
            Indices sorted best-first (lowest entropy first).
        """
        if logits_histories is None:
            raise ValueError("EntropyRanker requires logits_histories")

        scores: list[float] = []
        for logits in logits_histories:
            # logits: [K, V]
            probs = F.softmax(logits.float(), dim=-1)
            # Per-position entropy: -sum(p * log(p))
            log_probs = torch.log(probs + 1e-10)
            entropy_per_pos = -torch.sum(probs * log_probs, dim=-1)  # [K]

            # Lower mean entropy = higher confidence = better
            # Use negative entropy so higher is better
            scores.append(-entropy_per_pos.mean().item())

        return self._argsort_scores(scores, descending=True)


class MajorityVoteRanker(BaseRanker):
    """Rank by agreement with the majority vote at each position.

    For each position in the draft, compute the mode token across all N
    trajectories. Rank each trajectory by the fraction of positions that
    match the mode. Trajectories that agree more with the "consensus"
    are likely to be higher quality.

    Cost: Zero additional compute.
    """

    def rank(
        self,
        sequences: list[torch.Tensor],
        **kwargs,
    ) -> list[int]:
        """Rank sequences by agreement with positional majority vote.

        Args:
            sequences: List of N tensors each of shape [K] (draft token IDs).

        Returns:
            Indices sorted best-first (highest agreement first).
        """
        N = len(sequences)
        if N <= 1:
            return list(range(N))

        K = sequences[0].shape[0]
        # Stack into [N, K]
        stacked = torch.stack(sequences, dim=0)

        # Compute mode at each position
        # mode_tokens: [K] - the most common token at each position across N trajectories
        mode_tokens = torch.mode(stacked, dim=0).values  # [K]

        # Score each trajectory by fraction of positions matching the mode
        scores: list[float] = []
        for i in range(N):
            agreement = (stacked[i] == mode_tokens).float().mean().item()
            scores.append(agreement)

        return self._argsort_scores(scores, descending=True)


class OracleRanker(BaseRanker):
    """Use the AR model to score all N drafts (upper bound, expensive).

    This ranker runs the AR verifier on every trajectory and selects the one
    with the longest accepted prefix. It defines the theoretical ceiling for
    any DBC ranker but is NOT practical for deployment since it multiplies
    verification cost by N.

    Cost: N AR forward passes.
    """

    def __init__(self, ar_model: torch.nn.Module, tokenizer):
        self.ar_model = ar_model
        self.tokenizer = tokenizer

    @torch.no_grad()
    def rank(
        self,
        sequences: list[torch.Tensor],
        prefix_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> list[int]:
        """Rank sequences by AR model acceptance length.

        Args:
            sequences: List of N tensors each of shape [K] (draft token IDs).
            prefix_ids: 1-D tensor of prefix/prompt token IDs.

        Returns:
            Indices sorted best-first (longest acceptance first).
        """
        if prefix_ids is None:
            raise ValueError("OracleRanker requires prefix_ids")

        device = prefix_ids.device
        prefix_len = prefix_ids.shape[0]
        scores: list[float] = []

        for seq in sequences:
            # Build full candidate: prefix + draft
            candidate = torch.cat([prefix_ids, seq], dim=0).unsqueeze(0)
            attention_mask = torch.ones_like(candidate)

            # AR forward pass (with KV cache disabled for simplicity)
            outputs = self.ar_model(candidate, attention_mask=attention_mask)
            logits = outputs.logits  # [1, L, V]

            # For greedy verification: at position i, the AR model predicts
            # the token for position i+1. Compare AR's greedy prediction at
            # positions [prefix_len-1, prefix_len, ..., prefix_len+K-2]
            # with the draft tokens at positions [0, 1, ..., K-1].
            ar_predictions = logits[0, prefix_len - 1: prefix_len + seq.shape[0] - 1, :].argmax(dim=-1)

            # Count consecutive accepted tokens from the start
            accepted = 0
            for j in range(seq.shape[0]):
                if ar_predictions[j].item() == seq[j].item():
                    accepted += 1
                else:
                    break

            # Use accepted length as score; break ties by total log-prob
            # to make ranking more stable
            scores.append(float(accepted))

        return self._argsort_scores(scores, descending=True)
