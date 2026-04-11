"""STB (Stochastic Trajectory Branching): shared-then-branch denoising + tree construction.

The core idea:
  1. Initialize ``draft_length`` masked positions after the prefix.
  2. **Shared phase**: run ``branching_point * total_steps`` denoising steps on
     a *single* trajectory (deterministic / low temperature) to establish a
     coherent intermediate state.
  3. **Branch phase**: replicate the intermediate state K times and continue
     denoising with independent stochastic sampling (higher temperature) so
     that each trajectory explores a different completion.
  4. Collect the K final sequences and organize them into a prefix tree.

This approach yields diverse yet coherent drafts from a single DLM without any
additional training.  The prefix tree is then verified by the AR target model
in a single forward pass using a tree attention mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from dllm.core.samplers.utils import get_num_transfer_tokens
from dllm.core.schedulers.alpha import BaseAlphaScheduler, LinearAlphaScheduler
from dllm.pipelines.dream.sampler import sample_tokens

from src.tree.prefix_tree import PrefixTree


# ------------------------------------------------------------------
# STBDrafter
# ------------------------------------------------------------------

@dataclass
class STBDrafterConfig:
    """Configuration for the STB drafter."""

    draft_length: int = 16
    num_branches: int = 4
    branching_point: float = 0.5
    total_denoising_steps: int = 16
    shared_temperature: float = 0.0
    branch_temperature: float = 0.6
    top_k: int | None = 50
    top_p: float | None = None
    alg: str = "maskgit_plus"
    right_shift_logits: bool = True


class STBDrafter:
    """Stochastic Trajectory Branching: shared denoising then independent branching.

    This class wraps a DLM model (e.g., Dream-7B) and produces a
    :class:`PrefixTree` of draft tokens that can be verified in one AR forward
    pass.

    The drafter does NOT require any training — it leverages the stochastic
    nature of masked-diffusion denoising to produce diverse branches.

    Note: STB requires a custom denoising loop (shared phase → branch phase)
    that cannot be expressed as a single DreamSampler.infill() call. However,
    it uses dllm's ``sample_tokens``, ``get_num_transfer_tokens``, and
    ``BaseAlphaScheduler`` to stay consistent with the dllm backbone.

    Args:
        dlm_model: A pretrained DLM whose forward pass signature is
            ``model(input_ids, attention_mask, position_ids) -> output``
            with ``output.logits`` of shape ``[B, T, V]``.
        tokenizer: Tokenizer with ``mask_token_id`` and ``eos_token_id``.
        scheduler: Alpha scheduler for the transfer schedule. Defaults to
            ``LinearAlphaScheduler`` (matching dllm's default).
    """

    def __init__(
        self,
        dlm_model: torch.nn.Module,
        tokenizer,
        scheduler: BaseAlphaScheduler | None = None,
    ) -> None:
        self.model = dlm_model
        self.tokenizer = tokenizer
        self.scheduler = scheduler or LinearAlphaScheduler()
        self.device = next(dlm_model.parameters()).device

    # ------------------------------------------------------------------
    # Main drafting entry point
    # ------------------------------------------------------------------

    @torch.no_grad()
    def draft_tree(
        self,
        prefix_ids: torch.Tensor,
        config: STBDrafterConfig | None = None,
        *,
        draft_length: int | None = None,
        num_branches: int | None = None,
        branching_point: float | None = None,
        total_denoising_steps: int | None = None,
        shared_temperature: float | None = None,
        branch_temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> PrefixTree:
        """Generate a tree-structured draft via stochastic trajectory branching.

        1. Initialize: ``prefix + draft_length`` masked positions.
        2. **Shared phase**: run ``branching_point * total_steps`` denoising
           steps with a single trajectory (low/zero temperature for coherence).
        3. **Branch phase**: duplicate the intermediate state K times, run the
           remaining steps independently with different random seeds and higher
           temperature for diversity.
        4. Collect K sequences and build a prefix tree.

        Args:
            prefix_ids: ``[1, prefix_len]`` or ``[prefix_len]`` accepted prefix
                token IDs.
            config: Optional :class:`STBDrafterConfig`.
            draft_length: Override config draft length.
            num_branches: K — number of parallel trajectories after branching.
            branching_point: Fraction of steps that are shared.
                0.0 = all independent, 1.0 = all shared (no diversity).
            total_denoising_steps: Total denoising steps T.
            shared_temperature: Temperature during shared phase.
            branch_temperature: Temperature during independent phase.
            top_k: Top-k filtering.
            top_p: Nucleus filtering.

        Returns:
            A :class:`PrefixTree` containing all K trajectories organized by
            shared prefixes.
        """
        if config is None:
            config = STBDrafterConfig()

        L = draft_length if draft_length is not None else config.draft_length
        K = num_branches if num_branches is not None else config.num_branches
        bp = branching_point if branching_point is not None else config.branching_point
        T = total_denoising_steps if total_denoising_steps is not None else config.total_denoising_steps
        temp_shared = shared_temperature if shared_temperature is not None else config.shared_temperature
        temp_branch = branch_temperature if branch_temperature is not None else config.branch_temperature
        tk = top_k if top_k is not None else config.top_k
        tp = top_p if top_p is not None else config.top_p
        right_shift = config.right_shift_logits

        # Ensure prefix is 2-D: [1, prefix_len]
        if prefix_ids.dim() == 1:
            prefix_ids = prefix_ids.unsqueeze(0)
        prefix_ids = prefix_ids.to(self.device)
        prefix_len = prefix_ids.size(1)

        mask_token_id = self.tokenizer.mask_token_id
        eos_token_id = self.tokenizer.eos_token_id

        # --- Step counts ---
        shared_steps = int(bp * T)
        independent_steps = T - shared_steps

        # --- Initialize canvas: [1, prefix_len + L] ---
        total_len = prefix_len + L
        x = torch.full(
            (1, total_len), eos_token_id, dtype=torch.long, device=self.device
        )
        x[0, :prefix_len] = prefix_ids[0]
        x[0, prefix_len:] = mask_token_id

        # Attention mask (1-D, all valid).
        attention_mask = torch.ones(1, total_len, dtype=torch.long, device=self.device)

        # Transfer schedule via dllm's get_num_transfer_tokens (scheduler-based).
        # Note: get_num_transfer_tokens compacts zeros, so effective_steps <= T.
        # We pad to length T so indexing by step is safe.
        mask_index = (x == mask_token_id)  # [1, total_len]
        num_transfer_tokens = get_num_transfer_tokens(
            mask_index=mask_index, steps=T, scheduler=self.scheduler,
        )  # [1, effective_steps]
        effective_steps = num_transfer_tokens.size(1)
        schedule = num_transfer_tokens[0].tolist()  # list of ints
        if effective_steps < T:
            schedule.extend([0] * (T - effective_steps))

        # ================================================================
        # Phase 1: Shared denoising (single batch element)
        # ================================================================
        for step in range(shared_steps):
            n_commit = schedule[step]
            if n_commit == 0:
                continue

            x = self._denoise_step(
                x, attention_mask, mask_token_id,
                temperature=temp_shared,
                n_commit=n_commit,
                top_k=tk, top_p=tp,
                right_shift=right_shift,
            )

        # ================================================================
        # Phase 2: Branch — duplicate intermediate state K times
        # ================================================================
        # x is [1, total_len]; replicate to [K, total_len].
        x_branches = x.expand(K, -1).clone()
        attn_branches = attention_mask.expand(K, -1).clone()

        # ================================================================
        # Phase 3: Independent denoising with different random seeds
        # ================================================================
        for step in range(shared_steps, T):
            n_commit = schedule[step]
            if n_commit == 0:
                continue

            x_branches = self._denoise_step(
                x_branches, attn_branches, mask_token_id,
                temperature=temp_branch,
                n_commit=n_commit,
                top_k=tk, top_p=tp,
                right_shift=right_shift,
            )

        # ================================================================
        # Phase 4: Extract K token sequences, build prefix tree
        # ================================================================
        # Draft tokens are at positions [prefix_len : prefix_len + L].
        draft_sequences = x_branches[:, prefix_len: prefix_len + L]  # [K, L]

        tree = PrefixTree()
        tree.build_from_sequences(draft_sequences)
        return tree

    # ------------------------------------------------------------------
    # Single denoising step
    # ------------------------------------------------------------------

    def _denoise_step(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        mask_token_id: int,
        temperature: float,
        n_commit: int,
        top_k: int | None,
        top_p: float | None,
        right_shift: bool,
    ) -> torch.Tensor:
        """Run one denoising step: forward pass, sample tokens, commit the
        ``n_commit`` most-confident masked positions for each batch element.

        Uses dllm's ``sample_tokens`` for token sampling and confidence scoring,
        matching the DreamSampler's maskgit_plus algorithm.

        Args:
            x: ``[B, T]`` current canvas.
            attention_mask: ``[B, T]`` attention mask.
            mask_token_id: Mask token ID.
            temperature: Sampling temperature.
            n_commit: Number of tokens to unmask.
            top_k: Top-k filtering.
            top_p: Nucleus filtering.
            right_shift: Whether to AR-shift logits by one position.

        Returns:
            Updated ``x`` tensor with ``n_commit`` masks replaced per sample.
        """
        B = x.size(0)

        # Forward pass.
        logits = self.model(x, attention_mask).logits  # [B, T, V]

        # AR-shift: predict token at position i from logits at position i-1.
        if right_shift:
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

        mask_index = x == mask_token_id  # [B, T]

        # Sample tokens at masked positions using dllm's sample_tokens.
        mask_logits = logits[mask_index]  # [total_masked, V]
        confidence, x0 = sample_tokens(
            mask_logits, temperature=temperature, top_p=top_p, top_k=top_k
        )

        # Scatter confidence back to full canvas.
        full_confidence = torch.full_like(
            x, -float("inf"), dtype=logits.dtype, device=x.device
        )
        full_confidence[mask_index] = confidence

        # Commit top-confidence tokens per batch element.
        # Build candidate canvas: mask positions filled with sampled tokens.
        x_cand = torch.full_like(x, mask_token_id)
        x_cand[mask_index] = x0.clone()

        for j in range(B):
            num_to_commit = min(n_commit, mask_index[j].sum().item())
            if num_to_commit <= 0:
                continue

            _, transfer_indices = torch.topk(full_confidence[j], num_to_commit)
            x[j, transfer_indices] = x_cand[j, transfer_indices]

        return x

    # ------------------------------------------------------------------
    # Convenience: draft and return raw sequences (no tree)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def draft_sequences(
        self,
        prefix_ids: torch.Tensor,
        config: STBDrafterConfig | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Draft K token sequences without building a prefix tree.

        Useful for diversity analysis experiments.

        Returns:
            ``[K, draft_length]`` tensor of draft token IDs.
        """
        if config is None:
            config = STBDrafterConfig()

        L = kwargs.get("draft_length", config.draft_length)
        K = kwargs.get("num_branches", config.num_branches)
        bp = kwargs.get("branching_point", config.branching_point)
        T = kwargs.get("total_denoising_steps", config.total_denoising_steps)
        temp_shared = kwargs.get("shared_temperature", config.shared_temperature)
        temp_branch = kwargs.get("branch_temperature", config.branch_temperature)
        tk = kwargs.get("top_k", config.top_k)
        tp = kwargs.get("top_p", config.top_p)
        right_shift = config.right_shift_logits

        if prefix_ids.dim() == 1:
            prefix_ids = prefix_ids.unsqueeze(0)
        prefix_ids = prefix_ids.to(self.device)
        prefix_len = prefix_ids.size(1)

        mask_token_id = self.tokenizer.mask_token_id
        eos_token_id = self.tokenizer.eos_token_id

        shared_steps = int(bp * T)
        total_len = prefix_len + L

        x = torch.full(
            (1, total_len), eos_token_id, dtype=torch.long, device=self.device
        )
        x[0, :prefix_len] = prefix_ids[0]
        x[0, prefix_len:] = mask_token_id
        attention_mask = torch.ones(1, total_len, dtype=torch.long, device=self.device)

        # Transfer schedule via dllm's get_num_transfer_tokens.
        mask_idx = (x == mask_token_id)
        num_transfer_tokens = get_num_transfer_tokens(
            mask_index=mask_idx, steps=T, scheduler=self.scheduler,
        )
        effective_steps = num_transfer_tokens.size(1)
        schedule = num_transfer_tokens[0].tolist()
        if effective_steps < T:
            schedule.extend([0] * (T - effective_steps))

        # Shared phase
        for step in range(shared_steps):
            n_commit = schedule[step]
            if n_commit == 0:
                continue
            x = self._denoise_step(
                x, attention_mask, mask_token_id,
                temperature=temp_shared, n_commit=n_commit,
                top_k=tk, top_p=tp, right_shift=right_shift,
            )

        # Branch
        x_branches = x.expand(K, -1).clone()
        attn_branches = attention_mask.expand(K, -1).clone()

        # Independent phase
        for step in range(shared_steps, T):
            n_commit = schedule[step]
            if n_commit == 0:
                continue
            x_branches = self._denoise_step(
                x_branches, attn_branches, mask_token_id,
                temperature=temp_branch, n_commit=n_commit,
                top_k=tk, top_p=tp, right_shift=right_shift,
            )

        return x_branches[:, prefix_len: prefix_len + L]
