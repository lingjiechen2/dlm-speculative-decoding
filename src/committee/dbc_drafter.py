"""Draft by Committee (DBC): generate N parallel DLM denoising trajectories,
rank them with a lightweight scoring function, and select the best draft
for linear AR verification.

Key design:
- N trajectories are produced via a SINGLE batched DLM forward pass
  (not N sequential calls). Stochasticity comes from temperature > 0.
- Only the *best* draft is sent to the AR verifier, so verification
  cost is O(K) -- identical to single-trajectory speculative decoding.
- Intermediate denoising states and final-step logits are captured
  during the batched pass so that free rankers (ConvergenceRanker,
  EntropyRanker, MajorityVoteRanker) incur zero additional cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from dllm.core.samplers.base import BaseSamplerOutput
from dllm.core.schedulers.alpha import BaseAlphaScheduler
from dllm.pipelines.dream.sampler import DreamSampler, DreamSamplerConfig

from src.committee.rankers import BaseRanker


@dataclass
class DBCOutput:
    """Output from a DBC drafting round."""

    best_draft: torch.Tensor          # [K] token IDs of the top-ranked draft
    best_index: int                    # Index of the best trajectory (0..N-1)
    all_drafts: list[torch.Tensor]    # [N] list of [K] tensors (always populated)
    ranks: list[int]                  # Indices sorted best-first
    ranker_scores: Optional[list]     # Raw scores from the ranker (if available)
    convergence_histories: Optional[list[list[torch.Tensor]]]  # Per-trajectory denoising histories
    logits_histories: Optional[list[torch.Tensor]]             # Per-trajectory final-step logits


class DBCDrafter:
    """Draft by Committee: generate N parallel trajectories, rank, select best.

    Wraps a DLM model and a ranking strategy. The ``draft()`` method:
    1. Creates a batch of N copies of (prefix + masked positions).
    2. Runs DLM denoising in a single batched forward pass. Temperature > 0
       ensures diversity across trajectories.
    3. Collects N candidate draft sequences plus optional metadata
       (convergence histories, final-step logits).
    4. Ranks trajectories using the configured ``BaseRanker``.
    5. Returns the top-ranked draft (and optionally all N drafts).

    Args:
        dlm_model: Pre-trained DLM (e.g. Dream-7B) already loaded to device.
        tokenizer: Matching tokenizer (must have ``mask_token_id``).
        scheduler: Alpha scheduler for the denoising schedule.
        ranker: Ranking strategy (any ``BaseRanker`` subclass).
        device: Torch device string.
    """

    def __init__(
        self,
        dlm_model: torch.nn.Module,
        tokenizer,
        scheduler: BaseAlphaScheduler,
        ranker: BaseRanker,
        device: str = "cuda:0",
    ):
        self.dlm_model = dlm_model
        self.tokenizer = tokenizer
        self.scheduler = scheduler
        self.ranker = ranker
        self.device = device

        # Build the underlying DreamSampler
        self.sampler = DreamSampler(
            model=dlm_model,
            tokenizer=tokenizer,
            scheduler=scheduler,
        )

    @torch.no_grad()
    def draft(
        self,
        prefix_ids: torch.Tensor,
        draft_length: int = 16,
        num_trajectories: int = 4,
        denoising_steps: int = 10,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        alg: str = "maskgit_plus",
        alg_temp: float = 0.0,
        return_all: bool = False,
    ) -> DBCOutput:
        """Generate N parallel draft sequences and select the best one.

        Args:
            prefix_ids: 1-D tensor of accepted prefix token IDs.
            draft_length: K -- number of tokens to draft per trajectory.
            num_trajectories: N -- number of independent trajectories.
            denoising_steps: T -- denoising steps per trajectory.
            temperature: Sampling temperature (MUST be > 0 for diversity).
            top_k: Top-k filtering for token sampling.
            top_p: Top-p (nucleus) filtering for token sampling.
            alg: MaskGIT confidence algorithm.
            alg_temp: Algorithm temperature for confidence-based index sampling.
            return_all: If True, populate ``all_drafts`` in the output.

        Returns:
            ``DBCOutput`` with the best draft, rankings, and optional metadata.
        """
        N = num_trajectories
        K = draft_length

        # Ensure prefix is 1-D and on the correct device
        if prefix_ids.dim() == 2:
            prefix_ids = prefix_ids.squeeze(0)
        if prefix_ids.device != torch.device(self.device):
            prefix_ids = prefix_ids.to(self.device)

        mask_token_id = self.tokenizer.mask_token_id

        # ------------------------------------------------------------------
        # Step 1: Build batched input -- N copies of (prefix + [MASK] * K)
        # The DreamSampler.infill() method handles batching natively.
        # Temperature > 0 ensures each trajectory samples different tokens.
        # ------------------------------------------------------------------
        masked_suffix = torch.full(
            (K,), mask_token_id, dtype=torch.long, device=self.device
        )
        single_input = torch.cat([prefix_ids, masked_suffix], dim=0)
        inputs = [single_input.clone() for _ in range(N)]

        # ------------------------------------------------------------------
        # Step 2: Capture final-step logits via a hook
        # ------------------------------------------------------------------
        captured_logits = [None]

        def logits_hook(step, x, logits):
            """Capture logits from every denoising step (last one retained)."""
            if logits is not None:
                captured_logits[0] = logits.clone()
            return logits

        # ------------------------------------------------------------------
        # Step 3: Run batched denoising (single pass for all N trajectories)
        # ------------------------------------------------------------------
        config = DreamSamplerConfig(
            steps=denoising_steps,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            alg=alg,
            alg_temp=alg_temp,
            return_dict=True,  # Enable history tracking for ConvergenceRanker
        )

        result: BaseSamplerOutput = self.sampler.infill(
            inputs=inputs,
            config=config,
            generation_logits_hook_func=logits_hook,
        )

        # result.sequences: [N, total_length]
        # result.histories: list of [N, total_length] tensors (one per step + initial)
        all_sequences = result.sequences  # [N, L]

        # ------------------------------------------------------------------
        # Step 4: Extract N draft sequences (last K positions of each)
        # ------------------------------------------------------------------
        draft_tokens_batch = all_sequences[:, -K:]  # [N, K]
        all_drafts = [draft_tokens_batch[i] for i in range(N)]

        # ------------------------------------------------------------------
        # Step 5: Build convergence histories (per-trajectory, draft region only)
        # ------------------------------------------------------------------
        convergence_histories: Optional[list[list[torch.Tensor]]] = None
        if result.histories is not None:
            convergence_histories = []
            for traj_idx in range(N):
                traj_history = []
                for state in result.histories:
                    # state: [N, L] -- extract draft region for this trajectory
                    traj_history.append(state[traj_idx, -K:].clone())
                convergence_histories.append(traj_history)

        # ------------------------------------------------------------------
        # Step 6: Build per-trajectory final-step logits (draft region only)
        # ------------------------------------------------------------------
        logits_histories: Optional[list[torch.Tensor]] = None
        if captured_logits[0] is not None:
            # captured_logits[0]: [N, L, V]
            # Right-shift to match Dream convention
            full_logits = captured_logits[0]
            full_logits = torch.cat([full_logits[:, :1], full_logits[:, :-1]], dim=1)
            draft_logits = full_logits[:, -K:, :]  # [N, K, V]
            logits_histories = [draft_logits[i] for i in range(N)]

        # ------------------------------------------------------------------
        # Step 7: Rank trajectories
        # ------------------------------------------------------------------
        ranks = self.ranker.rank(
            sequences=all_drafts,
            prefix_ids=prefix_ids,
            convergence_histories=convergence_histories,
            logits_histories=logits_histories,
        )

        best_index = ranks[0]
        best_draft = all_drafts[best_index]

        return DBCOutput(
            best_draft=best_draft,
            best_index=best_index,
            all_drafts=all_drafts if return_all else all_drafts,
            ranks=ranks,
            ranker_scores=None,  # Ranker does not expose raw scores via current API
            convergence_histories=convergence_histories,
            logits_histories=logits_histories,
        )
