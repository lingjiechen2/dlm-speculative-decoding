"""
DLM Drafter: Wrapper around dllm DreamSampler for speculative decoding drafting.

Provides a simple `draft()` interface that supports configurable draft length (L)
and denoising steps (D) at runtime, enabling all five research ideas (POCS, RGFCD,
SED, STB, DBC) to share the same drafter infrastructure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

# Register Dream model classes with HuggingFace Auto classes so that
# AutoModelForMaskedLM.from_pretrained() can load Dream checkpoints.
import dllm.pipelines.dream.models  # noqa: F401

from dllm.core.samplers.base import BaseSamplerOutput
from dllm.core.schedulers.alpha import (
    BaseAlphaScheduler,
    LinearAlphaScheduler,
    CosineAlphaScheduler,
    make_alpha_scheduler,
)
from dllm.pipelines.dream.sampler import DreamSampler, DreamSamplerConfig


@dataclass
class DraftOutput:
    """Output from a single drafting call."""

    draft_ids: torch.Tensor          # [num_trajectories, draft_length] or [draft_length]
    full_sequences: torch.Tensor     # [num_trajectories, total_length] full canvas
    draft_logits: Optional[torch.Tensor] = None  # Optional logits for stochastic verification
    num_denoising_steps: int = 0
    draft_length: int = 0


class DLMDrafter:
    """
    Wrapper around dllm DreamSampler for speculative decoding drafting.

    Supports:
    - Configurable denoising steps D and draft length L at runtime
    - Batched drafting (multiple trajectories) for STB/DBC
    - Dream-7B or open-dcoder-0.5B models

    Args:
        model_name: HuggingFace model name (e.g., "Dream-org/Dream-v0-Base-7B")
        device: Device to load model on
        dtype: Model dtype (float16, bfloat16, float32)
        scheduler_name: Alpha scheduler name ("linear" or "cosine")
        temperature: Default sampling temperature
        top_k: Default top-k filtering
        top_p: Default top-p (nucleus) filtering
        alg: Confidence algorithm for MaskGIT-style selection
        alg_temp: Temperature for confidence-based index sampling
    """

    def __init__(
        self,
        model_name: str = "Dream-org/Dream-v0-Base-7B",
        device: str = "cuda:0",
        dtype: str = "float16",
        scheduler_name: str = "LinearAlphaScheduler",
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 1.0,
        alg: str = "maskgit_plus",
        alg_temp: float = 0.0,
    ):
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.alg = alg
        self.alg_temp = alg_temp
        self.model_name = model_name

        # Load model and tokenizer.
        # Note: dllm registers DreamConfig with AutoModelForMaskedLM, so we
        # must NOT use trust_remote_code=True (which would download a
        # separate DreamConfig from the Hub, causing class mismatch).
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model: PreTrainedModel = AutoModelForMaskedLM.from_pretrained(
            model_name,
            torch_dtype=self.dtype,
        ).to(device)
        self.model.eval()

        # Create alpha scheduler
        self.scheduler: BaseAlphaScheduler = make_alpha_scheduler(scheduler_name)

        # Create DreamSampler
        self.sampler = DreamSampler(
            model=self.model,
            tokenizer=self.tokenizer,
            scheduler=self.scheduler,
        )

    @torch.no_grad()
    def draft(
        self,
        prefix_ids: torch.Tensor,
        draft_length: int = 16,
        denoising_steps: int = 10,
        num_trajectories: int = 1,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        alg: Optional[str] = None,
        alg_temp: Optional[float] = None,
        return_logits: bool = False,
    ) -> DraftOutput:
        """
        Generate draft tokens using the DLM model.

        This is the primary interface for all speculative decoding ideas.
        Both L (draft_length) and D (denoising_steps) can be configured at
        runtime, enabling POCS grid search and adaptive scheduling.

        Args:
            prefix_ids: 1D tensor of prefix token IDs (the prompt / context).
            draft_length: L -- number of tokens to draft.
            denoising_steps: D -- number of DLM denoising iterations.
            num_trajectories: Number of parallel draft trajectories (for STB/DBC).
            temperature: Sampling temperature (overrides default).
            top_k: Top-k filtering (overrides default).
            top_p: Top-p filtering (overrides default).
            alg: Confidence algorithm (overrides default).
            alg_temp: Algorithm temperature (overrides default).
            return_logits: If True, capture logits from the final denoising step
                          (useful for stochastic verification).

        Returns:
            DraftOutput with draft token IDs and metadata.
        """
        temperature = temperature if temperature is not None else self.temperature
        top_k = top_k if top_k is not None else self.top_k
        top_p = top_p if top_p is not None else self.top_p
        alg = alg if alg is not None else self.alg
        alg_temp = alg_temp if alg_temp is not None else self.alg_temp

        # Ensure prefix is on the correct device
        if prefix_ids.device != torch.device(self.device):
            prefix_ids = prefix_ids.to(self.device)
        if prefix_ids.dim() == 2:
            prefix_ids = prefix_ids.squeeze(0)

        # Build input for DreamSampler: prefix + [MASK] * draft_length
        mask_token_id = self.tokenizer.mask_token_id

        # For multiple trajectories, replicate the input
        inputs = []
        for _ in range(num_trajectories):
            # Construct the full sequence: prefix tokens + mask tokens
            masked_suffix = torch.full(
                (draft_length,), mask_token_id, dtype=torch.long, device=self.device
            )
            full_input = torch.cat([prefix_ids, masked_suffix], dim=0)
            inputs.append(full_input)

        # Optionally capture final-step logits for stochastic verification
        captured_logits = [None]

        def logits_hook(step, x, logits):
            """Hook to capture logits at the last denoising step."""
            if logits is not None:
                captured_logits[0] = logits.clone()
            return logits

        hook_fn = logits_hook if return_logits else (lambda step, x, logits: logits)

        # Configure the sampler for this specific call
        config = DreamSamplerConfig(
            max_new_tokens=draft_length,
            steps=denoising_steps,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            alg=alg,
            alg_temp=alg_temp,
            return_dict=False,
        )

        # Use infill to fill the masked positions
        # infill expects inputs that already contain mask tokens
        result = self.sampler.infill(
            inputs=inputs,
            config=config,
            generation_logits_hook_func=hook_fn,
        )

        # result shape: [num_trajectories, total_length]
        # Extract only the draft tokens (the last draft_length tokens per sequence)
        prefix_len = prefix_ids.shape[0]

        # The result is right-aligned, so draft tokens are at the end
        # The total canvas length is max(seq_lens) which equals prefix_len + draft_length
        draft_tokens = result[:, -draft_length:]

        # Handle logits
        final_logits = None
        if return_logits and captured_logits[0] is not None:
            # Extract logits for the draft positions
            final_logits = captured_logits[0][:, -draft_length:, :]

        # Squeeze if single trajectory
        if num_trajectories == 1:
            draft_tokens = draft_tokens.squeeze(0)
            if final_logits is not None:
                final_logits = final_logits.squeeze(0)

        return DraftOutput(
            draft_ids=draft_tokens,
            full_sequences=result,
            draft_logits=final_logits,
            num_denoising_steps=denoising_steps,
            draft_length=draft_length,
        )

    @torch.no_grad()
    def draft_with_intermediate_states(
        self,
        prefix_ids: torch.Tensor,
        draft_length: int = 16,
        denoising_steps: int = 10,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> tuple[DraftOutput, list[torch.Tensor]]:
        """
        Draft tokens and return intermediate denoising states.

        Useful for SED (entropy-based early stopping) and RGFCD (residual guidance).
        Returns the DraftOutput plus a list of intermediate canvas states at each
        denoising step.

        Args:
            prefix_ids: 1D tensor of prefix token IDs.
            draft_length: Number of tokens to draft.
            denoising_steps: Number of DLM denoising steps.
            temperature: Sampling temperature.
            top_k: Top-k filtering.
            top_p: Top-p filtering.

        Returns:
            Tuple of (DraftOutput, list of intermediate state tensors).
        """
        temperature = temperature if temperature is not None else self.temperature
        top_k = top_k if top_k is not None else self.top_k
        top_p = top_p if top_p is not None else self.top_p

        if prefix_ids.device != torch.device(self.device):
            prefix_ids = prefix_ids.to(self.device)
        if prefix_ids.dim() == 2:
            prefix_ids = prefix_ids.squeeze(0)

        mask_token_id = self.tokenizer.mask_token_id
        masked_suffix = torch.full(
            (draft_length,), mask_token_id, dtype=torch.long, device=self.device
        )
        full_input = torch.cat([prefix_ids, masked_suffix], dim=0)

        config = DreamSamplerConfig(
            max_new_tokens=draft_length,
            steps=denoising_steps,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            alg=self.alg,
            alg_temp=self.alg_temp,
            return_dict=True,  # Enable history tracking
        )

        result: BaseSamplerOutput = self.sampler.infill(
            inputs=[full_input],
            config=config,
        )

        sequences = result.sequences
        draft_tokens = sequences[:, -draft_length:].squeeze(0)

        # Extract intermediate states (draft positions only)
        intermediate_states = []
        if result.histories is not None:
            for state in result.histories:
                intermediate_states.append(state[:, -draft_length:].squeeze(0))

        draft_output = DraftOutput(
            draft_ids=draft_tokens,
            full_sequences=sequences,
            draft_logits=None,
            num_denoising_steps=denoising_steps,
            draft_length=draft_length,
        )

        return draft_output, intermediate_states

    def get_draft_logprobs(
        self,
        draft_ids: torch.Tensor,
        prefix_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute approximate log-probabilities for draft tokens under the DLM.

        For stochastic acceptance in speculative decoding, we need q(x) from the
        draft model. This performs a single forward pass with the completed sequence
        and extracts per-token log-probs.

        Args:
            draft_ids: Draft token IDs, shape [draft_length].
            prefix_ids: Prefix token IDs, shape [prefix_length].

        Returns:
            Log-probabilities for each draft token, shape [draft_length].
        """
        if prefix_ids.device != torch.device(self.device):
            prefix_ids = prefix_ids.to(self.device)
        if draft_ids.device != torch.device(self.device):
            draft_ids = draft_ids.to(self.device)

        full_seq = torch.cat([prefix_ids, draft_ids], dim=0).unsqueeze(0)
        attention_mask = torch.ones_like(full_seq)

        with torch.no_grad():
            logits = self.model(full_seq, attention_mask).logits

        # Right-shift logits (AR convention used by Dream models)
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

        # Extract logits at draft positions
        prefix_len = prefix_ids.shape[0]
        draft_logits = logits[0, prefix_len: prefix_len + draft_ids.shape[0], :]

        # Compute log-probs for the actual draft tokens
        log_probs = torch.log_softmax(draft_logits, dim=-1)
        token_log_probs = log_probs.gather(
            dim=-1, index=draft_ids.unsqueeze(-1)
        ).squeeze(-1)

        return token_log_probs
