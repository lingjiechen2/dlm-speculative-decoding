"""
AR Verifier: Autoregressive target model wrapper with speculative decoding verification.

Supports both greedy verification (argmax match) and stochastic acceptance
(min(1, p_target/q_draft)) for speculative decoding with DLM drafters.
Uses KV cache for efficient prefix processing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer


@dataclass
class VerificationOutput:
    """Output from verification of draft tokens."""

    accepted_ids: torch.Tensor       # Accepted token IDs (prefix + accepted draft tokens + bonus)
    num_accepted: int                # Number of draft tokens accepted
    total_drafted: int               # Total number of draft tokens presented
    acceptance_mask: torch.Tensor    # Boolean mask: which draft positions were accepted
    target_logprobs: torch.Tensor    # Target model log-probs at draft positions
    bonus_token: Optional[torch.Tensor] = None  # Extra token sampled after last accepted position


class ARVerifier:
    """
    Autoregressive target model wrapper for speculative decoding verification.

    Supports:
    - Greedy verification (argmax comparison)
    - Stochastic acceptance (min(1, p_target / q_draft))
    - KV cache for efficient prefix processing
    - Qwen2.5-{7B, 14B, 32B} models

    Args:
        model_name: HuggingFace model name (e.g., "Qwen/Qwen2.5-7B")
        device: Device to load model on
        dtype: Model dtype
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B",
        device: str = "cuda:0",
        dtype: str = "float16",
    ):
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.model_name = model_name

        # Load model and tokenizer
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self.dtype,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()

        # KV cache state
        self._kv_cache = None
        self._cached_prefix_len: int = 0

    def _clear_cache(self) -> None:
        """Clear the KV cache."""
        self._kv_cache = None
        self._cached_prefix_len = 0

    @torch.no_grad()
    def _forward_with_cache(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, Optional[tuple]]:
        """
        Forward pass through the AR model, optionally using and updating KV cache.

        Args:
            input_ids: Token IDs, shape [1, seq_len].
            use_cache: Whether to use/update the KV cache.

        Returns:
            Tuple of (logits [1, seq_len, vocab_size], updated past_key_values).
        """
        outputs = self.model(
            input_ids=input_ids,
            past_key_values=self._kv_cache if use_cache else None,
            use_cache=use_cache,
        )
        return outputs.logits, outputs.past_key_values if use_cache else None

    @torch.no_grad()
    def verify(
        self,
        prefix_ids: torch.Tensor,
        draft_ids: torch.Tensor,
        strategy: str = "greedy",
        draft_logprobs: Optional[torch.Tensor] = None,
        use_cache: bool = True,
    ) -> VerificationOutput:
        """
        Verify draft tokens against the AR target model.

        Implements the core speculative decoding verification step:
        1. Run the target model on [prefix + draft_tokens] in a single forward pass
        2. Compare target model predictions with draft tokens
        3. Accept/reject using the chosen strategy

        Args:
            prefix_ids: 1D tensor of prefix token IDs.
            draft_ids: 1D tensor of draft token IDs to verify.
            strategy: "greedy" for argmax matching, "stochastic" for probabilistic acceptance.
            draft_logprobs: Log-probs from draft model (required for stochastic strategy).
            use_cache: Whether to use KV cache for prefix.

        Returns:
            VerificationOutput with accepted tokens and metrics.
        """
        if prefix_ids.device != torch.device(self.device):
            prefix_ids = prefix_ids.to(self.device)
        if draft_ids.device != torch.device(self.device):
            draft_ids = draft_ids.to(self.device)

        # Ensure 1D
        if prefix_ids.dim() == 2:
            prefix_ids = prefix_ids.squeeze(0)
        if draft_ids.dim() == 2:
            draft_ids = draft_ids.squeeze(0)

        draft_len = draft_ids.shape[0]

        # Combine prefix and draft tokens
        full_input = torch.cat([prefix_ids, draft_ids], dim=0).unsqueeze(0)  # [1, total_len]

        # Run the target model on the full sequence
        # With cache: only forward the new tokens if prefix is cached
        if use_cache and self._kv_cache is not None and self._cached_prefix_len > 0:
            # Only pass tokens after the cached prefix
            new_tokens = full_input[:, self._cached_prefix_len:]
            logits, new_cache = self._forward_with_cache(new_tokens, use_cache=True)
            self._kv_cache = new_cache
        else:
            # Forward the full sequence
            self._clear_cache()
            logits, new_cache = self._forward_with_cache(full_input, use_cache=use_cache)
            if use_cache:
                self._kv_cache = new_cache
            # logits: [1, total_len, vocab_size]

        # For full forward: logits are for all positions
        # For cached forward: logits are only for new positions
        # We need logits at positions [prefix_len-1, prefix_len, ..., prefix_len+draft_len-1]
        # These predict tokens at positions [prefix_len, prefix_len+1, ..., prefix_len+draft_len]

        if use_cache and self._cached_prefix_len > 0:
            # logits correspond to positions [cached_prefix_len, ...]
            # We need positions from (prefix_len - cached_prefix_len - 1) onward
            offset = prefix_ids.shape[0] - self._cached_prefix_len
            # Get logits that predict the draft token positions
            # Position offset-1 predicts position offset (first draft token)
            if offset > 0:
                verify_logits = logits[0, offset - 1: offset - 1 + draft_len, :]
                bonus_logits = logits[0, offset - 1 + draft_len: offset + draft_len, :]
            else:
                verify_logits = logits[0, :draft_len, :]
                bonus_logits = logits[0, draft_len: draft_len + 1, :]
        else:
            # Full forward: logits[0, prefix_len-1] predicts token at prefix_len
            prefix_len = prefix_ids.shape[0]
            verify_logits = logits[0, prefix_len - 1: prefix_len - 1 + draft_len, :]
            bonus_logits = logits[0, prefix_len - 1 + draft_len: prefix_len + draft_len, :]

        # Compute target log-probs
        target_logprobs = F.log_softmax(verify_logits, dim=-1)

        # Extract target log-probs for the draft tokens
        target_draft_logprobs = target_logprobs.gather(
            dim=-1, index=draft_ids.unsqueeze(-1)
        ).squeeze(-1)

        # Verify using the chosen strategy
        if strategy == "greedy":
            acceptance_mask, num_accepted = self._greedy_verify(
                verify_logits, draft_ids
            )
        elif strategy == "stochastic":
            if draft_logprobs is None:
                raise ValueError(
                    "draft_logprobs required for stochastic verification. "
                    "Use DLMDrafter.get_draft_logprobs() or draft with return_logits=True."
                )
            acceptance_mask, num_accepted = self._stochastic_verify(
                target_logprobs, draft_ids, draft_logprobs
            )
        else:
            raise ValueError(f"Unknown verification strategy: {strategy}")

        # Construct accepted sequence: prefix + accepted draft tokens
        accepted_draft = draft_ids[:num_accepted]
        accepted_ids = torch.cat([prefix_ids, accepted_draft], dim=0)

        # Sample a bonus token from the target model at the next position
        bonus_token = None
        if bonus_logits.numel() > 0 and num_accepted == draft_len:
            # All draft tokens accepted: sample bonus from position after last draft
            bonus_probs = F.softmax(bonus_logits[0], dim=-1)
            bonus_token = torch.argmax(bonus_probs, dim=-1).unsqueeze(0)
            accepted_ids = torch.cat([accepted_ids, bonus_token], dim=0)
        elif num_accepted < draft_len:
            # Some tokens rejected: sample from target at the rejection point
            reject_logits = verify_logits[num_accepted]
            reject_probs = F.softmax(reject_logits, dim=-1)
            bonus_token = torch.argmax(reject_probs, dim=-1).unsqueeze(0)
            accepted_ids = torch.cat([accepted_ids, bonus_token], dim=0)

        # Update cached prefix length for next call
        if use_cache:
            self._cached_prefix_len = accepted_ids.shape[0]
            # Trim cache to only keep up to accepted tokens
            # We need to rebuild cache on next call if tokens were rejected
            if num_accepted < draft_len:
                self._clear_cache()

        return VerificationOutput(
            accepted_ids=accepted_ids,
            num_accepted=num_accepted,
            total_drafted=draft_len,
            acceptance_mask=acceptance_mask,
            target_logprobs=target_draft_logprobs,
            bonus_token=bonus_token,
        )

    def _greedy_verify(
        self,
        verify_logits: torch.Tensor,
        draft_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """
        Greedy verification: accept draft tokens that match the target model's argmax.

        Accepts tokens left-to-right until the first mismatch.

        Args:
            verify_logits: Target model logits at draft positions, [draft_len, vocab_size].
            draft_ids: Draft token IDs, [draft_len].

        Returns:
            Tuple of (acceptance_mask [draft_len], num_accepted).
        """
        target_tokens = torch.argmax(verify_logits, dim=-1)  # [draft_len]
        matches = (target_tokens == draft_ids)  # [draft_len]

        # Accept contiguously from the start
        acceptance_mask = torch.zeros_like(matches)
        num_accepted = 0
        for i in range(matches.shape[0]):
            if matches[i]:
                acceptance_mask[i] = True
                num_accepted += 1
            else:
                break

        return acceptance_mask, num_accepted

    def _stochastic_verify(
        self,
        target_logprobs: torch.Tensor,
        draft_ids: torch.Tensor,
        draft_logprobs: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """
        Stochastic verification: accept with probability min(1, p_target / q_draft).

        This preserves the target distribution exactly (unlike greedy which
        is only valid for temperature=0).

        Args:
            target_logprobs: Target model log-probs at draft positions, [draft_len, vocab_size].
            draft_ids: Draft token IDs, [draft_len].
            draft_logprobs: Draft model log-probs for each draft token, [draft_len].

        Returns:
            Tuple of (acceptance_mask [draft_len], num_accepted).
        """
        draft_len = draft_ids.shape[0]

        # Get target log-probs for the actual draft tokens
        target_token_logprobs = target_logprobs.gather(
            dim=-1, index=draft_ids.unsqueeze(-1)
        ).squeeze(-1)  # [draft_len]

        # Acceptance probability: min(1, p_target(x) / q_draft(x))
        log_ratio = target_token_logprobs - draft_logprobs
        acceptance_prob = torch.clamp(torch.exp(log_ratio), max=1.0)

        # Sample acceptance decisions
        uniform_samples = torch.rand_like(acceptance_prob)
        accepted = uniform_samples < acceptance_prob

        # Accept contiguously from the start
        acceptance_mask = torch.zeros(draft_len, dtype=torch.bool, device=draft_ids.device)
        num_accepted = 0
        for i in range(draft_len):
            if accepted[i]:
                acceptance_mask[i] = True
                num_accepted += 1
            else:
                break

        return acceptance_mask, num_accepted

    @torch.no_grad()
    def generate_greedy(
        self,
        prefix_ids: torch.Tensor,
        max_new_tokens: int = 256,
    ) -> torch.Tensor:
        """
        Standard autoregressive greedy decoding (baseline).

        Used for comparison against speculative decoding.

        Args:
            prefix_ids: 1D tensor of prefix token IDs.
            max_new_tokens: Maximum number of tokens to generate.

        Returns:
            Full sequence tensor including prefix and generated tokens.
        """
        if prefix_ids.device != torch.device(self.device):
            prefix_ids = prefix_ids.to(self.device)
        if prefix_ids.dim() == 1:
            prefix_ids = prefix_ids.unsqueeze(0)

        generated = self.model.generate(
            input_ids=prefix_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )

        return generated.squeeze(0)
