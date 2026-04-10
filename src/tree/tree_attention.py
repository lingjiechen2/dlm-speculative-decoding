"""Tree attention mask generation and token acceptance for AR verification.

The tree attention mask allows an AR verifier to evaluate all branches of a
prefix tree in a single forward pass.  Each draft token attends to:
  - All prefix (context) tokens.
  - Its ancestors in the tree (traced via parent_indices).
  - Itself.

IMPORTANT: This mask is designed for eager / SDPA attention implementations.
Flash Attention 2 does NOT support arbitrary 2-D masks; ensure the AR model
is loaded with ``attn_implementation="eager"`` or ``"sdpa"``.
"""

from __future__ import annotations

import torch

from src.tree.prefix_tree import PrefixTree


# ------------------------------------------------------------------
# Mask construction
# ------------------------------------------------------------------

def build_tree_attention_mask(
    parent_indices: list[int],
    prefix_len: int,
    depth_indices: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a 2-D boolean attention mask for tree-structured AR verification.

    Args:
        parent_indices: Parent index for each tree node.  A value of -1
            indicates that the parent is the last prefix token (i.e., the node
            is a child of the virtual root).
        prefix_len: Number of accepted prefix tokens preceding the tree.
        depth_indices: Optional depth of each tree node (1-indexed).  Used to
            compute position IDs.  If ``None``, depths are inferred by walking
            parent pointers.

    Returns:
        attention_mask: ``[total_len, total_len]`` boolean tensor where
            ``True`` means "can attend".  ``total_len = prefix_len + N``
            where N is the number of tree nodes.
        position_ids: ``[total_len]`` long tensor of position IDs.  Prefix
            tokens get ``[0 .. prefix_len-1]``.  Each tree node gets
            ``prefix_len + depth - 1`` so that nodes at the same tree depth
            share the same positional encoding.
    """
    N = len(parent_indices)
    total_len = prefix_len + N

    mask = torch.zeros(total_len, total_len, dtype=torch.bool)

    # 1) Standard causal mask for the prefix.
    for i in range(prefix_len):
        mask[i, : i + 1] = True

    # 2) Precompute ancestor set for each tree node.
    ancestor_sets: list[set[int]] = []
    for i in range(N):
        ancestors: set[int] = set()
        node = i
        while node >= 0:
            ancestors.add(node)
            node = parent_indices[node]
        ancestor_sets.append(ancestors)

    # 3) Tree-node rows: attend to full prefix + ancestors + self.
    for i in range(N):
        row = prefix_len + i
        # Attend to all prefix tokens.
        mask[row, :prefix_len] = True
        # Attend to tree ancestors (including self).
        for anc in ancestor_sets[i]:
            mask[row, prefix_len + anc] = True

    # 4) Position IDs.
    position_ids = torch.zeros(total_len, dtype=torch.long)
    position_ids[:prefix_len] = torch.arange(prefix_len)

    if depth_indices is not None:
        for i in range(N):
            position_ids[prefix_len + i] = prefix_len + depth_indices[i] - 1
    else:
        # Infer depth by walking parent pointers.
        for i in range(N):
            depth = 0
            node = i
            while node >= 0:
                depth += 1
                node = parent_indices[node]
            position_ids[prefix_len + i] = prefix_len + depth - 1

    return mask, position_ids


def mask_to_4d(mask: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert a 2-D boolean mask to a 4-D additive mask for HuggingFace models.

    HF transformer models expect ``attention_mask`` of shape
    ``[batch, 1, seq_len, seq_len]`` where attended positions are 0.0 and
    masked positions are a large negative value.

    Args:
        mask: ``[seq_len, seq_len]`` boolean tensor (True = can attend).
        dtype: Target floating-point dtype.

    Returns:
        ``[1, 1, seq_len, seq_len]`` additive mask.
    """
    # True -> 0.0, False -> -1e9
    additive = torch.where(mask, 0.0, -1e9).to(dtype)
    return additive.unsqueeze(0).unsqueeze(0)


# ------------------------------------------------------------------
# Token acceptance (greedy)
# ------------------------------------------------------------------

def extract_accepted_tokens(
    tree: PrefixTree,
    ar_logits: torch.Tensor,
    draft_tokens: list[int],
    prefix_len: int,
    verification_mode: str = "greedy",
) -> tuple[list[int], int]:
    """Given AR logits over the tree, extract the longest accepted path.

    For **greedy** verification: a draft token at tree-node *i* is accepted
    if ``argmax(ar_logits[parent_position])`` equals the draft token.  We walk
    the tree depth-first, greedily accepting along each path, and return the
    longest accepted sequence.

    The function also returns a **bonus token** — the AR model's own next-token
    prediction at the end of the longest accepted path (standard speculative
    decoding bonus).

    Args:
        tree: The :class:`PrefixTree` used for drafting.
        ar_logits: ``[1, prefix_len + N, vocab_size]`` logits from the AR
            model's forward pass with the tree attention mask.
        draft_tokens: Flat list of N token IDs (DFS order, matching the tree's
            ``to_token_list()``).
        prefix_len: Number of prefix tokens that precede the tree.
        verification_mode: ``"greedy"`` (only mode currently supported).

    Returns:
        accepted_tokens: List of accepted token IDs along the best path,
            **including** the bonus token at the end.
        n_accepted_draft: Number of draft tokens accepted (excludes the bonus
            token).
    """
    if verification_mode != "greedy":
        raise NotImplementedError(
            f"Verification mode '{verification_mode}' is not implemented. "
            "Only 'greedy' is supported."
        )

    parent_indices = tree.to_parent_indices()
    N = len(draft_tokens)

    # --- Greedy tree traversal ---
    # For each tree node, determine acceptance by comparing argmax at parent
    # position with the draft token.

    def _traverse(node_idx: int) -> list[int]:
        """Return the longest accepted path starting from *node_idx*."""
        # Determine parent logit position.
        parent_idx = parent_indices[node_idx]
        if parent_idx == -1:
            # Parent is the last prefix token.
            parent_logit_pos = prefix_len - 1
        else:
            parent_logit_pos = prefix_len + parent_idx

        target_token = ar_logits[0, parent_logit_pos].argmax(dim=-1).item()
        draft_token = draft_tokens[node_idx]

        if target_token != draft_token:
            return []

        # Accepted — continue to children.
        path = [draft_token]
        children = tree.get_children_indices(node_idx)
        if not children:
            return path

        # Try each child; pick the longest continuation.
        best_child_path: list[int] = []
        for child_idx in children:
            child_path = _traverse(child_idx)
            if len(child_path) > len(best_child_path):
                best_child_path = child_path
        path.extend(best_child_path)
        return path

    # Start from root children.
    root_children = tree.get_root_children_indices()
    best_path: list[int] = []
    best_last_accepted_idx: int = -1  # DFS index of the last accepted node

    for rc in root_children:
        candidate = _traverse(rc)
        if len(candidate) > len(best_path):
            best_path = candidate
            # Find the DFS index of the deepest accepted node along this path.
            # Walk the tree to locate it.
            best_last_accepted_idx = _find_deepest_accepted_idx(
                tree, rc, parent_indices, draft_tokens, ar_logits, prefix_len
            )

    n_accepted_draft = len(best_path)

    # Bonus token: sample from AR logits at the last accepted position.
    if best_last_accepted_idx >= 0:
        bonus_logit_pos = prefix_len + best_last_accepted_idx
    elif n_accepted_draft == 0:
        # Nothing accepted — bonus token comes from last prefix position.
        bonus_logit_pos = prefix_len - 1
    else:
        bonus_logit_pos = prefix_len - 1

    bonus_token = ar_logits[0, bonus_logit_pos].argmax(dim=-1).item()

    # Append bonus token only if we haven't already covered it.
    accepted_tokens = best_path + [bonus_token]

    return accepted_tokens, n_accepted_draft


def _find_deepest_accepted_idx(
    tree: PrefixTree,
    start_idx: int,
    parent_indices: list[int],
    draft_tokens: list[int],
    ar_logits: torch.Tensor,
    prefix_len: int,
) -> int:
    """Walk the tree greedily from *start_idx* and return the DFS index of the
    deepest accepted node."""
    parent_idx = parent_indices[start_idx]
    parent_logit_pos = (
        prefix_len - 1 if parent_idx == -1 else prefix_len + parent_idx
    )
    target = ar_logits[0, parent_logit_pos].argmax(dim=-1).item()
    if target != draft_tokens[start_idx]:
        return -1

    deepest = start_idx
    children = tree.get_children_indices(start_idx)
    for child_idx in children:
        candidate = _find_deepest_accepted_idx(
            tree, child_idx, parent_indices, draft_tokens, ar_logits, prefix_len
        )
        if candidate >= 0:
            # Compare depths: the candidate with greater depth is deeper.
            depth_indices = tree.to_depth_indices()
            if depth_indices[candidate] > depth_indices[deepest]:
                deepest = candidate
    return deepest
