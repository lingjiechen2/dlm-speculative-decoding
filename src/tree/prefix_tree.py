"""Trie-based prefix tree from K token sequences for tree-structured speculative decoding."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class TrieNode:
    """A single node in the prefix-sharing trie.

    Attributes:
        token_id: The vocabulary token ID stored at this node (-1 for virtual root).
        children: Mapping from token ID to child TrieNode.
        depth: Depth of this node (root children have depth 1).
        is_leaf: Whether this node terminates a trajectory.
        tree_index: Index assigned during DFS flattening (-1 until serialized).
    """

    token_id: int = -1
    children: dict[int, "TrieNode"] = field(default_factory=dict)
    depth: int = 0
    is_leaf: bool = False
    tree_index: int = -1


class PrefixTree:
    """Build a prefix-sharing trie from K token sequences.

    The trie merges common prefixes so that K parallel denoising trajectories
    share as many nodes as possible, reducing both the number of tree nodes the
    AR verifier must evaluate and the total attention mask size.
    """

    def __init__(self) -> None:
        self.root = TrieNode()
        self._num_sequences: int = 0
        self._sequence_length: int = 0
        # Cached flattened representations (populated by _serialize)
        self._flat_tokens: list[int] | None = None
        self._parent_indices: list[int] | None = None
        self._depth_indices: list[int] | None = None

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def insert(self, sequence: list[int]) -> None:
        """Insert a single token sequence into the trie."""
        node = self.root
        for pos, token in enumerate(sequence):
            if token not in node.children:
                child = TrieNode(token_id=token, depth=pos + 1)
                node.children[token] = child
            node = node.children[token]
        node.is_leaf = True
        self._invalidate_cache()

    def build_from_sequences(self, sequences: list[list[int]] | torch.Tensor) -> None:
        """Build the trie from K parallel denoising trajectories.

        Args:
            sequences: Either a list of K token-id lists, each of length L,
                       or a ``[K, L]`` int tensor.
        """
        if isinstance(sequences, torch.Tensor):
            sequences = sequences.tolist()
        self._num_sequences = len(sequences)
        self._sequence_length = len(sequences[0]) if sequences else 0
        for seq in sequences:
            self.insert(seq)

    # ------------------------------------------------------------------
    # Serialization (DFS flattening)
    # ------------------------------------------------------------------

    def _serialize(self) -> None:
        """DFS-flatten the trie and cache results."""
        flat_tokens: list[int] = []
        parent_indices: list[int] = []
        depth_indices: list[int] = []
        counter = [0]

        def _dfs(node: TrieNode, parent_idx: int) -> None:
            for _token_id, child in sorted(node.children.items()):
                idx = counter[0]
                child.tree_index = idx
                flat_tokens.append(child.token_id)
                parent_indices.append(parent_idx)
                depth_indices.append(child.depth)
                counter[0] += 1
                _dfs(child, idx)

        _dfs(self.root, -1)  # -1 means parent is the context prefix
        self._flat_tokens = flat_tokens
        self._parent_indices = parent_indices
        self._depth_indices = depth_indices

    def _invalidate_cache(self) -> None:
        self._flat_tokens = None
        self._parent_indices = None
        self._depth_indices = None

    def _ensure_serialized(self) -> None:
        if self._flat_tokens is None:
            self._serialize()

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def to_token_list(self) -> list[int]:
        """Flatten trie to a token list via DFS for AR verification."""
        self._ensure_serialized()
        assert self._flat_tokens is not None
        return list(self._flat_tokens)

    def to_token_tensor(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return the flattened token IDs as a 1-D ``LongTensor``."""
        return torch.tensor(self.to_token_list(), dtype=torch.long, device=device)

    def to_parent_indices(self) -> list[int]:
        """Return parent index for each node (needed for tree attention mask).

        A value of -1 indicates that the node's parent is the context prefix
        (i.e., the node is a child of the virtual root).
        """
        self._ensure_serialized()
        assert self._parent_indices is not None
        return list(self._parent_indices)

    def to_depth_indices(self) -> list[int]:
        """Return the depth of each node in DFS order (1-indexed)."""
        self._ensure_serialized()
        assert self._depth_indices is not None
        return list(self._depth_indices)

    @property
    def num_nodes(self) -> int:
        """Total number of (non-root) nodes in the trie."""
        self._ensure_serialized()
        assert self._flat_tokens is not None
        return len(self._flat_tokens)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Return tree statistics.

        Keys:
            total_nodes: Total unique token nodes in the tree.
            max_depth: Longest root-to-leaf path.
            width_per_level: dict mapping depth -> number of nodes at that depth.
            max_width: Maximum branching factor at any depth level.
            prefix_sharing_ratio: ``1 - num_nodes / (K * L)``.  Higher means
                more prefix sharing across trajectories.
            compression_ratio: ``num_nodes / (K * L)``.
            num_sequences: K (number of inserted trajectories).
            sequence_length: L (length of each trajectory).
            num_leaves: Number of leaf nodes.
            num_internal: Number of internal (non-leaf, non-root) nodes.
        """
        self._ensure_serialized()
        assert self._depth_indices is not None
        assert self._flat_tokens is not None

        N = len(self._flat_tokens)
        K = max(self._num_sequences, 1)
        L = max(self._sequence_length, 1)

        # Width at each depth level
        width_per_level: dict[int, int] = {}
        for d in self._depth_indices:
            width_per_level[d] = width_per_level.get(d, 0) + 1

        max_depth = max(self._depth_indices) if self._depth_indices else 0
        max_width = max(width_per_level.values()) if width_per_level else 0

        # PSR: 1 - N/(K*L).  PSR=0 means no sharing, PSR approaching 1-1/K means maximal sharing.
        psr = 1.0 - N / (K * L) if K * L > 0 else 0.0

        # Count leaves
        num_leaves = self._count_leaves(self.root)

        return {
            "total_nodes": N,
            "max_depth": max_depth,
            "width_per_level": width_per_level,
            "max_width": max_width,
            "prefix_sharing_ratio": psr,
            "compression_ratio": N / (K * L) if K * L > 0 else 1.0,
            "num_sequences": K,
            "sequence_length": L,
            "num_leaves": num_leaves,
            "num_internal": N - num_leaves,
        }

    @staticmethod
    def _count_leaves(node: TrieNode) -> int:
        if not node.children:
            return 1 if node.token_id != -1 else 0  # don't count virtual root
        total = 0
        for child in node.children.values():
            total += PrefixTree._count_leaves(child)
        if node.is_leaf and node.children:
            # Node is both a leaf of one trajectory and an internal node
            total += 1
        return total

    # ------------------------------------------------------------------
    # Utility: path enumeration
    # ------------------------------------------------------------------

    def enumerate_paths(self) -> list[list[int]]:
        """Return all root-to-leaf paths as lists of token IDs."""
        paths: list[list[int]] = []

        def _walk(node: TrieNode, path: list[int]) -> None:
            if node.is_leaf and not node.children:
                paths.append(list(path))
                return
            if node.is_leaf and node.children:
                paths.append(list(path))
            for _tok, child in sorted(node.children.items()):
                path.append(child.token_id)
                _walk(child, path)
                path.pop()

        _walk(self.root, [])
        return paths

    # ------------------------------------------------------------------
    # Children lookup for verification
    # ------------------------------------------------------------------

    def get_children_indices(self, node_index: int) -> list[int]:
        """Return the DFS indices of the children of the node at *node_index*.

        Args:
            node_index: Index in the flattened DFS order.

        Returns:
            List of child indices in the flattened order.
        """
        self._ensure_serialized()
        assert self._parent_indices is not None
        return [
            i for i, p in enumerate(self._parent_indices) if p == node_index
        ]

    def get_root_children_indices(self) -> list[int]:
        """Return DFS indices of the root's children (parent == -1)."""
        self._ensure_serialized()
        assert self._parent_indices is not None
        return [i for i, p in enumerate(self._parent_indices) if p == -1]

    def __repr__(self) -> str:
        stats = self.get_stats()
        return (
            f"PrefixTree(nodes={stats['total_nodes']}, "
            f"depth={stats['max_depth']}, "
            f"leaves={stats['num_leaves']}, "
            f"PSR={stats['prefix_sharing_ratio']:.3f})"
        )
