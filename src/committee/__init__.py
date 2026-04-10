"""Draft by Committee (DBC): parallel short-trajectory ensemble speculative decoding.

DBC generates N independent DLM denoising trajectories in a single batched forward
pass, ranks them using a lightweight scoring function, and selects the best draft
for linear AR verification. Only the top-ranked draft is verified -- verification
cost is O(K), not O(N*K).
"""

from src.committee.rankers import (
    BaseRanker,
    DenoisingLossRanker,
    ConvergenceRanker,
    EntropyRanker,
    MajorityVoteRanker,
    OracleRanker,
)
from src.committee.dbc_drafter import DBCDrafter

__all__ = [
    "BaseRanker",
    "DenoisingLossRanker",
    "ConvergenceRanker",
    "EntropyRanker",
    "MajorityVoteRanker",
    "OracleRanker",
    "DBCDrafter",
]
