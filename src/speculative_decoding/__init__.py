"""Core speculative decoding engine, verification strategies, and metrics."""

from src.speculative_decoding.engine import SpeculativeDecodingEngine, GenerationOutput
from src.speculative_decoding.verification import GreedyVerifier, StochasticVerifier
from src.speculative_decoding.metrics import MetricsCollector, compute_speedup

__all__ = [
    "SpeculativeDecodingEngine",
    "GenerationOutput",
    "GreedyVerifier",
    "StochasticVerifier",
    "MetricsCollector",
    "compute_speedup",
]
