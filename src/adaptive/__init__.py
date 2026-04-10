"""Adaptive modules for Step-Elastic Denoising (SED).

SED dynamically adjusts the number of denoising steps T per speculative decoding
round based on the available free compute budget. As context length grows, AR
target decode becomes increasingly memory-bound, leaving more compute headroom
for the DLM drafter to run additional denoising steps -- improving draft quality
at zero or near-zero wall-clock cost.
"""

from src.adaptive.performance_model import FreeComputeEstimator
from src.adaptive.step_elastic import StepElasticController

__all__ = ["FreeComputeEstimator", "StepElasticController"]
