"""Adaptive T controller: adjusts DLM denoising steps per speculative decoding round.

The StepElasticController wraps a FreeComputeEstimator and provides a simple
interface for the main SD loop to query the optimal number of denoising steps
T* for the current round, given the current context length and batch size.

Key design principles:
  - Sub-microsecond query time (pre-computed lookup + interpolation).
  - Records per-round metrics for trajectory analysis and feedback loop validation.
  - Supports configurable T_min/T_max bounds and overhead tolerance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.adaptive.performance_model import FreeComputeEstimator


@dataclass
class RoundRecord:
    """Per-round metrics recorded during generation."""
    round_idx: int
    ctx_len: int
    T: int
    acceptance_rate: float
    mat: float  # Mean accepted tokens (accepted + 1 bonus)
    latency_ms: float = 0.0  # Round wall-clock time in ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "round": self.round_idx,
            "ctx_len": self.ctx_len,
            "T": self.T,
            "acceptance_rate": self.acceptance_rate,
            "mat": self.mat,
            "latency_ms": self.latency_ms,
        }


@dataclass
class StepElasticController:
    """Adapts denoising steps T per speculative decoding round.

    At each round, the controller queries the FreeComputeEstimator to
    determine how many denoising steps the DLM drafter can afford within the
    free compute budget of the AR target's decode step. The result is clamped
    to [T_min, T_max].

    Parameters
    ----------
    estimator : FreeComputeEstimator
        Pre-calibrated hardware performance model.
    flops_per_step : float
        FLOPs for one DLM denoising forward pass (on the draft block).
    T_min : int
        Minimum denoising steps (ensures baseline draft quality).
    T_max : int
        Maximum denoising steps (caps diminishing returns).
    overhead_tolerance : float
        Fraction of extra latency tolerated beyond the free compute envelope.
    """

    estimator: FreeComputeEstimator
    flops_per_step: float
    T_min: int = 5
    T_max: int = 50
    overhead_tolerance: float = 0.05

    # Per-round history for trajectory analysis
    history: list[RoundRecord] = field(default_factory=list)

    # ---------------------------------------------------------------
    # Core API
    # ---------------------------------------------------------------

    def get_T(self, current_ctx_len: int, batch_size: int = 1) -> int:
        """Get optimal denoising steps T* for this round.

        Parameters
        ----------
        current_ctx_len : int
            Current context length (total tokens generated so far + prompt).
        batch_size : int
            Current batch size for AR target decode.

        Returns
        -------
        int
            Optimal denoising steps T* in [T_min, T_max].
        """
        T_star = self.estimator.optimal_T(
            ctx_len=current_ctx_len,
            batch_size=batch_size,
            flops_per_step=self.flops_per_step,
            T_min=self.T_min,
            T_max=self.T_max,
            overhead_tolerance=self.overhead_tolerance,
        )
        return T_star

    def record(
        self,
        round_idx: int,
        ctx_len: int,
        T: int,
        acceptance_rate: float,
        mat: float,
        latency_ms: float = 0.0,
    ) -> None:
        """Record round metrics for trajectory analysis.

        Parameters
        ----------
        round_idx : int
            Drafting round index (0-based).
        ctx_len : int
            Context length at the start of this round.
        T : int
            Number of denoising steps used in this round.
        acceptance_rate : float
            Fraction of drafted tokens accepted (0 to 1).
        mat : float
            Mean accepted tokens (accepted count + 1 bonus).
        latency_ms : float
            Wall-clock time for this round in milliseconds.
        """
        rec = RoundRecord(
            round_idx=round_idx,
            ctx_len=ctx_len,
            T=T,
            acceptance_rate=acceptance_rate,
            mat=mat,
            latency_ms=latency_ms,
        )
        self.history.append(rec)

    # ---------------------------------------------------------------
    # Analysis helpers
    # ---------------------------------------------------------------

    def get_trajectory(self) -> list[dict[str, Any]]:
        """Return the recorded trajectory as a list of dicts."""
        return [r.to_dict() for r in self.history]

    def compute_feedback_gain(self) -> float | None:
        """Compute the feedback loop gain coefficient G.

        G = d(alpha)/dT * dT*/d(ctx_len)

        Uses finite differences over the recorded trajectory. Returns None
        if there are fewer than 3 rounds recorded.
        """
        if len(self.history) < 3:
            return None

        # Compute d(alpha)/dT and dT*/d(ctx_len) using finite differences
        d_alpha_dT_values = []
        d_T_d_ctx_values = []

        for i in range(1, len(self.history)):
            prev = self.history[i - 1]
            curr = self.history[i]

            dT = curr.T - prev.T
            d_ctx = curr.ctx_len - prev.ctx_len
            d_alpha = curr.acceptance_rate - prev.acceptance_rate

            if dT != 0:
                d_alpha_dT_values.append(d_alpha / dT)
            if d_ctx != 0:
                d_T_d_ctx_values.append(dT / d_ctx)

        if not d_alpha_dT_values or not d_T_d_ctx_values:
            return 0.0

        avg_d_alpha_dT = sum(d_alpha_dT_values) / len(d_alpha_dT_values)
        avg_d_T_d_ctx = sum(d_T_d_ctx_values) / len(d_T_d_ctx_values)

        return avg_d_alpha_dT * avg_d_T_d_ctx

    def summary_stats(self) -> dict[str, float]:
        """Compute summary statistics over the trajectory."""
        if not self.history:
            return {}

        T_vals = [r.T for r in self.history]
        alpha_vals = [r.acceptance_rate for r in self.history]
        mat_vals = [r.mat for r in self.history]
        ctx_vals = [r.ctx_len for r in self.history]
        lat_vals = [r.latency_ms for r in self.history if r.latency_ms > 0]

        stats = {
            "num_rounds": len(self.history),
            "T_mean": sum(T_vals) / len(T_vals),
            "T_min_observed": min(T_vals),
            "T_max_observed": max(T_vals),
            "alpha_mean": sum(alpha_vals) / len(alpha_vals),
            "alpha_first": alpha_vals[0],
            "alpha_last": alpha_vals[-1],
            "mat_mean": sum(mat_vals) / len(mat_vals),
            "mat_total": sum(mat_vals),
            "ctx_start": ctx_vals[0],
            "ctx_end": ctx_vals[-1],
        }
        if lat_vals:
            stats["latency_mean_ms"] = sum(lat_vals) / len(lat_vals)
            stats["latency_total_ms"] = sum(lat_vals)
            stats["tokens_per_sec"] = stats["mat_total"] / (stats["latency_total_ms"] / 1000.0)

        gain = self.compute_feedback_gain()
        if gain is not None:
            stats["feedback_gain_G"] = gain

        return stats

    def reset(self) -> None:
        """Clear recorded history for a new generation run."""
        self.history.clear()

    # ---------------------------------------------------------------
    # Serialization
    # ---------------------------------------------------------------

    def save_trajectory(self, path: str | Path) -> None:
        """Save trajectory to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "config": {
                "flops_per_step": self.flops_per_step,
                "T_min": self.T_min,
                "T_max": self.T_max,
                "overhead_tolerance": self.overhead_tolerance,
                "gpu_type": self.estimator.gpu_type,
            },
            "trajectory": self.get_trajectory(),
            "summary": self.summary_stats(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load_trajectory(path: str | Path) -> dict[str, Any]:
        """Load a saved trajectory file."""
        with open(path) as f:
            return json.load(f)
