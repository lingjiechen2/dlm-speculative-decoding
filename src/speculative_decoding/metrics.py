"""
Metrics for speculative decoding evaluation.

Provides:
- Mean Accepted Tokens (MAT)
- Acceptance Rate (per token and per round)
- Wall-clock speedup vs vanilla AR
- Tokens per second
- Aggregation across multiple prompts/runs
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class SingleRunMetrics:
    """Metrics from a single generation run."""

    prompt_id: str
    draft_length: int                # L configuration
    denoising_steps: int             # D configuration
    num_rounds: int                  # Number of draft-verify rounds
    total_generated_tokens: int      # Total tokens generated
    total_time_ms: float             # Total wall-clock (GPU) time
    mean_accepted_tokens: float      # MAT for this run
    acceptance_rate: float           # Overall acceptance rate
    tokens_per_second: float         # Throughput
    per_round_accepted: list[int]    # Accepted tokens per round
    per_round_draft_time_ms: list[float]   # Draft time per round
    per_round_verify_time_ms: list[float]  # Verify time per round


@dataclass
class AggregateMetrics:
    """Aggregated metrics across multiple runs."""

    draft_length: int
    denoising_steps: int
    num_runs: int

    # MAT statistics
    mat_mean: float
    mat_std: float
    mat_median: float

    # Acceptance rate statistics
    acceptance_rate_mean: float
    acceptance_rate_std: float

    # Throughput statistics
    tokens_per_second_mean: float
    tokens_per_second_std: float

    # Time statistics (ms)
    total_time_mean_ms: float
    avg_draft_time_ms: float
    avg_verify_time_ms: float

    # Speedup vs baseline
    speedup_vs_ar: Optional[float] = None


class MetricsCollector:
    """
    Collects and aggregates speculative decoding metrics across runs.

    Usage:
        collector = MetricsCollector()

        # Record individual runs
        for prompt in prompts:
            output = engine.generate(prompt, ...)
            collector.record_run(prompt_id, output, L, D)

        # Get aggregate metrics
        agg = collector.aggregate(L, D)

        # Compute speedup vs baseline
        collector.set_baseline_throughput(baseline_tps)
        speedup = collector.compute_speedup(L, D)
    """

    def __init__(self):
        self._runs: list[SingleRunMetrics] = []
        self._baseline_tokens_per_second: Optional[float] = None

    def record_run(
        self,
        prompt_id: str,
        generation_output,  # GenerationOutput from engine
        draft_length: int,
        denoising_steps: int,
    ) -> SingleRunMetrics:
        """
        Record metrics from a single generation run.

        Args:
            prompt_id: Identifier for the prompt.
            generation_output: GenerationOutput from SpeculativeDecodingEngine.
            draft_length: L configuration used.
            denoising_steps: D configuration used.

        Returns:
            SingleRunMetrics for this run.
        """
        per_round_accepted = [rm.num_accepted for rm in generation_output.round_metrics]
        per_round_draft_time = [rm.draft_time_ms for rm in generation_output.round_metrics]
        per_round_verify_time = [rm.verify_time_ms for rm in generation_output.round_metrics]

        metrics = SingleRunMetrics(
            prompt_id=prompt_id,
            draft_length=draft_length,
            denoising_steps=denoising_steps,
            num_rounds=generation_output.total_rounds,
            total_generated_tokens=generation_output.num_generated_tokens,
            total_time_ms=generation_output.total_time_ms,
            mean_accepted_tokens=generation_output.mean_accepted_tokens,
            acceptance_rate=generation_output.total_acceptance_rate,
            tokens_per_second=generation_output.tokens_per_second,
            per_round_accepted=per_round_accepted,
            per_round_draft_time_ms=per_round_draft_time,
            per_round_verify_time_ms=per_round_verify_time,
        )

        self._runs.append(metrics)
        return metrics

    def get_runs(
        self,
        draft_length: Optional[int] = None,
        denoising_steps: Optional[int] = None,
    ) -> list[SingleRunMetrics]:
        """
        Filter runs by (L, D) configuration.

        Args:
            draft_length: Filter by draft length (None = all).
            denoising_steps: Filter by denoising steps (None = all).

        Returns:
            Filtered list of SingleRunMetrics.
        """
        runs = self._runs
        if draft_length is not None:
            runs = [r for r in runs if r.draft_length == draft_length]
        if denoising_steps is not None:
            runs = [r for r in runs if r.denoising_steps == denoising_steps]
        return runs

    def aggregate(
        self,
        draft_length: int,
        denoising_steps: int,
    ) -> AggregateMetrics:
        """
        Compute aggregate metrics for a specific (L, D) configuration.

        Args:
            draft_length: Draft length L.
            denoising_steps: Denoising steps D.

        Returns:
            AggregateMetrics with mean/std/median statistics.
        """
        runs = self.get_runs(draft_length, denoising_steps)
        if not runs:
            raise ValueError(f"No runs found for L={draft_length}, D={denoising_steps}")

        mats = np.array([r.mean_accepted_tokens for r in runs])
        acc_rates = np.array([r.acceptance_rate for r in runs])
        tps_values = np.array([r.tokens_per_second for r in runs])
        total_times = np.array([r.total_time_ms for r in runs])

        # Average draft and verify times across all rounds across all runs
        all_draft_times = []
        all_verify_times = []
        for r in runs:
            all_draft_times.extend(r.per_round_draft_time_ms)
            all_verify_times.extend(r.per_round_verify_time_ms)

        avg_draft = float(np.mean(all_draft_times)) if all_draft_times else 0.0
        avg_verify = float(np.mean(all_verify_times)) if all_verify_times else 0.0

        # Compute speedup if baseline is set
        speedup = None
        if self._baseline_tokens_per_second is not None and self._baseline_tokens_per_second > 0:
            speedup = float(np.mean(tps_values)) / self._baseline_tokens_per_second

        return AggregateMetrics(
            draft_length=draft_length,
            denoising_steps=denoising_steps,
            num_runs=len(runs),
            mat_mean=float(np.mean(mats)),
            mat_std=float(np.std(mats)),
            mat_median=float(np.median(mats)),
            acceptance_rate_mean=float(np.mean(acc_rates)),
            acceptance_rate_std=float(np.std(acc_rates)),
            tokens_per_second_mean=float(np.mean(tps_values)),
            tokens_per_second_std=float(np.std(tps_values)),
            total_time_mean_ms=float(np.mean(total_times)),
            avg_draft_time_ms=avg_draft,
            avg_verify_time_ms=avg_verify,
            speedup_vs_ar=speedup,
        )

    def set_baseline_throughput(self, tokens_per_second: float) -> None:
        """
        Set the vanilla AR baseline throughput for speedup calculation.

        Args:
            tokens_per_second: Baseline AR tokens per second.
        """
        self._baseline_tokens_per_second = tokens_per_second

    def all_configs(self) -> list[tuple[int, int]]:
        """Return all unique (L, D) configurations that have been recorded."""
        configs = set()
        for r in self._runs:
            configs.add((r.draft_length, r.denoising_steps))
        return sorted(configs)

    def to_records(self) -> list[dict]:
        """
        Export all aggregated metrics as a list of dicts (for JSON/CSV export).

        Returns:
            List of dicts, one per (L, D) configuration.
        """
        records = []
        for L, D in self.all_configs():
            agg = self.aggregate(L, D)
            records.append({
                "draft_length": agg.draft_length,
                "denoising_steps": agg.denoising_steps,
                "num_runs": agg.num_runs,
                "mat_mean": agg.mat_mean,
                "mat_std": agg.mat_std,
                "mat_median": agg.mat_median,
                "acceptance_rate_mean": agg.acceptance_rate_mean,
                "acceptance_rate_std": agg.acceptance_rate_std,
                "tokens_per_second_mean": agg.tokens_per_second_mean,
                "tokens_per_second_std": agg.tokens_per_second_std,
                "total_time_mean_ms": agg.total_time_mean_ms,
                "avg_draft_time_ms": agg.avg_draft_time_ms,
                "avg_verify_time_ms": agg.avg_verify_time_ms,
                "speedup_vs_ar": agg.speedup_vs_ar,
            })
        return records

    def clear(self) -> None:
        """Clear all recorded runs."""
        self._runs.clear()


def compute_speedup(
    sd_tokens_per_second: float,
    ar_tokens_per_second: float,
) -> float:
    """
    Compute wall-clock speedup of speculative decoding vs vanilla AR.

    Args:
        sd_tokens_per_second: Speculative decoding throughput.
        ar_tokens_per_second: Vanilla AR throughput.

    Returns:
        Speedup ratio (>1 means SD is faster).
    """
    if ar_tokens_per_second <= 0:
        return 0.0
    return sd_tokens_per_second / ar_tokens_per_second


def compute_efficiency_ratio(
    mean_accepted_tokens: float,
    draft_length: int,
    denoising_steps: int,
    draft_time_ms: float,
    verify_time_ms: float,
) -> float:
    """
    Compute the efficiency ratio: effective tokens per unit GPU time.

    This metric captures the trade-off between acceptance quality and
    computational cost, useful for POCS Pareto analysis.

    Efficiency = (MAT + 1) / (draft_time + verify_time)

    The +1 accounts for the bonus token always generated.

    Args:
        mean_accepted_tokens: Average tokens accepted per round.
        draft_length: L configuration.
        denoising_steps: D configuration.
        draft_time_ms: Average draft time per round.
        verify_time_ms: Average verify time per round.

    Returns:
        Efficiency ratio (tokens per ms).
    """
    total_time = draft_time_ms + verify_time_ms
    if total_time <= 0:
        return 0.0
    return (mean_accepted_tokens + 1.0) / total_time
