"""Lightweight hardware performance model for free compute estimation.

The key idea: during autoregressive target decode, the GPU is heavily
memory-bandwidth-bound (especially at long context lengths due to KV cache
reads). The unused compute capacity ("free FLOPs") can be used to run DLM
denoising steps at near-zero additional wall-clock cost.

This module provides:
  - FreeComputeEstimator: Pre-calibrated lookup table mapping
    (ctx_len, batch_size) -> free_flops, with piecewise linear interpolation
    for sub-microsecond runtime queries.
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# GPU hardware specs used for analytical fallback estimates
# ---------------------------------------------------------------------------
_GPU_SPECS: dict[str, dict[str, float]] = {
    "a100": {
        "peak_flops_bf16": 312e12,   # 312 TFLOPS BF16 tensor cores
        "peak_bandwidth": 2.0e12,    # 2.0 TB/s HBM2e
        "sm_count": 108,
    },
    "h100": {
        "peak_flops_bf16": 989e12,   # 989 TFLOPS BF16 tensor cores (SXM)
        "peak_bandwidth": 3.35e12,   # 3.35 TB/s HBM3
        "sm_count": 132,
    },
    "a6000": {
        "peak_flops_bf16": 155e12,
        "peak_bandwidth": 768e9,
        "sm_count": 84,
    },
}


@dataclass
class FreeComputeEstimator:
    """Estimates available free compute budget based on current context length and batch size.

    At runtime, performs O(log N) piecewise-linear interpolation over a
    pre-calibrated lookup table, achieving <1 us query time.

    The lookup table can be populated in three ways:
      1. ``load()`` from a JSON file produced by ``calibrate_performance_model.py``.
      2. ``from_measurements()`` from raw profiling data (ar_latency, dlm_step_cost).
      3. ``from_analytical()`` using a simple roofline model (no profiling needed).

    Parameters
    ----------
    gpu_type : str
        GPU identifier ("a100", "h100"). Used for analytical fallback.
    """

    gpu_type: str = "a100"

    # Pre-calibrated lookup table: (ctx_len, batch_size) -> free_flops
    # Populated by calibration or analytical model.
    lookup_table: dict[tuple[int, int], float] = field(default_factory=dict)

    # Internal sorted structure for fast interpolation, built lazily.
    _ctx_breakpoints: dict[int, list[int]] = field(default_factory=dict, repr=False)
    _free_flops_by_bs: dict[int, list[float]] = field(default_factory=dict, repr=False)
    _slopes_by_bs: dict[int, list[float]] = field(default_factory=dict, repr=False)
    _built: bool = field(default=False, repr=False)

    # ---------------------------------------------------------------
    # Construction helpers
    # ---------------------------------------------------------------

    @classmethod
    def from_analytical(
        cls,
        gpu_type: str = "a100",
        target_params_b: float = 32.0,
        target_num_layers: int = 64,
        target_d_model: int = 5120,
        dtype_bytes: int = 2,
        batch_sizes: tuple[int, ...] = (1, 2, 4, 8),
        ctx_lens: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536),
    ) -> "FreeComputeEstimator":
        """Build estimator from a roofline model (no GPU profiling required).

        Uses the observation that single-token AR decode is memory-bound:
        the bottleneck is reading model weights + KV cache, and compute
        utilization is typically 1-5%.
        """
        specs = _GPU_SPECS.get(gpu_type, _GPU_SPECS["a100"])
        peak_flops = specs["peak_flops_bf16"]
        peak_bw = specs["peak_bandwidth"]

        table: dict[tuple[int, int], float] = {}
        for bs in batch_sizes:
            for ctx_len in ctx_lens:
                # Bytes read per token: model weights + KV cache
                weight_bytes = target_params_b * 1e9 * dtype_bytes
                kv_bytes = (
                    2 * target_num_layers * 2 * target_d_model * ctx_len * dtype_bytes * bs
                )
                total_bytes = weight_bytes + kv_bytes

                # Time = bytes / bandwidth (memory-bound regime)
                latency_s = total_bytes / peak_bw

                # FLOPs actually needed per token (2 * params * batch for matmuls)
                compute_flops = 2 * target_params_b * 1e9 * bs

                # Free FLOPs = peak_flops * latency - compute_flops
                free_flops = max(0.0, peak_flops * latency_s - compute_flops)
                table[(ctx_len, bs)] = free_flops

        est = cls(gpu_type=gpu_type, lookup_table=table)
        est._build_interpolation()
        return est

    @classmethod
    def from_measurements(
        cls,
        gpu_type: str,
        ar_latency_ms: dict[tuple[int, int], float],
        dlm_flops_per_step: float,
    ) -> "FreeComputeEstimator":
        """Build from measured AR decode latencies.

        Parameters
        ----------
        ar_latency_ms : dict
            Mapping (ctx_len, batch_size) -> mean AR decode latency in ms.
        dlm_flops_per_step : float
            Estimated FLOPs for one DLM denoising step (used to convert
            time budget to step count in ``optimal_T``).
        """
        specs = _GPU_SPECS.get(gpu_type, _GPU_SPECS["a100"])
        peak_flops = specs["peak_flops_bf16"]

        table: dict[tuple[int, int], float] = {}
        for (ctx_len, bs), lat_ms in ar_latency_ms.items():
            latency_s = lat_ms * 1e-3
            # Assume compute utilization is low (1-5%); free flops ~ peak * latency * 0.95
            # More precisely: we know the actual compute needed is small, so
            # free_flops ~ peak * latency - actual_compute. Use 95% as conservative.
            free_flops = peak_flops * latency_s * 0.95
            table[(ctx_len, bs)] = free_flops

        est = cls(gpu_type=gpu_type, lookup_table=table)
        est._build_interpolation()
        return est

    # ---------------------------------------------------------------
    # Serialization
    # ---------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save lookup table to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            "gpu_type": self.gpu_type,
            "table": {f"{k[0]},{k[1]}": v for k, v in self.lookup_table.items()},
        }
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "FreeComputeEstimator":
        """Load from a JSON file produced by ``save()`` or calibration script."""
        with open(path) as f:
            data = json.load(f)
        table: dict[tuple[int, int], float] = {}
        for key_str, val in data["table"].items():
            ctx_len, bs = key_str.split(",")
            table[(int(ctx_len), int(bs))] = float(val)
        est = cls(gpu_type=data.get("gpu_type", "a100"), lookup_table=table)
        est._build_interpolation()
        return est

    # ---------------------------------------------------------------
    # Internal: build piecewise-linear interpolation structures
    # ---------------------------------------------------------------

    def _build_interpolation(self) -> None:
        """Build sorted breakpoint arrays for O(log N) interpolation."""
        if not self.lookup_table:
            self._built = False
            return

        # Group by batch size
        by_bs: dict[int, list[tuple[int, float]]] = {}
        for (ctx_len, bs), free_flops in self.lookup_table.items():
            by_bs.setdefault(bs, []).append((ctx_len, free_flops))

        self._ctx_breakpoints = {}
        self._free_flops_by_bs = {}
        self._slopes_by_bs = {}

        for bs, pairs in by_bs.items():
            pairs.sort(key=lambda x: x[0])
            ctx_bps = [p[0] for p in pairs]
            ff_vals = [p[1] for p in pairs]

            slopes = []
            for i in range(len(ctx_bps) - 1):
                dc = ctx_bps[i + 1] - ctx_bps[i]
                df = ff_vals[i + 1] - ff_vals[i]
                slopes.append(df / dc if dc > 0 else 0.0)

            self._ctx_breakpoints[bs] = ctx_bps
            self._free_flops_by_bs[bs] = ff_vals
            self._slopes_by_bs[bs] = slopes

        self._built = True

    # ---------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------

    def estimate_free_compute(self, ctx_len: int, batch_size: int = 1) -> float:
        """Return estimated free FLOPs available during AR decode.

        Uses piecewise-linear interpolation over pre-calibrated breakpoints.
        Falls back to analytical roofline if no calibration data is available.

        Parameters
        ----------
        ctx_len : int
            Current context length (number of tokens in the KV cache).
        batch_size : int
            Current batch size for AR decode.

        Returns
        -------
        float
            Estimated free FLOPs.
        """
        if not self._built:
            self._build_interpolation()

        if not self._built:
            # Absolute fallback: analytical estimate for single query
            return self._analytical_fallback(ctx_len, batch_size)

        # Find the closest batch size we have data for
        available_bs = sorted(self._ctx_breakpoints.keys())
        bs = self._find_nearest(available_bs, batch_size)

        ctx_bps = self._ctx_breakpoints[bs]
        ff_vals = self._free_flops_by_bs[bs]
        slopes = self._slopes_by_bs[bs]

        # Piecewise-linear interpolation using bisect (O(log N))
        idx = bisect.bisect_right(ctx_bps, ctx_len) - 1
        idx = max(0, min(idx, len(ctx_bps) - 1))

        base_ff = ff_vals[idx]
        if idx < len(slopes):
            delta = ctx_len - ctx_bps[idx]
            return base_ff + slopes[idx] * delta
        return base_ff

    def optimal_T(
        self,
        ctx_len: int,
        batch_size: int,
        flops_per_step: float,
        T_min: int = 5,
        T_max: int = 50,
        overhead_tolerance: float = 0.05,
    ) -> int:
        """Compute optimal denoising steps T* for the current configuration.

        T* = min(T_max, max(T_min, floor(free_compute * (1 + overhead_tol) / flops_per_step)))

        Parameters
        ----------
        ctx_len : int
            Current context length.
        batch_size : int
            Current batch size.
        flops_per_step : float
            FLOPs required for one DLM denoising step.
        T_min : int
            Minimum denoising steps (quality floor).
        T_max : int
            Maximum denoising steps (diminishing returns cap).
        overhead_tolerance : float
            Fraction of extra latency tolerated beyond free compute (default 5%).

        Returns
        -------
        int
            Optimal number of denoising steps T*.
        """
        free_flops = self.estimate_free_compute(ctx_len, batch_size)
        budget_flops = free_flops * (1.0 + overhead_tolerance)

        if flops_per_step <= 0:
            return T_max

        T_star = int(budget_flops / flops_per_step)
        return min(T_max, max(T_min, T_star))

    # ---------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------

    @staticmethod
    def _find_nearest(sorted_vals: list[int], target: int) -> int:
        """Find the nearest value in a sorted list."""
        idx = bisect.bisect_left(sorted_vals, target)
        if idx == 0:
            return sorted_vals[0]
        if idx == len(sorted_vals):
            return sorted_vals[-1]
        before = sorted_vals[idx - 1]
        after = sorted_vals[idx]
        return before if (target - before) <= (after - target) else after

    def _analytical_fallback(self, ctx_len: int, batch_size: int) -> float:
        """Roofline-based fallback when no calibration data is available."""
        specs = _GPU_SPECS.get(self.gpu_type, _GPU_SPECS["a100"])
        peak_flops = specs["peak_flops_bf16"]
        peak_bw = specs["peak_bandwidth"]

        # Default assumptions: Qwen2.5-32B-like target
        weight_bytes = 32e9 * 2  # bf16
        kv_bytes = 2 * 64 * 2 * 5120 * ctx_len * 2 * batch_size
        total_bytes = weight_bytes + kv_bytes
        latency_s = total_bytes / peak_bw

        compute_flops = 2 * 32e9 * batch_size
        free_flops = max(0.0, peak_flops * latency_s - compute_flops)
        return free_flops
