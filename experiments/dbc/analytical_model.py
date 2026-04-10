#!/usr/bin/env python3
"""Analytical model for Draft-by-Committee (DBC) expected MAT.

Core theoretical contribution:

    E[MAT_N] = sum_{k=1}^{K} [1 - (1 - p^k)^N]

where p is the per-token acceptance rate, K is the draft length, and N is
the number of independent trajectories from which the best is selected.

Key result: the MAT gain from best-of-N scales *logarithmically* with N:

    E[MAT_N] ~ E[MAT_1] + log(N) / log(1/p)

This module provides:
- Exact formulas for E[MAT_1] and E[MAT_N]
- Optimal (N, K) search given a compute budget
- Position-dependent acceptance model
- Plotting utilities for paper figures
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Core analytical formulas
# ---------------------------------------------------------------------------

def expected_mat_single(p: float, K: int) -> float:
    """Expected MAT for a single trajectory with per-token acceptance rate p.

    E[MAT_1] = sum_{j=1}^{K} p^j = p * (1 - p^K) / (1 - p)

    Args:
        p: Per-token acceptance probability (0 < p < 1).
        K: Draft length.

    Returns:
        Expected number of consecutively accepted tokens.
    """
    if p >= 1.0:
        return float(K)
    if p <= 0.0:
        return 0.0
    return p * (1.0 - p ** K) / (1.0 - p)


def expected_mat_best_of_n(p: float, K: int, N: int) -> float:
    """Expected MAT for best-of-N selection (oracle ranking).

    Each trajectory has accepted prefix length X_n with:
        P(X_n >= k) = p^k  for k = 1, ..., K

    Best-of-N selects max(X_1, ..., X_N):
        P(max >= k) = 1 - (1 - p^k)^N

    Therefore:
        E[MAT_N] = sum_{k=1}^{K} [1 - (1 - p^k)^N]

    Args:
        p: Per-token acceptance probability.
        K: Draft length.
        N: Number of independent trajectories.

    Returns:
        Expected MAT under oracle best-of-N selection.
    """
    if N <= 0:
        return 0.0
    if p >= 1.0:
        return float(K)
    if p <= 0.0:
        return 0.0

    mat = 0.0
    for k in range(1, K + 1):
        mat += 1.0 - (1.0 - p ** k) ** N
    return mat


def expected_mat_position_dependent(
    p_values: list[float] | np.ndarray,
    N: int,
) -> float:
    """Expected MAT with position-dependent acceptance probabilities.

    For position-dependent p_j:
        P(X >= j) = prod_{i=1}^{j} p_i

    Best-of-N:
        E[MAT_N] = sum_{j=1}^{K} [1 - (1 - prod_{i=1}^{j} p_i)^N]

    Args:
        p_values: Per-position acceptance probabilities [p_1, ..., p_K].
        N: Number of independent trajectories.

    Returns:
        Expected MAT.
    """
    mat = 0.0
    cumulative_prob = 1.0
    for j, p_j in enumerate(p_values):
        cumulative_prob *= p_j
        if cumulative_prob < 1e-15:
            break  # Remaining terms are negligible
        mat += 1.0 - (1.0 - cumulative_prob) ** N
    return mat


def mat_gain_log_approximation(p: float, N: int) -> float:
    """Approximate MAT gain from best-of-N (large-K limit).

    E[MAT_N] ~ E[MAT_1] + log(N) / log(1/p)

    Args:
        p: Per-token acceptance probability.
        N: Number of trajectories.

    Returns:
        Approximate additional tokens accepted beyond single trajectory.
    """
    if p <= 0.0 or p >= 1.0 or N <= 1:
        return 0.0
    return np.log(N) / np.log(1.0 / p)


# ---------------------------------------------------------------------------
# Throughput optimization
# ---------------------------------------------------------------------------

def throughput(
    p: float,
    N: int,
    K: int,
    draft_cost_per_step: float,
    denoising_steps: int,
    verify_cost: float,
    rank_cost: float = 0.0,
) -> float:
    """Compute DBC throughput in tokens per unit cost.

    throughput = E[MAT_N(p, K)] / total_cycle_cost

    For DBC, total_cycle_cost includes:
    - Batched DLM drafting: N trajectories share a single batch, but cost
      scales with batch size. We model this as ~ N * K * T * draft_cost_per_step
      (conservative; actual batching efficiency is sublinear).
    - Ranking: rank_cost(N) -- lightweight for non-oracle rankers.
    - Linear verification: verify_cost * K (only the best draft is verified).

    Args:
        p: Per-token acceptance probability.
        N: Number of trajectories.
        K: Draft length per trajectory.
        draft_cost_per_step: Cost per denoising step per position per trajectory.
        denoising_steps: T -- number of denoising steps.
        verify_cost: Cost per token for AR verification.
        rank_cost: Fixed cost for ranking N trajectories.

    Returns:
        Throughput (tokens per unit cost).
    """
    mat = expected_mat_best_of_n(p, K, N)
    draft_total = N * K * denoising_steps * draft_cost_per_step
    verify_total = verify_cost * K  # Linear verification of the best draft only
    total_cost = draft_total + verify_total + rank_cost
    if total_cost <= 0:
        return 0.0
    return mat / total_cost


def optimal_n_k(
    p: float,
    denoising_steps: int = 8,
    draft_cost_per_step: float = 1.0,
    verify_cost_per_token: float = 10.0,
    rank_cost: float = 0.0,
    max_N: int = 32,
    max_K: int = 64,
) -> tuple[int, int, float]:
    """Find optimal (N, K) that maximizes throughput.

    Exhaustive search over the (N, K) grid.

    Args:
        p: Per-token acceptance probability.
        denoising_steps: T -- number of denoising steps.
        draft_cost_per_step: Cost per denoising step per position per trajectory.
        verify_cost_per_token: Cost per token for AR verification.
        rank_cost: Fixed cost for ranking.
        max_N: Maximum N to search.
        max_K: Maximum K to search.

    Returns:
        (best_N, best_K, best_throughput).
    """
    best_N, best_K, best_tp = 1, 1, 0.0

    for N in range(1, max_N + 1):
        for K in range(1, max_K + 1):
            tp = throughput(
                p=p,
                N=N,
                K=K,
                draft_cost_per_step=draft_cost_per_step,
                denoising_steps=denoising_steps,
                verify_cost=verify_cost_per_token,
                rank_cost=rank_cost,
            )
            if tp > best_tp:
                best_tp = tp
                best_N = N
                best_K = K

    return best_N, best_K, best_tp


# ---------------------------------------------------------------------------
# Numerical predictions table
# ---------------------------------------------------------------------------

def print_mat_table(p: float, K: int, N_values: list[int]) -> None:
    """Print the E[MAT_N] table for given p and K."""
    print(f"\nE[MAT_N] for p={p}, K={K}:")
    print(f"{'N':>4}  {'E[MAT_N]':>10}  {'Lift vs N=1':>12}  {'Marginal':>10}")
    print("-" * 42)

    mat_1 = expected_mat_best_of_n(p, K, 1)
    prev_mat = mat_1

    for N in N_values:
        mat_n = expected_mat_best_of_n(p, K, N)
        lift = (mat_n - mat_1) / mat_1 * 100 if mat_1 > 0 else 0.0
        marginal = (mat_n - prev_mat) / max(1, N - (N_values[N_values.index(N) - 1] if N_values.index(N) > 0 else 0))
        if N == N_values[0]:
            print(f"{N:>4}  {mat_n:>10.2f}  {'--':>12}  {'--':>10}")
        else:
            print(f"{N:>4}  {mat_n:>10.2f}  {lift:>11.1f}%  {marginal:>10.2f}")
        prev_mat = mat_n


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def plot_mat_vs_n(
    p_values: list[float],
    K: int,
    N_range: list[int],
    output_path: str = "results/mat_vs_n.pdf",
) -> None:
    """Plot E[MAT_N] vs N for different acceptance rates p.

    Args:
        p_values: List of per-token acceptance probabilities to plot.
        K: Draft length.
        N_range: List of N values to evaluate.
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    for p in p_values:
        mats = [expected_mat_best_of_n(p, K, N) for N in N_range]
        ax.plot(N_range, mats, "o-", label=f"p = {p:.2f}", linewidth=2, markersize=5)

    ax.set_xlabel("Number of Trajectories (N)", fontsize=13)
    ax.set_ylabel("Expected MAT", fontsize=13)
    ax.set_title(f"Expected MAT vs N  (K = {K})", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(N_range)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_mat_gain_vs_n(
    p_values: list[float],
    K: int,
    N_range: list[int],
    output_path: str = "results/mat_gain_vs_n.pdf",
) -> None:
    """Plot MAT *gain* (over N=1) vs N, including the log(N) approximation.

    Args:
        p_values: List of per-token acceptance probabilities.
        K: Draft length.
        N_range: List of N values.
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    for p in p_values:
        mat_1 = expected_mat_best_of_n(p, K, 1)
        gains_exact = [expected_mat_best_of_n(p, K, N) - mat_1 for N in N_range]
        gains_approx = [mat_gain_log_approximation(p, N) for N in N_range]

        ax.plot(
            N_range, gains_exact, "o-",
            label=f"Exact (p={p:.2f})", linewidth=2, markersize=5,
        )
        ax.plot(
            N_range, gains_approx, "--",
            label=f"log(N)/log(1/p) (p={p:.2f})", linewidth=1.5, alpha=0.7,
        )

    ax.set_xlabel("Number of Trajectories (N)", fontsize=13)
    ax.set_ylabel("MAT Gain over N=1", fontsize=13)
    ax.set_title(f"MAT Gain vs N  (K = {K})", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_nk_frontier(
    p: float,
    denoising_steps: int = 8,
    draft_cost_per_step: float = 1.0,
    verify_cost_per_token: float = 10.0,
    max_N: int = 16,
    max_K: int = 64,
    output_path: str = "results/nk_frontier.pdf",
) -> None:
    """Plot throughput heatmap in (N, K) space and highlight the Pareto frontier.

    Args:
        p: Per-token acceptance probability.
        denoising_steps: T.
        draft_cost_per_step: Cost per step per position per trajectory.
        verify_cost_per_token: Cost per token for AR verification.
        max_N: Maximum N.
        max_K: Maximum K.
        output_path: Path to save the figure.
    """
    N_vals = list(range(1, max_N + 1))
    K_vals = list(range(1, max_K + 1))

    tp_grid = np.zeros((len(N_vals), len(K_vals)))
    for i, N in enumerate(N_vals):
        for j, K in enumerate(K_vals):
            tp_grid[i, j] = throughput(
                p=p, N=N, K=K,
                draft_cost_per_step=draft_cost_per_step,
                denoising_steps=denoising_steps,
                verify_cost=verify_cost_per_token,
            )

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    im = ax.imshow(
        tp_grid, aspect="auto", origin="lower",
        extent=[0.5, max_K + 0.5, 0.5, max_N + 0.5],
        cmap="viridis",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Throughput (tokens / cost)", fontsize=12)

    # Find and plot Pareto frontier: for each N, the K with highest throughput
    pareto_N = []
    pareto_K = []
    for i, N in enumerate(N_vals):
        best_j = int(np.argmax(tp_grid[i, :]))
        pareto_N.append(N)
        pareto_K.append(K_vals[best_j])
    ax.plot(pareto_K, pareto_N, "r*-", markersize=10, linewidth=2, label="Best K per N")

    ax.set_xlabel("Draft Length (K)", fontsize=13)
    ax.set_ylabel("Number of Trajectories (N)", fontsize=13)
    ax.set_title(f"Throughput Heatmap  (p={p}, T={denoising_steps})", fontsize=14)
    ax.legend(fontsize=11, loc="upper right")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_mat_surface(
    p: float,
    max_N: int = 16,
    max_K: int = 32,
    output_path: str = "results/mat_surface.pdf",
) -> None:
    """Plot 3D surface of E[MAT_N] as a function of (N, K).

    Args:
        p: Per-token acceptance probability.
        max_N: Maximum number of trajectories.
        max_K: Maximum draft length.
        output_path: Path to save the figure.
    """
    N_vals = np.arange(1, max_N + 1)
    K_vals = np.arange(1, max_K + 1)
    N_grid, K_grid = np.meshgrid(N_vals, K_vals, indexing="ij")

    mat_grid = np.zeros_like(N_grid, dtype=float)
    for i in range(len(N_vals)):
        for j in range(len(K_vals)):
            mat_grid[i, j] = expected_mat_best_of_n(p, int(K_vals[j]), int(N_vals[i]))

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(
        N_grid, K_grid, mat_grid,
        cmap="viridis", alpha=0.85, edgecolor="none",
    )
    fig.colorbar(surf, ax=ax, shrink=0.6, label="E[MAT_N]")

    ax.set_xlabel("N (trajectories)", fontsize=12)
    ax.set_ylabel("K (draft length)", fontsize=12)
    ax.set_zlabel("E[MAT_N]", fontsize=12)
    ax.set_title(f"Expected MAT Surface  (p = {p})", fontsize=14)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Validation against empirical data
# ---------------------------------------------------------------------------

def validate_model(
    empirical_data: dict,
    output_path: str = "results/analytical_validation.pdf",
) -> dict:
    """Validate analytical E[MAT_N] against empirical measurements.

    Args:
        empirical_data: Dict with keys:
            - "p_hat": estimated per-token acceptance probability
            - "K": draft length used
            - "measurements": list of dicts with "N" and "mat" fields

    Returns:
        Dict with R^2, MAE, and per-N comparison.
    """
    p = empirical_data["p_hat"]
    K = empirical_data["K"]
    measurements = empirical_data["measurements"]

    predicted = []
    actual = []
    N_values = []

    for m in measurements:
        N = m["N"]
        mat_actual = m["mat"]
        mat_predicted = expected_mat_best_of_n(p, K, N)
        N_values.append(N)
        predicted.append(mat_predicted)
        actual.append(mat_actual)

    predicted = np.array(predicted)
    actual = np.array(actual)

    # R^2
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # MAE
    mae = np.mean(np.abs(actual - predicted))

    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    ax.plot(N_values, actual, "bo-", label="Empirical", linewidth=2, markersize=8)
    ax.plot(N_values, predicted, "r^--", label="Predicted", linewidth=2, markersize=8)
    ax.set_xlabel("N (trajectories)", fontsize=13)
    ax.set_ylabel("E[MAT_N]", fontsize=13)
    ax.set_title(
        f"Analytical vs Empirical  (p={p:.3f}, K={K})  R²={r_squared:.3f}",
        fontsize=13,
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")

    return {
        "r_squared": r_squared,
        "mae": mae,
        "comparisons": [
            {"N": n, "predicted": p_val, "actual": a_val}
            for n, p_val, a_val in zip(N_values, predicted.tolist(), actual.tolist())
        ],
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analytical model for DBC expected MAT."
    )
    parser.add_argument(
        "--action",
        type=str,
        default="tables",
        choices=["tables", "plots", "optimize", "validate", "all"],
        help="What to compute/generate.",
    )
    parser.add_argument("--p_values", type=float, nargs="+", default=[0.6, 0.7, 0.8, 0.9])
    parser.add_argument("--K", type=int, default=16)
    parser.add_argument("--N_values", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--output_dir", type=str, default="results/dbc_analytical")
    parser.add_argument(
        "--empirical_json", type=str, default=None,
        help="Path to empirical data JSON for validation.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    if args.action in ("tables", "all"):
        for p in args.p_values:
            print_mat_table(p, args.K, args.N_values)

    if args.action in ("plots", "all"):
        plot_mat_vs_n(
            args.p_values, args.K, args.N_values,
            output_path=os.path.join(output_dir, "mat_vs_n.pdf"),
        )
        plot_mat_gain_vs_n(
            args.p_values, args.K, args.N_values,
            output_path=os.path.join(output_dir, "mat_gain_vs_n.pdf"),
        )
        for p in args.p_values:
            plot_nk_frontier(
                p, output_path=os.path.join(output_dir, f"nk_frontier_p{p:.2f}.pdf"),
            )
            plot_mat_surface(
                p, output_path=os.path.join(output_dir, f"mat_surface_p{p:.2f}.pdf"),
            )

    if args.action in ("optimize", "all"):
        print("\nOptimal (N, K) configurations:")
        print(f"{'p':>5}  {'N*':>4}  {'K*':>4}  {'Throughput':>12}")
        print("-" * 30)
        for p in args.p_values:
            best_N, best_K, best_tp = optimal_n_k(p)
            print(f"{p:>5.2f}  {best_N:>4}  {best_K:>4}  {best_tp:>12.4f}")

    if args.action in ("validate", "all") and args.empirical_json:
        with open(args.empirical_json) as f:
            empirical_data = json.load(f)
        results = validate_model(
            empirical_data,
            output_path=os.path.join(output_dir, "analytical_validation.pdf"),
        )
        print(f"\nValidation: R^2 = {results['r_squared']:.4f}, MAE = {results['mae']:.4f}")
        for comp in results["comparisons"]:
            print(f"  N={comp['N']:>3}  predicted={comp['predicted']:.3f}  actual={comp['actual']:.3f}")


if __name__ == "__main__":
    main()
