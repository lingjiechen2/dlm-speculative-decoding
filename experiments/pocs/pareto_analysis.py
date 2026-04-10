"""
POCS Pareto Analysis: Extract Pareto frontier and fit D*(L) relationship.

Loads grid search results and:
1. Extracts Pareto frontier in (throughput, acceptance_rate) space
2. Fits the D*(L) relationship: D* ~ L^beta
3. Generates matplotlib plots for analysis

Usage:
    python experiments/pocs/pareto_analysis.py --results results/pocs/grid_search.json
    python experiments/pocs/pareto_analysis.py --results results/pocs/grid_search.json --output_dir results/pocs/plots/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_grid_results(results_path: str) -> dict:
    """Load grid search results JSON."""
    with open(results_path, "r") as f:
        return json.load(f)


def extract_pareto_frontier(
    points: list[dict],
    x_key: str = "tokens_per_second_mean",
    y_key: str = "acceptance_rate_mean",
    maximize_x: bool = True,
    maximize_y: bool = True,
) -> list[dict]:
    """
    Extract the Pareto frontier from a set of (L, D) configuration results.

    A point is Pareto-optimal if no other point is better in both dimensions.

    Args:
        points: List of result dicts from grid search.
        x_key: Key for the x-axis metric (e.g., throughput).
        y_key: Key for the y-axis metric (e.g., acceptance rate).
        maximize_x: Whether higher x is better.
        maximize_y: Whether higher y is better.

    Returns:
        List of Pareto-optimal points.
    """
    if not points:
        return []

    # Sort by x value
    sorted_pts = sorted(points, key=lambda p: p[x_key], reverse=maximize_x)

    pareto = []
    best_y = -float("inf") if maximize_y else float("inf")

    for pt in sorted_pts:
        y = pt[y_key]
        if (maximize_y and y > best_y) or (not maximize_y and y < best_y):
            pareto.append(pt)
            best_y = y

    return pareto


def find_optimal_d_for_each_l(
    results: list[dict],
    objective: str = "throughput",
) -> dict[int, dict]:
    """
    For each draft length L, find the optimal denoising steps D*.

    Args:
        results: Grid search results.
        objective: Optimization objective ("throughput" or "mat" or "acceptance_rate").

    Returns:
        Dict mapping L -> best configuration dict including D*.
    """
    # Group by L
    by_l: dict[int, list[dict]] = {}
    for r in results:
        L = r["draft_length"]
        if L not in by_l:
            by_l[L] = []
        by_l[L].append(r)

    obj_key_map = {
        "throughput": "tokens_per_second_mean",
        "mat": "mat_mean",
        "acceptance_rate": "acceptance_rate_mean",
    }
    obj_key = obj_key_map.get(objective, objective)

    optimal = {}
    for L, configs in sorted(by_l.items()):
        best = max(configs, key=lambda c: c[obj_key])
        optimal[L] = best

    return optimal


def fit_d_star_relationship(
    optimal_configs: dict[int, dict],
) -> dict:
    """
    Fit the D*(L) ~ L^beta power-law relationship.

    Takes the optimal D for each L from the grid search and fits:
        log(D*) = beta * log(L) + log(c)
    i.e., D*(L) = c * L^beta

    Args:
        optimal_configs: Dict mapping L -> best configuration.

    Returns:
        Dict with fitted parameters: beta, c, r_squared, and per-L data.
    """
    L_values = []
    D_star_values = []

    for L, config in sorted(optimal_configs.items()):
        L_values.append(L)
        D_star_values.append(config["denoising_steps"])

    L_arr = np.array(L_values, dtype=float)
    D_arr = np.array(D_star_values, dtype=float)

    # Fit in log-space: log(D*) = beta * log(L) + log(c)
    # Avoid log(0)
    mask = (L_arr > 0) & (D_arr > 0)
    log_L = np.log(L_arr[mask])
    log_D = np.log(D_arr[mask])

    if len(log_L) < 2:
        return {
            "beta": 0.0,
            "c": D_arr[0] if len(D_arr) > 0 else 1.0,
            "r_squared": 0.0,
            "L_values": L_values,
            "D_star_values": D_star_values,
        }

    # Linear regression in log-space
    coeffs = np.polyfit(log_L, log_D, 1)
    beta = coeffs[0]
    c = np.exp(coeffs[1])

    # R-squared
    predicted_log_D = np.polyval(coeffs, log_L)
    ss_res = np.sum((log_D - predicted_log_D) ** 2)
    ss_tot = np.sum((log_D - np.mean(log_D)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "beta": float(beta),
        "c": float(c),
        "r_squared": float(r_squared),
        "L_values": L_values,
        "D_star_values": D_star_values,
    }


def plot_grid_heatmap(
    results: list[dict],
    metric: str = "tokens_per_second_mean",
    output_path: Optional[str] = None,
    title: Optional[str] = None,
) -> None:
    """
    Plot a heatmap of a metric across the (L, D) grid.

    Args:
        results: Grid search results.
        metric: Metric key to plot.
        output_path: Path to save the plot (shows interactive if None).
        title: Plot title.
    """
    import matplotlib.pyplot as plt
    import matplotlib

    if output_path:
        matplotlib.use("Agg")

    # Extract unique L and D values
    L_values = sorted(set(r["draft_length"] for r in results))
    D_values = sorted(set(r["denoising_steps"] for r in results))

    # Build 2D grid
    grid = np.full((len(D_values), len(L_values)), np.nan)
    for r in results:
        i = D_values.index(r["denoising_steps"])
        j = L_values.index(r["draft_length"])
        grid[i, j] = r[metric]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    im = ax.imshow(grid, aspect="auto", cmap="viridis", origin="lower")

    ax.set_xticks(range(len(L_values)))
    ax.set_xticklabels(L_values)
    ax.set_yticks(range(len(D_values)))
    ax.set_yticklabels(D_values)
    ax.set_xlabel("Draft Length (L)")
    ax.set_ylabel("Denoising Steps (D)")

    metric_label = metric.replace("_", " ").title()
    ax.set_title(title or f"{metric_label} Across (L, D) Grid")

    # Annotate cells
    for i in range(len(D_values)):
        for j in range(len(L_values)):
            val = grid[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        color="white" if val < np.nanmedian(grid) else "black",
                        fontsize=8)

    plt.colorbar(im, ax=ax, label=metric_label)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved heatmap to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_pareto_frontier(
    results: list[dict],
    pareto: list[dict],
    x_key: str = "tokens_per_second_mean",
    y_key: str = "acceptance_rate_mean",
    output_path: Optional[str] = None,
) -> None:
    """
    Plot all (L, D) points with the Pareto frontier highlighted.

    Args:
        results: All grid search results.
        pareto: Pareto-optimal points.
        x_key: X-axis metric key.
        y_key: Y-axis metric key.
        output_path: Path to save the plot.
    """
    import matplotlib.pyplot as plt
    import matplotlib

    if output_path:
        matplotlib.use("Agg")

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    # Plot all points, colored by L
    L_values = sorted(set(r["draft_length"] for r in results))
    colors = plt.cm.tab10(np.linspace(0, 1, len(L_values)))

    for idx, L in enumerate(L_values):
        pts = [r for r in results if r["draft_length"] == L]
        x = [p[x_key] for p in pts]
        y = [p[y_key] for p in pts]
        ax.scatter(x, y, color=colors[idx], label=f"L={L}", s=60, alpha=0.7, zorder=2)

        # Annotate with D value
        for p in pts:
            ax.annotate(
                f"D={p['denoising_steps']}",
                (p[x_key], p[y_key]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=7,
                alpha=0.7,
            )

    # Plot Pareto frontier
    if pareto:
        pareto_sorted = sorted(pareto, key=lambda p: p[x_key])
        px = [p[x_key] for p in pareto_sorted]
        py = [p[y_key] for p in pareto_sorted]
        ax.plot(px, py, "r--", linewidth=2, label="Pareto Frontier", zorder=3)
        ax.scatter(px, py, color="red", s=120, marker="*", zorder=4)

    x_label = x_key.replace("_mean", "").replace("_", " ").title()
    y_label = y_key.replace("_mean", "").replace("_", " ").title()
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title("Speculative Decoding: (L, D) Trade-off Space with Pareto Frontier")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved Pareto plot to {output_path}")
    else:
        plt.show()

    plt.close()


def plot_d_star_fit(
    fit_result: dict,
    output_path: Optional[str] = None,
) -> None:
    """
    Plot the D*(L) power-law fit.

    Args:
        fit_result: Output from fit_d_star_relationship().
        output_path: Path to save the plot.
    """
    import matplotlib.pyplot as plt
    import matplotlib

    if output_path:
        matplotlib.use("Agg")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    L_arr = np.array(fit_result["L_values"], dtype=float)
    D_arr = np.array(fit_result["D_star_values"], dtype=float)
    beta = fit_result["beta"]
    c = fit_result["c"]
    r_sq = fit_result["r_squared"]

    # Left: Linear scale
    ax = axes[0]
    ax.scatter(L_arr, D_arr, s=80, color="blue", zorder=3, label="Data")

    # Fitted curve
    L_fit = np.linspace(min(L_arr) * 0.8, max(L_arr) * 1.2, 100)
    D_fit = c * L_fit ** beta
    ax.plot(L_fit, D_fit, "r-", linewidth=2,
            label=f"Fit: D* = {c:.2f} * L^{beta:.2f} (R2={r_sq:.3f})")

    ax.set_xlabel("Draft Length (L)")
    ax.set_ylabel("Optimal Denoising Steps (D*)")
    ax.set_title("D*(L) Relationship (Linear Scale)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: Log-log scale
    ax = axes[1]
    ax.scatter(np.log(L_arr), np.log(D_arr), s=80, color="blue", zorder=3, label="Data")

    log_L_fit = np.log(L_fit)
    log_D_fit = np.log(D_fit)
    ax.plot(log_L_fit, log_D_fit, "r-", linewidth=2,
            label=f"Slope (beta) = {beta:.3f}")

    ax.set_xlabel("log(L)")
    ax.set_ylabel("log(D*)")
    ax.set_title("D*(L) Relationship (Log-Log Scale)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle(f"POCS: Optimal Denoising Steps as a Function of Draft Length",
                 fontsize=13, y=1.02)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved D*(L) fit plot to {output_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="POCS Pareto Analysis: Extract Pareto frontier and fit D*(L)"
    )
    parser.add_argument(
        "--results", type=str, required=True,
        help="Path to grid search results JSON"
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/pocs/plots",
        help="Directory for output plots"
    )
    parser.add_argument(
        "--objective", type=str, default="throughput",
        choices=["throughput", "mat", "acceptance_rate"],
        help="Objective for finding optimal D"
    )
    parser.add_argument(
        "--no_plots", action="store_true",
        help="Skip plot generation (analysis only)"
    )

    args = parser.parse_args()

    # Load results
    print("Loading grid search results...")
    data = load_grid_results(args.results)
    results = data["results"]
    metadata = data.get("metadata", {})

    print(f"Loaded {len(results)} (L, D) configurations")
    ar_baseline_tps = metadata.get("ar_baseline_tokens_per_second", 0.0)
    if ar_baseline_tps > 0:
        print(f"AR Baseline: {ar_baseline_tps:.1f} tokens/sec")

    # Extract Pareto frontier
    print("\nExtracting Pareto frontier (throughput vs acceptance rate)...")
    pareto = extract_pareto_frontier(results)
    print(f"Found {len(pareto)} Pareto-optimal configurations:")
    for p in pareto:
        speedup_str = ""
        if p.get("speedup_vs_ar"):
            speedup_str = f", Speedup={p['speedup_vs_ar']:.2f}x"
        print(f"  L={p['draft_length']}, D={p['denoising_steps']}: "
              f"TPS={p['tokens_per_second_mean']:.1f}, "
              f"AccRate={p['acceptance_rate_mean']:.3f}, "
              f"MAT={p['mat_mean']:.2f}{speedup_str}")

    # Find optimal D for each L
    print(f"\nOptimal D* for each L (objective: {args.objective}):")
    optimal_configs = find_optimal_d_for_each_l(results, objective=args.objective)
    for L, config in sorted(optimal_configs.items()):
        print(f"  L={L}: D*={config['denoising_steps']} "
              f"(TPS={config['tokens_per_second_mean']:.1f}, "
              f"MAT={config['mat_mean']:.2f})")

    # Fit D*(L) relationship
    print("\nFitting D*(L) ~ L^beta relationship...")
    fit = fit_d_star_relationship(optimal_configs)
    print(f"  D*(L) = {fit['c']:.3f} * L^{fit['beta']:.3f}")
    print(f"  R-squared = {fit['r_squared']:.4f}")

    # Save analysis results
    analysis_output = {
        "pareto_frontier": pareto,
        "optimal_d_per_l": {str(L): config for L, config in optimal_configs.items()},
        "d_star_fit": fit,
    }
    analysis_path = os.path.join(args.output_dir, "pareto_analysis.json")
    os.makedirs(os.path.dirname(analysis_path) or ".", exist_ok=True)
    with open(analysis_path, "w") as f:
        json.dump(analysis_output, f, indent=2)
    print(f"\nAnalysis saved to {analysis_path}")

    # Generate plots
    if not args.no_plots:
        print("\nGenerating plots...")

        # Heatmap: throughput
        plot_grid_heatmap(
            results,
            metric="tokens_per_second_mean",
            output_path=os.path.join(args.output_dir, "heatmap_throughput.png"),
            title="Throughput (tokens/sec) Across (L, D) Grid",
        )

        # Heatmap: MAT
        plot_grid_heatmap(
            results,
            metric="mat_mean",
            output_path=os.path.join(args.output_dir, "heatmap_mat.png"),
            title="Mean Accepted Tokens Across (L, D) Grid",
        )

        # Heatmap: acceptance rate
        plot_grid_heatmap(
            results,
            metric="acceptance_rate_mean",
            output_path=os.path.join(args.output_dir, "heatmap_acceptance_rate.png"),
            title="Acceptance Rate Across (L, D) Grid",
        )

        # Pareto frontier plot
        plot_pareto_frontier(
            results,
            pareto,
            output_path=os.path.join(args.output_dir, "pareto_frontier.png"),
        )

        # D*(L) fit plot
        if len(fit["L_values"]) >= 2:
            plot_d_star_fit(
                fit,
                output_path=os.path.join(args.output_dir, "d_star_fit.png"),
            )

    print("\nDone!")


if __name__ == "__main__":
    main()
