#!/usr/bin/env python3
"""Log and visualize per-round SED trajectory: (ctx_len, T*, acceptance_rate, MAT).

This module provides:
  - TrajectoryTracker: records per-round metrics during SED generation
  - Visualization of the positive feedback loop signature
  - Computation of the feedback gain coefficient G = d(alpha)/dT * dT*/d(ctx_len)

Usage as a script:
    python experiments/sed/trajectory_tracker.py \
        --trajectory_file results/sed/trajectory_sed.json \
        --baseline_files results/sed/trajectory_T10.json results/sed/trajectory_T20.json \
        --output_dir results/sed/trajectory_plots

Usage as a library:
    tracker = TrajectoryTracker(name="SED")
    for round_idx in range(num_rounds):
        tracker.record(round_idx, ctx_len, T_star, accepted, acceptance_rate, mat, latency_ms)
    tracker.save("trajectory.json")
    tracker.plot("plots/")
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@dataclass
class TrajectoryTracker:
    """Record and analyze per-round SED trajectory metrics.

    Tracks the positive feedback loop by logging at each drafting round:
    (round_idx, context_length, T*, accepted_count, acceptance_rate, MAT, latency_ms).
    """

    name: str = "SED"
    entries: list[dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        round_idx: int,
        ctx_len: int,
        T: int,
        accepted: int,
        acceptance_rate: float,
        mat: float,
        latency_ms: float = 0.0,
    ) -> None:
        """Record metrics for a single drafting round."""
        self.entries.append({
            "round": round_idx,
            "ctx_len": ctx_len,
            "T": T,
            "accepted": accepted,
            "acceptance_rate": acceptance_rate,
            "mat": mat,
            "latency_ms": latency_ms,
        })

    def reset(self) -> None:
        """Clear all recorded entries."""
        self.entries.clear()

    # ---------------------------------------------------------------
    # Analysis
    # ---------------------------------------------------------------

    def compute_feedback_gain(self, window: int = 5) -> list[float]:
        """Compute rolling feedback gain G = d(alpha)/dT * dT*/d(ctx_len).

        Uses a sliding window of `window` rounds for smoothing.

        Returns
        -------
        list[float]
            Gain values at each round (starting from round `window`).
        """
        if len(self.entries) < window + 1:
            return []

        gains = []
        for i in range(window, len(self.entries)):
            # Window: [i - window, i]
            prev = self.entries[i - window]
            curr = self.entries[i]

            dT = curr["T"] - prev["T"]
            d_ctx = curr["ctx_len"] - prev["ctx_len"]
            d_alpha = curr["acceptance_rate"] - prev["acceptance_rate"]

            d_alpha_dT = d_alpha / dT if dT != 0 else 0.0
            dT_d_ctx = dT / d_ctx if d_ctx != 0 else 0.0
            G = d_alpha_dT * dT_d_ctx
            gains.append(G)

        return gains

    def compute_context_growth_rate(self) -> list[float]:
        """Compute tokens added per round (context growth rate)."""
        rates = []
        for i in range(1, len(self.entries)):
            delta = self.entries[i]["ctx_len"] - self.entries[i - 1]["ctx_len"]
            rates.append(delta)
        return rates

    def summary(self) -> dict[str, Any]:
        """Compute summary statistics for the trajectory."""
        if not self.entries:
            return {"name": self.name, "num_rounds": 0}

        T_vals = [e["T"] for e in self.entries]
        alpha_vals = [e["acceptance_rate"] for e in self.entries]
        mat_vals = [e["mat"] for e in self.entries]
        ctx_vals = [e["ctx_len"] for e in self.entries]
        lat_vals = [e["latency_ms"] for e in self.entries if e["latency_ms"] > 0]

        gains = self.compute_feedback_gain()

        stats: dict[str, Any] = {
            "name": self.name,
            "num_rounds": len(self.entries),
            "T_mean": float(np.mean(T_vals)),
            "T_range": [int(min(T_vals)), int(max(T_vals))],
            "alpha_mean": float(np.mean(alpha_vals)),
            "alpha_first_10": float(np.mean(alpha_vals[:10])) if len(alpha_vals) >= 10 else float(np.mean(alpha_vals)),
            "alpha_last_10": float(np.mean(alpha_vals[-10:])) if len(alpha_vals) >= 10 else float(np.mean(alpha_vals)),
            "alpha_improvement": float(np.mean(alpha_vals[-10:]) - np.mean(alpha_vals[:10])) if len(alpha_vals) >= 20 else 0.0,
            "mat_mean": float(np.mean(mat_vals)),
            "mat_total": float(sum(mat_vals)),
            "ctx_start": int(ctx_vals[0]),
            "ctx_end": int(ctx_vals[-1]),
        }

        if lat_vals:
            stats["total_time_ms"] = float(sum(lat_vals))
            stats["tokens_per_sec"] = stats["mat_total"] / (stats["total_time_ms"] / 1000.0)

        if gains:
            stats["feedback_gain_mean"] = float(np.mean(gains))
            stats["feedback_gain_max"] = float(max(gains))

        growth = self.compute_context_growth_rate()
        if growth:
            stats["growth_rate_mean"] = float(np.mean(growth))
            stats["growth_rate_first_10"] = float(np.mean(growth[:10])) if len(growth) >= 10 else float(np.mean(growth))
            stats["growth_rate_last_10"] = float(np.mean(growth[-10:])) if len(growth) >= 10 else float(np.mean(growth))
            stats["growth_acceleration"] = stats.get("growth_rate_last_10", 0) - stats.get("growth_rate_first_10", 0)

        return stats

    # ---------------------------------------------------------------
    # Serialization
    # ---------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save trajectory to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "name": self.name,
            "entries": self.entries,
            "summary": self.summary(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "TrajectoryTracker":
        """Load trajectory from JSON."""
        with open(path) as f:
            data = json.load(f)
        tracker = cls(name=data.get("name", "loaded"))
        tracker.entries = data.get("entries", [])
        return tracker

    # ---------------------------------------------------------------
    # Plotting
    # ---------------------------------------------------------------

    def plot(self, output_dir: str | Path, baselines: list["TrajectoryTracker"] | None = None) -> None:
        """Generate trajectory plots.

        Parameters
        ----------
        output_dir : str | Path
            Directory to save plots.
        baselines : list[TrajectoryTracker], optional
            Baseline trajectories (e.g., fixed-T) to compare against.
        """
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available, skipping plots.")
            return

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        all_trackers = [self] + (baselines or [])
        colors = plt.cm.tab10(np.linspace(0, 1, len(all_trackers)))

        # --- Plot 1: Multi-panel trajectory ---
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)

        for idx, tracker in enumerate(all_trackers):
            if not tracker.entries:
                continue
            rounds = [e["round"] for e in tracker.entries]
            color = colors[idx]
            label = tracker.name

            # Top-left: Context length
            axes[0, 0].plot(rounds, [e["ctx_len"] for e in tracker.entries],
                           label=label, color=color, linewidth=2)
            axes[0, 0].set_ylabel("Context Length", fontsize=12)
            axes[0, 0].set_title("Context Growth", fontsize=13)

            # Top-right: T*
            axes[0, 1].plot(rounds, [e["T"] for e in tracker.entries],
                           label=label, color=color, linewidth=2)
            axes[0, 1].set_ylabel("Denoising Steps (T*)", fontsize=12)
            axes[0, 1].set_title("Adaptive T", fontsize=13)

            # Bottom-left: Acceptance rate
            axes[1, 0].plot(rounds, [e["acceptance_rate"] for e in tracker.entries],
                           label=label, color=color, linewidth=2, alpha=0.7)
            # Add smoothed version
            alpha_vals = np.array([e["acceptance_rate"] for e in tracker.entries])
            if len(alpha_vals) > 5:
                smoothed = np.convolve(alpha_vals, np.ones(5) / 5, mode="valid")
                axes[1, 0].plot(rounds[2:-2], smoothed, color=color, linewidth=2.5)
            axes[1, 0].set_ylabel("Acceptance Rate", fontsize=12)
            axes[1, 0].set_xlabel("Round", fontsize=12)
            axes[1, 0].set_title("Acceptance Rate", fontsize=13)

            # Bottom-right: MAT
            axes[1, 1].plot(rounds, [e["mat"] for e in tracker.entries],
                           label=label, color=color, linewidth=2, alpha=0.7)
            mat_vals = np.array([e["mat"] for e in tracker.entries])
            if len(mat_vals) > 5:
                smoothed = np.convolve(mat_vals, np.ones(5) / 5, mode="valid")
                axes[1, 1].plot(rounds[2:-2], smoothed, color=color, linewidth=2.5)
            axes[1, 1].set_ylabel("Mean Accepted Tokens", fontsize=12)
            axes[1, 1].set_xlabel("Round", fontsize=12)
            axes[1, 1].set_title("MAT per Round", fontsize=13)

        for ax in axes.flat:
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)

        fig.suptitle("SED Trajectory During Generation", fontsize=16, fontweight="bold")
        fig.tight_layout()
        fig.savefig(output_dir / "trajectory_panels.png", dpi=150)
        plt.close(fig)

        # --- Plot 2: Feedback loop visualization ---
        if len(self.entries) > 10:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))

            ctx_vals = np.array([e["ctx_len"] for e in self.entries])
            T_vals = np.array([e["T"] for e in self.entries])
            alpha_vals = np.array([e["acceptance_rate"] for e in self.entries])

            # ctx -> T*
            axes[0].scatter(ctx_vals, T_vals, c="steelblue", alpha=0.6, s=20)
            z = np.polyfit(ctx_vals, T_vals, 2)
            p = np.poly1d(z)
            x_smooth = np.linspace(ctx_vals.min(), ctx_vals.max(), 200)
            axes[0].plot(x_smooth, p(x_smooth), "r-", linewidth=2, label="Quadratic fit")
            axes[0].set_xlabel("Context Length", fontsize=12)
            axes[0].set_ylabel("T*", fontsize=12)
            axes[0].set_title("Free Compute -> T*", fontsize=13)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # T* -> alpha
            axes[1].scatter(T_vals, alpha_vals, c="darkorange", alpha=0.6, s=20)
            axes[1].set_xlabel("T*", fontsize=12)
            axes[1].set_ylabel("Acceptance Rate", fontsize=12)
            axes[1].set_title("More Steps -> Better Quality", fontsize=13)
            axes[1].grid(True, alpha=0.3)

            # Feedback gain over time
            gains = self.compute_feedback_gain(window=5)
            if gains:
                gain_rounds = list(range(5, 5 + len(gains)))
                axes[2].plot(gain_rounds, gains, "g-", linewidth=2)
                axes[2].axhline(y=0, color="k", linewidth=0.5, linestyle="--")
                axes[2].set_xlabel("Round", fontsize=12)
                axes[2].set_ylabel("Feedback Gain G", fontsize=12)
                axes[2].set_title("Feedback Loop Strength", fontsize=13)
                axes[2].grid(True, alpha=0.3)

            fig.suptitle("Positive Feedback Loop Analysis", fontsize=16, fontweight="bold")
            fig.tight_layout()
            fig.savefig(output_dir / "feedback_loop.png", dpi=150)
            plt.close(fig)

        # --- Plot 3: Context growth acceleration ---
        growth_rates = self.compute_context_growth_rate()
        if growth_rates and len(growth_rates) > 5:
            fig, ax = plt.subplots(figsize=(10, 5))
            rounds = list(range(1, len(growth_rates) + 1))
            ax.bar(rounds, growth_rates, alpha=0.5, color="steelblue", label="Per-round growth")
            # Rolling average
            window = 5
            rolling = np.convolve(growth_rates, np.ones(window) / window, mode="valid")
            ax.plot(
                rounds[window // 2 : window // 2 + len(rolling)],
                rolling, "r-", linewidth=2, label=f"Rolling avg (w={window})",
            )
            ax.set_xlabel("Round", fontsize=12)
            ax.set_ylabel("Tokens Added", fontsize=12)
            ax.set_title("Context Growth Rate (Acceleration = Positive Feedback)", fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(output_dir / "growth_rate.png", dpi=150)
            plt.close(fig)

        print(f"Trajectory plots saved to: {output_dir}")


# ---------------------------------------------------------------------------
# CLI for post-hoc analysis
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Analyze and visualize SED trajectory logs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--trajectory_file", type=str, required=True,
        help="Path to the main (SED) trajectory JSON file.",
    )
    parser.add_argument(
        "--baseline_files", type=str, nargs="*", default=[],
        help="Paths to baseline trajectory JSON files for comparison.",
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/sed/trajectory_plots",
        help="Directory for output plots.",
    )

    args = parser.parse_args()

    # Load main trajectory
    print(f"Loading SED trajectory: {args.trajectory_file}")
    sed_tracker = TrajectoryTracker.load(args.trajectory_file)
    summary = sed_tracker.summary()
    print(f"  Rounds: {summary['num_rounds']}")
    print(f"  T range: {summary.get('T_range', 'N/A')}")
    print(f"  Alpha mean: {summary.get('alpha_mean', 'N/A'):.3f}")
    print(f"  Alpha improvement: {summary.get('alpha_improvement', 'N/A'):.3f}")
    if "feedback_gain_mean" in summary:
        print(f"  Feedback gain G (mean): {summary['feedback_gain_mean']:.4f}")

    # Load baselines
    baselines = []
    for bf in args.baseline_files:
        print(f"Loading baseline: {bf}")
        bl = TrajectoryTracker.load(bf)
        baselines.append(bl)
        bl_summary = bl.summary()
        print(f"  {bl.name}: alpha_mean={bl_summary.get('alpha_mean', 'N/A'):.3f}")

    # Generate plots
    sed_tracker.plot(args.output_dir, baselines=baselines)

    # Print comparison table
    if baselines:
        print("\n=== Comparison Summary ===")
        all_trackers = [sed_tracker] + baselines
        header = f"{'Method':<20} {'Rounds':<8} {'T_mean':<8} {'Alpha':<8} {'MAT':<8} {'Growth/round':<12}"
        print(header)
        print("-" * len(header))
        for t in all_trackers:
            s = t.summary()
            print(
                f"{s['name']:<20} "
                f"{s['num_rounds']:<8} "
                f"{s.get('T_mean', 0):<8.1f} "
                f"{s.get('alpha_mean', 0):<8.3f} "
                f"{s.get('mat_mean', 0):<8.1f} "
                f"{s.get('growth_rate_mean', 0):<12.1f}"
            )


if __name__ == "__main__":
    main()
