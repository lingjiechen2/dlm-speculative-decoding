#!/usr/bin/env python3
"""Generate roofline diagrams for RGFCD analysis.

Plots AR decode and DLM denoise data points on the same roofline model,
showing the compute gap between AR decode and the GPU peak.  Uses actual
GPU specs (A100: 312 TFLOPS, 2 TB/s; H100: 989 TFLOPS, 3.35 TB/s).

Usage:
    # From profiling data:
    python roofline_plot.py \
        --ar_profile results/ar_decode_profile.json \
        --dlm_profile results/dlm_denoise_profile.json \
        --gpu H100 \
        --output figures/roofline.pdf

    # With theoretical estimates only (no profiling data needed):
    python roofline_plot.py \
        --mode theoretical \
        --gpu H100 \
        --output figures/roofline_theoretical.pdf
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GPU specs
# ---------------------------------------------------------------------------
GPU_SPECS: dict[str, dict[str, float]] = {
    "A100": {
        "peak_tflops": 312.0,
        "hbm_bw_tb_s": 2.0,
        "label": "NVIDIA A100 80GB",
    },
    "H100": {
        "peak_tflops": 989.0,
        "hbm_bw_tb_s": 3.35,
        "label": "NVIDIA H100 80GB",
    },
}


def compute_roofline(
    ai: np.ndarray,
    peak_tflops: float,
    hbm_bw_tb_s: float,
) -> np.ndarray:
    """Compute attainable performance (TFLOPS) for given arithmetic intensities.

    roofline(AI) = min(peak_tflops, AI * hbm_bw_tb_s)
    """
    mem_bound = ai * hbm_bw_tb_s
    return np.minimum(peak_tflops, mem_bound)


def generate_theoretical_points() -> tuple[list[dict], list[dict]]:
    """Generate theoretical AR decode and DLM denoise data points.

    Returns (ar_points, dlm_points).
    """
    ar_points = []

    # AR decode: FLOPs = 2 * P * bs, bytes = 2 * P + KV_cache
    # AI = 2*P*bs / (2*P + KV), for bs=1 and small KV, AI ~ 1
    ar_configs = [
        ("Qwen2.5-7B", 7e9, [1, 2, 4, 8, 16], [256, 1024, 4096]),
        ("Qwen2.5-14B", 14e9, [1, 2, 4, 8], [256, 1024, 4096]),
        ("Qwen2.5-32B", 32e9, [1, 2, 4], [256, 1024, 4096]),
    ]

    for model_name, num_params, batch_sizes, ctx_lengths in ar_configs:
        for bs in batch_sizes:
            for ctx_len in ctx_lengths:
                flops = 2.0 * num_params * bs
                # KV cache bytes: 2 * n_layers * n_kv_heads * head_dim * ctx * bs * 2
                # Approximate: for 7B, ~28 layers, 4 kv_heads, 128 head_dim
                n_layers = {7e9: 28, 14e9: 48, 32e9: 64}[num_params]
                n_kv_heads = {7e9: 4, 14e9: 8, 32e9: 8}[num_params]
                head_dim = 128
                weight_bytes = 2.0 * num_params
                kv_bytes = 2.0 * n_layers * n_kv_heads * head_dim * ctx_len * bs * 2.0
                total_bytes = weight_bytes + kv_bytes
                ai = flops / total_bytes

                ar_points.append({
                    "model": model_name,
                    "batch_size": bs,
                    "ctx_len": ctx_len,
                    "AI": ai,
                    "flops": flops,
                    "bytes": total_bytes,
                    "type": "AR decode",
                })

    # DLM denoise: FLOPs = 2 * P * seq_len, bytes = 2*P + activations
    dlm_points = []
    dlm_configs = [
        ("Dream-7B", 7e9, 28, 3584),
        ("open-dcoder-0.5B", 0.5e9, 24, 896),
    ]
    draft_lengths = [8, 16, 32, 64]
    ctx_lengths_dlm = [256, 1024, 4096]

    for model_name, num_params, n_layers, d_model in dlm_configs:
        for K in draft_lengths:
            for ctx_len in ctx_lengths_dlm:
                seq_len = ctx_len + K
                flops = 2.0 * num_params * seq_len
                weight_bytes = 2.0 * num_params
                act_bytes = 2.0 * seq_len * d_model * 2.0 * n_layers
                total_bytes = weight_bytes + act_bytes
                ai = flops / total_bytes

                dlm_points.append({
                    "model": model_name,
                    "draft_len_K": K,
                    "ctx_len": ctx_len,
                    "AI": ai,
                    "flops": flops,
                    "bytes": total_bytes,
                    "type": "DLM denoise",
                })

    return ar_points, dlm_points


def load_profiling_points(
    ar_path: str | None,
    dlm_path: str | None,
) -> tuple[list[dict], list[dict]]:
    """Load profiling data and extract (AI, measured_tflops) points."""
    ar_points: list[dict] = []
    dlm_points: list[dict] = []

    if ar_path and Path(ar_path).exists():
        with open(ar_path) as f:
            data = json.load(f)
        for entry in data:
            measured_tflops = entry["flops"] / (entry["latency_ms"] * 1e9)
            ar_points.append({
                **entry,
                "measured_tflops": measured_tflops,
                "type": "AR decode",
            })
        logger.info("Loaded %d AR profiling points", len(ar_points))

    if dlm_path and Path(dlm_path).exists():
        with open(dlm_path) as f:
            data = json.load(f)
        for entry in data:
            measured_tflops = entry["flops_per_step"] / (entry["per_step_latency_ms"] * 1e9)
            dlm_points.append({
                **entry,
                "measured_tflops": measured_tflops,
                "type": "DLM denoise",
            })
        logger.info("Loaded %d DLM profiling points", len(dlm_points))

    return ar_points, dlm_points


def plot_roofline(
    ar_points: list[dict],
    dlm_points: list[dict],
    gpu: str,
    output_path: str,
    title: str | None = None,
    show_free_zone: bool = True,
    use_measured: bool = False,
) -> None:
    """Generate a roofline diagram with AR and DLM data points.

    Args:
        ar_points: AR decode profiling/theoretical data.
        dlm_points: DLM denoise profiling/theoretical data.
        gpu: GPU family name ('A100' or 'H100').
        output_path: File path for the output figure.
        title: Plot title override.
        show_free_zone: Whether to shade the free-compute zone.
        use_measured: If True, use measured TFLOPS; else use theoretical.
    """
    spec = GPU_SPECS[gpu]
    peak_tflops = spec["peak_tflops"]
    hbm_bw = spec["hbm_bw_tb_s"]
    crossover_ai = peak_tflops / hbm_bw

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Roofline curve
    ai_range = np.logspace(-2, 4, 1000)
    roofline_perf = compute_roofline(ai_range, peak_tflops, hbm_bw)
    ax.loglog(ai_range, roofline_perf, "k-", linewidth=2.5, label="Roofline")

    # Mark crossover point
    ax.axvline(
        crossover_ai, color="gray", linestyle="--", alpha=0.5, linewidth=1
    )
    ax.annotate(
        f"Crossover\nAI={crossover_ai:.0f}",
        xy=(crossover_ai, peak_tflops * 0.7),
        fontsize=9,
        ha="center",
        color="gray",
    )

    # Plot AR decode points
    if ar_points:
        ar_ais = [p["AI"] for p in ar_points]
        if use_measured and "measured_tflops" in ar_points[0]:
            ar_perfs = [p["measured_tflops"] for p in ar_points]
        else:
            ar_perfs = [
                compute_roofline(np.array([p["AI"]]), peak_tflops, hbm_bw)[0]
                * 0.6  # assume ~60% of roofline achieved
                for p in ar_points
            ]

        # Color by batch size
        ar_batch_sizes = [p.get("batch_size", 1) for p in ar_points]
        unique_bs = sorted(set(ar_batch_sizes))
        cmap_ar = plt.cm.Blues  # type: ignore[attr-defined]
        bs_colors = {
            bs: cmap_ar(0.3 + 0.7 * i / max(len(unique_bs) - 1, 1))
            for i, bs in enumerate(unique_bs)
        }

        for i, (ai, perf) in enumerate(zip(ar_ais, ar_perfs)):
            bs = ar_batch_sizes[i]
            ax.scatter(
                ai, perf,
                c=[bs_colors[bs]],
                marker="o", s=80, edgecolors="navy",
                linewidths=0.5, zorder=5,
            )

        # Legend entries for AR batch sizes
        for bs in unique_bs:
            ax.scatter(
                [], [], c=[bs_colors[bs]], marker="o", s=60,
                edgecolors="navy", linewidths=0.5,
                label=f"AR decode (bs={bs})",
            )

    # Plot DLM denoise points
    if dlm_points:
        dlm_ais = [p["AI"] for p in dlm_points]
        if use_measured and "measured_tflops" in dlm_points[0]:
            dlm_perfs = [p["measured_tflops"] for p in dlm_points]
        else:
            dlm_perfs = [
                compute_roofline(np.array([p["AI"]]), peak_tflops, hbm_bw)[0]
                * 0.5  # assume ~50% of roofline achieved
                for p in dlm_points
            ]

        # Color by model
        dlm_models = [p.get("model", "DLM") for p in dlm_points]
        unique_models = sorted(set(dlm_models))
        model_markers = {"Dream-7B": "^", "open-dcoder-0.5B": "s"}
        model_colors = {"Dream-7B": "red", "open-dcoder-0.5B": "orange"}

        for i, (ai, perf) in enumerate(zip(dlm_ais, dlm_perfs)):
            m = dlm_models[i]
            ax.scatter(
                ai, perf,
                c=model_colors.get(m, "red"),
                marker=model_markers.get(m, "^"),
                s=80, edgecolors="darkred", linewidths=0.5, zorder=5,
            )

        for m in unique_models:
            ax.scatter(
                [], [],
                c=model_colors.get(m, "red"),
                marker=model_markers.get(m, "^"),
                s=60, edgecolors="darkred", linewidths=0.5,
                label=f"DLM denoise ({m})",
            )

    # Shade the free-compute zone
    if show_free_zone and ar_points and dlm_points:
        ar_ai_max = max(p["AI"] for p in ar_points)
        dlm_ai_min = min(p["AI"] for p in dlm_points)
        if dlm_ai_min > ar_ai_max:
            # No overlap, show the gap
            pass
        # Shade below roofline between typical AR and DLM AI ranges
        ar_ai_typical = np.median([p["AI"] for p in ar_points if p.get("batch_size", 1) == 1])
        dlm_ai_typical = np.median([p["AI"] for p in dlm_points])

        shade_ai = np.logspace(
            np.log10(max(ar_ai_typical, 0.1)),
            np.log10(min(dlm_ai_typical * 2, crossover_ai)),
            200,
        )
        shade_perf_upper = compute_roofline(shade_ai, peak_tflops, hbm_bw)
        # Lower bound: performance actually used by AR
        shade_perf_lower = np.full_like(shade_perf_upper, peak_tflops * 0.03)

        ax.fill_between(
            shade_ai, shade_perf_lower, shade_perf_upper,
            alpha=0.12, color="green",
            label="Free compute zone",
        )

        # Arrow annotation
        mid_ai = np.sqrt(ar_ai_typical * dlm_ai_typical)
        mid_perf = compute_roofline(np.array([mid_ai]), peak_tflops, hbm_bw)[0] * 0.3
        ax.annotate(
            "RGFCD: use idle\ncompute for DLM",
            xy=(mid_ai, mid_perf),
            fontsize=10,
            ha="center",
            color="green",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="green", alpha=0.8),
        )

    # Formatting
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)", fontsize=13)
    ax.set_ylabel("Attainable Performance (TFLOPS)", fontsize=13)
    if title:
        ax.set_title(title, fontsize=14)
    else:
        ax.set_title(
            f"Roofline Model — {spec['label']}\n"
            f"Peak: {peak_tflops:.0f} TFLOPS BF16, {hbm_bw:.2f} TB/s HBM",
            fontsize=14,
        )
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim(0.01, 10000)
    ax.set_ylim(0.1, peak_tflops * 2)
    ax.grid(True, which="both", alpha=0.3)
    ax.tick_params(labelsize=11)

    plt.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Roofline plot saved to %s", output_path)


def plot_free_compute_heatmap(
    envelope_path: str,
    output_path: str,
    gpu: str = "H100",
) -> None:
    """Plot the free-compute envelope as a heatmap.

    X-axis: context length, Y-axis: batch size.
    Color: max free FLOPs (in GFLOP).
    """
    with open(envelope_path) as f:
        data = json.load(f)

    envelope = data.get("envelope", data)
    if not envelope:
        logger.warning("No envelope data found.")
        return

    # Group by AR model
    models = sorted(set(e["ar_model"] for e in envelope))
    n_models = len(models)

    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5), squeeze=False)

    for idx, model_name in enumerate(models):
        entries = [e for e in envelope if e["ar_model"] == model_name]
        batch_sizes = sorted(set(e["batch_size"] for e in entries))
        ctx_lengths = sorted(set(e["ctx_len"] for e in entries))

        # Build matrix
        matrix = np.zeros((len(batch_sizes), len(ctx_lengths)))
        for e in entries:
            bi = batch_sizes.index(e["batch_size"])
            ci = ctx_lengths.index(e["ctx_len"])
            budget_key = "max_free_flops" if "max_free_flops" in e else "max_free_flops_roofline"
            matrix[bi, ci] = e.get(budget_key, 0) / 1e9  # to GFLOP

        ax = axes[0, idx]
        im = ax.imshow(
            matrix, aspect="auto", cmap="YlOrRd_r",
            origin="lower",
        )
        ax.set_xticks(range(len(ctx_lengths)))
        ax.set_xticklabels([str(c) for c in ctx_lengths])
        ax.set_yticks(range(len(batch_sizes)))
        ax.set_yticklabels([str(b) for b in batch_sizes])
        ax.set_xlabel("Context Length")
        ax.set_ylabel("Batch Size")
        ax.set_title(f"{model_name}\nFree Compute (GFLOP)")

        # Annotate cells
        for bi in range(len(batch_sizes)):
            for ci in range(len(ctx_lengths)):
                val = matrix[bi, ci]
                ax.text(
                    ci, bi, f"{val:.0f}",
                    ha="center", va="center",
                    fontsize=9,
                    color="white" if val < matrix.max() * 0.5 else "black",
                )

        plt.colorbar(im, ax=ax, label="GFLOP")

    plt.suptitle(
        f"Free Compute Envelope (< overhead threshold) — {gpu}",
        fontsize=14, y=1.02,
    )
    plt.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Heatmap saved to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate roofline diagrams for RGFCD analysis."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="theoretical",
        choices=["theoretical", "profile"],
        help="'theoretical': use estimated data; 'profile': load from JSON.",
    )
    parser.add_argument(
        "--ar_profile",
        type=str,
        default="results/ar_decode_profile.json",
        help="AR decode profiling JSON (profile mode).",
    )
    parser.add_argument(
        "--dlm_profile",
        type=str,
        default="results/dlm_denoise_profile.json",
        help="DLM denoise profiling JSON (profile mode).",
    )
    parser.add_argument(
        "--envelope",
        type=str,
        default=None,
        help="Free compute envelope JSON (for heatmap plot).",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="H100",
        choices=list(GPU_SPECS.keys()),
        help="GPU to plot roofline for.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="figures/roofline.pdf",
        help="Output figure path.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Custom plot title.",
    )
    parser.add_argument(
        "--no_free_zone",
        action="store_true",
        help="Disable free-compute zone shading.",
    )
    args = parser.parse_args()

    # Load or generate data points
    if args.mode == "theoretical":
        ar_points, dlm_points = generate_theoretical_points()
        use_measured = False
    else:
        ar_points, dlm_points = load_profiling_points(
            args.ar_profile, args.dlm_profile
        )
        use_measured = True
        if not ar_points and not dlm_points:
            logger.warning(
                "No profiling data found. Falling back to theoretical estimates."
            )
            ar_points, dlm_points = generate_theoretical_points()
            use_measured = False

    # Generate roofline plot
    plot_roofline(
        ar_points, dlm_points,
        gpu=args.gpu,
        output_path=args.output,
        title=args.title,
        show_free_zone=not args.no_free_zone,
        use_measured=use_measured,
    )

    # Generate heatmap if envelope data is provided
    if args.envelope and Path(args.envelope).exists():
        heatmap_path = str(Path(args.output).with_suffix("")) + "_heatmap.pdf"
        plot_free_compute_heatmap(args.envelope, heatmap_path, gpu=args.gpu)


if __name__ == "__main__":
    main()
