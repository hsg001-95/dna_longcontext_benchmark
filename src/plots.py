"""
Publication figure generator. Purely reads from saved files in results/
to produce clean, high-resolution figures in figures/
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def setup_style():
    """Configure publication plot styling."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "lines.linewidth": 2.0
    })

def plot_tier1_benchmark(results_dir="results", output_dir="figures"):
    """Plot Tier 1 task performance (mean +- std across 3 seeds)."""
    csv_path = os.path.join(results_dir, "tier1.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping Tier 1 plot: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    if "status" in df.columns:
        df = df[df["status"] == "SUCCESS"]

    metric_col = "mcc" if "mcc" in df.columns else "score"
    df = df.drop_duplicates(subset=["model", "task", "seed"])

    if df.empty:
        return

    summary = df.groupby(["task", "model"])[metric_col].agg(["mean", "std"]).reset_index()
    tasks = sorted(summary["task"].unique())
    models = sorted(summary["model"].unique())

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    x = np.arange(len(tasks))
    width = 0.24
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    for i, model in enumerate(models):
        m_data = summary[summary["model"] == model]
        # Align with tasks
        m_dict = dict(zip(m_data["task"], zip(m_data["mean"], m_data["std"])))
        means = [m_dict.get(t, (0, 0))[0] for t in tasks]
        stds = [m_dict.get(t, (0, 0))[1] for t in tasks]

        offset = (i - (len(models) - 1) / 2) * width
        rects = ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=model,
                       color=colors[i % len(colors)], alpha=0.9, edgecolor="black", linewidth=0.8)

        # Value labels above bars
        for r, m in zip(rects, means):
            if m > 0:
                ax.annotate(f"{m:.3f}",
                            xy=(r.get_x() + r.get_width() / 2, r.get_height()),
                            xytext=(0, 5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title("Tier 1 Genomic Tasks: Matthews Correlation Coefficient (Mean ± SD across 3 Seeds)", fontweight="bold")
    ax.set_ylabel("MCC Score")
    ax.set_xlabel("Genomic Benchmark Task")
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", " ").title() for t in tasks], fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(title="Model Architecture", frameon=True)
    plt.tight_layout()

    out_file = os.path.join(output_dir, "tier1_comparison.png")
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def plot_scaling_curves(results_dir="results", output_dir="figures"):
    """Plot Peak GPU Memory and Throughput vs Sequence Length."""
    csv_path = os.path.join(results_dir, "bench.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping scaling plot: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    for model, mdf in df.groupby("model"):
        valid_mem = mdf.dropna(subset=["peak_memory_mb"])
        ax1.plot(valid_mem["sequence_length"], valid_mem["peak_memory_mb"], marker="o", label=model)

        valid_speed = mdf.dropna(subset=["throughput_tokens_sec"])
        ax2.plot(valid_speed["sequence_length"], valid_speed["throughput_tokens_sec"], marker="s", label=model)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_title("Peak GPU Memory vs Sequence Length", fontweight="bold")
    ax1.set_xlabel("Sequence Length (bp)")
    ax1.set_ylabel("Peak VRAM (MB)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.set_xscale("log", base=2)
    ax2.set_title("Throughput vs Sequence Length", fontweight="bold")
    ax2.set_xlabel("Sequence Length (bp)")
    ax2.set_ylabel("Throughput (Tokens / Sec)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_file = os.path.join(output_dir, "scaling_memory_and_speed.png")
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def plot_synthetic_probe(results_dir="results", output_dir="figures"):
    """Plot Synthetic Probe Accuracy vs Motif Distance d."""
    csv_path = os.path.join(results_dir, "probe.csv")
    if not os.path.exists(csv_path):
        print(f"Skipping probe plot: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)

    for model, mdf in df.groupby("model"):
        ax.plot(mdf["distance_bp"], mdf["accuracy"], marker="o", label=model)

    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.7, label="Chance Level")
    ax.set_xscale("log", base=10)
    ax.set_ylim(0.4, 1.05)
    ax.set_title("Synthetic Long-Distance Motif Probe Accuracy vs Distance", fontweight="bold")
    ax.set_xlabel("Distance $d$ between Planted Motif and Reporter (bp)")
    ax.set_ylabel("Binary Classification Accuracy")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    out_file = os.path.join(output_dir, "synthetic_probe.png")
    plt.savefig(out_file)
    plt.close()
    print(f"Saved: {out_file}")


def generate_all_plots(results_dir="results", output_dir="figures"):
    """Regenerate all figures purely from results/."""
    setup_style()
    os.makedirs(output_dir, exist_ok=True)
    plot_tier1_benchmark(results_dir, output_dir)
    plot_scaling_curves(results_dir, output_dir)
    plot_synthetic_probe(results_dir, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--output_dir", default="figures")
    args = parser.parse_args()
    generate_all_plots(args.results_dir, args.output_dir)
