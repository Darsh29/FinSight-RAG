#!/usr/bin/env python3
"""Comprehensive evaluation visualization."""
import argparse, json, sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_INPUT_DIR = PROJECT_ROOT / "results" / "evaluation"
DEFAULT_FINAL_DIR = PROJECT_ROOT / "results" / "evaluation" / "final"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "plots"
FIGURE_DPI = 150

CHUNKING_COLORS = {"hybrid": "#2563EB", "recursive": "#16A34A", "semantic": "#EA580C", "fixed_1000": "#6B7280", "fixed_512": "#9CA3AF"}
RETRIEVAL_COLORS = {"hybrid_07": "#2563EB", "hybrid_05": "#60A5FA", "hybrid_03": "#93C5FD", "dense_only": "#EA580C", "sparse_only": "#A855F7"}
DIMENSION_COLORS = {"relevance": "#2563EB", "groundedness": "#16A34A", "completeness": "#EA580C", "coherence": "#A855F7"}


def find_latest_file(directory: Path, pattern: str) -> Optional[Path]:
    """Find most recent file matching pattern."""
    files = list(directory.glob(pattern))
    return max(files, key=lambda f: f.stat().st_mtime) if files else None


def load_strategy_data(input_dir: Path) -> Optional[pd.DataFrame]:
    """Load strategy comparison CSV."""
    csv_file = find_latest_file(input_dir, "focused_strategy_comparison_*.csv")
    if csv_file is None:
        csv_file = find_latest_file(input_dir, "strategy_comparison_*.csv")
    if csv_file is None:
        print("  WARNING: No strategy comparison CSV found")
        return None
    print(f"  Loading: {csv_file.name}")
    return pd.read_csv(csv_file)


def load_final_rag_data(final_dir: Path) -> Dict:
    """Load final RAG evaluation data."""
    data = {}
    csv_file = find_latest_file(final_dir, "final_rag_scores_*.csv")
    if csv_file:
        print(f"  Loading: {csv_file.name}")
        data["scores"] = pd.read_csv(csv_file)
    json_file = find_latest_file(final_dir, "final_summary_*.json")
    if json_file:
        print(f"  Loading: {json_file.name}")
        with open(json_file, "r", encoding="utf-8") as f:
            data["summary"] = json.load(f)
    return data


def plot_strategy_scores(df: pd.DataFrame, output_dir: Path, show: bool):
    """Strategy scores horizontal bar chart."""
    if df is None: return
    fig, ax = plt.subplots(figsize=(10, 6))
    df_sorted = df.sort_values("avg_retrieval_score", ascending=True)
    colors = [CHUNKING_COLORS.get(c, "#888888") for c in df_sorted["chunking"]]
    bars = ax.barh(range(len(df_sorted)), df_sorted["avg_retrieval_score"], color=colors, edgecolor="white", linewidth=0.5)
    for bar, score in zip(bars, df_sorted["avg_retrieval_score"]):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2, f"{score:.4f}", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted["strategy_key"], fontsize=9)
    ax.set_xlabel("Average Retrieval Score", fontsize=11)
    ax.set_title("RAG Strategy Comparison - Retrieval Scores", fontsize=13, fontweight="bold")
    handles = [mpatches.Patch(color=c, label=k) for k, c in CHUNKING_COLORS.items() if k in df["chunking"].values]
    ax.legend(handles=handles, title="Chunking", loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "strategy_score_comparison.png", dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"    OK strategy_score_comparison.png")
    if show: plt.show()
    plt.close()


def plot_score_vs_latency(df: pd.DataFrame, output_dir: Path, show: bool):
    """Score vs latency scatter plot."""
    if df is None: return
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = [CHUNKING_COLORS.get(c, "#888888") for c in df["chunking"]]
    latency_sec = df["avg_total_latency_ms"] / 1000
    ax.scatter(latency_sec, df["avg_retrieval_score"], c=colors, s=150, alpha=0.8, edgecolors="white", linewidth=2)
    best_idx = df["avg_retrieval_score"].idxmax()
    ax.scatter(latency_sec.iloc[best_idx], df["avg_retrieval_score"].iloc[best_idx], marker="*", s=400, c="gold", edgecolors="black", linewidth=1.5, zorder=5, label="Best Score")
    for idx, row in df.iterrows():
        ax.annotate(row["strategy_key"], (latency_sec.iloc[idx], row["avg_retrieval_score"]), xytext=(8, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Average Latency (seconds)", fontsize=11)
    ax.set_ylabel("Average Retrieval Score", fontsize=11)
    ax.set_title("Strategy Tradeoff: Score vs Latency", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_dir / "strategy_score_vs_latency.png", dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"    OK strategy_score_vs_latency.png")
    if show: plt.show()
    plt.close()


def plot_dimension_scores(final_data: Dict, output_dir: Path, show: bool):
    """Dimension scores bar chart."""
    if "scores" not in final_data: return
    df = final_data["scores"]
    fig, ax = plt.subplots(figsize=(10, 6))
    dimensions = ["relevance", "groundedness", "completeness", "coherence"]
    means = [df[d].mean() for d in dimensions]
    stds = [df[d].std() for d in dimensions]
    colors = [DIMENSION_COLORS[d] for d in dimensions]
    bars = ax.bar(dimensions, means, yerr=stds, capsize=5, color=colors, edgecolor="white", linewidth=1)
    overall_avg = df["overall_score"].mean()
    ax.axhline(overall_avg, color="#6B7280", linestyle="--", linewidth=2, label=f"Overall Avg: {overall_avg:.2f}")
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15, f"{mean:.2f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylabel("Score (1-5)", fontsize=11)
    ax.set_title("Answer Quality by Dimension", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 5.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "final_dimension_scores.png", dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"    OK final_dimension_scores.png")
    if show: plt.show()
    plt.close()


def plot_category_scores(final_data: Dict, output_dir: Path, show: bool):
    """Category scores horizontal bar chart."""
    if "scores" not in final_data: return
    df = final_data["scores"]
    fig, ax = plt.subplots(figsize=(10, 6))
    category_stats = df.groupby("query_category").agg({"overall_score": ["mean", "count"]}).reset_index()
    category_stats.columns = ["category", "avg_score", "count"]
    category_stats = category_stats.sort_values("avg_score", ascending=True)
    cmap = plt.cm.RdYlGn
    norm_scores = (category_stats["avg_score"] - 1) / 4
    colors = [cmap(s) for s in norm_scores]
    bars = ax.barh(category_stats["category"], category_stats["avg_score"], color=colors, edgecolor="white", linewidth=0.5)
    for bar, row in zip(bars, category_stats.itertuples()):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2, f"{row.avg_score:.2f} ({row.count})", va="center", fontsize=9)
    ax.set_xlabel("Average Overall Score", fontsize=11)
    ax.set_title("Performance by Risk Category", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 5.5)
    plt.tight_layout()
    plt.savefig(output_dir / "final_category_scores.png", dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"    OK final_category_scores.png")
    if show: plt.show()
    plt.close()


def plot_ticker_category_heatmap(final_data: Dict, output_dir: Path, show: bool):
    """Ticker x category heatmap."""
    if "scores" not in final_data: return
    df = final_data["scores"]
    fig, ax = plt.subplots(figsize=(12, 10))
    pivot = df.pivot_table(values="overall_score", index="ticker", columns="query_category", aggfunc="mean")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn", linewidths=0.5, cbar_kws={"label": "Score"}, ax=ax, vmin=1, vmax=5)
    ax.set_title("Score Heatmap: Ticker x Category", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "final_ticker_category_heatmap.png", dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"    OK final_ticker_category_heatmap.png")
    if show: plt.show()
    plt.close()


def plot_radar_chart(final_data: Dict, output_dir: Path, show: bool):
    """Dimension radar chart."""
    if "scores" not in final_data: return
    df = final_data["scores"]
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    dimensions = ["Relevance", "Groundedness", "Completeness", "Coherence"]
    values = [df["relevance"].mean(), df["groundedness"].mean(), df["completeness"].mean(), df["coherence"].mean()]
    values.append(values[0])
    angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
    angles.append(angles[0])
    ax.plot(angles, values, 'o-', linewidth=2, color="#2563EB")
    ax.fill(angles, values, alpha=0.25, color="#2563EB")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dimensions, fontsize=11)
    ax.set_ylim(0, 5)
    ax.set_title("Answer Quality Dimensions", fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(output_dir / "final_dimension_radar.png", dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"    OK final_dimension_radar.png")
    if show: plt.show()
    plt.close()


def plot_executive_summary(strategy_df: pd.DataFrame, final_data: Dict, output_dir: Path, show: bool):
    """Multi-panel executive summary."""
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    if strategy_df is not None:
        top3 = strategy_df.nlargest(3, "avg_retrieval_score")
        colors = [CHUNKING_COLORS.get(c, "#888") for c in top3["chunking"]]
        bars = ax1.barh(range(3), top3["avg_retrieval_score"], color=colors)
        ax1.set_yticks(range(3))
        ax1.set_yticklabels(top3["strategy_key"], fontsize=9)
        for bar, score in zip(bars, top3["avg_retrieval_score"]):
            ax1.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2, f"{score:.4f}", va="center", fontsize=9, fontweight="bold")
    ax1.set_title("Top 3 Strategies by Score", fontsize=11, fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    if "scores" in final_data:
        df = final_data["scores"]
        dims = ["relevance", "groundedness", "completeness", "coherence"]
        means = [df[d].mean() for d in dims]
        colors = [DIMENSION_COLORS[d] for d in dims]
        bars = ax2.bar(dims, means, color=colors)
        for bar, m in zip(bars, means):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f"{m:.2f}", ha="center", fontsize=9, fontweight="bold")
        ax2.set_ylim(0, 5.5)
    ax2.set_title("Final Quality Scores", fontsize=11, fontweight="bold")

    ax3 = fig.add_subplot(gs[1, 0])
    if "scores" in final_data:
        df = final_data["scores"]
        cat_stats = df.groupby("query_category")["overall_score"].mean().sort_values(ascending=True)
        cmap = plt.cm.RdYlGn
        norm_scores = (cat_stats - 1) / 4
        colors = [cmap(s) for s in norm_scores]
        ax3.barh(cat_stats.index, cat_stats.values, color=colors)
    ax3.set_title("Performance by Category", fontsize=11, fontweight="bold")

    ax4 = fig.add_subplot(gs[1, 1])
    sizes = [750, 3150, 700]
    if "summary" in final_data:
        breakdown = final_data["summary"].get("overall_metrics", {}).get("latency_breakdown", {})
        if breakdown:
            sizes = [breakdown.get("avg_retrieval_ms", 750), breakdown.get("avg_generation_ms", 3150), breakdown.get("avg_judging_ms", 700)]
    labels = ["Retrieval", "Generation", "Judging"]
    colors = ["#2563EB", "#16A34A", "#EA580C"]
    ax4.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax4.set_title("Latency Breakdown", fontsize=11, fontweight="bold")

    fig.suptitle("FinSight RAG - Evaluation Summary", fontsize=15, fontweight="bold", y=0.98)
    plt.savefig(output_dir / "executive_summary.png", dpi=FIGURE_DPI, bbox_inches="tight")
    print(f"    OK executive_summary.png")
    if show: plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Generate evaluation visualizations")
    parser.add_argument("--input-dir", type=str, default=str(DEFAULT_INPUT_DIR))
    parser.add_argument("--final-dir", type=str, default=str(DEFAULT_FINAL_DIR))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    input_dir, final_dir, output_dir = Path(args.input_dir), Path(args.final_dir), Path(args.output_dir)
    show = not args.no_display

    print("=" * 60)
    print("FinSight RAG - Comprehensive Visualization")
    print("=" * 60)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")

    sns.set_style("whitegrid")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 10

    print("\nLoading data...")
    strategy_df = load_strategy_data(input_dir)
    final_data = load_final_rag_data(final_dir)

    print("\nGenerating visualizations...")
    plot_strategy_scores(strategy_df, output_dir, show)
    plot_score_vs_latency(strategy_df, output_dir, show)
    plot_dimension_scores(final_data, output_dir, show)
    plot_category_scores(final_data, output_dir, show)
    plot_ticker_category_heatmap(final_data, output_dir, show)
    plot_radar_chart(final_data, output_dir, show)
    plot_executive_summary(strategy_df, final_data, output_dir, show)

    print("\n" + "=" * 60)
    print(f"Visualization complete! Plots saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
