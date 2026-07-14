"""Visualizations comparing zero-shot vs few-shot performance."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import config

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"   # zero-shot
AQUA = "#1baf7a"   # few-shot


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
            "axes.edgecolor": MUTED, "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK, "axes.grid": True, "axes.axisbelow": True,
            "grid.color": GRID, "grid.linewidth": 0.8,
            "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
            "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold",
            "axes.spines.top": False, "axes.spines.right": False,
            "legend.frameon": False, "font.family": "sans-serif",
        }
    )


def _save(fig, name: str, figures_dir: Path) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_strategy_comparison(
    results: dict[str, dict], figures_dir: Path = config.FIGURES_DIR
) -> Path:
    """Grouped bars comparing zero-shot vs few-shot across metrics."""
    _apply_style()
    metrics = ["top1_accuracy", "top3_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Top-1 Acc", "Top-3 Acc", "Precision", "Recall", "F1"]
    strategies = list(results.keys())
    palette = [BLUE, AQUA]

    x = np.arange(len(metrics))
    width = 0.8 / len(strategies)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, strat in enumerate(strategies):
        vals = [results[strat][m] for m in metrics]
        offset = (i - (len(strategies) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=strat, color=palette[i % len(palette)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Zero-shot vs Few-shot Performance")
    ax.legend(loc="lower right")
    return _save(fig, "01_strategy_comparison.png", figures_dir)


def plot_confusion_matrix(
    cm, strategy: str, figures_dir: Path = config.FIGURES_DIR
) -> Path:
    """Top-1 confusion-matrix heatmap for one strategy."""
    _apply_style()
    cm = np.asarray(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    n = len(config.CATEGORIES)
    short = [c.split(" & ")[0].split(" ")[0] for c in config.CATEGORIES]
    ax.set_xticks(range(n), short, rotation=40, ha="right")
    ax.set_yticks(range(n), config.CATEGORIES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    thresh = cm.max() / 2 if cm.max() else 0.5
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                        color="white" if cm[i, j] > thresh else INK, fontsize=10)
    ax.set_title(f"Top-1 Confusion Matrix — {strategy}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, f"02_confusion_{strategy}.png", figures_dir)
