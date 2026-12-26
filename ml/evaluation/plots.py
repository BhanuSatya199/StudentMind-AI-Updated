"""Generate publication-quality evaluation and EDA figures for StudentMind AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ml.config import CLASS_LABELS, FIGURES_DIR, ensure_directories

# Cohesive navy & slate scientific palette
NAVY = "#0F2A4A"
BLUE = "#1E4E79"
TEAL = "#0D9488"
RISK_COLORS = {
    "Low": "#16A34A",     # Green
    "Medium": "#EA580C",  # Orange
    "High": "#DC2626",    # Red
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def plot_class_distribution(df: pd.DataFrame, out_path: Path | None = None) -> Path:
    """Bar chart of OULAD 3-class risk label distribution."""
    ensure_directories()
    if out_path is None:
        out_path = FIGURES_DIR / "class_distribution.png"

    counts = df["risk_label"].value_counts().sort_index()
    total = int(counts.sum())
    vals = [int(counts.get(i, 0)) for i in range(3)]
    pcts = [v / total * 100 if total > 0 else 0 for v in vals]
    colors = [RISK_COLORS[lbl] for lbl in CLASS_LABELS]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bars = ax.bar(CLASS_LABELS, vals, color=colors, width=0.56, edgecolor="white", linewidth=1.2)
    for bar, v, p in zip(bars, vals, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.015,
            f"{v:,}\n({p:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_title("OULAD Academic Risk Class Distribution", color=NAVY, pad=14)
    ax.set_xlabel("Risk Category (Derived from official OULAD final_result)")
    ax.set_ylabel("Student-Module Enrollments")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        0.01,
        "Low = Distinction / Pass  |  Medium = Fail  |  High = Withdrawn",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_eda_score_and_vle(df: pd.DataFrame, out_path: Path | None = None) -> Path:
    """Side-by-side boxplot of average coursework score and VLE active days by risk class."""
    ensure_directories()
    if out_path is None:
        out_path = FIGURES_DIR / "eda_score_vs_risk.png"

    plot_df = df.copy()
    plot_df["Risk"] = plot_df["risk_label"].map({0: "Low", 1: "Medium", 2: "High"})
    palette = [RISK_COLORS[lbl] for lbl in CLASS_LABELS]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))

    sns.boxplot(
        data=plot_df.dropna(subset=["avg_assessment_score"]),
        x="Risk",
        y="avg_assessment_score",
        hue="Risk",
        order=CLASS_LABELS,
        hue_order=CLASS_LABELS,
        palette=palette,
        legend=False,
        width=0.5,
        ax=axes[0],
        fliersize=2,
        linewidth=1.1,
    )
    axes[0].set_title("Coursework Score vs. Risk Class", color=NAVY)
    axes[0].set_xlabel("Risk Category")
    axes[0].set_ylabel("Avg. Coursework Score (0–100)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    sns.boxplot(
        data=plot_df,
        x="Risk",
        y="vle_active_days",
        hue="Risk",
        order=CLASS_LABELS,
        hue_order=CLASS_LABELS,
        palette=palette,
        legend=False,
        width=0.5,
        ax=axes[1],
        fliersize=2,
        linewidth=1.1,
    )
    axes[1].set_title("VLE Active Days vs. Risk Class", color=NAVY)
    axes[1].set_xlabel("Risk Category")
    axes[1].set_ylabel("Unique Active Days (VLE)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.suptitle("Exploratory Data Analysis: OULAD Key Predictors", color=NAVY, fontweight="bold", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_model_comparison(model_results: List[Dict[str, Any]], out_path: Path | None = None) -> Path:
    """Grouped bar chart comparing CV Macro F1, Test Accuracy, Test Macro F1, and Test Weighted F1."""
    ensure_directories()
    if out_path is None:
        out_path = FIGURES_DIR / "model_comparison.png"

    names = [m["display_name"] for m in model_results]
    cv_f1 = [m["cv_summary"]["f1_macro"]["mean"] for m in model_results]
    test_acc = [m["test_metrics"]["accuracy"] for m in model_results]
    test_macro_f1 = [m["test_metrics"]["f1_macro"] for m in model_results]
    test_weighted_f1 = [m["test_metrics"]["f1_weighted"] for m in model_results]

    x = np.arange(len(names))
    w = 0.19

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    series = [
        ("CV Macro F1 (5-Fold)", cv_f1, "#64748B"),
        ("Test Accuracy", test_acc, NAVY),
        ("Test Macro F1", test_macro_f1, TEAL),
        ("Test Weighted F1", test_weighted_f1, "#3B82F6"),
    ]
    for i, (label, values, color) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, values, width=w, label=label, color=color, edgecolor="white")
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=NAVY,
                rotation=0,
            )

    ax.set_title("Model Comparison (Student-Grouped Holdout & 5-Fold Group CV)", color=NAVY, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontweight="bold", color=NAVY)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    cm: List[List[int]],
    model_name: str,
    out_path: Path | None = None,
) -> Path:
    """Heatmap of confusion matrix showing raw counts and row-normalized percentages."""
    ensure_directories()
    if out_path is None:
        out_path = FIGURES_DIR / "confusion_matrix.png"

    cm_arr = np.asarray(cm, dtype=float)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums != 0)

    annot = np.empty_like(cm_arr, dtype=object)
    for r in range(cm_arr.shape[0]):
        for c in range(cm_arr.shape[1]):
            annot[r, c] = f"{int(cm_arr[r, c]):,}\n({cm_norm[r, c] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        linewidths=1.0,
        linecolor="white",
        cbar_kws={"label": "Row Recall Proportion"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}\n(Holdout Test Set)", color=NAVY, pad=12)
    ax.set_xlabel("Predicted Risk Category")
    ax.set_ylabel("Actual Risk Category")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_feature_importance(
    importances: List[Tuple[str, float]],
    model_name: str,
    top_n: int = 15,
    out_path: Path | None = None,
) -> Path:
    """Horizontal bar chart of top feature importances."""
    ensure_directories()
    if out_path is None:
        out_path = FIGURES_DIR / "feature_importance.png"

    top = sorted(importances, key=lambda kv: kv[1], reverse=True)[:top_n]
    top = list(reversed(top))
    labels = [t[0] for t in top]
    values = [t[1] for t in top]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    bars = ax.barh(labels, values, color=BLUE, edgecolor="white", height=0.68)
    max_v = max(values) if values else 1.0
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_width() + max_v * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.4f}",
            va="center",
            fontsize=8.5,
            color=NAVY,
        )
    ax.set_title(f"Top Feature Importance — {model_name}", color=NAVY, pad=12)
    ax.set_xlabel("Importance Magnitude")
    ax.set_xlim(0, max_v * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_shap_summary(
    shap_global: List[Dict[str, Any]],
    model_name: str,
    top_n: int = 15,
    out_path: Path | None = None,
) -> Path:
    """Horizontal bar chart of global mean |SHAP| impact across classes."""
    ensure_directories()
    if out_path is None:
        out_path = FIGURES_DIR / "shap_summary.png"

    top = list(reversed(shap_global[:top_n]))
    labels = [item["feature"] for item in top]
    values = [item["mean_abs_shap"] for item in top]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    bars = ax.barh(labels, values, color=TEAL, edgecolor="white", height=0.68)
    max_v = max(values) if values else 1.0
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_width() + max_v * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.4f}",
            va="center",
            fontsize=8.5,
            color=NAVY,
        )
    ax.set_title(f"Global SHAP Feature Impact — {model_name}\n(Mean |SHAP Value| Across Risk Classes)", color=NAVY, pad=12)
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_xlim(0, max_v * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
