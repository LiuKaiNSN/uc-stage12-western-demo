# -*- coding: utf-8 -*-
"""Stage3 supplement: 10-model external validation heatmap + macro AUC forest."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from _pub_plot_style import apply_pub_style, save_pub_figure, style_axes
from _stage3_figure_common import auc_forest_stage3, metrics_table_stage3_external

_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "metrics_light_blue",
    ["#ffffff", "#f7fbff", "#e9f2fa", "#d4e8f5", "#b9d9eb", "#8fc1de", "#6baed6", "#4292c6"],
    N=256,
)
_HEATMAP_VMIN = 0.5
_HEATMAP_VMAX = 1.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TCM Stage3 supplement: 10-model comparison")
    p.add_argument("--stage3-root", type=str, default=r"F:\KeTi\Project\TCM\output\Stage3")
    p.add_argument(
        "--out-dir",
        type=str,
        default=r"F:\KeTi\Project\Figure\Stage3_TCM\supplement",
    )
    p.add_argument(
        "--best-run-dir",
        type=str,
        default=r"F:\KeTi\Project\TCM\output\Stage3\3_run_20260611_192609",
    )
    p.add_argument("--bootstrap-iter", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def plot_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    apply_pub_style()
    metrics = ["acc", "balanced_acc", "macro_f1", "macro_auc_ovr"]
    labels = ["Accuracy", "Balanced accuracy", "Macro F1", "Macro AUC-OVR"]
    mat = df.set_index("model")[metrics].to_numpy(dtype=float)
    models = df["model"].tolist()
    fig, ax = plt.subplots(figsize=(8, max(5, 0.45 * len(models))))
    im = ax.imshow(mat, aspect="auto", cmap=_HEATMAP_CMAP, vmin=_HEATMAP_VMIN, vmax=_HEATMAP_VMAX)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    span = _HEATMAP_VMAX - _HEATMAP_VMIN
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if np.isfinite(val):
                norm_pos = (float(val) - _HEATMAP_VMIN) / span
                color = "#ffffff" if norm_pos > 0.78 else "#222222"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8, color=color)
    ax.set_title("External validation — Stage3 multiclass models (overall)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Score")
    style_axes(ax)
    fig.tight_layout()
    save_pub_figure(fig, out_path)


def plot_forest(df: pd.DataFrame, out_path: Path) -> None:
    apply_pub_style()
    df = df.sort_values("auc", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, max(4.5, 0.42 * len(df))))
    for i, row in df.iterrows():
        ax.plot([row["auc_lo"], row["auc_hi"]], [y_pos[i], y_pos[i]], color="#2166AC", linewidth=2)
        ax.scatter(row["auc"], y_pos[i], color="#2166AC", s=40, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["model"])
    ax.set_xlabel("Macro AUC-OVR (95% CI, bootstrap)")
    ax.set_title("External validation macro AUC — Stage3 models")
    ax.set_xlim(0.5, 1.0)
    style_axes(ax)
    fig.tight_layout()
    save_pub_figure(fig, out_path)


def plot_confusion_heatmap(cm_df: pd.DataFrame, out_path: Path) -> None:
    apply_pub_style()
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm_df.to_numpy(dtype=float), cmap="Blues")
    ax.set_xticks(range(len(cm_df.columns)))
    ax.set_yticks(range(len(cm_df.index)))
    ax.set_xticklabels([c.replace("pred_", "Pred ") for c in cm_df.columns], rotation=25, ha="right")
    ax.set_yticklabels([r.replace("true_", "True ") for r in cm_df.index])
    for i in range(cm_df.shape[0]):
        for j in range(cm_df.shape[1]):
            ax.text(j, i, str(int(cm_df.iloc[i, j])), ha="center", va="center", color="#111", fontsize=12)
    ax.set_title("Confusion matrix — external validation (overall)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_pub_figure(fig, out_path)


def main() -> None:
    args = parse_args()
    stage_root = Path(args.stage3_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = metrics_table_stage3_external(stage_root)
    metrics_df.to_csv(out_dir / "supplement_10model_metrics.csv", index=False, encoding="utf-8-sig")
    plot_heatmap(metrics_df, out_dir / "supplement_10model_heatmap.jpg")

    forest_df = auc_forest_stage3(stage_root, args.bootstrap_iter, args.seed)
    forest_df.to_csv(out_dir / "supplement_10model_auc_forest_data.csv", index=False, encoding="utf-8-sig")
    plot_forest(forest_df, out_dir / "supplement_10model_forest_auc.jpg")

    # Confusion matrix heatmap for best model (3_run)
    from _stage3_figure_common import load_stage3_report

    best_run = Path(args.best_run_dir)
    if best_run.is_dir():
        report = load_stage3_report(best_run)
        cm = report.get("overall", {}).get("confusion_matrix", {})
        if cm.get("matrix"):
            cm_df = pd.DataFrame(cm["matrix"], index=cm.get("rows", []), columns=cm.get("cols", []))
            plot_confusion_heatmap(cm_df, out_dir / "supplement_confusion_matrix_heatmap.jpg")

    print(f"[OK] Supplement model comparison -> {out_dir}")


if __name__ == "__main__":
    main()
