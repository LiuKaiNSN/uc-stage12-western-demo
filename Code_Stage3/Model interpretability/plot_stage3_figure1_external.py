# -*- coding: utf-8 -*-
"""Stage3 Figure 1: OvR ROC (E1, E2, E3) + E3 vs (E1+E2) DCA."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve

from _figure_common import bootstrap_auc_ci
from _pub_plot_style import (
    COLOR_TREAT_ALL,
    COLOR_TREAT_NONE,
    COLOR_WESTERN,
    apply_pub_style,
    save_pub_figure,
    style_axes,
)
from _stage3_figure_common import class_display, load_stage3_predictions, ovr_binary_arrays


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage3 Fig1: OvR ROC + E3 DCA")
    p.add_argument(
        "--model-run-dir",
        type=str,
        default=r"F:\KeTi\Project\outputs\Stage3\3_run_20260610_212320",
    )
    p.add_argument(
        "--dca-dir",
        type=str,
        default=r"F:\KeTi\Project\outputs\Stage3\dca_batch\3_run_20260610_212320",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=r"F:\KeTi\Project\Figure\Stage3\figure1",
    )
    p.add_argument("--bootstrap-iter", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _read_operating_pt(dca_dir: Path) -> float | None:
    op = dca_dir / "operating_point.csv"
    if not op.is_file():
        return None
    df = pd.read_csv(op)
    if df.empty or "threshold" not in df.columns:
        return None
    return float(df.iloc[0]["threshold"])


def _draw_roc_ax(ax, df: pd.DataFrame, class_index: int, n_boot: int, seed: int) -> None:
    y_bin, scores = ovr_binary_arrays(df, class_index)
    auc, lo, hi = bootstrap_auc_ci(y_bin, scores, n_boot=n_boot, seed=seed)
    fpr, tpr, _ = roc_curve(y_bin, scores)
    label = class_display(str(class_index + 1))
    ax.plot(fpr, tpr, color="#2166AC", linewidth=2.2, label=f"AUC = {auc:.3f} ({lo:.3f}–{hi:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#969696", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"OvR ROC — {label}", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    style_axes(ax)


def _draw_dca_ax(ax, dca_dir: Path) -> None:
    dca = pd.read_csv(dca_dir / "dca_curve.csv")
    op_pt = _read_operating_pt(dca_dir)
    ax.plot(dca["threshold"], dca["model"], label="LightGBM", color=COLOR_WESTERN, linewidth=2.2)
    ax.plot(
        dca["threshold"],
        dca["treat_all"],
        label="Treat all",
        color=COLOR_TREAT_ALL,
        linestyle="--",
        linewidth=1.4,
    )
    ax.plot(
        dca["threshold"],
        dca["treat_none"],
        label="Treat none",
        color=COLOR_TREAT_NONE,
        linestyle=":",
        linewidth=1.4,
    )
    if op_pt is not None:
        ax.axvline(op_pt, color="#555555", linestyle="-.", linewidth=1.1, label=f"Operating pt = {op_pt:.2f}")
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title("DCA — Extensive (E3) vs Limited+Intermediate (E1+E2)", fontsize=10)
    ax.legend(loc="best", fontsize=7)
    style_axes(ax)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.model_run_dir)
    dca_dir = Path(args.dca_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_stage3_predictions(run_dir)
    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    _draw_roc_ax(axes[0, 0], df, 0, args.bootstrap_iter, args.seed)
    _draw_roc_ax(axes[0, 1], df, 1, args.bootstrap_iter, args.seed + 11)
    _draw_roc_ax(axes[1, 0], df, 2, args.bootstrap_iter, args.seed + 22)
    _draw_dca_ax(axes[1, 1], dca_dir)
    fig.suptitle(
        "External validation: Montreal classification (one-vs-rest ROC & E3 clinical utility)",
        fontsize=13,
        y=0.98,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.08, hspace=0.32, wspace=0.28)
    out_path = out_dir / "stage3_figure1_external_roc_dca.jpg"
    save_pub_figure(fig, out_path)
    print(f"[OK] Figure 1 -> {out_path}")


if __name__ == "__main__":
    main()
