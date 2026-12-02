# -*- coding: utf-8 -*-
"""Export Stage3 main Table 1 (overall only) with bootstrap 95% CI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from Try3 import bootstrap_multiclass_ci, compute_multiclass_metrics
from _stage3_figure_common import (
    bootstrap_pairwise_metrics_ci,
    class_display,
    load_stage3_predictions,
    load_stage3_report,
    pairwise_binary_arrays,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage3 Table 1 export (overall)")
    p.add_argument(
        "--model-run-dir",
        type=str,
        default=r"F:\KeTi\Project\outputs\Stage3\3_run_20260610_212320",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=r"F:\KeTi\Project\Figure\Stage3\data",
    )
    p.add_argument("--bootstrap-iter", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _fmt_ci(pt: float, lo: float, hi: float, digits: int = 3) -> str:
    if not np.isfinite(pt):
        return ""
    return f"{pt:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})"


def main() -> None:
    args = parse_args()
    run_dir = Path(args.model_run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = load_stage3_report(run_dir)
    df = load_stage3_predictions(run_dir)
    class_names = report.get("class_names", ["1", "2", "3"])

    y = df["y_true"].astype(int).to_numpy()
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    y_prob = df[prob_cols].astype(float).to_numpy()

    mc = compute_multiclass_metrics(y, y_prob, class_names)
    mc_ci = bootstrap_multiclass_ci(y, y_prob, class_names, args.bootstrap_iter, args.seed)

    mc_rows: List[Dict[str, Any]] = []
    for key in ("acc", "balanced_acc", "macro_f1", "macro_auc_ovr"):
        pt = mc.get(key, np.nan)
        lo, hi = mc_ci.get(key, (pt, pt))
        mc_rows.append(
            {
                "section": "multiclass_overall",
                "metric": key,
                "value": pt,
                "ci_low": lo,
                "ci_high": hi,
                "formatted": _fmt_ci(pt, lo, hi),
            }
        )

    overall = report.get("overall", {})
    cm = overall.get("confusion_matrix", {})
    cm_df = pd.DataFrame(
        cm.get("matrix", []),
        index=cm.get("rows", []),
        columns=cm.get("cols", []),
    )
    cm_path = out_dir / "table1_confusion_matrix_overall.csv"
    cm_df.to_csv(cm_path, encoding="utf-8-sig")

    pair_specs = [
        ("1_vs_2", 0, 1, "Limited (E1) vs Intermediate (E2)"),
        ("1_vs_3", 0, 2, "Limited (E1) vs Extensive (E3)"),
        ("2_vs_3", 1, 2, "Intermediate (E2) vs Extensive (E3)"),
    ]
    pair_rows: List[Dict[str, Any]] = []
    for pair_name, i, j, desc in pair_specs:
        y_bin, scores = pairwise_binary_arrays(df, i, j)
        cis = bootstrap_pairwise_metrics_ci(y_bin, scores, args.bootstrap_iter, args.seed + i * 10 + j)
        for metric in ("auc", "acc", "f1"):
            pt, lo, hi = cis[metric]
            pair_rows.append(
                {
                    "section": "pairwise_overall",
                    "pair": pair_name,
                    "pair_description": desc,
                    "metric": metric,
                    "value": pt,
                    "ci_low": lo,
                    "ci_high": hi,
                    "formatted": _fmt_ci(pt, lo, hi),
                }
            )

    long_df = pd.DataFrame(mc_rows + pair_rows)
    long_path = out_dir / "table1_external_validation_long.csv"
    long_df.to_csv(long_path, index=False, encoding="utf-8-sig")

    # Wide summary for quick paste into Word
    wide_mc = {r["metric"]: r["formatted"] for r in mc_rows}
    wide_pairs: Dict[str, str] = {}
    for r in pair_rows:
        wide_pairs[f"{r['pair']}__{r['metric']}"] = r["formatted"]

    summary = {
        "n_external": int(overall.get("n_samples", len(df))),
        "model_run": str(run_dir),
        **wide_mc,
        **wide_pairs,
    }
    (out_dir / "table1_external_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[OK] Table 1 data -> {out_dir}")
    print(f"     {long_path}")
    print(f"     {cm_path}")


if __name__ == "__main__":
    main()
