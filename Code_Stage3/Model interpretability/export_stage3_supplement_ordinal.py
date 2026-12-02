# -*- coding: utf-8 -*-
"""Stage3 supplement: ordinal models 11–13 external validation summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from _ordinal_stage3_common import ordinal_mae, quadratic_weighted_kappa
from _stage3_figure_common import ORDINAL_MODEL_NAMES, detect_stage3_run_dirs, load_stage3_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage3 supplement: ordinal models 11-13")
    p.add_argument("--stage3-root", type=str, default=r"F:\KeTi\Project\outputs\Stage3")
    p.add_argument(
        "--out-dir",
        type=str,
        default=r"F:\KeTi\Project\Figure\Stage3\supplement",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    stage_root = Path(args.stage3_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for idx, run_dir in sorted(detect_stage3_run_dirs(stage_root, (11, 12, 13)).items()):
        report = load_stage3_report(run_dir)
        overall = report.get("overall", {})
        m = dict(overall.get("metrics", {}))
        pred_path = run_dir / "external_validation" / "external_predictions.csv"
        row: Dict[str, Any] = {
            "model_index": idx,
            "model_name": ORDINAL_MODEL_NAMES[idx],
            "run_dir": str(run_dir),
            "n_external": overall.get("n_samples"),
            "acc": m.get("acc"),
            "balanced_acc": m.get("balanced_acc"),
            "macro_f1": m.get("macro_f1"),
            "macro_auc_ovr": m.get("macro_auc_ovr"),
        }
        if pred_path.is_file():
            pred = pd.read_csv(pred_path)
            if "y_true" in pred.columns and "y_pred" in pred.columns:
                yt = pred["y_true"].astype(int).to_numpy()
                yp = pred["y_pred"].astype(int).to_numpy()
                row["ordinal_mae"] = float(ordinal_mae(yt, yp))
                row["qwk"] = float(quadratic_weighted_kappa(yt, yp))
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = out_dir / "supplement_ordinal_models_external.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    meta = {
        "note": "Ordinal LR models (11-13); not pooled with 10 multiclass models in heatmap.",
        "models": ORDINAL_MODEL_NAMES,
    }
    (out_dir / "supplement_ordinal_models_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] Ordinal supplement table -> {out_csv}")


if __name__ == "__main__":
    main()
