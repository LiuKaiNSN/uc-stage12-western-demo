# -*- coding: utf-8 -*-
"""Build Stage3 10-model supplement tables (overall + per-class recall + pairwise)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from _figure_common import model_name
from _stage3_figure_common import (
    STAGE3_MODEL_INDICES,
    detect_stage3_run_dirs,
    load_stage3_predictions,
    load_stage3_report,
)

PAIR_ORDER = ["1_vs_2", "1_vs_3", "2_vs_3"]

PAIR_POSITIVE_CLASS: Dict[str, str] = {
    "1_vs_2": "E2",
    "1_vs_3": "E3",
    "2_vs_3": "E3",
}

PAIR_POSITIVE_LABEL: Dict[str, str] = {
    "1_vs_2": "Intermediate (E2)",
    "1_vs_3": "Extensive (E3)",
    "2_vs_3": "Extensive (E3)",
}

PAIR_METRICS = ["auc", "acc", "f1", "sensitivity", "specificity"]


def _fmt_num(v: float, digits: int = 3) -> str:
    if v is None or not np.isfinite(float(v)):
        return ""
    return f"{float(v):.{digits}f}"


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def find_pairwise_metrics_path(run_dir: Path, model_index: int) -> Optional[Path]:
    explicit = [
        run_dir / "pairwise_binary_metrics.csv",
        run_dir / f"pairwise_binary_metrics{model_index}.csv",
    ]
    for p in explicit:
        if p.is_file():
            return p
    matches = sorted(run_dir.glob("pairwise_binary_metrics*.csv"))
    return matches[0] if matches else None


def load_oof_confusion_matrix(run_dir: Path) -> Optional[pd.DataFrame]:
    path = run_dir / "oof_confusion_matrix.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path, index_col=0)
    return df


def per_class_recall_from_cm_df(cm_df: pd.DataFrame) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for row_label in cm_df.index:
        row = cm_df.loc[row_label]
        total = float(row.sum())
        if total <= 0:
            continue
        cls = str(row_label).replace("true_", "")
        diag_col = f"pred_{cls}"
        if diag_col in cm_df.columns:
            out[f"recall_{cls}"] = float(row[diag_col] / total)
    return out


def per_class_recall_from_report_cm(cm: Dict[str, Any]) -> Dict[str, float]:
    if not cm or not cm.get("matrix"):
        return {}
    mat = np.asarray(cm["matrix"], dtype=float)
    rows = cm.get("rows", [])
    cols = cm.get("cols", [])
    out: Dict[str, float] = {}
    for i, row_label in enumerate(rows):
        total = float(mat[i].sum())
        if total <= 0:
            continue
        cls = str(row_label).replace("true_", "")
        out[f"recall_{cls}"] = float(mat[i, i] / total)
    return out


def load_oof_overall_metrics(run_dir: Path) -> Dict[str, float]:
    path = run_dir / "oof_metrics.json"
    if path.is_file():
        raw = _read_json(path)
        return {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    cv_path = run_dir / "cv_summary.json"
    if cv_path.is_file():
        raw = _read_json(cv_path)
        mapping = {
            "acc_mean": "acc",
            "balanced_acc_mean": "balanced_acc",
            "macro_f1_mean": "macro_f1",
            "weighted_f1_mean": "weighted_f1",
            "macro_auc_ovr_mean": "macro_auc_ovr",
        }
        out: Dict[str, float] = {}
        for src, dst in mapping.items():
            if src in raw:
                out[dst] = float(raw[src])
        return out
    return {}


def load_pairwise_records(run_dir: Path, model_index: int) -> List[Dict[str, Any]]:
    path = find_pairwise_metrics_path(run_dir, model_index)
    if path is None:
        return []
    df = pd.read_csv(path)
    return df.to_dict(orient="records")


def pairwise_to_columns(records: List[Dict[str, Any]], prefix: str) -> Dict[str, float]:
    by_pair: Dict[str, Dict[str, Any]] = {str(r["pair"]): r for r in records if "pair" in r}
    out: Dict[str, float] = {}
    for pair in PAIR_ORDER:
        rec = by_pair.get(pair)
        if not rec:
            continue
        pos = PAIR_POSITIVE_CLASS.get(pair, "")
        for metric in PAIR_METRICS:
            val = rec.get(metric)
            if val is None:
                continue
            if metric == "sensitivity":
                key = f"{prefix}_pair_{pair}_sensitivity_{pos}"
            else:
                key = f"{prefix}_pair_{pair}_{metric}"
            out[key] = float(val)
    return out


def external_pairwise_records(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    overall = report.get("overall", {})
    return list(overall.get("pairwise_binary") or [])


def bootstrap_macro_auc_ovr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int,
    seed: int,
) -> Tuple[float, float, float]:
    n_class = y_prob.shape[1]
    labels = list(range(n_class))
    try:
        auc = float(
            roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro",
                labels=labels,
            )
        )
    except Exception:
        return float("nan"), float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    n = len(y_true)
    boots: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        pp = y_prob[idx]
        if len(np.unique(yt)) < n_class:
            continue
        try:
            boots.append(
                float(
                    roc_auc_score(
                        yt,
                        pp,
                        multi_class="ovr",
                        average="macro",
                        labels=labels,
                    )
                )
            )
        except Exception:
            continue
    if not boots:
        return auc, auc, auc
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


def build_pairwise_definition_table() -> pd.DataFrame:
    rows: List[Dict[str, str]] = []
    for pair in PAIR_ORDER:
        pos = PAIR_POSITIVE_CLASS[pair]
        class_set = pair.replace("_vs_", ", ")
        rows.append(
            {
                "pair": pair,
                "positive_class": pos,
                "positive_class_label": PAIR_POSITIVE_LABEL[pair],
                "score_column": f"prob_{pos}",
                "sensitivity_definition": (
                    f"Recall for {PAIR_POSITIVE_LABEL[pair]} among samples with true class in {{{class_set}}}"
                ),
                "specificity_definition": (
                    f"Specificity for detecting {PAIR_POSITIVE_LABEL[pair]} vs the other class in the pair"
                ),
            }
        )
    return pd.DataFrame(rows)


def collect_model_row(
    model_index: int,
    run_dir: Path,
    bootstrap_iter: int,
    seed: int,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "model_index": model_index,
        "model": model_name(model_index),
        "run_dir": str(run_dir),
    }

    report = load_stage3_report(run_dir)
    overall = report.get("overall", {})
    ext_metrics = dict(overall.get("metrics", {}))
    row["ext_n"] = overall.get("n_samples")
    for k in ("acc", "balanced_acc", "macro_f1", "weighted_f1", "macro_precision", "macro_recall", "macro_auc_ovr"):
        if k in ext_metrics:
            row[f"ext_{k}"] = float(ext_metrics[k])

    ext_recalls = per_class_recall_from_report_cm(overall.get("confusion_matrix", {}))
    for cls_key, val in ext_recalls.items():
        row[f"ext_{cls_key}"] = val

    ext_pw = external_pairwise_records(report)
    row.update(pairwise_to_columns(ext_pw, "ext"))

    try:
        pred_df = load_stage3_predictions(run_dir)
        y = pred_df["y_true"].astype(int).to_numpy()
        prob_cols = [c for c in pred_df.columns if c.startswith("prob_")]
        y_prob = pred_df[prob_cols].astype(float).to_numpy()
        auc, lo, hi = bootstrap_macro_auc_ovr(y, y_prob, bootstrap_iter, seed + model_index)
        row["ext_macro_auc_ovr_bootstrap"] = auc
        row["ext_macro_auc_ovr_ci_lower"] = lo
        row["ext_macro_auc_ovr_ci_upper"] = hi
    except Exception:
        pass

    oof_overall = load_oof_overall_metrics(run_dir)
    for k, v in oof_overall.items():
        row[f"oof_{k}"] = v

    oof_cm = load_oof_confusion_matrix(run_dir)
    if oof_cm is not None:
        for cls_key, val in per_class_recall_from_cm_df(oof_cm).items():
            row[f"oof_{cls_key}"] = val

    oof_pw = load_pairwise_records(run_dir, model_index)
    row.update(pairwise_to_columns(oof_pw, "oof"))

    row["oof_pairwise_file"] = str(find_pairwise_metrics_path(run_dir, model_index) or "")
    return row


def wide_to_formatted(wide: pd.DataFrame) -> pd.DataFrame:
    formatted = wide.copy()
    skip_cols = {"model_index", "model", "run_dir", "ext_n", "oof_pairwise_file"}
    for col in formatted.columns:
        if col in skip_cols:
            continue
        formatted[col] = formatted[col].map(lambda v: _fmt_num(v, 3) if pd.notna(v) else "")
    return formatted


def wide_to_long(wide: pd.DataFrame) -> pd.DataFrame:
    id_cols = ["model_index", "model", "run_dir", "oof_pairwise_file"]
    rows: List[Dict[str, Any]] = []
    for _, r in wide.iterrows():
        base = {c: r[c] for c in id_cols if c in wide.columns}
        for col in wide.columns:
            if col in id_cols:
                continue
            val = r[col]
            if pd.isna(val):
                continue
            if isinstance(val, str):
                continue
            try:
                val_f = float(val)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(val_f):
                continue
            cohort = "external"
            metric_group = "overall"
            metric_name = col
            if col.startswith("ext_"):
                metric_name = col[4:]
                if metric_name.startswith("pair_"):
                    metric_group = "pairwise"
                elif metric_name.startswith("recall_"):
                    metric_group = "per_class_recall"
            elif col.startswith("oof_"):
                cohort = "internal_oof"
                metric_name = col[4:]
                if metric_name.startswith("pair_"):
                    metric_group = "pairwise"
                elif metric_name.startswith("recall_"):
                    metric_group = "per_class_recall"
            else:
                metric_group = "meta"
            rows.append(
                {
                    **base,
                    "cohort": cohort,
                    "metric_group": metric_group,
                    "metric_key": col,
                    "metric_name": metric_name,
                    "value": val_f,
                    "formatted": _fmt_num(val_f, 3),
                }
            )
    return pd.DataFrame(rows)


def export_stage3_model_selection_table(
    stage_root: Path,
    out_dir: Path,
    paper_label: str,
    bootstrap_iter: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    stage_root = stage_root.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_map = detect_stage3_run_dirs(stage_root, STAGE3_MODEL_INDICES)
    missing = [i for i in STAGE3_MODEL_INDICES if i not in run_map]
    if missing:
        raise FileNotFoundError(f"Missing Stage3 run folders for indices: {missing} under {stage_root}")

    rows = [
        collect_model_row(idx, run_map[idx], bootstrap_iter, seed)
        for idx in sorted(run_map.keys())
    ]
    wide = pd.DataFrame(rows)
    formatted = wide_to_formatted(wide)
    long_df = wide_to_long(wide)
    pair_notes = build_pairwise_definition_table()

    wide_path = out_dir / "supplement_table_model_selection_wide.csv"
    fmt_path = out_dir / "supplement_table_model_selection_formatted.csv"
    long_path = out_dir / "supplement_table_model_selection_long.csv"
    notes_path = out_dir / "supplement_table_pairwise_definitions.csv"
    manifest_path = out_dir / "supplement_table_model_selection_manifest.json"

    wide.to_csv(wide_path, index=False, encoding="utf-8-sig")
    formatted.to_csv(fmt_path, index=False, encoding="utf-8-sig")
    long_df.to_csv(long_path, index=False, encoding="utf-8-sig")
    pair_notes.to_csv(notes_path, index=False, encoding="utf-8-sig")

    manifest: Dict[str, Any] = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "paper": paper_label,
        "stage_root": str(stage_root),
        "model_indices": list(STAGE3_MODEL_INDICES),
        "missing_indices": missing,
        "bootstrap_iter": bootstrap_iter,
        "seed": seed,
        "output_files": {
            "wide": str(wide_path),
            "formatted": str(fmt_path),
            "long": str(long_path),
            "pairwise_definitions": str(notes_path),
        },
        "column_notes": {
            "ext_*": "External validation (overall stratum)",
            "oof_*": "Nested-CV out-of-fold on development cohort",
            "pair_*_sensitivity_E2": "Pairwise 1_vs_2: sensitivity for E2 (positive class)",
            "pair_*_sensitivity_E3": "Pairwise 1_vs_3 / 2_vs_3: sensitivity for E3",
        },
        "selected_default_index": 3,
        "selected_default_model": model_name(3),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
