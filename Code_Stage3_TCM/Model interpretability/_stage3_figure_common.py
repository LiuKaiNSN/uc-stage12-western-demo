# -*- coding: utf-8 -*-
"""Shared helpers for Stage3 publication figures."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from _figure_common import model_name
from _interpret_feature_labels import STAGE3_CLASS_DISPLAY
from _pub_plot_style import MODEL_INDEX_MAP

RUN_DIR_PATTERN = re.compile(r"^(\d+)", re.IGNORECASE)
STAGE3_MODEL_INDICES = tuple(range(1, 11))
ORDINAL_MODEL_INDICES = (11, 12, 13)
ORDINAL_MODEL_NAMES = {
    11: "LR3_ord_IT",
    12: "LR3_ord_AT",
    13: "LR3_cumlink",
}


def detect_stage3_run_dirs(stage_root: Path, indices: Tuple[int, ...]) -> Dict[int, Path]:
    stage_root = Path(stage_root)
    candidates: Dict[int, List[Path]] = {}
    for p in stage_root.iterdir():
        if not p.is_dir():
            continue
        m = RUN_DIR_PATTERN.match(p.name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx not in indices:
            continue
        candidates.setdefault(idx, []).append(p)
    resolved: Dict[int, Path] = {}
    for idx, paths in candidates.items():
        paths_sorted = sorted(paths, key=lambda x: x.stat().st_mtime, reverse=True)
        resolved[idx] = paths_sorted[0]
    return resolved


def load_stage3_predictions(run_dir: Path) -> pd.DataFrame:
    path = Path(run_dir) / "external_validation" / "external_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def load_stage3_report(run_dir: Path) -> dict:
    path = Path(run_dir) / "external_validation" / "external_validation_report.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def class_display(label: str) -> str:
    return STAGE3_CLASS_DISPLAY.get(str(label), str(label))


def ovr_binary_arrays(df: pd.DataFrame, class_index: int) -> Tuple[np.ndarray, np.ndarray]:
    y = df["y_true"].astype(int).to_numpy()
    prob_col = f"prob_{class_index + 1}"
    s = df[prob_col].astype(float).to_numpy()
    return (y == class_index).astype(int), s


def pairwise_binary_arrays(df: pd.DataFrame, i: int, j: int) -> Tuple[np.ndarray, np.ndarray]:
    y = df["y_true"].astype(int).to_numpy()
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    y_prob = df[prob_cols].astype(float).to_numpy()
    mask = (y == i) | (y == j)
    ys = y[mask]
    ps = y_prob[mask, j]
    return (ys == j).astype(int), ps


def bootstrap_pairwise_metrics_ci(
    y_bin: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, float]]:
    y_bin = np.asarray(y_bin, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= 0.5).astype(int)
    auc = float(roc_auc_score(y_bin, scores)) if len(np.unique(y_bin)) == 2 else float("nan")
    acc = float(accuracy_score(y_bin, pred))
    f1 = float(f1_score(y_bin, pred, zero_division=0))

    rng = np.random.default_rng(seed)
    n = len(y_bin)
    boots_auc: List[float] = []
    boots_acc: List[float] = []
    boots_f1: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_bin[idx]
        sc = scores[idx]
        if len(np.unique(yt)) < 2:
            continue
        pr = (sc >= 0.5).astype(int)
        boots_auc.append(float(roc_auc_score(yt, sc)))
        boots_acc.append(float(accuracy_score(yt, pr)))
        boots_f1.append(float(f1_score(yt, pr, zero_division=0)))

    def _ci(vals: List[float], point: float) -> Tuple[float, float, float]:
        if not vals:
            return point, point, point
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return point, float(lo), float(hi)

    return {
        "auc": _ci(boots_auc, auc),
        "acc": _ci(boots_acc, acc),
        "f1": _ci(boots_f1, f1),
    }


def metrics_table_stage3_external(stage_root: Path) -> pd.DataFrame:
    rows: List[dict] = []
    for idx, run_dir in sorted(detect_stage3_run_dirs(stage_root, STAGE3_MODEL_INDICES).items()):
        report = load_stage3_report(run_dir)
        overall = report.get("overall", {})
        m = dict(overall.get("metrics", {}))
        rows.append(
            {
                "model_index": idx,
                "model": model_name(idx),
                "run_dir": str(run_dir),
                "n": overall.get("n_samples"),
                "acc": m.get("acc"),
                "balanced_acc": m.get("balanced_acc"),
                "macro_f1": m.get("macro_f1"),
                "macro_auc_ovr": m.get("macro_auc_ovr"),
            }
        )
    return pd.DataFrame(rows)


def auc_forest_stage3(stage_root: Path, n_boot: int, seed: int) -> pd.DataFrame:
    rows: List[dict] = []
    for idx, run_dir in sorted(detect_stage3_run_dirs(stage_root, STAGE3_MODEL_INDICES).items()):
        df = load_stage3_predictions(run_dir)
        y = df["y_true"].astype(int).to_numpy()
        prob_cols = [c for c in df.columns if c.startswith("prob_")]
        y_prob = df[prob_cols].astype(float).to_numpy()
        try:
            auc = float(
                roc_auc_score(
                    y,
                    y_prob,
                    multi_class="ovr",
                    average="macro",
                    labels=list(range(len(prob_cols))),
                )
            )
        except Exception:
            auc = float("nan")
        rng = np.random.default_rng(seed + idx)
        n = len(y)
        boots: List[float] = []
        for _ in range(n_boot):
            bi = rng.integers(0, n, n)
            yt = y[bi]
            pp = y_prob[bi]
            if len(np.unique(yt)) < len(prob_cols):
                continue
            try:
                boots.append(
                    float(
                        roc_auc_score(
                            yt,
                            pp,
                            multi_class="ovr",
                            average="macro",
                            labels=list(range(len(prob_cols))),
                        )
                    )
                )
            except Exception:
                continue
        if boots:
            lo, hi = np.percentile(boots, [2.5, 97.5])
        else:
            lo, hi = auc, auc
        rows.append(
            {
                "model": model_name(idx),
                "auc": auc,
                "auc_lo": float(lo),
                "auc_hi": float(hi),
                "model_index": idx,
            }
        )
    return pd.DataFrame(rows)
