# -*- coding: utf-8 -*-
"""
Stage3 三分类（E1/E2/E3）：中医融合 vs 西医基础 —— 13 对成对比较（OOF + 外部验证）。

模型分组：
- 1–10：多分类建模（与 Try3.py 序号一致）
- 11–13：有序/三等级建模路线（与 Try3_ordinal.py 一致）；主指标仍对齐三分类

主指标（1–13 统一）：
- macro_auc_ovr、macro_f1：Bootstrap 配对 Δ（TCM − Western，2000 次，seed=42）
- 确认性 FDR：模型 1–6、仅 macro_auc_ovr（BH；OOF / 外部各 6 次为一族）；macro_f1 不校正

次指标：
- pairwise AUC（1_vs_2 / 1_vs_3 / 2_vs_3）：Bootstrap ΔAUC + DeLong（补充）

补充（仅 11–13）：
- QWK、ordinal_mae：Bootstrap 配对 Δ（MAE 为 TCM−Western，负值表示 TCM 更好）

数据对齐：
- OOF：``oof_predictions.csv``，``row_index`` 合并
- 外部：``external_validation/external_predictions.csv``，``No`` 合并

输出目录（默认）::
  F:\\KeTi\\Project\\Stage3_TCM_vs_Western_comparison\\comparison_YYYYMMDD_HHMMSS\\

启动示例::

  python "F:\\KeTi\\Project\\Script\\compare_stage3_tcm_vs_western.py"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from Try3 import compute_multiclass_metrics  # noqa: E402
from _compare_fdr_utils import (  # noqa: E402
    add_confirmatory_auc_fdr,
    build_confirmatory_auc_fdr_summary,
    parse_confirmatory_indices,
)
from _ordinal_stage3_common import ordinal_mae, quadratic_weighted_kappa  # noqa: E402

MULTICLASS_INDEX_MAP: Dict[int, str] = {
    1: "XGBoost3",
    2: "LR3",
    3: "LightGBM3",
    4: "CatBoost3",
    5: "SVM3",
    6: "RF3",
    7: "MLP3",
    8: "DCNV23",
    9: "FTTransformer3",
    10: "TabTransformer3",
}

ORDINAL_INDEX_MAP: Dict[int, str] = {
    11: "LR3_ord_IT",
    12: "LR3_ord_AT",
    13: "LR3_cumlink",
}

ALL_MODEL_INDEX_MAP: Dict[int, str] = {**MULTICLASS_INDEX_MAP, **ORDINAL_INDEX_MAP}

CLASS_NAMES = ["1", "2", "3"]
PAIR_LABELS = ["1_vs_2", "1_vs_3", "2_vs_3"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage3 TCM vs Western pairwise comparison (13 models)")
    p.add_argument("--western-root", type=str, default=r"F:\KeTi\Project\outputs\Stage3")
    p.add_argument("--tcm-root", type=str, default=r"F:\KeTi\Project\TCM\output\Stage3")
    p.add_argument(
        "--output-root",
        type=str,
        default=r"F:\KeTi\Project\Stage3_TCM_vs_Western_comparison",
    )
    p.add_argument("--bootstrap-iter", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=42)
    p.add_argument("--id-col-external", type=str, default="No")
    p.add_argument(
        "--confirmatory-indices",
        type=str,
        default="1,2,3,4,5,6",
        help="确认性 ML 模型序号（仅对这些模型的 macro_auc_ovr p 做 BH-FDR）",
    )
    return p.parse_args()


def _is_complete_run(run_dir: Path) -> bool:
    return (
        (run_dir / "oof_predictions.csv").exists()
        and (run_dir / "external_validation" / "external_predictions.csv").exists()
    )


def _detect_model_dirs(root: Path) -> Dict[int, Path]:
    candidates: Dict[int, List[Path]] = {}
    for p in root.iterdir():
        if not p.is_dir():
            continue
        m = re.match(r"^(\d+)", p.name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx in ALL_MODEL_INDEX_MAP and _is_complete_run(p):
            candidates.setdefault(idx, []).append(p)
    resolved: Dict[int, Path] = {}
    for idx, paths in candidates.items():
        paths_sorted = sorted(paths, key=lambda x: x.stat().st_mtime, reverse=True)
        resolved[idx] = paths_sorted[0]
    return resolved


def _prob_columns(side: str) -> List[str]:
    return [f"prob_{c}_{side}" for c in CLASS_NAMES]


def _stack_probs(df: pd.DataFrame, side: str) -> np.ndarray:
    cols = _prob_columns(side)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"缺少概率列: {missing}")
    return df[cols].to_numpy(dtype=float)


def _load_oof_pair(west_dir: Path, tcm_dir: Path) -> pd.DataFrame:
    w = pd.read_csv(west_dir / "oof_predictions.csv")
    t = pd.read_csv(tcm_dir / "oof_predictions.csv")
    merged = w.merge(t, on="row_index", suffixes=("_western", "_tcm"), how="inner")
    if not (merged["y_true_western"] == merged["y_true_tcm"]).all():
        raise ValueError(f"OOF y_true 不一致: {west_dir.name} vs {tcm_dir.name}")
    return merged.rename(columns={"y_true_western": "y_true"})


def _load_external_pair(west_dir: Path, tcm_dir: Path, id_col: str) -> pd.DataFrame:
    w = pd.read_csv(west_dir / "external_validation" / "external_predictions.csv")
    t = pd.read_csv(tcm_dir / "external_validation" / "external_predictions.csv")
    if id_col not in w.columns or id_col not in t.columns:
        raise ValueError(f"外部预测缺少 {id_col!r}")
    merged = w.merge(t, on=id_col, suffixes=("_western", "_tcm"), how="inner")
    if not (merged["y_true_western"] == merged["y_true_tcm"]).all():
        raise ValueError(f"外部 y_true 不一致: {west_dir.name} vs {tcm_dir.name}")
    return merged.rename(columns={"y_true_western": "y_true"})


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j2 = i
        while j2 < n and z[j2] == z[i]:
            j2 += 1
        t[i:j2] = 0.5 * (i + j2 - 1)
        i = j2
    t2 = np.empty(n, dtype=float)
    t2[j] = t + 1
    return t2


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    if k == 1:
        sx = np.array([[float(sx)]])
        sy = np.array([[float(sy)]])
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_paired_test(y_bin: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> Dict[str, float]:
    y_bin = np.asarray(y_bin, dtype=int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    label_1_count = int(y_bin.sum())
    n = len(y_bin)
    if label_1_count == 0 or label_1_count == n:
        return {
            "auc_western": float("nan"),
            "auc_tcm": float("nan"),
            "delta_auc": float("nan"),
            "delong_z": float("nan"),
            "delong_p_two_sided": float("nan"),
        }
    order = np.argsort(-y_bin)
    preds = np.vstack([score_a, score_b])[:, order]
    aucs, cov = _fast_delong(preds, label_1_count)
    delta = float(aucs[0] - aucs[1])
    var_delta = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_delta <= 0 or not np.isfinite(var_delta):
        z = float("nan")
        p = float("nan")
    else:
        z = delta / np.sqrt(var_delta)
        p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_western": float(aucs[0]),
        "auc_tcm": float(aucs[1]),
        "delta_auc": delta,
        "delong_z": float(z),
        "delong_p_two_sided": p,
    }


def _bootstrap_delta_from_deltas(
    delta_obs: float,
    boot_deltas: List[float],
) -> Dict[str, float]:
    if not boot_deltas:
        return {
            "delta": delta_obs,
            "bootstrap_delta_ci_low": float("nan"),
            "bootstrap_delta_ci_high": float("nan"),
            "bootstrap_p_two_sided": float("nan"),
            "bootstrap_n_valid": 0,
        }
    arr = np.asarray(boot_deltas, dtype=float)
    ci_low, ci_high = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
    if delta_obs >= 0:
        p_two = 2.0 * float(np.mean(arr <= 0))
    else:
        p_two = 2.0 * float(np.mean(arr >= 0))
    return {
        "delta": delta_obs,
        "bootstrap_delta_ci_low": ci_low,
        "bootstrap_delta_ci_high": ci_high,
        "bootstrap_p_two_sided": min(1.0, p_two),
        "bootstrap_n_valid": int(len(arr)),
    }


def _pack_bootstrap_metric(
    prefix: str,
    v_w: float,
    v_t: float,
    boot_deltas: List[float],
) -> Dict[str, Any]:
    delta_obs = v_t - v_w
    out = _bootstrap_delta_from_deltas(delta_obs, boot_deltas)
    return {
        f"{prefix}_western": v_w,
        f"{prefix}_tcm": v_t,
        f"delta_{prefix}": out["delta"],
        f"bootstrap_delta_{prefix}_ci_low": out["bootstrap_delta_ci_low"],
        f"bootstrap_delta_{prefix}_ci_high": out["bootstrap_delta_ci_high"],
        f"bootstrap_delta_{prefix}_p_two_sided": out["bootstrap_p_two_sided"],
        f"bootstrap_delta_{prefix}_n_valid": out["bootstrap_n_valid"],
    }


def _paired_bootstrap_collect(
    y_true: np.ndarray,
    prob_w: np.ndarray,
    prob_t: np.ndarray,
    pred_w: np.ndarray,
    pred_t: np.ndarray,
    n_boot: int,
    seed: int,
    *,
    include_ordinal: bool,
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]], Dict[str, List[float]]]:
    """单次 Bootstrap 重采样，同时收集主指标 / 有序补充 / pairwise Δ。"""
    y_true = np.asarray(y_true, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pairs = [(0, 1), (0, 2), (1, 2)]

    primary_boot: Dict[str, List[float]] = {
        "macro_auc_ovr": [],
        "macro_f1": [],
    }
    ordinal_boot: Dict[str, List[float]] = {"qwk": [], "ordinal_mae": []}
    pairwise_boot: Dict[str, List[float]] = {p: [] for p in PAIR_LABELS}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ys = y_true[idx]
        pw = prob_w[idx]
        pt = prob_t[idx]

        if len(np.unique(ys)) >= len(CLASS_NAMES):
            try:
                mw = compute_multiclass_metrics(ys, pw, CLASS_NAMES)
                mt = compute_multiclass_metrics(ys, pt, CLASS_NAMES)
                for key in ("macro_auc_ovr", "macro_f1"):
                    dw, dt = mw[key], mt[key]
                    if np.isfinite(dw) and np.isfinite(dt):
                        primary_boot[key].append(dt - dw)
            except Exception:
                pass

        if include_ordinal:
            try:
                qw = quadratic_weighted_kappa(ys, pred_w[idx])
                qt = quadratic_weighted_kappa(ys, pred_t[idx])
                if np.isfinite(qw) and np.isfinite(qt):
                    ordinal_boot["qwk"].append(qt - qw)
                mw_mae = ordinal_mae(ys, pred_w[idx])
                mt_mae = ordinal_mae(ys, pred_t[idx])
                if np.isfinite(mw_mae) and np.isfinite(mt_mae):
                    ordinal_boot["ordinal_mae"].append(mt_mae - mw_mae)
            except Exception:
                pass

        for (i, j), pair_label in zip(pairs, PAIR_LABELS):
            m = (ys == i) | (ys == j)
            if m.sum() == 0:
                continue
            y_sub = ys[m]
            y_b = (y_sub == j).astype(int)
            if len(np.unique(y_b)) < 2:
                continue
            try:
                aw = roc_auc_score(y_b, pw[m, j])
                at = roc_auc_score(y_b, pt[m, j])
                pairwise_boot[pair_label].append(at - aw)
            except ValueError:
                continue

    return primary_boot, ordinal_boot, pairwise_boot


def compare_pairwise_block(
    y_true: np.ndarray,
    prob_w: np.ndarray,
    prob_t: np.ndarray,
    pairwise_boot: Dict[str, List[float]],
) -> List[Dict[str, Any]]:
    y_true = np.asarray(y_true, dtype=int)
    pairs = [(0, 1), (0, 2), (1, 2)]
    rows: List[Dict[str, Any]] = []

    for (i, j), pair_label in zip(pairs, PAIR_LABELS):
        mask = (y_true == i) | (y_true == j)
        ys = y_true[mask]
        sw = prob_w[mask, j]
        st = prob_t[mask, j]
        y_bin = (ys == j).astype(int)
        if len(np.unique(y_bin)) < 2:
            rows.append(
                {
                    "pair": pair_label,
                    "n_pair_samples": int(mask.sum()),
                    "computable": False,
                }
            )
            continue

        auc_w = float(roc_auc_score(y_bin, sw))
        auc_t = float(roc_auc_score(y_bin, st))
        delta_obs = auc_t - auc_w
        delong = delong_paired_test(y_bin, sw, st)
        boot = _bootstrap_delta_from_deltas(delta_obs, pairwise_boot.get(pair_label, []))
        rows.append(
            {
                "pair": pair_label,
                "n_pair_samples": int(mask.sum()),
                "computable": True,
                "auc_western": auc_w,
                "auc_tcm": auc_t,
                "delta_auc": delta_obs,
                "bootstrap_delta_ci_low": boot["bootstrap_delta_ci_low"],
                "bootstrap_delta_ci_high": boot["bootstrap_delta_ci_high"],
                "bootstrap_p_two_sided": boot["bootstrap_p_two_sided"],
                "bootstrap_n_valid": boot["bootstrap_n_valid"],
                "delong_z": delong["delong_z"],
                "delong_p_two_sided": delong["delong_p_two_sided"],
            }
        )
    return rows


def _compare_model_pair(
    idx: int,
    wdir: Path,
    tdir: Path,
    dataset: str,
    merged: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    y = merged["y_true"].to_numpy(dtype=int)
    prob_w = _stack_probs(merged, "western")
    prob_t = _stack_probs(merged, "tcm")
    pred_w = merged["y_pred_western"].to_numpy(dtype=int)
    pred_t = merged["y_pred_tcm"].to_numpy(dtype=int)
    is_ordinal = idx in ORDINAL_INDEX_MAP

    m_w = compute_multiclass_metrics(y, prob_w, CLASS_NAMES)
    m_t = compute_multiclass_metrics(y, prob_t, CLASS_NAMES)

    primary_boot, ordinal_boot, pairwise_boot = _paired_bootstrap_collect(
        y, prob_w, prob_t, pred_w, pred_t, n_boot, seed, include_ordinal=is_ordinal
    )

    primary: Dict[str, Any] = {
        "model_index": idx,
        "model_name": ALL_MODEL_INDEX_MAP[idx],
        "model_group": _model_group(idx),
        "dataset": dataset,
        "n_samples": len(merged),
        "western_run_dir": str(wdir),
        "tcm_run_dir": str(tdir),
    }
    for key in ("macro_auc_ovr", "macro_f1"):
        primary.update(_pack_bootstrap_metric(key, m_w[key], m_t[key], primary_boot[key]))

    if is_ordinal:
        primary.update(
            _pack_bootstrap_metric(
                "qwk",
                quadratic_weighted_kappa(y, pred_w),
                quadratic_weighted_kappa(y, pred_t),
                ordinal_boot["qwk"],
            )
        )
        primary.update(
            _pack_bootstrap_metric(
                "ordinal_mae",
                ordinal_mae(y, pred_w),
                ordinal_mae(y, pred_t),
                ordinal_boot["ordinal_mae"],
            )
        )

    pairwise_rows = compare_pairwise_block(y, prob_w, prob_t, pairwise_boot)
    for pr in pairwise_rows:
        pr.update(
            {
                "model_index": idx,
                "model_name": ALL_MODEL_INDEX_MAP[idx],
                "model_group": _model_group(idx),
                "dataset": dataset,
                "n_samples_total": len(merged),
                "western_run_dir": str(wdir),
                "tcm_run_dir": str(tdir),
            }
        )
    return primary, pairwise_rows


def _model_group(idx: int) -> str:
    return "ordinal" if idx in ORDINAL_INDEX_MAP else "multiclass"


def _preflight(west_dirs: Dict[int, Path], tcm_dirs: Dict[int, Path]) -> List[str]:
    errors: List[str] = []
    missing_w = sorted(set(ALL_MODEL_INDEX_MAP) - set(west_dirs))
    missing_t = sorted(set(ALL_MODEL_INDEX_MAP) - set(tcm_dirs))
    if missing_w:
        errors.append(
            f"西医目录缺失完整 run（需 oof + external_validation）序号: {missing_w}"
        )
    if missing_t:
        errors.append(
            f"中医目录缺失完整 run（需 oof + external_validation）序号: {missing_t}"
        )
    return errors


def main() -> None:
    args = parse_args()
    western_root = Path(args.western_root).resolve()
    tcm_root = Path(args.tcm_root).resolve()
    output_root = Path(args.output_root).resolve()

    west_dirs = _detect_model_dirs(western_root)
    tcm_dirs = _detect_model_dirs(tcm_root)
    errors = _preflight(west_dirs, tcm_dirs)
    if errors:
        raise FileNotFoundError("预检未通过:\n  " + "\n  ".join(errors))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = output_root / f"comparison_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    primary_oof: List[Dict[str, Any]] = []
    primary_ext: List[Dict[str, Any]] = []
    pairwise_oof: List[Dict[str, Any]] = []
    pairwise_ext: List[Dict[str, Any]] = []
    manifest: Dict[str, Any] = {
        "created_at": ts,
        "western_root": str(western_root),
        "tcm_root": str(tcm_root),
        "bootstrap_iter": int(args.bootstrap_iter),
        "bootstrap_seed": int(args.bootstrap_seed),
        "primary_metrics": ["macro_auc_ovr", "macro_f1"],
        "confirmatory_fdr_metric": "macro_auc_ovr",
        "confirmatory_fdr_models": None,
        "secondary_metrics": ["pairwise_auc"],
        "ordinal_supplementary": ["qwk", "ordinal_mae"],
        "delta_definition": "TCM - Western (positive favors TCM; ordinal_mae negative favors TCM)",
        "pairs": {},
    }

    for idx in sorted(ALL_MODEL_INDEX_MAP):
        wdir = west_dirs[idx]
        tdir = tcm_dirs[idx]
        manifest["pairs"][str(idx)] = {
            "model_name": ALL_MODEL_INDEX_MAP[idx],
            "model_group": _model_group(idx),
            "western_run_dir": str(wdir),
            "tcm_run_dir": str(tdir),
        }

        oof_m = _load_oof_pair(wdir, tdir)
        po, pwo = _compare_model_pair(
            idx, wdir, tdir, "oof", oof_m, args.bootstrap_iter, args.bootstrap_seed
        )
        primary_oof.append(po)
        pairwise_oof.extend(pwo)

        ext_m = _load_external_pair(wdir, tdir, args.id_col_external)
        pe, pwe = _compare_model_pair(
            idx, wdir, tdir, "external", ext_m, args.bootstrap_iter, args.bootstrap_seed
        )
        primary_ext.append(pe)
        pairwise_ext.extend(pwe)

    primary_oof_df = pd.DataFrame(primary_oof).sort_values("model_index")
    primary_ext_df = pd.DataFrame(primary_ext).sort_values("model_index")
    primary_combined_df = pd.concat([primary_oof_df, primary_ext_df], ignore_index=True)

    confirmatory_indices = parse_confirmatory_indices(args.confirmatory_indices)
    primary_combined_df = add_confirmatory_auc_fdr(
        primary_combined_df,
        "bootstrap_delta_macro_auc_ovr_p_two_sided",
        confirmatory_indices=confirmatory_indices,
    )
    primary_oof_df = primary_combined_df[primary_combined_df["dataset"] == "oof"].copy()
    primary_ext_df = primary_combined_df[primary_combined_df["dataset"] == "external"].copy()

    fdr_summary_df = build_confirmatory_auc_fdr_summary(
        primary_combined_df,
        "bootstrap_delta_macro_auc_ovr_p_two_sided",
        confirmatory_indices=confirmatory_indices,
        delta_col="delta_macro_auc_ovr",
        metric_label="macro_auc_ovr",
    )

    pairwise_oof_df = pd.DataFrame(pairwise_oof)
    pairwise_ext_df = pd.DataFrame(pairwise_ext)
    pairwise_combined_df = pd.concat([pairwise_oof_df, pairwise_ext_df], ignore_index=True)

    mc_oof = primary_oof_df[primary_oof_df["model_group"] == "multiclass"]
    mc_ext = primary_ext_df[primary_ext_df["model_group"] == "multiclass"]
    ord_oof = primary_oof_df[primary_oof_df["model_group"] == "ordinal"]
    ord_ext = primary_ext_df[primary_ext_df["model_group"] == "ordinal"]

    paths = {
        "stage3_primary_oof_all.csv": primary_oof_df,
        "stage3_primary_external_all.csv": primary_ext_df,
        "stage3_primary_combined_all.csv": primary_combined_df,
        "stage3_fdr_confirmatory_auc_ml1-6.csv": fdr_summary_df,
        "stage3_multiclass_1-10_primary_oof.csv": mc_oof,
        "stage3_multiclass_1-10_primary_external.csv": mc_ext,
        "stage3_ordinal_11-13_primary_oof.csv": ord_oof,
        "stage3_ordinal_11-13_primary_external.csv": ord_ext,
        "stage3_pairwise_oof_all.csv": pairwise_oof_df,
        "stage3_pairwise_external_all.csv": pairwise_ext_df,
        "stage3_pairwise_combined_all.csv": pairwise_combined_df,
    }
    for name, df in paths.items():
        df.to_csv(out_dir / name, index=False, encoding="utf-8-sig")

    manifest["confirmatory_fdr_models"] = confirmatory_indices
    manifest["confirmatory_fdr"] = {
        "method": "benjamini_hochberg",
        "metric": "macro_auc_ovr",
        "model_indices": confirmatory_indices,
        "families": [
            f"ml_{confirmatory_indices[0]}-{confirmatory_indices[-1]}_macro_auc_ovr_oof",
            f"ml_{confirmatory_indices[0]}-{confirmatory_indices[-1]}_macro_auc_ovr_external",
        ],
        "note": "macro_f1 / pairwise / models 7-13 not FDR-adjusted",
        "summary_csv": str((out_dir / "stage3_fdr_confirmatory_auc_ml1-6.csv").resolve()),
    }

    manifest_path = out_dir / "run_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    readme = out_dir / "README_comparison.txt"
    readme.write_text(
        "\n".join(
            [
                "Stage3 triclass (E1/E2/E3): TCM-integrated vs Western baseline",
                f"Generated: {ts}",
                "",
                "Primary: delta macro_auc_ovr, delta macro_f1 (TCM - Western)",
                "Confirmatory FDR (BH): ML models 1-6, macro_auc_ovr only; "
                "columns auc_p_raw / auc_p_fdr_bh; macro_f1 not adjusted",
                "Secondary: pairwise AUC (1_vs_2, 1_vs_3, 2_vs_3) with Bootstrap + DeLong",
                "Supplementary (models 11-13 only): delta QWK, delta ordinal_mae",
                f"Bootstrap: {args.bootstrap_iter} paired resamples, seed={args.bootstrap_seed}",
                f"FDR summary: stage3_fdr_confirmatory_auc_ml1-6.csv",
            ]
        ),
        encoding="utf-8",
    )

    def _print_primary(df: pd.DataFrame, title: str) -> None:
        print(f"\n=== {title} ===")
        cols = [
            "model_index",
            "model_name",
            "model_group",
            "n_samples",
            "macro_auc_ovr_western",
            "macro_auc_ovr_tcm",
            "delta_macro_auc_ovr",
            "bootstrap_delta_macro_auc_ovr_p_two_sided",
            "auc_p_raw",
            "auc_p_fdr_bh",
            "delta_macro_f1",
            "bootstrap_delta_macro_f1_p_two_sided",
        ]
        show = df[[c for c in cols if c in df.columns]].copy()
        for c in show.columns:
            if c.startswith(("macro_", "delta_", "bootstrap_delta_macro")) and "p_" not in c:
                show[c] = show[c].map(lambda x: f"{x:.4f}" if isinstance(x, (float, int)) and np.isfinite(x) else x)
            if "p_two_sided" in c or c == "auc_p_fdr_bh":
                show[c] = show[c].map(lambda x: f"{x:.4g}" if isinstance(x, (float, int)) and np.isfinite(x) else x)
        print(show.to_string(index=False))

    print(">>> Stage3 中医融合 vs 西医基础 成对比较完成")
    print(f"    输出目录: {out_dir}")
    _print_primary(primary_oof_df, "主指标 OOF（1–13）")
    _print_primary(primary_ext_df, "主指标 外部验证（1–13）")


if __name__ == "__main__":
    main()
