# -*- coding: utf-8 -*-
"""
三分类 Stage3 训练结果汇总脚本（10 模型，与 Try.py 呼应）
--------------------------------------------------------
目标：
1) 读取 outputs 下「前缀 1..10」的各模型 run 目录，汇总 locked_params、特征表、cv_summary；
2) 基于各模型 oof_predictions.csv（含 y_true / y_pred / prob_*）计算多分类 OOF 指标与 95%CI；
3) 可选：基于 Stage B final_model.joblib 做 KernelSHAP（按类别概率输出逐类 SHAP 后取平均绝对值）。

目录约定（与 Try.py 一致）：
- 文件夹名以数字开头：1..10 对应 MODEL_INDEX_MAP 中的模型名；
- 同一序号多个目录时取「最近修改」的一个。

终端示例（在 Script 目录或任意目录）：
  cd /d F:\\KeTi\\Project\\Script
  python Try3.py
  python Try3.py --outputs-root F:\\KeTi\\Project\\outputs --data-path F:\\KeTi\\Project\\Data\\ATrain3.csv --label-col Disease --skip-shap
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False
    shap = None  # type: ignore

try:
    from _deep_tabular_pipeline import predict_bundle

    HAS_DEEP_BUNDLE = True
except Exception:
    HAS_DEEP_BUNDLE = False
    predict_bundle = None  # type: ignore


MODEL_INDEX_MAP = {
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate Stage3 multiclass outputs (10 models)")
    p.add_argument("--outputs-root", type=str, default=r"F:\KeTi\Project\outputs")
    p.add_argument("--data-path", type=str, default=r"F:\KeTi\Project\Data\ATrain3.csv")
    p.add_argument("--id-col", type=str, default="No")
    p.add_argument("--label-col", type=str, default="Disease")
    p.add_argument("--bootstrap-iter", type=int, default=2000)
    p.add_argument("--ci-seed", type=int, default=42)
    p.add_argument("--skip-shap", action="store_true")
    p.add_argument("--shap-background-size", type=int, default=80)
    p.add_argument("--shap-eval-size", type=int, default=200)
    p.add_argument("--shap-nsamples", type=int, default=100)
    return p.parse_args()


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        nk = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, nk))
        else:
            out[nk] = v
    return out


def _detect_model_dirs(outputs_root: Path) -> Dict[int, Path]:
    candidates: Dict[int, List[Path]] = {}
    for p in outputs_root.iterdir():
        if not p.is_dir():
            continue
        m = re.match(r"^(\d+)", p.name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx in MODEL_INDEX_MAP:
            candidates.setdefault(idx, []).append(p)

    resolved: Dict[int, Path] = {}
    for idx, paths in candidates.items():
        paths_sorted = sorted(paths, key=lambda x: x.stat().st_mtime, reverse=True)
        resolved[idx] = paths_sorted[0]
    return resolved


def _load_full_X(data_path: Path, id_col: str, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    X = df.drop(columns=[id_col, label_col]).copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    return X


def compute_multiclass_metrics(y_true: np.ndarray, y_prob: np.ndarray, class_names: List[str]) -> Dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = np.argmax(y_prob, axis=1)
    out: Dict[str, float] = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    try:
        out["macro_auc_ovr"] = float(
            roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro",
                labels=list(range(len(class_names))),
            )
        )
    except Exception:
        out["macro_auc_ovr"] = float("nan")
    return out


def bootstrap_multiclass_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    n_boot: int,
    seed: int,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = [
        "acc",
        "balanced_acc",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "macro_auc_ovr",
    ]
    vals: Dict[str, List[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ys = y_true[idx]
        ps = y_prob[idx]
        if len(np.unique(ys)) < len(class_names):
            continue
        try:
            m = compute_multiclass_metrics(ys, ps, class_names)
        except Exception:
            continue
        for k in keys:
            v = m.get(k, np.nan)
            if np.isfinite(v):
                vals[k].append(float(v))
    ci: Dict[str, Tuple[float, float]] = {}
    for k in keys:
        arr = np.array(vals[k], dtype=float)
        if arr.size == 0:
            ci[k] = (float("nan"), float("nan"))
        else:
            ci[k] = (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
    return ci


def _build_predict_fn_multiclass(
    model_obj: Any,
    feature_names: List[str],
    class_index: int,
) -> Callable[[np.ndarray], np.ndarray]:
    """KernelSHAP 用标量输出：取 predict_proba 的第 class_index 列。"""

    if isinstance(model_obj, dict) and "model_name" in model_obj and "state_dict" in model_obj:
        if not HAS_DEEP_BUNDLE:
            raise RuntimeError("检测到深度学习 bundle，但无法导入 _deep_tabular_pipeline.predict_bundle（当前为二分类接口）")

        def _pred(arr: np.ndarray) -> np.ndarray:
            df = pd.DataFrame(arr, columns=feature_names)
            proba = predict_bundle(model_obj, df, batch_size=64)
            proba = np.asarray(proba, dtype=float)
            if proba.ndim == 1:
                return proba
            return proba[:, min(class_index, proba.shape[1] - 1)]

        return _pred

    if hasattr(model_obj, "predict_proba"):

        def _pred(arr: np.ndarray) -> np.ndarray:
            df = pd.DataFrame(arr, columns=feature_names)
            proba = np.asarray(model_obj.predict_proba(df), dtype=float)
            return proba[:, class_index].reshape(-1)

        return _pred

    raise TypeError("final_model.joblib 不支持 predict_proba / 多分类 deep bundle")


def _sample_rows(arr: np.ndarray, n_max: int, seed: int) -> np.ndarray:
    if len(arr) <= n_max:
        return arr
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(arr), size=n_max, replace=False)
    return arr[idx]


def compute_shap_for_model_multiclass(
    model_obj: Any,
    X_model: pd.DataFrame,
    feature_names: List[str],
    class_names: List[str],
    background_size: int,
    eval_size: int,
    nsamples: int,
    seed: int,
) -> pd.DataFrame:
    if not HAS_SHAP:
        raise RuntimeError("未安装 shap，请先 pip install shap")

    X_vals = X_model[feature_names].values.astype(float)
    X_vals = np.nan_to_num(X_vals, nan=np.nanmedian(X_vals, axis=0))
    background = _sample_rows(X_vals, background_size, seed=seed)
    eval_data = _sample_rows(X_vals, eval_size, seed=seed + 1)

    n_class = len(class_names)
    mean_abs_accum = np.zeros(len(feature_names), dtype=float)
    for ci in range(n_class):
        pred_fn = _build_predict_fn_multiclass(model_obj, feature_names, ci)
        explainer = shap.KernelExplainer(pred_fn, background)
        shap_values = explainer.shap_values(eval_data, nsamples=nsamples)
        sv = np.asarray(shap_values, dtype=float)
        if sv.ndim != 2:
            raise RuntimeError(f"SHAP 输出维度异常 (class={ci}): {sv.shape}")
        mean_abs_accum += np.mean(np.abs(sv), axis=0)
    mean_abs = mean_abs_accum / max(n_class, 1)

    out = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["n_eval_samples"] = len(eval_data)
    out["n_background_samples"] = len(background)
    out["shap_note"] = "mean over classes of |SHAP| for KernelExplainer on P(class=k|x)"
    return out


def main() -> None:
    args = parse_args()
    outputs_root = Path(args.outputs_root)
    data_path = Path(args.data_path)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = outputs_root / f"summary_reports3_{ts}"
    result_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = _detect_model_dirs(outputs_root)
    if len(model_dirs) == 0:
        raise FileNotFoundError(
            f"未在 {outputs_root} 检测到前缀 1-10 的三分类模型目录。"
            "请将各模型 run 文件夹命名为以序号开头（例如 1_run_20260101_120000）。"
        )

    X_full = _load_full_X(data_path, args.id_col, args.label_col)

    table1_rows: List[Dict[str, Any]] = []
    table2_rows: List[Dict[str, Any]] = []
    table3_rows: List[Dict[str, Any]] = []
    table3_ci_rows: List[Dict[str, Any]] = []
    shap_rows: List[Dict[str, Any]] = []
    checklist_rows: List[Dict[str, Any]] = []

    checklist_rows.extend(
        [
            {"target_table": "table1_model_best_params.csv", "source_file": "locked_params.json", "columns_or_logic": "同 Try.py"},
            {"target_table": "table2_model_features.csv", "source_file": "final_features_used.txt / auto_locked_features.txt", "columns_or_logic": "同 Try.py"},
            {"target_table": "table3_model_internal_performance.csv", "source_file": "cv_summary.json + oof 多分类指标", "columns_or_logic": "cv_summary + oof_acc 等"},
            {"target_table": "table3_model_internal_performance_with_ci.csv", "source_file": "oof_predictions.csv", "columns_or_logic": "bootstrap 95%CI（多分类）"},
            {"target_table": "shap_feature_importance_long.csv", "source_file": "final_model.joblib + 特征 + 逐类 SHAP 平均", "columns_or_logic": "mean_abs_shap"},
        ]
    )

    for idx in sorted(model_dirs.keys()):
        model_dir = model_dirs[idx]
        model_name = MODEL_INDEX_MAP[idx]
        locked_params_path = model_dir / "locked_params.json"
        final_feats_path = model_dir / "final_features_used.txt"
        auto_feats_path = model_dir / "auto_locked_features.txt"
        cv_summary_path = model_dir / "cv_summary.json"
        oof_path = model_dir / "oof_predictions.csv"
        final_model_path = model_dir / "final_model.joblib"
        class_map_path = model_dir / "class_mapping.json"

        locked_params = _read_json(locked_params_path) if locked_params_path.exists() else {}
        row1: Dict[str, Any] = {
            "model_index": idx,
            "model": model_name,
            "folder_name": model_dir.name,
            "locked_params_json": json.dumps(locked_params, ensure_ascii=False),
        }
        row1.update(_flatten_dict(locked_params))
        table1_rows.append(row1)

        if final_feats_path.exists():
            feats = [x.strip() for x in final_feats_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            feat_source = "final_features_used.txt"
        elif auto_feats_path.exists():
            feats = [x.strip() for x in auto_feats_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            feat_source = "auto_locked_features.txt"
        else:
            feats = []
            feat_source = "missing"
        table2_rows.append(
            {
                "model_index": idx,
                "model": model_name,
                "folder_name": model_dir.name,
                "feature_source": feat_source,
                "n_features": len(feats),
                "feature_names": ";".join(feats),
            }
        )

        cv_summary = _read_json(cv_summary_path) if cv_summary_path.exists() else {}
        row3: Dict[str, Any] = {
            "model_index": idx,
            "model": model_name,
            "folder_name": model_dir.name,
        }
        row3.update(cv_summary)

        class_names: List[str] = []
        if class_map_path.exists():
            class_names = list(_read_json(class_map_path).get("class_names", []))

        if oof_path.exists() and len(class_names) >= 2:
            oof_df = pd.read_csv(oof_path)
            y_true = oof_df["y_true"].astype(int).values
            prob_cols = [c for c in oof_df.columns if str(c).startswith("prob_")]
            if len(prob_cols) != len(class_names):
                prob_cols = [f"prob_{c}" for c in class_names if f"prob_{c}" in oof_df.columns]
            if len(prob_cols) != len(class_names):
                row3["oof_note"] = "oof_predictions 缺少与 class_mapping 对齐的 prob_* 列"
                table3_ci_rows.append(
                    {
                        "model_index": idx,
                        "model": model_name,
                        "folder_name": model_dir.name,
                        "note": "missing or mismatched prob columns",
                    }
                )
            else:
                y_prob = oof_df[prob_cols].values.astype(float)
                oof_metrics = compute_multiclass_metrics(y_true, y_prob, class_names)
                for k, v in oof_metrics.items():
                    row3[f"oof_{k}"] = v

                ci = bootstrap_multiclass_ci(
                    y_true=y_true,
                    y_prob=y_prob,
                    class_names=class_names,
                    n_boot=args.bootstrap_iter,
                    seed=args.ci_seed + idx,
                )
                ci_row: Dict[str, Any] = {
                    "model_index": idx,
                    "model": model_name,
                    "folder_name": model_dir.name,
                }
                for k, v in oof_metrics.items():
                    ci_row[f"{k}_point"] = v
                    if k in ci:
                        lo, hi = ci[k]
                        ci_row[f"{k}_ci_lower"] = lo
                        ci_row[f"{k}_ci_upper"] = hi
                table3_ci_rows.append(ci_row)

                oof_cm = confusion_matrix(y_true, np.argmax(y_prob, axis=1), labels=list(range(len(class_names))))
                pd.DataFrame(
                    oof_cm,
                    index=[f"true_{c}" for c in class_names],
                    columns=[f"pred_{c}" for c in class_names],
                ).to_csv(result_dir / f"oof_confusion_matrix_model{idx}_{model_name}.csv", encoding="utf-8-sig")
        else:
            table3_ci_rows.append(
                {
                    "model_index": idx,
                    "model": model_name,
                    "folder_name": model_dir.name,
                    "note": "missing oof_predictions.csv or class_mapping.json",
                }
            )
        table3_rows.append(row3)

        if not args.skip_shap:
            if final_model_path.exists() and len(feats) > 0 and len(class_names) >= 2:
                try:
                    model_obj = joblib.load(final_model_path)
                    missing = [c for c in feats if c not in X_full.columns]
                    if len(missing) > 0:
                        raise ValueError(f"数据中缺少特征: {missing[:5]}")
                    X_model = X_full[feats].copy()
                    shap_df = compute_shap_for_model_multiclass(
                        model_obj=model_obj,
                        X_model=X_model,
                        feature_names=feats,
                        class_names=class_names,
                        background_size=args.shap_background_size,
                        eval_size=args.shap_eval_size,
                        nsamples=args.shap_nsamples,
                        seed=args.ci_seed + idx * 10,
                    )
                    shap_df["model_index"] = idx
                    shap_df["model"] = model_name
                    shap_df["folder_name"] = model_dir.name
                    shap_rows.extend(shap_df.to_dict(orient="records"))
                except Exception as e:
                    shap_rows.append(
                        {
                            "model_index": idx,
                            "model": model_name,
                            "folder_name": model_dir.name,
                            "feature": "__ERROR__",
                            "mean_abs_shap": float("nan"),
                            "rank": float("nan"),
                            "error": str(e),
                        }
                    )
            else:
                shap_rows.append(
                    {
                        "model_index": idx,
                        "model": model_name,
                        "folder_name": model_dir.name,
                        "feature": "__MISSING_FILES__",
                        "mean_abs_shap": float("nan"),
                        "rank": float("nan"),
                    }
                )

    table1_df = pd.DataFrame(table1_rows).sort_values(["model_index"])
    table2_df = pd.DataFrame(table2_rows).sort_values(["model_index"])
    table3_df = pd.DataFrame(table3_rows).sort_values(["model_index"])
    table3_ci_df = pd.DataFrame(table3_ci_rows).sort_values(["model_index"])
    checklist_df = pd.DataFrame(checklist_rows)

    table1_df.to_csv(result_dir / "table1_model_best_params.csv", index=False, encoding="utf-8-sig")
    table2_df.to_csv(result_dir / "table2_model_features.csv", index=False, encoding="utf-8-sig")
    table3_df.to_csv(result_dir / "table3_model_internal_performance.csv", index=False, encoding="utf-8-sig")
    table3_ci_df.to_csv(result_dir / "table3_model_internal_performance_with_ci.csv", index=False, encoding="utf-8-sig")
    checklist_df.to_csv(result_dir / "file_column_mapping_checklist.csv", index=False, encoding="utf-8-sig")

    if len(shap_rows) > 0:
        shap_long_df = pd.DataFrame(shap_rows).sort_values(["model_index", "rank"], na_position="last")
        shap_long_df.to_csv(result_dir / "shap_feature_importance_long.csv", index=False, encoding="utf-8-sig")
        ok_df = shap_long_df[
            (~shap_long_df["feature"].astype(str).str.startswith("__"))
            & (shap_long_df["mean_abs_shap"].notna())
        ].copy()
        if len(ok_df) > 0:
            shap_wide = ok_df.pivot_table(
                index="feature",
                columns="model",
                values="mean_abs_shap",
                aggfunc="mean",
            ).reset_index()
            shap_wide.to_csv(result_dir / "shap_feature_importance_wide.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "outputs_root": str(outputs_root.resolve()),
        "result_dir": str(result_dir.resolve()),
        "models_detected": {str(k): MODEL_INDEX_MAP[k] for k in sorted(model_dirs.keys())},
        "has_shap": HAS_SHAP,
        "skip_shap": bool(args.skip_shap),
        "bootstrap_iter": int(args.bootstrap_iter),
        "task": "multiclass_stage3",
    }
    (result_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(">>> 三分类汇总完成")
    print(f"    结果目录: {result_dir}")
    print("    输出文件:")
    print("      - table1_model_best_params.csv")
    print("      - table2_model_features.csv")
    print("      - table3_model_internal_performance.csv")
    print("      - table3_model_internal_performance_with_ci.csv")
    print("      - file_column_mapping_checklist.csv")
    print("      - oof_confusion_matrix_model{idx}_*.csv（每个模型一份，若 OOF 可读）")
    if not args.skip_shap:
        print("      - shap_feature_importance_long.csv")
        print("      - shap_feature_importance_wide.csv（若可生成）")


if __name__ == "__main__":
    main()
