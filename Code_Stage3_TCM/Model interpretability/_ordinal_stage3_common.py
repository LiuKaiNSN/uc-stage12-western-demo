# -*- coding: utf-8 -*-
"""Stage3 有序分类（E1/E2/E3）共用工具：评估指标、mord 包装、Stage3 编号输出、模块 patch。"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import cohen_kappa_score, f1_score, make_scorer

try:
    from mord import LogisticAT, LogisticIT

    HAS_MORD = True
except Exception:
    HAS_MORD = False
    LogisticIT = None  # type: ignore
    LogisticAT = None  # type: ignore

# 11=LogisticIT, 12=LogisticAT, 13=cumulative-link LR
# 数据/输出路径与 LR3、XGBoost3 相同，全部由命令行 --data-path、--output-dir 等指定，不在此写死。
ORDINAL_RUN_PREFIX_IT = 11
ORDINAL_RUN_PREFIX_AT = 12
ORDINAL_RUN_PREFIX_CUMLINK = 13


def make_prefixed_output_dir(base_dir: str, prefix: int) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(base_dir) / f"{prefix}_run_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def last_run_pointer_path(base_output_dir: Path, prefix: int) -> Path:
    return base_output_dir / f"LAST_RUN_DIR_{prefix}.txt"


def write_last_run_pointer_prefixed(base_output_dir: Path, run_dir: Path, prefix: int) -> None:
    base_output_dir.mkdir(parents=True, exist_ok=True)
    last_run_pointer_path(base_output_dir, prefix).write_text(str(run_dir.resolve()), encoding="utf-8")


def resolve_stage_b_run_dir(base_out: Path, cfg: Any, prefix: int) -> Path:
    ptr = last_run_pointer_path(base_out, prefix)
    if cfg.run_dir:
        if str(cfg.run_dir).strip().lower() == "auto":
            if not ptr.exists():
                raise FileNotFoundError(
                    f"未找到 {ptr}。请先运行一次阶段A，或用 --run-dir 指向具体 {prefix}_run_* 文件夹。"
                )
            return Path(ptr.read_text(encoding="utf-8").strip())
        return Path(cfg.run_dir)
    if ptr.exists():
        out_dir = Path(ptr.read_text(encoding="utf-8").strip())
        print(f">>> 未指定 --run-dir：使用 {ptr.name} -> {out_dir.resolve()}")
        print(f"    若本次不是前缀 {prefix} 的阶段B，请显式传入 --run-dir。")
        return out_dir
    raise FileNotFoundError(
        f"阶段B 未指定 --run-dir，且未找到 {ptr.name}。\n"
        f'请先运行阶段A，或：--run-dir "{base_out.resolve() / f"{prefix}_run_时间戳"}"'
    )


def install_ordinal_stage3_runtime(module: Any, *, prefix: int) -> None:
    """替换 make_output_dir / write_last_run_pointer / main；保留 LR3 的 parse_args（命令行自调路径）。"""

    def make_output_dir(base_dir: str) -> Path:
        return make_prefixed_output_dir(base_dir, prefix)

    def write_last_run_pointer(base_output_dir: Path, run_dir: Path) -> None:
        write_last_run_pointer_prefixed(base_output_dir, run_dir, prefix)

    def main_wrapped() -> None:
        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)

        cfg = module.parse_args()
        base_out = Path(cfg.output_dir)
        ptr = last_run_pointer_path(base_out, prefix)

        if cfg.stage in ["A", "all"]:
            out_dir = make_output_dir(str(base_out))
        else:
            out_dir = resolve_stage_b_run_dir(base_out, cfg, prefix)
            if not out_dir.exists():
                raise FileNotFoundError(f"阶段B指定的 run 目录不存在: {out_dir}")

        print(">>> 读取数据")
        X_df, y, feature_names, class_names, _ = module.load_data(cfg.data_path, cfg.id_col, cfg.label_col)
        print(f"    样本数: {len(y)}; 特征数: {len(feature_names)}; 类别: {class_names}")
        print(f"    HAS_SKREBATE={module.HAS_SKREBATE}, HAS_XGB={module.HAS_XGB}")
        cls_dist = pd.Series(y).value_counts().sort_index().to_dict()
        print(f"    类别分布(idx->count): {cls_dist}")

        if cfg.stage in ["A", "all"]:
            module.run_stage_a(X_df, y, cfg, out_dir, class_names=class_names)
            write_last_run_pointer(base_out, out_dir)
            print(f">>> 已写入最新 run 目录指针: {ptr.resolve()}")
            print(f"    内容为: {out_dir.resolve()}")

        if cfg.stage in ["B", "all"]:
            if cfg.stage == "B":
                class_map_path = out_dir / "class_mapping.json"
                if class_map_path.exists():
                    class_names = json.loads(class_map_path.read_text(encoding="utf-8"))["class_names"]
            module.run_stage_b(X_df, y, cfg, out_dir, class_names=class_names)

        print(">>> 全部完成")

    module.make_output_dir = make_output_dir
    module.write_last_run_pointer = write_last_run_pointer
    module.main = main_wrapped
    module.ORDINAL_RUN_PREFIX = prefix


def ordinal_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()
    return float(np.mean(np.abs(y_true - y_pred)))


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()
    if len(y_true) == 0:
        return float("nan")
    try:
        return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    except Exception:
        return float("nan")


def proba_from_cumulative(p_gt_0: np.ndarray, p_gt_1: np.ndarray) -> np.ndarray:
    """由 P(Y>0), P(Y>1) 单调合成三类概率 (n,3)。"""
    p1 = np.clip(np.asarray(p_gt_0, dtype=float).ravel(), 0.0, 1.0)
    p2 = np.clip(np.asarray(p_gt_1, dtype=float).ravel(), 0.0, 1.0)
    p2 = np.minimum(p2, p1)
    p0 = 1.0 - p1
    p_mid = p1 - p2
    p_last = p2
    out = np.column_stack([p0, p_mid, p_last])
    row_sum = out.sum(axis=1, keepdims=True)
    return out / np.clip(row_sum, 1e-12, None)


def scores_from_proba(y_prob: np.ndarray) -> np.ndarray:
    k = np.arange(y_prob.shape[1], dtype=float).reshape(1, -1)
    return (y_prob * k).sum(axis=1)


def proba_from_scores(scores: np.ndarray, n_classes: int, temperature: float = 0.5) -> np.ndarray:
    s = np.asarray(scores, dtype=float).reshape(-1, 1)
    k = np.arange(n_classes, dtype=float).reshape(1, -1)
    tau = max(float(temperature), 1e-6)
    logits = -((s - k) ** 2) / tau
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)


class _MordOrdinalClassifierBase(BaseEstimator, ClassifierMixin):
    _mord_class: Any = None
    _method_name: str = "mord"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray):
        if not HAS_MORD:
            raise ImportError("未安装 mord，请执行: pip install mord")
        if self._mord_class is None:
            raise RuntimeError("未设置 _mord_class")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int).ravel()
        self.estimator_ = self._mord_class(alpha=float(self.alpha))
        self.estimator_.fit(X, y)
        self.classes_ = np.sort(np.unique(y)).astype(int)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.estimator_.predict(np.asarray(X, dtype=float)).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if hasattr(self.estimator_, "predict_proba"):
            return np.asarray(self.estimator_.predict_proba(X), dtype=float)
        pred = self.predict(X)
        n = len(self.classes_)
        out = np.zeros((len(X), n), dtype=float)
        idx_map = {int(c): i for i, c in enumerate(self.classes_)}
        for i, p in enumerate(pred):
            j = idx_map.get(int(p), int(np.clip(p, 0, n - 1)))
            out[i, j] = 1.0
        return out


class MordLogisticITClassifier(_MordOrdinalClassifierBase):
    """mord.LogisticIT"""

    _mord_class = LogisticIT if HAS_MORD else None
    _method_name = "mord.LogisticIT"


class MordLogisticATClassifier(_MordOrdinalClassifierBase):
    """mord.LogisticAT"""

    _mord_class = LogisticAT if HAS_MORD else None
    _method_name = "mord.LogisticAT"


class OrdinalRegressionClassifier(BaseEstimator, ClassifierMixin):
    """树回归有序近似（保留供参考，当前 Stage3 有序方案未使用）。"""

    def __init__(self, regressor: Any, n_classes: int = 3, prob_temperature: float = 0.5):
        from sklearn.base import clone

        self.regressor = regressor
        self.n_classes = int(n_classes)
        self.prob_temperature = float(prob_temperature)
        self._clone = clone

    def fit(self, X: np.ndarray, y: np.ndarray):
        from sklearn.base import clone

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X, y)
        self.classes_ = np.arange(self.n_classes, dtype=int)
        return self

    def _scores(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.regressor_.predict(np.asarray(X, dtype=float)), dtype=float).ravel()

    def predict(self, X: np.ndarray) -> np.ndarray:
        s = self._scores(X)
        return np.clip(np.rint(s), 0, self.n_classes - 1).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return proba_from_scores(self._scores(X), self.n_classes, self.prob_temperature)


def make_macro_f1_scorer(n_classes: int = 3):
    def _score(y_true, y_prob):
        y_prob = np.asarray(y_prob)
        if y_prob.ndim == 1:
            y_prob = np.column_stack([1.0 - y_prob, y_prob])
        y_pred = np.argmax(y_prob, axis=1)
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return make_scorer(_score, needs_proba=True)


def evaluate_with_ordinal(
    evaluate_multiclass_fn: Callable,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
) -> Dict[str, float]:
    y_pred = np.argmax(y_prob, axis=1)
    out = dict(evaluate_multiclass_fn(y_true, y_prob, class_names))
    out["ordinal_mae"] = ordinal_mae(y_true, y_pred)
    out["qwk"] = quadratic_weighted_kappa(y_true, y_pred)
    return out


def extend_cv_summary_with_ordinal(out_dir: Path) -> None:
    fold_path = out_dir / "fold_metrics.csv"
    summary_path = out_dir / "cv_summary.json"
    if not fold_path.exists() or not summary_path.exists():
        return
    fold_df = pd.read_csv(fold_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for col, prefix in [("ordinal_mae", "ordinal_mae"), ("qwk", "qwk")]:
        if col in fold_df.columns:
            summary[f"{prefix}_mean"] = float(fold_df[col].mean())
            summary[f"{prefix}_std"] = float(fold_df[col].std(ddof=1))
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def extend_oof_metrics_with_ordinal(out_dir: Path) -> None:
    oof_path = out_dir / "oof_metrics.json"
    ci_path = out_dir / "oof_metrics_with_ci.json"
    if not oof_path.exists():
        return
    oof_df = pd.read_csv(out_dir / "oof_predictions.csv")
    if "y_true" not in oof_df.columns or "y_pred" not in oof_df.columns:
        return
    yt = oof_df["y_true"].values.astype(int)
    yp = oof_df["y_pred"].values.astype(int)
    metrics = json.loads(oof_path.read_text(encoding="utf-8"))
    metrics["ordinal_mae"] = ordinal_mae(yt, yp)
    metrics["qwk"] = quadratic_weighted_kappa(yt, yp)
    with open(oof_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    if ci_path.exists():
        ci_obj = json.loads(ci_path.read_text(encoding="utf-8"))
        ci_obj["point"] = metrics
        with open(ci_path, "w", encoding="utf-8") as f:
            json.dump(ci_obj, f, ensure_ascii=False, indent=2)


def patch_module_for_ordinal(
    module: Any,
    *,
    build_pipeline_fn: Callable,
    tune_fn: Callable,
    model_display: str,
    ordinal_method: str,
    orig_evaluate_multiclass: Callable,
    build_with_num_class: bool = False,
    run_prefix: int | None = None,
) -> None:
    """替换 build/tune/evaluate/run_stage_a，并在 stage_a 结束后补充有序汇总字段。"""

    module.build_lr_pipeline = build_pipeline_fn  # type: ignore[attr-defined]
    module.build_xgb_pipeline = build_pipeline_fn  # type: ignore[attr-defined]
    module.build_rf_pipeline = build_pipeline_fn  # type: ignore[attr-defined]
    module.tune_lr_on_outer_train = tune_fn  # type: ignore[attr-defined]
    module.evaluate_fixed_params_on_outer_train = tune_fn  # type: ignore[attr-defined]
    module.tune_rf_on_outer_train = tune_fn  # type: ignore[attr-defined]

    def evaluate_ord(y_true, y_prob, class_names):
        return evaluate_with_ordinal(orig_evaluate_multiclass, y_true, y_prob, class_names)

    module.evaluate_multiclass = evaluate_ord

    def run_stage_a_ord(X_df, y, cfg, out_dir, class_names):
        run_stage_a_ordinal(
            module,
            X_df,
            y,
            cfg,
            out_dir,
            class_names,
            build_pipeline_fn=build_pipeline_fn,
            tune_fn=tune_fn,
            build_with_num_class=build_with_num_class,
        )
        extend_cv_summary_with_ordinal(Path(out_dir))
        extend_oof_metrics_with_ordinal(Path(out_dir))
        meta_path = Path(out_dir) / "stage_a_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["task"] = "ordinal"
            meta["model"] = model_display
            meta["ordinal_method"] = ordinal_method
            meta["ordinal_endpoints_exploratory"] = ["qwk", "ordinal_mae"]
            if run_prefix is not None:
                meta["run_prefix"] = int(run_prefix)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

    module.run_stage_a = run_stage_a_ord

    orig_run_stage_b = module.run_stage_b

    def run_stage_b_ord(*args, **kwargs):
        orig_run_stage_b(*args, **kwargs)
        out_dir = args[3] if len(args) > 3 else kwargs["out_dir"]
        meta_path = Path(out_dir) / "final_model_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["task"] = "ordinal"
            meta["model"] = model_display
            meta["ordinal_method"] = ordinal_method
            meta["ordinal_endpoints_exploratory"] = ["qwk", "ordinal_mae"]
            if run_prefix is not None:
                meta["run_prefix"] = int(run_prefix)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

    module.run_stage_b = run_stage_b_ord


def run_stage_a_ordinal(
    module: Any,
    X_df: pd.DataFrame,
    y: np.ndarray,
    cfg: Any,
    out_dir: Path,
    class_names: List[str],
    *,
    build_pipeline_fn: Callable,
    tune_fn: Callable,
    build_with_num_class: bool = False,
) -> None:
    """与 LR3 的 run_stage_a 相同，fold_best_params 通用地写入 best_params。"""
    from collections import Counter

    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedKFold

    print(">>> 阶段A开始（有序）：嵌套CV + 特征共识 + 随机搜索调参 + 内部评估")
    skf_outer = StratifiedKFold(n_splits=cfg.outer_folds, shuffle=True, random_state=cfg.random_state)
    fold_metrics: List[dict] = []
    fold_best_params: List[dict] = []
    outer_feature_sets: List[List[str]] = []
    oof_records: List[dict] = []
    n_class = len(class_names)

    for fold_i, (tr_idx, va_idx) in enumerate(skf_outer.split(X_df, y), start=1):
        fold_dir = out_dir / f"outer_fold_{fold_i}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        X_tr, y_tr = X_df.iloc[tr_idx].copy(), y[tr_idx]
        X_va, y_va = X_df.iloc[va_idx].copy(), y[va_idx]

        consensus_feats, inner_freq_df = module.inner_consensus_features(
            X_outer_train=X_tr,
            y_outer_train=y_tr,
            cfg=cfg,
            num_class=n_class,
            seed_offset=fold_i * 1000,
            out_dir_fold=fold_dir,
        )
        pd.DataFrame({"feature": consensus_feats}).to_csv(
            fold_dir / "consensus_features_this_outer_fold.csv",
            index=False,
            encoding="utf-8-sig",
        )
        inner_freq_df.to_csv(fold_dir / "inner_feature_frequency.csv", index=False, encoding="utf-8-sig")
        outer_feature_sets.append(consensus_feats)

        X_tr_sel = X_tr[consensus_feats].copy()
        X_va_sel = X_va[consensus_feats].copy()

        tune_sig = tune_fn.__code__.co_varnames
        if "class_names" in tune_sig:
            best_params, cv_results = tune_fn(
                X_train_sel=X_tr_sel,
                y_train=y_tr,
                cfg=cfg,
                class_names=class_names,
                random_state=cfg.random_state + fold_i,
            )
        else:
            best_params, cv_results = tune_fn(
                X_train_sel=X_tr_sel,
                y_train=y_tr,
                cfg=cfg,
                random_state=cfg.random_state + fold_i,
            )
        cv_results.to_csv(fold_dir / "gridsearch_cv_results.csv", index=False, encoding="utf-8-sig")

        rs = cfg.random_state + fold_i
        if build_with_num_class:
            pipe = build_pipeline_fn(best_params, random_state=rs, num_class=n_class)
        else:
            pipe = build_pipeline_fn(best_params, random_state=rs)
        pipe.fit(X_tr_sel, y_tr)
        y_prob = pipe.predict_proba(X_va_sel)
        y_pred = np.argmax(y_prob, axis=1)
        m = module.evaluate_multiclass(y_va, y_prob, class_names=class_names)
        m["outer_fold"] = fold_i
        m["n_features"] = len(consensus_feats)
        fold_metrics.append(m)

        fold_rec: Dict[str, Any] = {"outer_fold": fold_i, "n_features": len(consensus_feats)}
        fold_rec.update(best_params)
        fold_best_params.append(fold_rec)

        for local_idx, idx in enumerate(va_idx):
            rec: Dict[str, Any] = {
                "row_index": int(idx),
                "y_true": int(y_va[local_idx]),
                "y_pred": int(y_pred[local_idx]),
                "outer_fold": fold_i,
            }
            for ci, cname in enumerate(class_names):
                rec[f"prob_{cname}"] = float(y_prob[local_idx, ci])
            oof_records.append(rec)

        cm = confusion_matrix(y_va, y_pred, labels=list(range(n_class)))
        pd.DataFrame(
            cm,
            index=[f"true_{c}" for c in class_names],
            columns=[f"pred_{c}" for c in class_names],
        ).to_csv(fold_dir / "confusion_matrix.csv", encoding="utf-8-sig")

    fold_metrics_df = pd.DataFrame(fold_metrics)
    fold_metrics_df.to_csv(out_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    summary: Dict[str, float] = {
        "macro_f1_mean": float(fold_metrics_df["macro_f1"].mean()),
        "macro_f1_std": float(fold_metrics_df["macro_f1"].std(ddof=1)),
        "weighted_f1_mean": float(fold_metrics_df["weighted_f1"].mean()),
        "weighted_f1_std": float(fold_metrics_df["weighted_f1"].std(ddof=1)),
        "balanced_acc_mean": float(fold_metrics_df["balanced_acc"].mean()),
        "balanced_acc_std": float(fold_metrics_df["balanced_acc"].std(ddof=1)),
        "acc_mean": float(fold_metrics_df["acc"].mean()),
        "acc_std": float(fold_metrics_df["acc"].std(ddof=1)),
        "macro_auc_ovr_mean": float(fold_metrics_df["macro_auc_ovr"].mean()),
        "macro_auc_ovr_std": float(fold_metrics_df["macro_auc_ovr"].std(ddof=1)),
    }
    if "ordinal_mae" in fold_metrics_df.columns:
        summary["ordinal_mae_mean"] = float(fold_metrics_df["ordinal_mae"].mean())
        summary["ordinal_mae_std"] = float(fold_metrics_df["ordinal_mae"].std(ddof=1))
    if "qwk" in fold_metrics_df.columns:
        summary["qwk_mean"] = float(fold_metrics_df["qwk"].mean())
        summary["qwk_std"] = float(fold_metrics_df["qwk"].std(ddof=1))
    module.save_json(summary, out_dir / "cv_summary.json")

    best_params_df = pd.DataFrame(fold_best_params)
    best_params_df.to_csv(out_dir / "best_params_per_fold.csv", index=False, encoding="utf-8-sig")

    oof_df = pd.DataFrame(oof_records).sort_values("row_index")
    oof_df.to_csv(out_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")

    oof_prob = oof_df[[f"prob_{c}" for c in class_names]].values.astype(float)
    oof_true = oof_df["y_true"].values.astype(int)
    oof_pred = oof_df["y_pred"].values.astype(int)
    oof_metrics = module.evaluate_multiclass(oof_true, oof_prob, class_names=class_names)
    module.save_json(oof_metrics, out_dir / "oof_metrics.json")
    oof_ci = module.bootstrap_multiclass_ci(
        y_true=oof_true,
        y_prob=oof_prob,
        class_names=class_names,
        n_boot=2000,
        seed=cfg.random_state,
    )
    module.save_json({"point": oof_metrics, "ci95": oof_ci}, out_dir / "oof_metrics_with_ci.json")
    pair_df = module.pairwise_metrics_from_multiclass(oof_true, oof_prob, class_names=class_names)
    pair_df.to_csv(out_dir / "pairwise_binary_metrics.csv", index=False, encoding="utf-8-sig")
    cm_oof = confusion_matrix(oof_true, oof_pred, labels=list(range(n_class)))
    pd.DataFrame(
        cm_oof,
        index=[f"true_{c}" for c in class_names],
        columns=[f"pred_{c}" for c in class_names],
    ).to_csv(out_dir / "oof_confusion_matrix.csv", encoding="utf-8-sig")

    feat_counter = Counter()
    for feats in outer_feature_sets:
        feat_counter.update(feats)
    freq_df = (
        pd.DataFrame([{"feature": f, "votes": c, "freq": c / cfg.outer_folds} for f, c in feat_counter.items()])
        .sort_values(["votes", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    freq_df.to_csv(out_dir / "feature_frequency.csv", index=False, encoding="utf-8-sig")
    auto_feats = freq_df.loc[(freq_df["votes"] / cfg.outer_folds) > cfg.consensus_threshold, "feature"].tolist()
    auto_feats = module.enforce_feature_count(auto_feats, freq_df["feature"].tolist(), cfg.final_max_features)
    (out_dir / "auto_locked_features.txt").write_text("\n".join(auto_feats) + "\n", encoding="utf-8")

    locked_params = module.aggregate_locked_params(best_params_df)
    module.save_json(locked_params, out_dir / "locked_params.json")
    module.save_json(
        {
            "class_names": class_names,
            "class_to_idx": {c: i for i, c in enumerate(class_names)},
            "idx_to_class": {str(i): c for i, c in enumerate(class_names)},
        },
        out_dir / "class_mapping.json",
    )

    stage_a_meta = {
        "model": getattr(module, "MODEL_ORD_NAME", "ordinal"),
        "task": "ordinal",
        "class_names": class_names,
        "consensus_threshold": cfg.consensus_threshold,
        "outer_folds": cfg.outer_folds,
        "inner_folds": cfg.inner_folds,
        "relief_top_k": cfg.relief_top_k,
        "rfe_n_features": cfg.rfe_n_features,
        "rfe_step": cfg.rfe_step,
        "corr_threshold": cfg.corr_threshold,
        "final_max_features": cfg.final_max_features,
        "hyperparam_search": {
            "method": "RandomizedSearchCV",
            "n_iter": cfg.random_search_n_iter,
            "scoring": "macro_f1",
        },
        "ordinal_endpoints_exploratory": ["qwk", "ordinal_mae"],
        "has_skrebate": module.HAS_SKREBATE,
        "has_xgboost": getattr(module, "HAS_XGB", False),
        "auto_locked_feature_count": len(auto_feats),
    }
    if hasattr(module, "ORDINAL_RUN_PREFIX"):
        stage_a_meta["run_prefix"] = int(module.ORDINAL_RUN_PREFIX)
    module.save_json(stage_a_meta, out_dir / "stage_a_meta.json")

    print(">>> 阶段A完成")
    print(f"    macro-F1(mean±sd): {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}")
    if "ordinal_mae_mean" in summary:
        print(f"    ordinal-MAE(mean±sd): {summary['ordinal_mae_mean']:.4f} ± {summary['ordinal_mae_std']:.4f}")
    if "qwk_mean" in summary:
        print(f"    QWK(mean±sd): {summary['qwk_mean']:.4f} ± {summary['qwk_std']:.4f}")
    print(f"    自动锁定特征数: {len(auto_feats)}")
    print(f"    结果目录: {out_dir}")
