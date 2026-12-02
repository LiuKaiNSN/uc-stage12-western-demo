# -*- coding: utf-8 -*-
"""Stage3 累积阈值二元 LR（T1/T2）合成三分类概率 — 共用逻辑。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from _ordinal_stage3_common import (
    ORDINAL_RUN_PREFIX_CUMLINK,
    evaluate_with_ordinal,
    extend_cv_summary_with_ordinal,
    extend_oof_metrics_with_ordinal,
    install_ordinal_stage3_runtime,
    proba_from_cumulative,
)


class CumulativeLinkLRClassifier(BaseEstimator, ClassifierMixin):
    """两个二分类 Pipeline（P(Y>0), P(Y>1)）单调合成三类 predict_proba。"""

    def __init__(self, n_classes: int = 3):
        self.n_classes = int(n_classes)

    def fit(self, X: np.ndarray, y: np.ndarray):
        del X, y
        if not hasattr(self, "pipe_t1_") or not hasattr(self, "pipe_t2_"):
            raise ValueError("请先设置已拟合的 pipe_t1_ 与 pipe_t2_")
        self.classes_ = np.arange(self.n_classes, dtype=int)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = self.pipe_t1_.predict_proba(X)[:, 1]
        p2 = self.pipe_t2_.predict_proba(X)[:, 1]
        return proba_from_cumulative(p1, p2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(int)


def y_binary_gt(y: np.ndarray, threshold: int) -> np.ndarray:
    return (np.asarray(y, dtype=int).ravel() > threshold).astype(int)


def tune_lr_binary_on_outer_train(
    module: Any,
    X_train_sel: pd.DataFrame,
    y_bin: np.ndarray,
    cfg: Any,
    random_state: int,
    param_prefix: str,
) -> Tuple[dict, pd.DataFrame]:
    pipe = module.build_lr_pipeline(
        final_params={"C": 1.0, "penalty": "l2", "solver": "lbfgs"},
        random_state=random_state,
    )
    param_distributions: List[dict] = []
    penalties = [p.lower() for p in cfg.lr_penalty_grid]
    solvers = [s.lower() for s in cfg.lr_solver_grid]
    c_candidates = sorted(float(x) for x in cfg.lr_c_grid if float(x) > 0)
    if len(c_candidates) == 0:
        raise ValueError("lr_c_grid 需至少包含一个正数")
    c_dist: Union[List[float], object]
    if len(c_candidates) == 1:
        c_dist = [c_candidates[0]]
    else:
        c_dist = loguniform(c_candidates[0], c_candidates[-1])

    if "liblinear" in solvers:
        valid_pen = [p for p in penalties if p in ("l1", "l2")]
        if valid_pen:
            param_distributions.append({"lr__C": c_dist, "lr__penalty": valid_pen, "lr__solver": ["liblinear"]})
    if "lbfgs" in solvers and "l2" in penalties:
        param_distributions.append({"lr__C": c_dist, "lr__penalty": ["l2"], "lr__solver": ["lbfgs"]})
    if "saga" in solvers:
        valid_pen = [p for p in penalties if p in ("l1", "l2")]
        if valid_pen:
            param_distributions.append({"lr__C": c_dist, "lr__penalty": valid_pen, "lr__solver": ["saga"]})
    if not param_distributions:
        raise ValueError("LR 参数候选无有效组合")

    inner_cv = StratifiedKFold(
        n_splits=cfg.inner_folds,
        shuffle=True,
        random_state=random_state + 99,
    )
    rs = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=cfg.random_search_n_iter,
        scoring="f1_macro",
        cv=inner_cv,
        n_jobs=-1,
        refit=True,
        verbose=0,
        random_state=random_state + 123,
    )
    rs.fit(X_train_sel, y_bin)
    bp = rs.best_params_
    best_params = {
        f"{param_prefix}_C": float(bp["lr__C"]),
        f"{param_prefix}_penalty": str(bp["lr__penalty"]),
        f"{param_prefix}_solver": str(bp["lr__solver"]),
        f"{param_prefix}_best_inner_macro_f1": float(rs.best_score_),
    }
    return best_params, pd.DataFrame(rs.cv_results_).sort_values("rank_test_score")


def _lr_penalty_solver_pair_mode(best_params_per_fold: pd.DataFrame, prefix: str) -> Tuple[str, str]:
    """Aggregate penalty+solver as a joint pair (never mode them separately)."""
    pairs = [
        (str(p).strip().lower(), str(s).strip().lower())
        for p, s in zip(
            best_params_per_fold[f"{prefix}_penalty"],
            best_params_per_fold[f"{prefix}_solver"],
        )
    ]
    if not pairs:
        return "l2", "lbfgs"
    pair_counts = Counter(pairs)
    top_count = pair_counts.most_common(1)[0][1]
    top_pairs = [p for p, c in pair_counts.items() if c == top_count]
    if len(top_pairs) == 1:
        return top_pairs[0]
    # Tie-break: prefer the pair from the outer fold with best inner macro-F1 for this threshold.
    score_col = f"{prefix}_best_inner_macro_f1"
    if score_col in best_params_per_fold.columns:
        best_score = -1.0
        best_pair = top_pairs[0]
        for _, row in best_params_per_fold.iterrows():
            pair = (str(row[f"{prefix}_penalty"]).strip().lower(), str(row[f"{prefix}_solver"]).strip().lower())
            if pair in top_pairs and float(row[score_col]) > best_score:
                best_score = float(row[score_col])
                best_pair = pair
        return best_pair
    return top_pairs[0]


def _reconcile_lr_penalty_solver(penalty: str, solver: str) -> Tuple[str, str]:
    """Ensure sklearn LogisticRegression penalty/solver compatibility."""
    penalty = str(penalty).strip().lower()
    solver = str(solver).strip().lower()
    if solver == "lbfgs" and penalty not in ("l2", "none"):
        penalty = "l2"
    if solver == "liblinear" and penalty not in ("l1", "l2"):
        penalty = "l2"
    if solver == "saga" and penalty not in ("l1", "l2", "elasticnet", "none"):
        penalty = "l2"
    return penalty, solver


def lr_params_from_locked(locked: dict, key: str) -> dict:
    penalty, solver = _reconcile_lr_penalty_solver(
        locked[f"{key}_penalty"],
        locked[f"{key}_solver"],
    )
    return {
        "C": float(locked[f"{key}_C"]),
        "penalty": penalty,
        "solver": solver,
    }


def aggregate_locked_params_cumlink(best_params_per_fold: pd.DataFrame) -> dict:
    def _med_mode_t1t2(prefix: str) -> dict:
        pen, sol = _lr_penalty_solver_pair_mode(best_params_per_fold, prefix)
        out: dict = {
            f"{prefix}_C": float(np.median(best_params_per_fold[f"{prefix}_C"].astype(float).values)),
            f"{prefix}_penalty": pen,
            f"{prefix}_solver": sol,
        }
        col = f"{prefix}_best_inner_macro_f1"
        if col in best_params_per_fold.columns:
            out[f"{prefix}_best_inner_macro_f1_median"] = float(best_params_per_fold[col].median())
        return out

    locked: dict = {}
    locked.update(_med_mode_t1t2("t1"))
    locked.update(_med_mode_t1t2("t2"))
    return locked


def fit_cumlink_model(
    module: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    locked: dict,
    random_state: int,
) -> CumulativeLinkLRClassifier:
    pipe_t1 = module.build_lr_pipeline(lr_params_from_locked(locked, "t1"), random_state=random_state + 11)
    pipe_t2 = module.build_lr_pipeline(lr_params_from_locked(locked, "t2"), random_state=random_state + 22)
    pipe_t1.fit(X, y_binary_gt(y, 0))
    pipe_t2.fit(X, y_binary_gt(y, 1))
    model = CumulativeLinkLRClassifier(n_classes=3)
    model.pipe_t1_ = pipe_t1
    model.pipe_t2_ = pipe_t2
    model.classes_ = np.arange(3, dtype=int)
    return model


def patch_module_for_cumlink(module: Any, *, model_display: str, orig_evaluate_multiclass: Any) -> None:
    module.MODEL_ORD_NAME = model_display
    module.aggregate_locked_params = aggregate_locked_params_cumlink

    def evaluate_ord(y_true, y_prob, class_names):
        return evaluate_with_ordinal(orig_evaluate_multiclass, y_true, y_prob, class_names)

    module.evaluate_multiclass = evaluate_ord
    module.run_stage_a = lambda X_df, y, cfg, out_dir, class_names: run_stage_a_cumlink(
        module, X_df, y, cfg, out_dir, class_names, model_display=model_display
    )
    module.run_stage_b = lambda X_df, y, cfg, out_dir, class_names: run_stage_b_cumlink(
        module, X_df, y, cfg, out_dir, class_names, model_display=model_display
    )


def run_stage_a_cumlink(
    module: Any,
    X_df: pd.DataFrame,
    y: np.ndarray,
    cfg: Any,
    out_dir: Path,
    class_names: List[str],
    *,
    model_display: str,
) -> None:
    print(">>> 阶段A开始（累积阈值 LR）：嵌套CV + 特征共识 + T1/T2 调参 + 合成三分类评估")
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
        rs = cfg.random_state + fold_i

        bp1, cv1 = tune_lr_binary_on_outer_train(module, X_tr_sel, y_binary_gt(y_tr, 0), cfg, rs, "t1")
        cv1.to_csv(fold_dir / "gridsearch_cv_results_t1.csv", index=False, encoding="utf-8-sig")
        bp2, cv2 = tune_lr_binary_on_outer_train(module, X_tr_sel, y_binary_gt(y_tr, 1), cfg, rs + 7, "t2")
        cv2.to_csv(fold_dir / "gridsearch_cv_results_t2.csv", index=False, encoding="utf-8-sig")

        locked_fold = {**bp1, **bp2}
        model = fit_cumlink_model(module, X_tr_sel, y_tr, locked_fold, random_state=rs)
        y_prob = model.predict_proba(X_va_sel)
        y_pred = np.argmax(y_prob, axis=1)
        m = module.evaluate_multiclass(y_va, y_prob, class_names=class_names)
        m["outer_fold"] = fold_i
        m["n_features"] = len(consensus_feats)
        fold_metrics.append(m)

        fold_rec: Dict[str, Any] = {"outer_fold": fold_i, "n_features": len(consensus_feats)}
        fold_rec.update(locked_fold)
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
        "model": model_display,
        "task": "ordinal",
        "ordinal_method": "cumulative_threshold_binary_LR (T1: y>0, T2: y>1) + monotonic proba",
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
            "note": "T1 and T2 tuned separately with macro-F1",
        },
        "ordinal_endpoints_exploratory": ["qwk", "ordinal_mae"],
        "run_prefix": ORDINAL_RUN_PREFIX_CUMLINK,
        "has_skrebate": module.HAS_SKREBATE,
        "has_xgboost": getattr(module, "HAS_XGB", False),
        "auto_locked_feature_count": len(auto_feats),
    }
    module.save_json(stage_a_meta, out_dir / "stage_a_meta.json")

    extend_cv_summary_with_ordinal(out_dir)
    extend_oof_metrics_with_ordinal(out_dir)

    print(">>> 阶段A完成")
    print(f"    macro-F1(mean±sd): {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}")
    if "ordinal_mae_mean" in summary:
        print(f"    ordinal-MAE(mean±sd): {summary['ordinal_mae_mean']:.4f} ± {summary['ordinal_mae_std']:.4f}")
    if "qwk_mean" in summary:
        print(f"    QWK(mean±sd): {summary['qwk_mean']:.4f} ± {summary['qwk_std']:.4f}")
    print(f"    自动锁定特征数: {len(auto_feats)}")
    print(f"    结果目录: {out_dir}")


def run_stage_b_cumlink(
    module: Any,
    X_df: pd.DataFrame,
    y: np.ndarray,
    cfg: Any,
    out_dir: Path,
    class_names: List[str],
    *,
    model_display: str,
) -> None:
    print(">>> 阶段B开始（累积阈值 LR）：加载锁定结果 -> 全数据训练 T1/T2 -> 合成最终模型")
    auto_feat_path = out_dir / "auto_locked_features.txt"
    locked_params_path = out_dir / "locked_params.json"
    class_map_path = out_dir / "class_mapping.json"
    if not auto_feat_path.exists() or not locked_params_path.exists() or not class_map_path.exists():
        raise FileNotFoundError("缺少阶段A输出文件")

    auto_feats = [x.strip() for x in auto_feat_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    locked_params = json.loads(locked_params_path.read_text(encoding="utf-8"))
    class_map = json.loads(class_map_path.read_text(encoding="utf-8"))
    class_names = class_map["class_names"]

    used_feature_source = "auto_locked_features"
    final_feats = auto_feats
    if cfg.manual_feature_file:
        manual_feats = module.load_manual_features(cfg.manual_feature_file)
        manual_feats = [f for f in manual_feats if f in X_df.columns]
        if not manual_feats:
            raise ValueError("manual feature file 无有效特征")
        final_feats = sorted(manual_feats)
        used_feature_source = f"manual_override({cfg.manual_feature_file})"

    X_sel = X_df[final_feats].copy()
    model = fit_cumlink_model(module, X_sel, y, locked_params, random_state=cfg.random_state + 777)
    y_prob_train = model.predict_proba(X_sel)
    y_pred_train = np.argmax(y_prob_train, axis=1)
    train_metrics = module.evaluate_multiclass(y, y_prob_train, class_names=class_names)

    joblib.dump(model, out_dir / "final_model.joblib")
    (out_dir / "final_features_used.txt").write_text("\n".join(final_feats) + "\n", encoding="utf-8")
    pd.DataFrame(
        {
            "y_true": y.astype(int),
            "y_pred": y_pred_train.astype(int),
            **{f"prob_{c}": y_prob_train[:, i] for i, c in enumerate(class_names)},
        }
    ).to_csv(out_dir / "train_predictions.csv", index=False, encoding="utf-8-sig")
    cm_train = confusion_matrix(y, y_pred_train, labels=list(range(len(class_names))))
    pd.DataFrame(
        cm_train,
        index=[f"true_{c}" for c in class_names],
        columns=[f"pred_{c}" for c in class_names],
    ).to_csv(out_dir / "train_confusion_matrix.csv", encoding="utf-8-sig")
    module.save_json(
        {
            "model": model_display,
            "task": "ordinal",
            "ordinal_method": "cumulative_threshold_binary_LR",
            "class_names": class_names,
            "feature_source": used_feature_source,
            "n_final_features": len(final_feats),
            "final_params": locked_params,
            "train_metrics_demo": train_metrics,
            "ordinal_endpoints_exploratory": ["qwk", "ordinal_mae"],
            "run_prefix": ORDINAL_RUN_PREFIX_CUMLINK,
        },
        out_dir / "final_model_meta.json",
    )

    if cfg.external_path:
        print(">>> 检测到 external_path，开始外部验证")
        ext_df = pd.read_csv(cfg.external_path)
        if cfg.id_col not in ext_df.columns or cfg.label_col not in ext_df.columns:
            raise ValueError("外部数据缺少 id_col 或 label_col")
        y_ext_raw = ext_df[cfg.label_col].astype(str).values
        class_to_idx = {c: i for i, c in enumerate(class_names)}
        y_ext = module.encode_labels_with_mapping(y_ext_raw, class_to_idx)
        X_ext = ext_df.drop(columns=[cfg.id_col, cfg.label_col]).copy()
        X_ext = X_ext.apply(pd.to_numeric, errors="coerce")
        miss = [c for c in final_feats if c not in X_ext.columns]
        if miss:
            raise ValueError(f"外部数据缺少最终特征列: {miss}")
        X_ext_sel = X_ext[final_feats].copy()
        y_prob_ext = model.predict_proba(X_ext_sel)
        y_pred_ext = np.argmax(y_prob_ext, axis=1)
        ext_metrics = module.evaluate_multiclass(y_ext, y_prob_ext, class_names=class_names)
        pd.DataFrame(
            {
                "y_true": y_ext.astype(int),
                "y_pred": y_pred_ext.astype(int),
                **{f"prob_{c}": y_prob_ext[:, i] for i, c in enumerate(class_names)},
            }
        ).to_csv(out_dir / "external_predictions.csv", index=False, encoding="utf-8-sig")
        cm_ext = confusion_matrix(y_ext, y_pred_ext, labels=list(range(len(class_names))))
        pd.DataFrame(
            cm_ext,
            index=[f"true_{c}" for c in class_names],
            columns=[f"pred_{c}" for c in class_names],
        ).to_csv(out_dir / "external_confusion_matrix.csv", encoding="utf-8-sig")
        module.save_json(ext_metrics, out_dir / "external_metrics.json")
        pair_ext = module.pairwise_metrics_from_multiclass(y_ext, y_prob_ext, class_names=class_names)
        pair_ext.to_csv(out_dir / "external_pairwise_binary_metrics.csv", index=False, encoding="utf-8-sig")
        print(f">>> 外部验证 macro-F1: {ext_metrics['macro_f1']:.4f}")

    print(">>> 阶段B完成")
    print(f"    最终特征数: {len(final_feats)}")
    print(f"    特征来源: {used_feature_source}")
    print(f"    结果目录: {out_dir}")


def setup_cumlink_lr3_runtime(module: Any) -> None:
    install_ordinal_stage3_runtime(module, prefix=ORDINAL_RUN_PREFIX_CUMLINK)
