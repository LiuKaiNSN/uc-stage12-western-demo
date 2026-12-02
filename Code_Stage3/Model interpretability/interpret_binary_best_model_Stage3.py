# -*- coding: utf-8 -*-
"""
Stage3 triclass (Montreal E1/E2/E3) best tree-model interpretability.

- Full-sample TreeExplainer SHAP on training + external CSVs
- Global mean |SHAP| over all locked features (typically 12)
- Per-class Top-K SHAP for P(E1), P(E2), P(E3)  (class labels from class_mapping.json)
- Multiclass PDP (Top-K by global SHAP): three lines P(class=k) per feature

Tree ML only: XGBoost / LightGBM / CatBoost / RandomForest Pipelines.

PowerShell example::

  cd F:\\KeTi\\Project
  .\\.venv\\Scripts\\Activate.ps1
  python "F:\\KeTi\\Project\\Script\\interpret_binary_best_model_Stage3.py" `
    --model-run-dir "F:\\KeTi\\Project\\TCM\\output\\Stage3\\4_run_20260607_162536" `
    --train-csv "F:\\KeTi\\Project\\TCM\\data\\ATrain-Stage3.csv" `
    --external-csv "F:\\KeTi\\Project\\TCM\\data\\ATest-Stage3.csv"
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence
from sklearn.pipeline import Pipeline

try:
    import shap

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    shap = None  # type: ignore

from external_validate_stage1 import build_feature_matrix

TREE_STEP_NAMES = frozenset({"rf", "xgb", "lgbm", "cat"})
PDP_CLASS_COLORS = ("#4C72B0", "#55A868", "#C44E52")


def _safe_feature_token(feature: str) -> str:
    token = "".join(c if c.isalnum() or c in "._-" else "_" for c in feature.strip())
    return token or "feature"


def ranked_plot_filename(rank: int, feature: str, plot_ext: str) -> str:
    return f"rank{int(rank):02d}_{_safe_feature_token(feature)}.{plot_ext}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage3 triclass tree-model: SHAP (train+external) + multiclass PDP"
    )
    p.add_argument("--model-run-dir", type=str, required=True)
    p.add_argument("--train-csv", type=str, required=True)
    p.add_argument("--external-csv", type=str, required=True)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--id-col", type=str, default="No")
    p.add_argument("--label-col", type=str, default="Disease")
    p.add_argument(
        "--per-class-top-k",
        type=int,
        default=5,
        help="Top features per class E1/E2/E3 by class-specific mean |SHAP| (default 5)",
    )
    p.add_argument(
        "--pdp-top-k",
        type=int,
        default=10,
        help="Top features for multiclass PDP by global training SHAP (default 10)",
    )
    p.add_argument("--grid-points", type=int, default=50, help="PDP grid resolution")
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--plot-format", type=str, default="png", choices=["png", "pdf"])
    p.add_argument("--save-shap-matrix", action="store_true")
    return p.parse_args()


def _load_pipeline(model_path: Path) -> Pipeline:
    obj = joblib.load(model_path)
    if isinstance(obj, dict):
        raise TypeError("Deep-learning bundle not supported; use tree ML Pipeline only.")
    if not isinstance(obj, Pipeline):
        raise TypeError(f"Expected sklearn Pipeline, got {type(obj).__name__}")
    tree_name = obj.steps[-1][0]
    if tree_name not in TREE_STEP_NAMES:
        raise ValueError(f"Unsupported tree step {tree_name!r}; expected {sorted(TREE_STEP_NAMES)}.")
    return obj


def _load_class_names(run_dir: Path) -> List[str]:
    path = run_dir / "class_mapping.json"
    if not path.exists():
        return ["1", "2", "3"]
    data = json.loads(path.read_text(encoding="utf-8"))
    names = list(data.get("class_names", ["1", "2", "3"]))
    if len(names) != 3:
        raise ValueError(f"class_mapping.json must list 3 classes, got {names}")
    return names


def _transform_imputed(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(pipe.named_steps["imputer"].transform(X), dtype=float)


def _tree_estimator(pipe: Pipeline) -> Any:
    return pipe.steps[-1][1]


def _shap_array_3d(raw: Any) -> np.ndarray:
    """Return (n_samples, n_features, n_classes)."""
    if isinstance(raw, list):
        stacked = [np.asarray(r, dtype=float) for r in raw]
        if len(stacked) == 1:
            return stacked[0][:, :, np.newaxis]
        return np.stack(stacked, axis=-1)
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise RuntimeError(f"Unexpected SHAP shape: {arr.shape}")
    return arr


def compute_multiclass_tree_shap(
    pipe: Pipeline,
    X: pd.DataFrame,
    feature_names: List[str],
    class_names: List[str],
) -> Tuple[np.ndarray, pd.DataFrame, List[pd.DataFrame]]:
    if not HAS_SHAP:
        raise RuntimeError("Package 'shap' is required.")

    X_imp = _transform_imputed(pipe, X)
    tree = _tree_estimator(pipe)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = shap.TreeExplainer(tree).shap_values(X_imp)
    sv = _shap_array_3d(raw)
    if sv.shape[0] != len(X) or sv.shape[1] != len(feature_names):
        raise RuntimeError(f"SHAP shape {sv.shape} incompatible with data.")
    if sv.shape[2] != len(class_names):
        raise RuntimeError(f"SHAP n_classes={sv.shape[2]} != {len(class_names)}")

    per_class: List[pd.DataFrame] = []
    class_mean_abs: List[np.ndarray] = []
    for ci, cname in enumerate(class_names):
        ma = np.mean(np.abs(sv[:, :, ci]), axis=0)
        class_mean_abs.append(ma)
        df_c = pd.DataFrame({"feature": feature_names, "mean_abs_shap": ma})
        df_c = df_c.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        df_c["rank"] = np.arange(1, len(df_c) + 1)
        df_c["class"] = cname
        df_c["shap_target"] = f"P(E{cname})"
        per_class.append(df_c)

    global_ma = np.mean(np.stack(class_mean_abs, axis=0), axis=0)
    imp_global = pd.DataFrame({"feature": feature_names, "mean_abs_shap": global_ma})
    imp_global = imp_global.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_global["rank"] = np.arange(1, len(imp_global) + 1)
    imp_global["n_samples"] = len(X)
    imp_global["shap_method"] = "TreeExplainer"
    imp_global["shap_target"] = "mean over classes of |SHAP| on P(class=k)"
    return sv, imp_global, per_class


def plot_shap_bar(importance: pd.DataFrame, out_path: Path, title: str, top_n: int | None = None) -> None:
    sub = importance if top_n is None else importance.head(top_n)
    sub = sub.sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(sub))))
    ax.barh(sub["feature"], sub["mean_abs_shap"], color="#4C72B0")
    ax.set_xlabel("Mean |SHAP|")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_multiclass_pdp(
    pipe: Pipeline,
    X: pd.DataFrame,
    feature: str,
    feature_names: List[str],
    class_names: List[str],
    grid_points: int,
    out_path: Path,
) -> pd.DataFrame:
    Xf = X.astype(float)
    feat_idx = feature_names.index(feature)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pd_res = partial_dependence(
            pipe,
            Xf,
            features=[feat_idx],
            grid_resolution=grid_points,
            response_method="predict_proba",
            method="brute",
        )
    grid = np.asarray(pd_res["grid_values"][0], dtype=float)
    avg = np.asarray(pd_res["average"], dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    rows: List[Dict[str, Any]] = []
    for ci, cname in enumerate(class_names):
        if avg.ndim == 3:
            y = avg[ci, 0, :]
        elif avg.ndim == 2:
            y = avg[ci, :] if avg.shape[0] == len(class_names) else avg[0, :]
        else:
            raise RuntimeError(f"Unexpected PDP average shape {avg.shape}")
        color = PDP_CLASS_COLORS[ci % len(PDP_CLASS_COLORS)]
        ax.plot(grid, y, linewidth=2, color=color, label=f"P(E{cname})")
        for g, p in zip(grid, y):
            rows.append(
                {
                    "feature": feature,
                    "grid": float(g),
                    "class": cname,
                    "p_class": float(p),
                }
            )

    ax.set_xlabel(feature)
    ax.set_ylabel("Predicted class probability")
    ax.set_title(f"Partial Dependence: {feature}")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


def _read_features(feats_path: Path) -> List[str]:
    return [x.strip() for x in feats_path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _load_X(csv_path: Path, feature_names: List[str], id_col: str, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    X, missing = build_feature_matrix(df, feature_names)
    extra = [c for c in df.columns if c not in feature_names and c not in {id_col, label_col}]
    if missing:
        print(
            f"    [note] {csv_path.name}: {len(missing)} feature(s) missing -> NaN: "
            f"{missing[:8]}{'...' if len(missing) > 8 else ''}"
        )
    if extra:
        print(
            f"    [note] {csv_path.name}: {len(extra)} extra column(s) ignored: "
            f"{extra[:8]}{'...' if len(extra) > 8 else ''}"
        )
    return X


def _write_shap_bundle(
    out_root: Path,
    split_name: str,
    sv: np.ndarray,
    imp_global: pd.DataFrame,
    per_class: List[pd.DataFrame],
    class_names: List[str],
    feature_names: List[str],
    per_class_top_k: int,
    plot_ext: str,
    n_samples: int,
) -> None:
    root = out_root / f"shap_{split_name}"
    root.mkdir(parents=True, exist_ok=True)
    imp_global.to_csv(root / "shap_feature_importance_global.csv", index=False, encoding="utf-8-sig")
    plot_shap_bar(
        imp_global,
        root / f"shap_summary_bar_global.{plot_ext}",
        title=f"Global SHAP (n={n_samples}, mean |SHAP| over E1/E2/E3)",
        top_n=None,
    )
    by_class = root / "by_class"
    by_class.mkdir(parents=True, exist_ok=True)
    for df_c, cname in zip(per_class, class_names):
        df_c.to_csv(by_class / f"shap_class_E{cname}.csv", index=False, encoding="utf-8-sig")
        plot_shap_bar(
            df_c,
            by_class / f"shap_summary_bar_E{cname}_top{per_class_top_k}.{plot_ext}",
            title=f"SHAP for P(E{cname}) (top {per_class_top_k}, n={n_samples})",
            top_n=per_class_top_k,
        )


def main() -> None:
    args = parse_args()
    run_dir = Path(args.model_run_dir).resolve()
    train_csv = Path(args.train_csv).resolve()
    external_csv = Path(args.external_csv).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (run_dir / "interpretability")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = run_dir / "final_model.joblib"
    feats_path = run_dir / "final_features_used.txt"
    if not model_path.exists() or not feats_path.exists():
        raise FileNotFoundError(f"Missing {model_path} or {feats_path}")

    pipe = _load_pipeline(model_path)
    feature_names = _read_features(feats_path)
    class_names = _load_class_names(run_dir)
    tree_step = pipe.steps[-1][0]

    X_train = _load_X(train_csv, feature_names, args.id_col, args.label_col)
    X_ext = _load_X(external_csv, feature_names, args.id_col, args.label_col)

    print(">>> SHAP (TreeExplainer, full samples, triclass)")
    sv_train, imp_train, per_train = compute_multiclass_tree_shap(pipe, X_train, feature_names, class_names)
    sv_ext, imp_ext, per_ext = compute_multiclass_tree_shap(pipe, X_ext, feature_names, class_names)

    ext = args.plot_format
    _write_shap_bundle(
        out_dir, "train", sv_train, imp_train, per_train, class_names, feature_names,
        args.per_class_top_k, ext, len(X_train),
    )
    _write_shap_bundle(
        out_dir, "external", sv_ext, imp_ext, per_ext, class_names, feature_names,
        args.per_class_top_k, ext, len(X_ext),
    )

    if args.save_shap_matrix:
        for split, sv in [("train", sv_train), ("external", sv_ext)]:
            for ci, cname in enumerate(class_names):
                pd.DataFrame(sv[:, :, ci], columns=feature_names).to_csv(
                    out_dir / f"shap_{split}" / f"shap_values_matrix_E{cname}.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

    pdp_rows = imp_train.head(args.pdp_top_k).copy()
    pdp_rows.to_csv(out_dir / "top_features_for_pdp.csv", index=False, encoding="utf-8-sig")
    print(f"    Global features (all {len(feature_names)}); PDP top-{args.pdp_top_k}: {pdp_rows['feature'].tolist()}")

    print(">>> Multiclass PDP on training set")
    pdp_dir = out_dir / "marginal_effects" / "pdp"
    pdp_dir.mkdir(parents=True, exist_ok=True)
    pdp_tables: List[pd.DataFrame] = []
    for _, row in pdp_rows.iterrows():
        rank = int(row["rank"])
        feat = str(row["feature"])
        plot_name = ranked_plot_filename(rank, feat, ext)
        print(f"    rank{rank:02d} {feat}: PDP -> {plot_name}")
        pdf = run_multiclass_pdp(
            pipe, X_train, feat, feature_names, class_names, args.grid_points, pdp_dir / plot_name
        )
        pdf["shap_rank"] = rank
        pdp_tables.append(pdf)

    pd.concat(pdp_tables, ignore_index=True).to_csv(
        out_dir / "marginal_effects" / "pdp_curves.csv", index=False, encoding="utf-8-sig"
    )

    manifest: Dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "stage3_triclass",
        "model_run_dir": str(run_dir),
        "train_csv": str(train_csv),
        "external_csv": str(external_csv),
        "output_dir": str(out_dir),
        "tree_step": tree_step,
        "class_names": class_names,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "n_train": int(len(X_train)),
        "n_external": int(len(X_ext)),
        "shap_method": "TreeExplainer",
        "global_shap": "mean over classes of |SHAP| on P(class=k)",
        "per_class_top_k": args.per_class_top_k,
        "pdp_top_k": args.pdp_top_k,
        "pdp_features": pdp_rows[["rank", "feature", "mean_abs_shap"]].to_dict(orient="records"),
        "marginal_effects": "multiclass PDP on training set only; no ALE",
        "grid_points": args.grid_points,
    }
    locked = run_dir / "locked_params.json"
    if locked.exists():
        manifest["locked_params"] = json.loads(locked.read_text(encoding="utf-8"))

    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(">>> Done")
    print(f"    Output: {out_dir}")


if __name__ == "__main__":
    main()
