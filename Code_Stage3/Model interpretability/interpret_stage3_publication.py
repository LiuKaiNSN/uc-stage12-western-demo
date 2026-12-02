# -*- coding: utf-8 -*-
"""
Stage3 triclass publication interpretability (3_run best model only).

Full TreeExplainer SHAP (train + external) with Stage12-equivalent outputs:
  - SHAP importance + correlation composite
  - Combined beeswarm / dependence (mean SHAP across P(E1), P(E2), P(E3))
  - Multiclass PDP (all locked features) + optional per-feature JPGs
  - Supplement: per-class P(Ek) composites

Does not modify Stage1/2 scripts.
"""

from __future__ import annotations

import argparse
import json
import shutil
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
from _interpret_feature_labels import STAGE3_CLASS_DISPLAY, display_names
from _pub_plot_style import apply_pub_style, save_pub_figure, style_axes
from _shap_composite_plot import plot_shap_importance_correlation

TREE_STEP_NAMES = frozenset({"rf", "xgb", "lgbm", "cat"})
PDP_CLASS_COLORS = ("#4C72B0", "#55A868", "#C44E52")
PUB_SHAP_STEMS = (
    "shap_importance_correlation",
    "shap_beeswarm_combined",
    "shap_dependence_combined",
)


def _safe_feature_token(feature: str) -> str:
    token = "".join(c if c.isalnum() or c in "._-" else "_" for c in feature.strip())
    return token or "feature"


def ranked_plot_filename(rank: int, feature: str, plot_ext: str) -> str:
    return f"rank{int(rank):02d}_{_safe_feature_token(feature)}.{plot_ext}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage3 publication: SHAP + PDP (train+external)")
    p.add_argument(
        "--model-run-dir",
        type=str,
        default=r"F:\KeTi\Project\outputs\Stage3\3_run_20260610_212320",
    )
    p.add_argument(
        "--train-csv",
        type=str,
        default=r"F:\KeTi\Project\Data\ATrain-Stage3.csv",
    )
    p.add_argument(
        "--external-csv",
        type=str,
        default=r"F:\KeTi\Project\Data\ATest-Stage3.csv",
    )
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--id-col", type=str, default="No")
    p.add_argument("--label-col", type=str, default="Disease")
    p.add_argument("--pdp-top-k", type=int, default=0, help="0 = all features for PDP")
    p.add_argument("--grid-points", type=int, default=25)
    p.add_argument("--random-seed", type=int, default=42)
    p.add_argument("--plot-format", type=str, default="jpg", choices=["jpg", "jpeg", "png", "pdf"])
    p.add_argument("--plot-max-samples", type=int, default=400)
    p.add_argument("--pdp-max-samples", type=int, default=400)
    p.add_argument("--save-individual-pdp", action="store_true", help="Save per-feature PDP JPGs")
    p.add_argument("--pdp-only", action="store_true", help="Only (re)compute PDP using existing SHAP tables")
    p.add_argument(
        "--pdp-features",
        type=str,
        default=None,
        help="Comma-separated PDP features only (e.g. FIB); merges into pdp_curves.csv",
    )
    p.add_argument("--save-shap-matrix", action="store_true")
    p.add_argument("--pub-figure-dir", type=str, default=None, help="Main Fig2: external SHAP copies")
    p.add_argument(
        "--pub-supplement-dir",
        type=str,
        default=None,
        help="Supplement SHAP/beeswarm/dependence/per-class composites",
    )
    p.add_argument("--pub-pdp-dir", type=str, default=None, help="Main Fig3 PDP copies")
    return p.parse_args()


def _plot_ext(args: argparse.Namespace) -> str:
    ext = args.plot_format.lower()
    return "jpg" if ext == "jpeg" else ext


def _load_pipeline(model_path: Path) -> Pipeline:
    obj = joblib.load(model_path)
    if isinstance(obj, dict):
        raise TypeError("Deep-learning bundle not supported.")
    if not isinstance(obj, Pipeline):
        raise TypeError(f"Expected Pipeline, got {type(obj).__name__}")
    if obj.steps[-1][0] not in TREE_STEP_NAMES:
        raise ValueError(f"Unsupported tree step {obj.steps[-1][0]!r}")
    return obj


def _read_features(feats_path: Path) -> List[str]:
    return [x.strip() for x in feats_path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _load_class_names(run_dir: Path) -> List[str]:
    path = run_dir / "class_mapping.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    names = list(data.get("class_names", ["1", "2", "3"]))
    if len(names) != 3:
        raise ValueError(f"Expected 3 classes, got {names}")
    return names


def _load_X(csv_path: Path, feature_names: List[str], id_col: str, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    X, missing = build_feature_matrix(df, feature_names)
    if missing:
        print(f"    [note] {csv_path.name}: {len(missing)} missing feature(s) -> NaN")
    return X


def _transform_imputed(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(pipe.named_steps["imputer"].transform(X), dtype=float)


def _tree_estimator(pipe: Pipeline) -> Any:
    return pipe.steps[-1][1]


def _shap_array_3d(raw: Any) -> np.ndarray:
    if isinstance(raw, list):
        stacked = [np.asarray(r, dtype=float) for r in raw]
        if len(stacked) == 1:
            return stacked[0][:, :, np.newaxis]
        return np.stack(stacked, axis=-1)
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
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
    per_class: List[pd.DataFrame] = []
    class_mean_abs: List[np.ndarray] = []
    for ci, cname in enumerate(class_names):
        ma = np.mean(np.abs(sv[:, :, ci]), axis=0)
        class_mean_abs.append(ma)
        df_c = pd.DataFrame({"feature": feature_names, "mean_abs_shap": ma})
        df_c = df_c.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        df_c["rank"] = np.arange(1, len(df_c) + 1)
        df_c["class"] = cname
        df_c["shap_target"] = f"P({class_display(cname)})"
        per_class.append(df_c)

    global_ma = np.mean(np.stack(class_mean_abs, axis=0), axis=0)
    imp_global = pd.DataFrame({"feature": feature_names, "mean_abs_shap": global_ma})
    imp_global = imp_global.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp_global["rank"] = np.arange(1, len(imp_global) + 1)
    imp_global["n_samples"] = len(X)
    imp_global["shap_method"] = "TreeExplainer"
    imp_global["shap_target"] = "mean |SHAP| over P(E1), P(E2), P(E3)"
    return sv, imp_global, per_class


def class_display(cname: str) -> str:
    return STAGE3_CLASS_DISPLAY.get(str(cname), f"E{cname}")


def pearson_corr_matrix(X_imp: np.ndarray) -> np.ndarray:
    if X_imp.shape[0] < 2:
        return np.eye(X_imp.shape[1])
    return np.corrcoef(X_imp, rowvar=False)


def shap_mean_across_classes(sv: np.ndarray) -> np.ndarray:
    return np.mean(sv, axis=2)


def _subsample(sv: np.ndarray, X_imp: np.ndarray, max_n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if len(sv) <= max_n:
        return sv, X_imp
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(sv), size=max_n, replace=False)
    return sv[idx], X_imp[idx]


def _feature_order(imp: pd.DataFrame) -> List[str]:
    return imp.sort_values("mean_abs_shap", ascending=False)["feature"].tolist()


def _reorder_shap(sv: np.ndarray, feature_names: List[str], order: List[str]) -> np.ndarray:
    idx = [feature_names.index(f) for f in order]
    return sv[:, idx]


def plot_beeswarm_combined(
    sv: np.ndarray,
    X_imp: np.ndarray,
    display_labels: List[str],
    out_path: Path,
    title: str,
    max_samples: int,
    seed: int,
) -> None:
    if not HAS_SHAP:
        return
    sv_p, x_p = _subsample(sv, X_imp, max_samples, seed)
    apply_pub_style()
    plt.figure()
    shap.summary_plot(
        sv_p,
        x_p,
        feature_names=display_labels,
        max_display=len(display_labels),
        show=False,
        plot_size=(10, max(6, 0.38 * len(display_labels))),
    )
    fig = plt.gcf()
    note = f"n={len(sv)}" if len(sv) == len(sv_p) else f"n={len(sv)}, plot n={len(sv_p)}"
    fig.suptitle(f"{title} ({note})", y=1.02, fontsize=12)
    save_pub_figure(fig, out_path)


def plot_dependence_combined(
    sv: np.ndarray,
    X_imp: np.ndarray,
    order: List[str],
    display_labels: List[str],
    out_path: Path,
    title: str,
    max_samples: int,
    seed: int,
) -> None:
    sv_p, x_p = _subsample(sv, X_imp, max_samples, seed + 1)
    n = len(order)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 2.8), squeeze=False)
    for k in range(n):
        ax = axes[k // ncols][k % ncols]
        ax.scatter(x_p[:, k], sv_p[:, k], c="#2166AC", alpha=0.35, s=10, edgecolors="none")
        ax.set_xlabel(display_labels[k], fontsize=8)
        ax.set_ylabel("SHAP", fontsize=8)
        ax.tick_params(labelsize=7)
        style_axes(ax)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout()
    save_pub_figure(fig, out_path)


def _write_global_composite(
    imp: pd.DataFrame,
    corr: np.ndarray,
    feature_names: List[str],
    disp_map: Dict[str, str],
    out_path: Path,
    title: str,
) -> None:
    order = _feature_order(imp)
    order_idx = [feature_names.index(f) for f in order]
    imp_ord = imp.set_index("feature").reindex(order).reset_index()
    corr_ord = corr[np.ix_(order_idx, order_idx)]
    plot_shap_importance_correlation(imp_ord, corr_ord, out_path, title, disp_map)


def _write_per_class_composites(
    per_class: List[pd.DataFrame],
    class_names: List[str],
    corr: np.ndarray,
    feature_names: List[str],
    disp_map: Dict[str, str],
    out_dir: Path,
    split_name: str,
    n_samples: int,
    ext: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    order = _feature_order(per_class[0])  # same feature set
    order_idx = [feature_names.index(f) for f in order]
    disp_ordered = [disp_map[f] for f in order]
    corr_ord = corr[np.ix_(order_idx, order_idx)]
    for df_c, cname in zip(per_class, class_names):
        imp_ord = df_c.set_index("feature").reindex(order).reset_index()
        label = class_display(cname)
        _write_global_composite(
            imp_ord,
            corr_ord,
            feature_names,
            disp_map,
            out_dir / f"shap_importance_correlation_E{cname}.{ext}",
            f"SHAP for P({label}) & correlation ({split_name}, n={n_samples})",
        )


def _write_shap_bundle(
    out_root: Path,
    split_name: str,
    sv3: np.ndarray,
    imp_global: pd.DataFrame,
    per_class: List[pd.DataFrame],
    class_names: List[str],
    pipe: Pipeline,
    X: pd.DataFrame,
    feature_names: List[str],
    corr_train: np.ndarray,
    ext: str,
    plot_max_samples: int,
    seed: int,
    supplement_class_dir: Path | None,
) -> None:
    root = out_root / f"shap_{split_name}"
    root.mkdir(parents=True, exist_ok=True)
    imp_global.to_csv(root / "shap_feature_importance_global.csv", index=False, encoding="utf-8-sig")
    by_class = root / "by_class"
    by_class.mkdir(parents=True, exist_ok=True)
    for df_c, cname in zip(per_class, class_names):
        df_c.to_csv(by_class / f"shap_class_E{cname}.csv", index=False, encoding="utf-8-sig")

    order = _feature_order(imp_global)
    disp_map = dict(zip(feature_names, display_names("stage3", feature_names)))
    disp_ordered = [disp_map[f] for f in order]

    print(f"    [{split_name}] composite...")
    _write_global_composite(
        imp_global,
        corr_train,
        feature_names,
        disp_map,
        root / f"shap_importance_correlation.{ext}",
        f"SHAP importance & feature correlation ({split_name}, n={len(X)})",
    )

    if supplement_class_dir is not None:
        _write_per_class_composites(
            per_class,
            class_names,
            corr_train,
            feature_names,
            disp_map,
            supplement_class_dir / split_name,
            split_name,
            len(X),
            ext,
        )

    sv_mean = shap_mean_across_classes(sv3)
    X_imp = _transform_imputed(pipe, X)
    sv_ord = _reorder_shap(sv_mean, feature_names, order)
    print(f"    [{split_name}] beeswarm + dependence...")
    plot_beeswarm_combined(
        sv_ord,
        X_imp[:, [feature_names.index(f) for f in order]],
        disp_ordered,
        root / f"shap_beeswarm_combined.{ext}",
        f"SHAP beeswarm ({split_name}, mean across classes)",
        plot_max_samples,
        seed,
    )
    plot_dependence_combined(
        sv_ord,
        X_imp[:, [feature_names.index(f) for f in order]],
        order,
        disp_ordered,
        root / f"shap_dependence_combined.{ext}",
        f"SHAP dependence ({split_name}, mean across classes)",
        plot_max_samples,
        seed,
    )


def run_multiclass_pdp(
    pipe: Pipeline,
    X: pd.DataFrame,
    feature: str,
    feature_names: List[str],
    class_names: List[str],
    grid_points: int,
    display_label: str,
    out_path: Path | None,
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
    rows: List[Dict[str, Any]] = []
    if out_path is not None:
        apply_pub_style()
        fig, ax = plt.subplots(figsize=(7, 4.5))
    for ci, cname in enumerate(class_names):
        if avg.ndim == 3:
            y = avg[ci, 0, :]
        elif avg.ndim == 2:
            y = avg[ci, :] if avg.shape[0] == len(class_names) else avg[0, :]
        else:
            y = avg.ravel()
        label = class_display(cname)
        if out_path is not None:
            ax.plot(
                grid,
                y,
                linewidth=2,
                color=PDP_CLASS_COLORS[ci % len(PDP_CLASS_COLORS)],
                label=f"P({label})",
            )
        for g, p in zip(grid, y):
            rows.append({"feature": feature, "grid": float(g), "class": cname, "p_class": float(p)})
    if out_path is not None:
        ax.set_xlabel(display_label)
        ax.set_ylabel("Predicted class probability")
        ax.set_title(f"Partial dependence: {display_label}")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, alpha=0.25)
        style_axes(ax)
        fig.tight_layout()
        save_pub_figure(fig, out_path)
    return pd.DataFrame(rows)


def plot_pdp_combined(
    pdp_tables: List[pd.DataFrame],
    order: List[str],
    display_map: Dict[str, str],
    class_names: List[str],
    out_path: Path,
    title: str,
) -> None:
    apply_pub_style()
    n = len(order)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 2.8), squeeze=False)
    table_map: Dict[str, pd.DataFrame] = {}
    for t in pdp_tables:
        table_map[str(t["feature"].iloc[0])] = t
    for k, feat in enumerate(order):
        ax = axes[k // ncols][k % ncols]
        t = table_map[feat]
        for ci, cname in enumerate(class_names):
            sub = t[t["class"] == cname]
            gx = pd.to_numeric(sub["grid"], errors="coerce").to_numpy(dtype=float)
            gy = pd.to_numeric(sub["p_class"], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(gx) & np.isfinite(gy)
            if ok.any():
                ax.plot(
                    gx[ok],
                    gy[ok],
                    color=PDP_CLASS_COLORS[ci % len(PDP_CLASS_COLORS)],
                    linewidth=1.8,
                    marker="o",
                    markersize=2,
                    label=f"P({class_display(cname)})",
                )
        ax.set_xlabel(display_map.get(feat, feat), fontsize=8)
        ax.set_ylabel("Probability", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)
        style_axes(ax)
    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout()
    save_pub_figure(fig, out_path)


def _copy_shap_pub(shap_dir: Path, pub_dir: Path, ext: str, prefix: str = "", stems: Tuple[str, ...] = PUB_SHAP_STEMS) -> None:
    pub_dir.mkdir(parents=True, exist_ok=True)
    pre = f"{prefix}_" if prefix else ""
    for stem in stems:
        src = shap_dir / f"{stem}.{ext}"
        if src.is_file():
            shutil.copy2(src, pub_dir / f"{pre}{stem}.jpg")


def main() -> None:
    args = parse_args()

    run_dir = Path(args.model_run_dir).resolve()
    train_csv = Path(args.train_csv).resolve()
    external_csv = Path(args.external_csv).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (run_dir / "interpretability")
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = _plot_ext(args)

    pipe = _load_pipeline(run_dir / "final_model.joblib")
    feature_names = _read_features(run_dir / "final_features_used.txt")
    class_names = _load_class_names(run_dir)
    n_feat = len(feature_names)
    pdp_k = n_feat if args.pdp_top_k <= 0 else min(args.pdp_top_k, n_feat)

    X_train = _load_X(train_csv, feature_names, args.id_col, args.label_col)
    X_ext = _load_X(external_csv, feature_names, args.id_col, args.label_col)

    corr_train = pearson_corr_matrix(_transform_imputed(pipe, X_train))

    shap_train_dir = out_dir / "shap_train"
    supp_class_path = (
        Path(args.pub_supplement_dir).resolve() / "per_class_composite" if args.pub_supplement_dir else None
    )

    if args.pdp_only:
        imp_path = shap_train_dir / "shap_feature_importance_global.csv"
        if not imp_path.is_file():
            raise FileNotFoundError(
                f"--pdp-only requires existing {imp_path}; run full interpret first"
            )
        imp_train = pd.read_csv(imp_path)
        print(">>> PDP-only mode (skipping SHAP; using existing global importance table)")
    else:
        print(">>> SHAP TreeExplainer (full samples, triclass)")
        sv_train, imp_train, per_train = compute_multiclass_tree_shap(pipe, X_train, feature_names, class_names)
        sv_ext, imp_ext, per_ext = compute_multiclass_tree_shap(pipe, X_ext, feature_names, class_names)

        _write_shap_bundle(
            out_dir,
            "train",
            sv_train,
            imp_train,
            per_train,
            class_names,
            pipe,
            X_train,
            feature_names,
            corr_train,
            ext,
            args.plot_max_samples,
            args.random_seed,
            supp_class_path,
        )
        _write_shap_bundle(
            out_dir,
            "external",
            sv_ext,
            imp_ext,
            per_ext,
            class_names,
            pipe,
            X_ext,
            feature_names,
            corr_train,
            ext,
            args.plot_max_samples,
            args.random_seed + 17,
            supp_class_path,
        )

        if args.save_shap_matrix:
            for split, sv in [("train", sv_train), ("external", sv_ext)]:
                for ci, cname in enumerate(class_names):
                    pd.DataFrame(sv[:, :, ci], columns=feature_names).to_csv(
                        out_dir / f"shap_{split}" / f"shap_values_matrix_E{cname}.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )

    pdp_rows = imp_train.head(pdp_k).copy()
    if args.pdp_features:
        want = {x.strip() for x in args.pdp_features.split(",") if x.strip()}
        pdp_rows = imp_train[imp_train["feature"].isin(want)].copy()
        if pdp_rows.empty:
            raise ValueError(f"--pdp-features matched nothing in importance table: {want}")
        print(f"    PDP subset: {pdp_rows['feature'].tolist()}")
    pdp_rows.to_csv(out_dir / "top_features_for_pdp.csv", index=False, encoding="utf-8-sig")
    disp_map = dict(zip(feature_names, display_names("stage3", feature_names)))

    me_dir = out_dir / "marginal_effects"
    pdp_dir = me_dir / "pdp"
    pdp_dir.mkdir(parents=True, exist_ok=True)

    pdp_n = min(len(X_train), args.pdp_max_samples)
    if pdp_n < len(X_train):
        rng = np.random.default_rng(args.random_seed)
        X_pdp = X_train.iloc[rng.choice(len(X_train), size=pdp_n, replace=False)].copy()
    else:
        X_pdp = X_train

    print(f">>> Multiclass PDP: {pdp_k} features, grid={args.grid_points}, n={len(X_pdp)}")
    pdp_tables: List[pd.DataFrame] = []
    for _, row in pdp_rows.iterrows():
        rank = int(row["rank"])
        feat = str(row["feature"])
        plot_label = disp_map[feat]
        print(f"    PDP rank{rank:02d} {feat} (label: {plot_label})...")
        pdp_out = pdp_dir / ranked_plot_filename(rank, feat, ext) if args.save_individual_pdp else None
        pdf = run_multiclass_pdp(
            pipe, X_pdp, feat, feature_names, class_names, args.grid_points, plot_label, pdp_out
        )
        pdf["shap_rank"] = rank
        pdp_tables.append(pdf)

    curves_path = me_dir / "pdp_curves.csv"
    if args.pdp_features and curves_path.is_file():
        old = pd.read_csv(curves_path)
        old = old[~old["feature"].isin(pdp_rows["feature"].tolist())]
        out_df = pd.concat([old, pd.concat(pdp_tables, ignore_index=True)], ignore_index=True)
    else:
        out_df = pd.concat(pdp_tables, ignore_index=True)
    out_df.to_csv(curves_path, index=False, encoding="utf-8-sig")

    combined_tables: List[pd.DataFrame] = []
    for _, row in imp_train.iterrows():
        sub = out_df[out_df["feature"] == row["feature"]]
        if not sub.empty:
            combined_tables.append(sub)
    plot_pdp_combined(
        combined_tables,
        imp_train["feature"].tolist(),
        disp_map,
        class_names,
        me_dir / f"pdp_combined.{ext}",
        f"Partial dependence (training, n={len(X_pdp)})",
    )

    if args.pub_figure_dir and not args.pdp_only:
        pub = Path(args.pub_figure_dir).resolve()
        _copy_shap_pub(out_dir / "shap_external", pub, ext, stems=("shap_importance_correlation",))
        print(f"    Main Fig2 copies -> {pub}")

    if args.pub_supplement_dir and not args.pdp_only:
        supp = Path(args.pub_supplement_dir).resolve()
        _copy_shap_pub(out_dir / "shap_train", supp, ext, "train")
        _copy_shap_pub(out_dir / "shap_external", supp, ext, "external")
        print(f"    Supplement SHAP copies -> {supp}")

    if args.pub_pdp_dir:
        pdp_pub = Path(args.pub_pdp_dir).resolve()
        pdp_pub.mkdir(parents=True, exist_ok=True)
        combined = me_dir / f"pdp_combined.{ext}"
        if combined.is_file():
            shutil.copy2(combined, pdp_pub / "pdp_combined.jpg")
        if args.save_individual_pdp:
            for jpg in pdp_dir.glob(f"*.{ext}"):
                shutil.copy2(jpg, pdp_pub / jpg.name)
        print(f"    Main Fig3 PDP copies -> {pdp_pub}")

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "stage": "stage3_publication",
        "model_run_dir": str(run_dir),
        "train_csv": str(train_csv),
        "external_csv": str(external_csv),
        "output_dir": str(out_dir),
        "n_train": len(X_train),
        "n_external": len(X_ext),
        "pdp_features": pdp_k,
        "plot_format": ext,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Stage3 interpret -> {out_dir}")


if __name__ == "__main__":
    main()
