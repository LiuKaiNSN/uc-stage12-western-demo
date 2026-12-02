# -*- coding: utf-8 -*-
"""
三分类 Stage3 外部验证：加载某次阶段 B 产出的 `final_model.joblib` + `final_features_used.txt`
+ `class_mapping.json`，在外部 CSV 上评估；并输出全验证集、按 Source、按 Agerange 的分组信息。
  各分层均计算与阶段 A `pairwise_binary_metrics.csv` 相同定义的二分类子问题指标（E1/E2/E3 对应标签 1/2/3），
  并写出 **纵向汇总表** 与 **横向对比表**，便于一次性对比五个外部验证分层。

注意：请在训练/导出该模型时所用的同一 Python 环境（如项目 .venv）中运行，
否则 joblib 反序列化可能因 sklearn / numpy 版本不一致而失败。

启动示例（PowerShell）::

  python "F:\\KeTi\\Project\\Script\\external_validate_stage3.py" ^
    --model-run-dir "F:\\KeTi\\Project\\outputs\\6_run_20260512_120519" ^
    --external-csv "F:\\KeTi\\Project\\Data\\ATest-Stage3.csv"

输出（默认在 model-run-dir/external_validation/）：

- ``external_validation_report.json``：各分层多分类指标 + ``pairwise_binary``（与 ``pairwise_binary_metrics.csv`` 列一致）。
- ``external_pairwise_summary_long.csv``：长表，便于筛选/画图（含 ``pair_computable``）。
- ``external_pairwise_summary_wide.csv``：**汇总对比表**，每行一对类别（如 ``1_vs_2``），列为各分层 ``{stratum_id}__auc`` 等，便于 Excel 横向对比五个外部验证分层。
- ``external_stratum_descriptor.csv``：``stratum_id`` 与中文标签、样本量对照。
- ``external_predictions.csv``：逐例预测与概率。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def evaluate_multiclass(y_true: np.ndarray, y_prob: np.ndarray, class_names: List[str]) -> Dict[str, float]:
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


def pairwise_metrics_from_multiclass(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
) -> pd.DataFrame:
    """与 RF3.py / pairwise_binary_metrics.csv 一致：对每一对类别 (i,j)，仅保留两类样本，
    以类别 j 的概率列为得分，0.5 阈值二分类，报告 AUC/ACC/F1/灵敏度/特异度。"""
    rows: List[Dict[str, float | str]] = []
    n_class = len(class_names)
    for i in range(n_class):
        for j in range(i + 1, n_class):
            mask = (y_true == i) | (y_true == j)
            ys = y_true[mask]
            ps = y_prob[mask, j]
            y_bin = (ys == j).astype(int)
            if len(np.unique(y_bin)) < 2:
                continue
            y_pred = (ps >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_bin, y_pred, labels=[0, 1]).ravel()
            rows.append(
                {
                    "pair": f"{class_names[i]}_vs_{class_names[j]}",
                    "auc": float(roc_auc_score(y_bin, ps)),
                    "acc": float(accuracy_score(y_bin, y_pred)),
                    "f1": float(f1_score(y_bin, y_pred, zero_division=0)),
                    "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan"),
                    "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def cm_to_dict(cm: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    return {
        "matrix": cm.tolist(),
        "rows": [f"true_{c}" for c in class_names],
        "cols": [f"pred_{c}" for c in class_names],
    }


def encode_labels(y_raw: np.ndarray, class_to_idx: Dict[str, int]) -> Tuple[np.ndarray, List[str]]:
    """返回 (y_idx, errors)；errors 为无法映射的原始标签字符串列表。"""
    ys: List[int] = []
    bad: List[str] = []
    for v in y_raw:
        k = str(v).strip()
        if k not in class_to_idx:
            bad.append(k)
            ys.append(-1)
        else:
            ys.append(class_to_idx[k])
    return np.array(ys, dtype=int), bad


def subgroup_block(
    name: str,
    y: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    n = int(len(y))
    uniq, cnt = np.unique(y, return_counts=True)
    dist = {class_names[int(u)]: int(c) for u, c in zip(uniq, cnt)}
    block: Dict[str, Any] = {
        "name": name,
        "n_samples": n,
        "true_class_counts": dist,
        "classes_present": [class_names[int(u)] for u in uniq],
    }
    if n == 0:
        block["note"] = "无样本"
        block["pairwise_binary"] = []
        return block
    if len(uniq) < 2:
        block["note"] = "仅含单一真实类别，macro 类指标参考意义有限；macro_auc_ovr 可能为 nan"
    y_pred = np.argmax(y_prob, axis=1)
    block["metrics"] = evaluate_multiclass(y, y_prob, class_names)
    block["confusion_matrix"] = cm_to_dict(
        confusion_matrix(y, y_pred, labels=list(range(len(class_names)))),
        class_names,
    )
    pw = pairwise_metrics_from_multiclass(y, y_prob, class_names)
    block["pairwise_binary"] = pw.to_dict(orient="records") if not pw.empty else []
    return block


def _expected_pairs(class_names: List[str]) -> List[str]:
    out: List[str] = []
    for i in range(len(class_names)):
        for j in range(i + 1, len(class_names)):
            out.append(f"{class_names[i]}_vs_{class_names[j]}")
    return out


def build_pairwise_long_and_wide(
    strata_rows: List[Dict[str, Any]],
    class_names: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """strata_rows: 每项含 stratum_id, stratum_label, n_samples, pairwise_binary(list of dict)"""
    exp_pairs = _expected_pairs(class_names)
    long_records: List[Dict[str, Any]] = []

    for row in strata_rows:
        sid = row["stratum_id"]
        slab = row["stratum_label"]
        n = int(row["n_samples"])
        pws = row.get("pairwise_binary") or []
        by_pair: Dict[str, Dict[str, Any]] = {}
        for rec in pws:
            by_pair[str(rec["pair"])] = rec

        for pair in exp_pairs:
            if pair in by_pair:
                pr = by_pair[pair]
                long_records.append(
                    {
                        "stratum_id": sid,
                        "stratum_label": slab,
                        "n_samples": n,
                        "pair": pair,
                        "auc": pr.get("auc", np.nan),
                        "acc": pr.get("acc", np.nan),
                        "f1": pr.get("f1", np.nan),
                        "sensitivity": pr.get("sensitivity", np.nan),
                        "specificity": pr.get("specificity", np.nan),
                        "pair_computable": True,
                    }
                )
            else:
                long_records.append(
                    {
                        "stratum_id": sid,
                        "stratum_label": slab,
                        "n_samples": n,
                        "pair": pair,
                        "auc": np.nan,
                        "acc": np.nan,
                        "f1": np.nan,
                        "sensitivity": np.nan,
                        "specificity": np.nan,
                        "pair_computable": False,
                    }
                )

    long_df = pd.DataFrame(long_records)

    metric_cols = ["n_samples", "auc", "acc", "f1", "sensitivity", "specificity"]
    wide_rows: List[Dict[str, Any]] = []
    stratum_ids = [r["stratum_id"] for r in strata_rows]
    for pair in exp_pairs:
        wrow: Dict[str, Any] = {"pair": pair}
        for sid in stratum_ids:
            sub = long_df[(long_df["stratum_id"] == sid) & (long_df["pair"] == pair)]
            if len(sub) == 0:
                for mc in metric_cols:
                    wrow[f"{sid}__{mc}"] = np.nan
                wrow[f"{sid}__pair_computable"] = False
                continue
            r = sub.iloc[0]
            for mc in metric_cols:
                wrow[f"{sid}__{mc}"] = r[mc]
            wrow[f"{sid}__pair_computable"] = bool(r["pair_computable"])
        wide_rows.append(wrow)
    wide_df = pd.DataFrame(wide_rows)
    return long_df, wide_df


def main() -> None:
    p = argparse.ArgumentParser(description="Stage3 外部验证（全量 + Source + Agerange 亚组）")
    p.add_argument(
        "--model-run-dir",
        type=str,
        required=True,
        help=r'阶段 B 产出目录，例如 F:\KeTi\Project\outputs\6_run_20260512_120519',
    )
    p.add_argument("--external-csv", type=str, required=True, help="外部验证集 CSV 路径")
    p.add_argument("--id-col", type=str, default="No", help="ID 列名")
    p.add_argument("--label-col", type=str, default="Disease", help="标签列名（与训练一致）")
    p.add_argument("--source-col", type=str, default="Source", help="医院来源列名")
    p.add_argument("--agerange-col", type=str, default="Agerange", help="年龄亚组列名")
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="结果输出目录；默认写入 model-run-dir 下的 external_validation/",
    )
    args = p.parse_args()

    run_dir = Path(args.model_run_dir).resolve()
    ext_path = Path(args.external_csv).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (run_dir / "external_validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = run_dir / "final_model.joblib"
    feats_path = run_dir / "final_features_used.txt"
    class_path = run_dir / "class_mapping.json"
    for req in (model_path, feats_path, class_path):
        if not req.exists():
            raise FileNotFoundError(f"缺少必要文件: {req}")

    pipe = joblib.load(model_path)
    final_feats = [x.strip() for x in feats_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    class_map = json.loads(class_path.read_text(encoding="utf-8"))
    class_names: List[str] = list(class_map["class_names"])
    class_to_idx: Dict[str, int] = {str(k): int(v) for k, v in class_map["class_to_idx"].items()}

    df = pd.read_csv(ext_path)
    need = {args.id_col, args.label_col, args.source_col, args.agerange_col}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"外部 CSV 缺少列: {sorted(miss)}")

    feat_miss = [c for c in final_feats if c not in df.columns]
    if feat_miss:
        raise ValueError(f"外部数据缺少模型所需特征列 ({len(feat_miss)} 个): {feat_miss[:20]}{'...' if len(feat_miss) > 20 else ''}")

    y_raw = df[args.label_col].values
    y, bad = encode_labels(y_raw, class_to_idx)
    if any(v == -1 for v in y):
        bad_u = sorted(set(bad))
        raise ValueError(f"标签无法映射到训练 class_mapping: {bad_u}；允许类别为 {list(class_to_idx.keys())}")

    X = df[final_feats].copy().apply(pd.to_numeric, errors="coerce")
    y_prob = pipe.predict_proba(X)
    y_pred = np.argmax(y_prob, axis=1)

    report: Dict[str, Any] = {
        "model_run_dir": str(run_dir),
        "external_csv": str(ext_path),
        "id_col": args.id_col,
        "label_col": args.label_col,
        "source_col": args.source_col,
        "agerange_col": args.agerange_col,
        "n_features": len(final_feats),
        "class_names": class_names,
        "overall": subgroup_block("全验证集", y, y_prob, class_names),
        "by_source": {},
        "by_agerange": {},
    }

    for s in sorted(df[args.source_col].astype(str).unique()):
        m = df[args.source_col].astype(str) == s
        report["by_source"][s] = subgroup_block(f"Source={s}", y[m], y_prob[m], class_names)

    for a in sorted(df[args.agerange_col].unique(), key=lambda x: (str(type(x)), str(x))):
        m = df[args.agerange_col] == a
        key = str(a)
        report["by_agerange"][key] = subgroup_block(f"Agerange={key}", y[m], y_prob[m], class_names)

    strata_rows: List[Dict[str, Any]] = [
        {
            "stratum_id": "overall",
            "stratum_label": "全验证集",
            "n_samples": report["overall"]["n_samples"],
            "pairwise_binary": report["overall"].get("pairwise_binary", []),
        }
    ]
    for s in sorted(report["by_source"].keys()):
        b = report["by_source"][s]
        strata_rows.append(
            {
                "stratum_id": f"source__{s}",
                "stratum_label": f"Source={s}",
                "n_samples": b["n_samples"],
                "pairwise_binary": b.get("pairwise_binary", []),
            }
        )
    for key in sorted(report["by_agerange"].keys(), key=lambda x: (len(str(x)), str(x))):
        b = report["by_agerange"][key]
        strata_rows.append(
            {
                "stratum_id": f"agerange__{key}",
                "stratum_label": f"Agerange={key}",
                "n_samples": b["n_samples"],
                "pairwise_binary": b.get("pairwise_binary", []),
            }
        )

    long_df, wide_df = build_pairwise_long_and_wide(strata_rows, class_names)
    long_path = out_dir / "external_pairwise_summary_long.csv"
    wide_path = out_dir / "external_pairwise_summary_wide.csv"
    long_df.to_csv(long_path, index=False, encoding="utf-8-sig")
    wide_df.to_csv(wide_path, index=False, encoding="utf-8-sig")
    strata_meta = long_df.groupby("stratum_id", as_index=False).agg(
        stratum_label=("stratum_label", "first"),
        n_samples_stratum=("n_samples", "first"),
    )
    strata_meta.to_csv(out_dir / "external_stratum_descriptor.csv", index=False, encoding="utf-8-sig")

    pred_df = pd.DataFrame(
        {
            args.id_col: df[args.id_col],
            args.source_col: df[args.source_col],
            args.agerange_col: df[args.agerange_col],
            "y_true": y,
            "y_true_label": [class_names[i] for i in y],
            "y_pred": y_pred,
            "y_pred_label": [class_names[i] for i in y_pred],
            **{f"prob_{c}": y_prob[:, i] for i, c in enumerate(class_names)},
        }
    )
    pred_path = out_dir / "external_predictions.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

    report_path = out_dir / "external_validation_report.json"
    report["pairwise_summary_note"] = (
        "各 stratum 的 pairwise_binary 与阶段 A 的 pairwise_binary_metrics.csv 定义一致；"
        "汇总对比见 external_pairwise_summary_long.csv（长表）与 external_pairwise_summary_wide.csv（宽表，每行一对类别）。"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    def _print_block(title: str, b: Dict[str, Any]) -> None:
        print(f"\n--- {title} ---")
        print(f"    n={b['n_samples']}; 真实标签分布: {b.get('true_class_counts', {})}")
        if "note" in b:
            print(f"    说明: {b['note']}")
        if "metrics" in b:
            m = b["metrics"]
            print(
                f"    acc={m['acc']:.4f} balanced_acc={m['balanced_acc']:.4f} "
                f"macro_f1={m['macro_f1']:.4f} weighted_f1={m['weighted_f1']:.4f} "
                f"macro_auc_ovr={m['macro_auc_ovr']}"
            )
        if b.get("pairwise_binary"):
            for pr in b["pairwise_binary"]:
                print(
                    f"       pairwise {pr['pair']}: auc={pr['auc']:.4f} f1={pr['f1']:.4f} "
                    f"sens={pr['sensitivity']:.4f} spec={pr['specificity']:.4f}"
                )
        elif b.get("n_samples", 0) > 0 and "metrics" in b:
            print("       pairwise: 无（子集内某对类别不足以构成二分类子问题）")

    print(">>> 外部验证完成")
    print(f"    模型目录: {run_dir}")
    print(f"    外部数据: {ext_path} (N={len(df)})")
    print(f"    报告: {report_path}")
    print(f"    逐例预测: {pred_path}")
    print(f"    Pairwise 长表: {long_path}")
    print(f"    Pairwise 宽表(五分层对比): {wide_path}")
    print(f"    分层说明: {out_dir / 'external_stratum_descriptor.csv'}")
    _print_block("全验证集", report["overall"])
    for k in sorted(report["by_source"].keys()):
        _print_block(f"Source={k}", report["by_source"][k])
    for k in sorted(report["by_agerange"].keys(), key=lambda x: (len(x), x)):
        _print_block(f"Agerange={k}", report["by_agerange"][k])


if __name__ == "__main__":
    main()
