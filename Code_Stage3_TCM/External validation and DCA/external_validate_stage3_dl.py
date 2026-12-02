# -*- coding: utf-8 -*-
"""
三分类（Stage3）深度学习外部验证：加载阶段 B 的 ``final_model.joblib``（sklearn Pipeline：
``imputer`` + ``torch``/``TorchMulticlassSklearnWrapper``）+ ``final_features_used.txt``
+ ``class_mapping.json``，在外部 CSV 上评估。

与 ``external_validate_stage3.py``（传统 ML 与其它 Pipeline）分离，避免误用 Stage2 的
``external_validate_stage_dl.py``（仅支持二分类 torch dict bundle）。

支持的训练脚本：MLP3.py / DCNV23.py / FTTransformer3.py / TabTransformer3.py
（``_torch_multiclass_stage3`` 保存的 Pipeline）。

输出目录与 ``external_validate_stage3.py`` 一致（默认 ``external_validation/``）。

启动示例（PowerShell）::

  python "F:\\KeTi\\Project\\Script\\external_validate_stage3_dl.py" ^
    --model-run-dir "F:\\KeTi\\Project\\TCM\\output\\Stage3\\7_run_20260604_164158" ^
    --external-csv "F:\\KeTi\\Project\\TCM\\data\\ATest-Stage3.csv"

请在训练该模型时所用的同一 Python 环境中运行（需 torch）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from external_validate_stage3 import (  # noqa: E402
    build_pairwise_long_and_wide,
    encode_labels,
    subgroup_block,
)

DL_STAGE3_MODEL_NAMES = frozenset(
    {"MLP3", "DCNV23", "FTTransformer3", "TabTransformer3", "MLP", "DCNV2", "FTTransformer", "TabTransformer"}
)
TORCH_STEP_NAMES = ("torch", "TorchMulticlassSklearnWrapper")


def _load_torch_multiclass_pipeline(model_path: Path) -> Pipeline:
    obj = joblib.load(model_path)
    if isinstance(obj, dict):
        raise TypeError(
            f"{model_path.name} 是 Stage2 深度学习 bundle（dict），不是 Stage3 Pipeline。"
            "请对 Stage2 二分类 DL 使用 external_validate_stage_dl.py。"
        )
    if not isinstance(obj, Pipeline):
        raise TypeError(
            f"{model_path.name} 类型为 {type(obj).__name__}，期望 sklearn Pipeline（imputer + torch）。"
        )
    step_names = [name for name, _ in obj.steps]
    if not any(n in step_names for n in TORCH_STEP_NAMES):
        raise TypeError(
            f"Pipeline 末步不是 torch 深度学习（steps={step_names}）。"
            "请对传统 ML Stage3 模型使用 external_validate_stage3.py。"
        )
    return obj


def _get_torch_step(pipe: Pipeline) -> Any:
    for name in TORCH_STEP_NAMES:
        if name in pipe.named_steps:
            return pipe.named_steps[name]
    for name, est in pipe.steps:
        if "torch" in name.lower() or type(est).__name__ == "TorchMulticlassSklearnWrapper":
            return est
    raise RuntimeError("无法在 Pipeline 中定位 torch 步骤")


def _resolve_model_name(run_dir: Path) -> str:
    meta_path = run_dir / "stage_a_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        m = meta.get("model")
        if m:
            return str(m)
    return "unknown"


def _resolve_batch_size(run_dir: Path, cli_batch_size: int | None) -> int | None:
    """推理 batch_size；默认保持 Pipeline 内训练时的值。"""
    if cli_batch_size is not None and cli_batch_size > 0:
        return int(cli_batch_size)
    meta_path = run_dir / "stage_a_meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    hp = meta.get("hyperparam_search") or {}
    tb = hp.get("train_budget") or meta.get("train_budget") or {}
    bs = tb.get("batch_size")
    return int(bs) if bs is not None else None


def _apply_batch_size(pipe: Pipeline, batch_size: int | None) -> None:
    if batch_size is None:
        return
    torch_step = _get_torch_step(pipe)
    if hasattr(torch_step, "batch_size"):
        torch_step.batch_size = int(batch_size)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Stage3 三分类外部验证（深度学习 Pipeline：MLP3/DCNV23/FTTransformer3/TabTransformer3）"
    )
    p.add_argument(
        "--model-run-dir",
        type=str,
        required=True,
        help=r"阶段 B 产出目录（含 final_model.joblib + final_features_used.txt + class_mapping.json）",
    )
    p.add_argument("--external-csv", type=str, required=True, help="外部验证集 CSV 路径")
    p.add_argument("--id-col", type=str, default="No")
    p.add_argument("--label-col", type=str, default="Disease")
    p.add_argument("--source-col", type=str, default="Source")
    p.add_argument("--agerange-col", type=str, default="Agerange")
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="默认: model-run-dir/external_validation/",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="覆盖 Pipeline 内 torch 步的 batch_size；默认读 stage_a_meta.json",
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

    pipe = _load_torch_multiclass_pipeline(model_path)
    model_name = _resolve_model_name(run_dir)
    if model_name not in DL_STAGE3_MODEL_NAMES and model_name != "unknown":
        print(
            f"    [提示] stage_a_meta.model={model_name!r} 不在常见 DL 列表 "
            f"{sorted(DL_STAGE3_MODEL_NAMES)}，仍按 Pipeline.predict_proba 推理。"
        )

    batch_size = _resolve_batch_size(run_dir, args.batch_size)
    _apply_batch_size(pipe, batch_size)
    torch_step = _get_torch_step(pipe)
    infer_bs = getattr(torch_step, "batch_size", batch_size)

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
        raise ValueError(
            f"外部数据缺少模型所需特征列 ({len(feat_miss)} 个): {feat_miss[:20]}{'...' if len(feat_miss) > 20 else ''}"
        )

    y_raw = df[args.label_col].values
    y, bad = encode_labels(y_raw, class_to_idx)
    if any(v == -1 for v in y):
        bad_u = sorted(set(bad))
        raise ValueError(f"标签无法映射到训练 class_mapping: {bad_u}；允许类别为 {list(class_to_idx.keys())}")

    X = df[final_feats].copy().apply(pd.to_numeric, errors="coerce")
    y_prob = np.asarray(pipe.predict_proba(X), dtype=float)
    if y_prob.ndim != 2 or y_prob.shape[1] != len(class_names):
        raise ValueError(
            f"predict_proba 形状 {y_prob.shape} 与 class_names 长度 {len(class_names)} 不一致"
        )
    y_pred = np.argmax(y_prob, axis=1)

    report: Dict[str, Any] = {
        "task": "multiclass",
        "model_type": "deep_learning_torch_pipeline",
        "model_name": model_name,
        "batch_size": infer_bs,
        "pipeline_steps": [name for name, _ in pipe.steps],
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
        "Stage3 深度学习 Pipeline 外部验证（predict_proba）；"
        "pairwise 定义与 external_validate_stage3.py / 阶段 A pairwise_binary_metrics.csv 一致。"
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

    print(">>> Stage3 深度学习三分类外部验证完成")
    print(f"    模型: {model_name} | batch_size={infer_bs}")
    print(f"    Pipeline steps: {[n for n, _ in pipe.steps]}")
    print(f"    模型目录: {run_dir}")
    print(f"    外部数据: {ext_path} (N={len(df)})")
    print(f"    报告: {report_path}")
    print(f"    逐例预测: {pred_path}")
    print(f"    Pairwise 长表: {long_path}")
    print(f"    Pairwise 宽表: {wide_path}")
    _print_block("全验证集", report["overall"])
    for k in sorted(report["by_source"].keys()):
        _print_block(f"Source={k}", report["by_source"][k])
    for k in sorted(report["by_agerange"].keys(), key=lambda x: (len(str(x)), str(x))):
        _print_block(f"Agerange={k}", report["by_agerange"][k])


if __name__ == "__main__":
    main()
