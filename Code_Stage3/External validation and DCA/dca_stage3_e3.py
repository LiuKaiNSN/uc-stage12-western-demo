# -*- coding: utf-8 -*-
"""
Stage3 DCA: E3 vs (E1+E2) using P(E3) from triclass external validation.

Rule C (default): sensitivity >= 0.85 for detecting E3, then maximize specificity.

Examples::

  python dca_stage3_e3.py ^
    --model-run-dir "F:\\KeTi\\Project\\outputs\\Stage3\\3_run_20260610_212320" ^
    --out-dir "F:\\KeTi\\Project\\outputs\\Stage3\\dca_final\\3_run_20260610_212320" ^
    --label-model "Machine learning model"

  python dca_stage3_e3.py ^
    --pred-csv "F:\\KeTi\\Project\\TCM\\output\\Stage3\\4_run_20260607_162536\\external_validation\\external_predictions.csv" ^
    --out-dir "F:\\KeTi\\Project\\TCM\\output\\Stage3\\dca_final\\4_run" ^
    --label-model "TCM-integrated model"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _dca_common import (  # noqa: E402
    load_stage3_predictions,
    resolve_stage3_pred_csv,
    run_stage3_e3_dca,
    stage_defaults,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage3 decision curve: E3 vs (E1+E2) on external validation P(E3)."
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model-run-dir", type=str, help="Run folder containing external_validation/.")
    src.add_argument("--pred-csv", type=str, help="Direct path to Stage3 external_predictions.csv.")

    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--label-model", type=str, default="Machine learning model")
    p.add_argument("--pt-min", type=float, default=0.01)
    p.add_argument("--pt-max", type=float, default=0.80)
    p.add_argument("--pt-step", type=float, default=0.01)
    p.add_argument("--plot-min", type=float, default=None)
    p.add_argument("--plot-max", type=float, default=None)
    p.add_argument(
        "--min-sens",
        type=float,
        default=None,
        help="Rule C default 0.85: among thresholds with sensitivity >= min_sens, maximize specificity.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    defaults = stage_defaults("stage3")

    if args.pred_csv:
        pred_path = Path(args.pred_csv)
    else:
        pred_path = resolve_stage3_pred_csv(Path(args.model_run_dir))

    df = load_stage3_predictions(pred_path)
    meta = run_stage3_e3_dca(
        df,
        out_dir=Path(args.out_dir),
        label_model=args.label_model,
        pt_min=args.pt_min,
        pt_max=args.pt_max,
        pt_step=args.pt_step,
        plot_min=args.plot_min if args.plot_min is not None else defaults["plot_min"],
        plot_max=args.plot_max if args.plot_max is not None else defaults["plot_max"],
        min_sens=args.min_sens if args.min_sens is not None else defaults["min_sens"],
    )

    op = meta["operating_point"]
    print(f"[OK] {pred_path}")
    print(f"     n={meta['n']} (E1={meta['n_e1']}, E2={meta['n_e2']}, E3={meta['n_e3']})")
    print(f"     prevalence(E3)={meta['prevalence']:.3f}, pair={meta['pair_id']}")
    print(
        f"     operating pt={op['threshold']:.4f}, sens={op['sensitivity']:.4f}, spec={op['specificity']:.4f}"
    )
    print(f"     useful pt range: [{meta['useful_pt_min']}, {meta['useful_pt_max']}]")
    print(f"     outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
