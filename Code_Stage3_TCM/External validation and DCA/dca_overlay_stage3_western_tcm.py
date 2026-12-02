# -*- coding: utf-8 -*-
"""
Stage3 overlay DCA: Western vs TCM-integrated (E3 vs E1+E2, same run index, merged by No).

Examples::

  python dca_overlay_stage3_western_tcm.py ^
    --western-run-dir "F:\\KeTi\\Project\\outputs\\Stage3\\3_run_20260610_212320" ^
    --tcm-run-dir "F:\\KeTi\\Project\\TCM\\output\\Stage3\\4_run_20260607_162536" ^
    --out-dir "F:\\KeTi\\Project\\outputs\\Stage3\\dca_overlay\\03_vs_04" ^
    --label-western "Western biomarker model" ^
    --label-tcm "TCM-integrated model"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _dca_common import (  # noqa: E402
    resolve_stage3_pred_csv,
    run_stage3_e3_overlay_dca,
    stage_defaults,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage3 overlay DCA: Western vs TCM (E3 vs E1+E2).")
    p.add_argument("--western-run-dir", type=str, default=None)
    p.add_argument("--tcm-run-dir", type=str, default=None)
    p.add_argument("--pred-western", type=str, default=None)
    p.add_argument("--pred-tcm", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--label-western", type=str, default="Western biomarker model")
    p.add_argument("--label-tcm", type=str, default="TCM-integrated model")
    p.add_argument("--pt-min", type=float, default=0.01)
    p.add_argument("--pt-max", type=float, default=0.80)
    p.add_argument("--pt-step", type=float, default=0.01)
    p.add_argument("--plot-min", type=float, default=None)
    p.add_argument("--plot-max", type=float, default=None)
    p.add_argument("--min-sens", type=float, default=None, help="Rule C default 0.85 for E3.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    defaults = stage_defaults("stage3")
    plot_min = args.plot_min if args.plot_min is not None else defaults["plot_min"]
    plot_max = args.plot_max if args.plot_max is not None else defaults["plot_max"]
    min_sens = args.min_sens if args.min_sens is not None else defaults["min_sens"]

    if args.pred_western and args.pred_tcm:
        w_csv = Path(args.pred_western)
        t_csv = Path(args.pred_tcm)
    elif args.western_run_dir and args.tcm_run_dir:
        w_csv = resolve_stage3_pred_csv(Path(args.western_run_dir))
        t_csv = resolve_stage3_pred_csv(Path(args.tcm_run_dir))
    else:
        raise SystemExit("Provide --western-run-dir and --tcm-run-dir, or --pred-western and --pred-tcm.")

    meta = run_stage3_e3_overlay_dca(
        w_csv,
        t_csv,
        out_dir=Path(args.out_dir),
        label_western=args.label_western,
        label_tcm=args.label_tcm,
        pt_min=args.pt_min,
        pt_max=args.pt_max,
        pt_step=args.pt_step,
        plot_min=plot_min,
        plot_max=plot_max,
        min_sens=min_sens,
    )
    op_w = meta["operating_point_western"]
    op_t = meta["operating_point_tcm"]
    print(f"[OK] Stage3 overlay e3_vs_e12: n={meta['n']}, prevalence(E3)={meta['prevalence_e3']:.3f}")
    print(f"     Western pt={op_w['threshold']:.4f}, TCM pt={op_t['threshold']:.4f}")
    print(f"     out -> {args.out_dir}")


if __name__ == "__main__":
    main()
