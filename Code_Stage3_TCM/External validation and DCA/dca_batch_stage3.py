# -*- coding: utf-8 -*-
"""
Batch Stage3 DCA (E3 vs E1+E2) for run folders 1–10 under a Stage3 root.

Examples::

  python dca_batch_stage3.py ^
    --stage-root "F:\\KeTi\\Project\\outputs\\Stage3" ^
    --label-model "Machine learning model"

  python dca_batch_stage3.py ^
    --stage-root "F:\\KeTi\\Project\\TCM\\output\\Stage3" ^
    --label-model "TCM-integrated model"

  python dca_batch_stage3.py ^
    --stage-root "F:\\KeTi\\Project\\outputs\\Stage3" ^
    --with-overlay ^
    --pair-root "F:\\KeTi\\Project\\TCM\\output\\Stage3" ^
    --label-model "Machine learning model" ^
    --label-western "Western biomarker model" ^
    --label-tcm "TCM-integrated model"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _dca_common import (  # noqa: E402
    discover_stage3_run_dirs,
    load_stage3_predictions,
    pair_stage3_run_by_index,
    resolve_stage3_pred_csv,
    run_index_from_dir,
    run_stage3_e3_dca,
    run_stage3_e3_overlay_dca,
    stage_defaults,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch Stage3 DCA (E3 vs E1+E2) for all model runs.")
    p.add_argument("--stage-root", type=str, required=True, help="e.g. F:\\KeTi\\Project\\outputs\\Stage3")
    p.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Default: {stage-root}/dca_batch",
    )
    p.add_argument("--label-model", type=str, default="Machine learning model")
    p.add_argument(
        "--with-overlay",
        action="store_true",
        help="Also pair with --pair-root (Western=stage-root, TCM=pair-root) by run index.",
    )
    p.add_argument(
        "--pair-root",
        type=str,
        default=None,
        help="TCM Stage3 root when stage-root is Western (or vice versa).",
    )
    p.add_argument("--label-western", type=str, default="Western biomarker model")
    p.add_argument("--label-tcm", type=str, default="TCM-integrated model")
    p.add_argument("--pt-min", type=float, default=0.01)
    p.add_argument("--pt-max", type=float, default=0.80)
    p.add_argument("--pt-step", type=float, default=0.01)
    p.add_argument("--plot-min", type=float, default=None)
    p.add_argument("--plot-max", type=float, default=None)
    p.add_argument("--min-sens", type=float, default=None, help="Default 0.85 (Rule C for E3).")
    p.add_argument("--run-indices", type=str, default=None, help="Optional comma list, e.g. 1,3,4,6")
    return p.parse_args()


def _filter_runs(runs: list[Path], run_indices: str | None) -> list[Path]:
    if not run_indices:
        return runs
    wanted = {int(x.strip()) for x in run_indices.split(",") if x.strip()}
    return [r for r in runs if run_index_from_dir(r) in wanted]


def main() -> None:
    args = parse_args()
    defaults = stage_defaults("stage3")
    plot_min = args.plot_min if args.plot_min is not None else defaults["plot_min"]
    plot_max = args.plot_max if args.plot_max is not None else defaults["plot_max"]
    min_sens = args.min_sens if args.min_sens is not None else defaults["min_sens"]

    stage_root = Path(args.stage_root)
    batch_out = Path(args.out_dir) if args.out_dir else stage_root / "dca_batch"
    batch_out.mkdir(parents=True, exist_ok=True)

    if args.with_overlay and not args.pair_root:
        raise SystemExit("--with-overlay requires --pair-root")

    pair_root = Path(args.pair_root) if args.pair_root else None
    runs = _filter_runs(discover_stage3_run_dirs(stage_root), args.run_indices)
    if not runs:
        raise SystemExit(f"No Stage3 run folders with external predictions under {stage_root}")

    summary: list[dict] = []
    for run_dir in runs:
        print(f"Processing {run_dir.name} ...")
        run_out = batch_out / run_dir.name
        df = load_stage3_predictions(resolve_stage3_pred_csv(run_dir))
        meta = run_stage3_e3_dca(
            df,
            out_dir=run_out,
            label_model=args.label_model,
            pt_min=args.pt_min,
            pt_max=args.pt_max,
            pt_step=args.pt_step,
            plot_min=plot_min,
            plot_max=plot_max,
            min_sens=min_sens,
        )
        summary.append({"run_dir": str(run_dir), "run_index": run_index_from_dir(run_dir), **meta})

        if args.with_overlay and pair_root is not None:
            idx = run_index_from_dir(run_dir)
            if idx is None:
                continue
            w_run, t_run = pair_stage3_run_by_index(stage_root, pair_root, idx)
            if w_run is None or t_run is None:
                print(f"  [skip overlay] missing pair for index {idx}")
            else:
                print(f"  overlay pair: {w_run.name} vs {t_run.name}")
                overlay_out = batch_out / f"overlay_{idx:02d}_{w_run.name}"
                overlay_meta = run_stage3_e3_overlay_dca(
                    resolve_stage3_pred_csv(w_run),
                    resolve_stage3_pred_csv(t_run),
                    out_dir=overlay_out,
                    label_western=args.label_western,
                    label_tcm=args.label_tcm,
                    pt_min=args.pt_min,
                    pt_max=args.pt_max,
                    pt_step=args.pt_step,
                    plot_min=plot_min,
                    plot_max=plot_max,
                    min_sens=min_sens,
                )
                summary.append(
                    {
                        "overlay": True,
                        "western_run": str(w_run),
                        "tcm_run": str(t_run),
                        "run_index": idx,
                        **overlay_meta,
                    }
                )

    manifest = {
        "stage_root": str(stage_root),
        "pair_id": "e3_vs_e12",
        "min_sens_rule": float(min_sens),
        "plot_min": float(plot_min),
        "plot_max": float(plot_max),
        "with_overlay": args.with_overlay,
        "pair_root": args.pair_root,
        "n_runs": len(runs),
        "runs": summary,
    }
    manifest_path = batch_out / "dca_batch_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)
    print(f"[DONE] {len(runs)} runs -> {batch_out}")
    print(f"       manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
