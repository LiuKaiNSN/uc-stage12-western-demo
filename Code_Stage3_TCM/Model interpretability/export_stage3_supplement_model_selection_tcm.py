# -*- coding: utf-8 -*-
"""
TCM-integrated Stage3: 10-model supplement table for model selection.

Same structure as Western export; reads TCM\\output\\Stage3 runs 1–10.

Outputs -> Figure\\Stage3_TCM\\supplement\\
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _stage3_model_selection_export import export_stage3_model_selection_table

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
DEFAULT_ROOT = PROJECT / "TCM" / "output" / "Stage3"
DEFAULT_OUT = PROJECT / "Figure" / "Stage3_TCM" / "supplement"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TCM Stage3 10-model model-selection supplement table")
    p.add_argument("--stage3-root", type=str, default=str(DEFAULT_ROOT))
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--bootstrap-iter", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = export_stage3_model_selection_table(
        Path(args.stage3_root),
        Path(args.out_dir),
        paper_label="TCM Stage3",
        bootstrap_iter=args.bootstrap_iter,
        seed=args.seed,
    )
    print(f"[OK] TCM Stage3 model-selection supplement table -> {args.out_dir}")
    print(f"     Files: supplement_table_model_selection_*.csv")
    print(f"     Default selected model: {manifest['selected_default_model']} (index {manifest['selected_default_index']})")


if __name__ == "__main__":
    main()
