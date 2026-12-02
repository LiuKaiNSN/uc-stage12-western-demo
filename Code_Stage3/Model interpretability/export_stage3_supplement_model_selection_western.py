# -*- coding: utf-8 -*-
"""
Western Stage3: 10-model supplement table for model selection.

Overall external + OOF metrics, per-class recall (E1/E2/E3), and pairwise
(1_vs_2, 1_vs_3, 2_vs_3) with explicit sensitivity for the pairwise positive class.

Outputs -> Figure\\Stage3\\supplement\\
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _stage3_model_selection_export import export_stage3_model_selection_table

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
DEFAULT_ROOT = PROJECT / "outputs" / "Stage3"
DEFAULT_OUT = PROJECT / "Figure" / "Stage3" / "supplement"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Western Stage3 10-model model-selection supplement table")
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
        paper_label="Western Stage3",
        bootstrap_iter=args.bootstrap_iter,
        seed=args.seed,
    )
    print(f"[OK] Western Stage3 model-selection supplement table -> {args.out_dir}")
    print(f"     Files: supplement_table_model_selection_*.csv")
    print(f"     Default selected model: {manifest['selected_default_model']} (index {manifest['selected_default_index']})")


if __name__ == "__main__":
    main()
