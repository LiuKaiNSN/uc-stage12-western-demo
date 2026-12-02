# -*- coding: utf-8 -*-
"""
TCM-integrated Stage3 publication interpretability (SHAP + multiclass PDP).

Defaults: LightGBM run 3_run_20260611_192609; outputs under Figure\\Stage3_TCM.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
PYTHON = sys.executable
DATA = PROJECT / "TCM" / "data"
FIG_ROOT = PROJECT / "Figure" / "Stage3_TCM"
S3_RUN = PROJECT / "TCM" / "output" / "Stage3" / "3_run_20260611_192609"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TCM Stage3 interpret (SHAP + PDP)")
    p.add_argument("--plot-format", type=str, default="jpg", choices=["jpg", "jpeg", "png", "pdf"])
    p.add_argument("--grid-points", type=int, default=25)
    p.add_argument("--plot-max-samples", type=int, default=400)
    p.add_argument("--pdp-max-samples", type=int, default=400)
    p.add_argument("--save-individual-pdp", action="store_true")
    p.add_argument("--pdp-only", action="store_true")
    p.add_argument("--pdp-features", type=str, default=None, help="e.g. FIB")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cmd = [
        PYTHON,
        str(SCRIPT_DIR / "interpret_stage3_publication.py"),
        "--model-run-dir",
        str(S3_RUN),
        "--train-csv",
        str(DATA / "ATrain-Stage3.csv"),
        "--external-csv",
        str(DATA / "ATest-Stage3.csv"),
        "--plot-format",
        args.plot_format,
        "--grid-points",
        str(args.grid_points),
        "--plot-max-samples",
        str(args.plot_max_samples),
        "--pdp-max-samples",
        str(args.pdp_max_samples),
        "--pub-figure-dir",
        str(FIG_ROOT / "figure2"),
        "--pub-supplement-dir",
        str(FIG_ROOT / "supplement"),
        "--pub-pdp-dir",
        str(FIG_ROOT / "figure3"),
        "--save-individual-pdp",
    ]
    if args.pdp_only:
        cmd.append("--pdp-only")
    if args.pdp_features:
        cmd.extend(["--pdp-features", args.pdp_features])

    subprocess.run(cmd, check=True, cwd=str(PROJECT))
    print(f"[OK] TCM Stage3 interpret -> {FIG_ROOT}")


if __name__ == "__main__":
    main()
