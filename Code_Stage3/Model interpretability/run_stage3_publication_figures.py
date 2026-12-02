# -*- coding: utf-8 -*-
"""Batch launcher for Western Stage3 publication figures (Fig 1–3 + table + supplement)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
PYTHON = sys.executable

FIG_ROOT = PROJECT / "Figure" / "Stage3"
S3_RUN = PROJECT / "outputs" / "Stage3" / "3_run_20260610_212320"
S3_DCA = PROJECT / "outputs" / "Stage3" / "dca_batch" / "3_run_20260610_212320"
DATA = PROJECT / "Data"


def run(cmd: list[str], label: str) -> None:
    print(f"\n>>> {label}")
    subprocess.run(cmd, check=True, cwd=str(PROJECT))


def main() -> None:
    FIG_ROOT.mkdir(parents=True, exist_ok=True)

    run(
        [
            PYTHON,
            str(SCRIPT_DIR / "export_stage3_table1.py"),
            "--model-run-dir",
            str(S3_RUN),
            "--out-dir",
            str(FIG_ROOT / "data"),
        ],
        "Table 1 data",
    )
    run(
        [
            PYTHON,
            str(SCRIPT_DIR / "plot_stage3_figure1_external.py"),
            "--model-run-dir",
            str(S3_RUN),
            "--dca-dir",
            str(S3_DCA),
            "--out-dir",
            str(FIG_ROOT / "figure1"),
        ],
        "Figure 1 (OvR ROC + E3 DCA)",
    )
    run(
        [
            PYTHON,
            str(SCRIPT_DIR / "interpret_stage3_publication.py"),
            "--model-run-dir",
            str(S3_RUN),
            "--train-csv",
            str(DATA / "ATrain-Stage3.csv"),
            "--external-csv",
            str(DATA / "ATest-Stage3.csv"),
            "--plot-format",
            "jpg",
            "--grid-points",
            "25",
            "--plot-max-samples",
            "400",
            "--pdp-max-samples",
            "400",
            "--save-individual-pdp",
            "--pub-figure-dir",
            str(FIG_ROOT / "figure2"),
            "--pub-supplement-dir",
            str(FIG_ROOT / "supplement"),
            "--pub-pdp-dir",
            str(FIG_ROOT / "figure3"),
        ],
        "Figure 2/3 interpret (SHAP + PDP)",
    )
    run(
        [
            PYTHON,
            str(SCRIPT_DIR / "plot_stage3_supplement_models.py"),
            "--stage3-root",
            str(PROJECT / "outputs" / "Stage3"),
            "--out-dir",
            str(FIG_ROOT / "supplement"),
        ],
        "Supplement: 10-model comparison",
    )
    run(
        [
            PYTHON,
            str(SCRIPT_DIR / "export_stage3_supplement_ordinal.py"),
            "--stage3-root",
            str(PROJECT / "outputs" / "Stage3"),
            "--out-dir",
            str(FIG_ROOT / "supplement"),
        ],
        "Supplement: ordinal models 11-13",
    )

    print(f"\n[OK] Stage3 figures under {FIG_ROOT}")
    print("  figure1/  stage3_figure1_external_roc_dca.jpg")
    print("  figure2/  external shap_importance_correlation (+ beeswarm/dependence in supplement)")
    print("  figure3/  pdp_combined + rank*.jpg")
    print("  data/     table1 CSV/JSON")
    print("  supplement/  train SHAP, 10-model plots, ordinal table, per-class composites")


if __name__ == "__main__":
    main()
