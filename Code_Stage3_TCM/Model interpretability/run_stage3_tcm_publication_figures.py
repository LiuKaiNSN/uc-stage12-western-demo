# -*- coding: utf-8 -*-
"""Batch launcher for TCM-integrated Stage3 publication figures."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
PYTHON = sys.executable

FIG_ROOT = PROJECT / "Figure" / "Stage3_TCM"
S3_RUN = PROJECT / "TCM" / "output" / "Stage3" / "3_run_20260611_192609"
S3_DCA = PROJECT / "TCM" / "output" / "Stage3" / "dca_batch" / "3_run_20260611_192609"
TCM_STAGE3 = PROJECT / "TCM" / "output" / "Stage3"


def run(cmd: list[str], label: str) -> None:
    print(f"\n>>> {label}")
    subprocess.run(cmd, check=True, cwd=str(PROJECT))


def main() -> None:
    FIG_ROOT.mkdir(parents=True, exist_ok=True)

    run(
        [
            PYTHON,
            str(SCRIPT_DIR / "export_stage3_tcm_table1.py"),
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
            str(SCRIPT_DIR / "plot_stage3_tcm_figure1_external.py"),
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
        [PYTHON, str(SCRIPT_DIR / "interpret_stage3_tcm_publication.py")],
        "Figure 2/3 interpret (SHAP + PDP)",
    )

    run(
        [
            PYTHON,
            str(SCRIPT_DIR / "plot_stage3_tcm_supplement_models.py"),
            "--stage3-root",
            str(TCM_STAGE3),
            "--out-dir",
            str(FIG_ROOT / "supplement"),
        ],
        "Supplement: 10-model comparison",
    )

    run(
        [
            PYTHON,
            str(SCRIPT_DIR / "export_stage3_tcm_supplement_ordinal.py"),
            "--stage3-root",
            str(TCM_STAGE3),
            "--out-dir",
            str(FIG_ROOT / "supplement"),
        ],
        "Supplement: ordinal models 11-13",
    )

    print(f"\n[OK] TCM Stage3 figures under {FIG_ROOT}")
    print("  figure1/  stage3_figure1_external_roc_dca.jpg")
    print("  figure2/  shap_importance_correlation.jpg")
    print("  figure3/  pdp_combined + rank*.jpg")
    print("  data/     table1 CSV/JSON")
    print("  supplement/  10-model, CM heatmap, train SHAP, ordinal")


if __name__ == "__main__":
    main()
