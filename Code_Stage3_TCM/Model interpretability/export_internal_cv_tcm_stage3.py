# -*- coding: utf-8 -*-
"""
Export nested-CV internal validation tables for TCM-integrated Stage3 (best LightGBM run).

Outputs under Figure\\Stage3_TCM\\data\\:
  internal_cv_stage3_*.csv
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from _internal_cv_export import export_multiclass_internal_cv

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent
DEFAULT_RUN = PROJECT / "TCM" / "output" / "Stage3" / "3_run_20260611_192609"
DEFAULT_OUT = PROJECT / "Figure" / "Stage3_TCM" / "data"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TCM Stage3 internal CV tables")
    p.add_argument("--model-run-dir", type=str, default=str(DEFAULT_RUN))
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--bootstrap-iter", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = export_multiclass_internal_cv(
        Path(args.model_run_dir),
        "stage3",
        out_dir,
        bootstrap_iter=args.bootstrap_iter,
        seed=args.seed,
    )

    bundle = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "paper": "TCM Stage3",
        "stage3": manifest,
    }
    bundle_path = out_dir / "internal_cv_tcm_stage3_bundle.json"
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] TCM Stage3 internal CV -> {out_dir}")
    print(f"     Model: {manifest['model']} ({manifest['model_run_dir']})")


if __name__ == "__main__":
    main()
