"""Run core BATC-vs-baseline impact evaluation using verified prediction and trust artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from batc.impact import (
    write_diagnostic_audit,
    write_dual_queue_outputs,
    write_impact_outputs,
    write_redesign_outputs,
    write_subgroup_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare BATC against simple error-prioritization baselines.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--impact-dir", type=Path, default=Path("outputs/impact"))
    args = parser.parse_args()
    result = write_impact_outputs(metrics_dir=args.metrics_dir, impact_dir=args.impact_dir)
    prediction_files = [
        args.metrics_dir / "predictions" / "validation_predictions.csv",
        args.metrics_dir / "predictions" / "test_predictions.csv",
    ]
    trust_files = [
        args.metrics_dir / "trust" / "validation_trust_predictions.csv",
        args.metrics_dir / "trust" / "test_trust_predictions.csv",
    ]
    prediction_frames = [pd.read_csv(path) for path in prediction_files if path.exists()]
    trust_frames = [pd.read_csv(path) for path in trust_files if path.exists()]
    if prediction_frames and trust_frames:
        subgroup_result = write_subgroup_outputs(
            pd.concat(prediction_frames, ignore_index=True),
            pd.concat(trust_frames, ignore_index=True),
            output_dir=args.impact_dir,
        )
        print(f"Saved subgroup diagnostics CSV to {subgroup_result['csv']}")
        print(f"Saved subgroup report to {subgroup_result['report']}")
        print(f"Saved subgroup figures to {subgroup_result['figures_dir']}")

        redesign_result = write_redesign_outputs(
            pd.concat(prediction_frames, ignore_index=True),
            pd.concat(trust_frames, ignore_index=True),
            output_dir=args.impact_dir,
        )
        print(f"Saved redesign comparison CSV to {redesign_result['csv']}")
        print(f"Saved redesign subgroup rates CSV to {redesign_result['subgroup_csv']}")
        print(f"Saved redesign report to {redesign_result['report']}")

        audit_result = write_diagnostic_audit(
            pd.concat(prediction_frames, ignore_index=True),
            pd.concat(trust_frames, ignore_index=True),
            output_dir=args.impact_dir,
        )
        print(f"Saved diagnostic audit CSV to {audit_result['csv']}")

        dual_queue_result = write_dual_queue_outputs(
            pd.concat(prediction_frames, ignore_index=True),
            pd.concat(trust_frames, ignore_index=True),
            output_dir=args.impact_dir,
        )
        print(f"Saved dual-queue comparison CSV to {dual_queue_result['csv']}")
        print(f"Saved dual-queue report to {dual_queue_result['report']}")

    print(f"Saved impact comparison CSV to {result['csv']}")
    print(f"Saved impact summary JSON to {result['json']}")


if __name__ == "__main__":
    main()
