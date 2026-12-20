"""Run robustness checks for the BATC research workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

from batc.data import load_yaml_config


def main() -> None:
    """Parse a config file and run the robustness-check workflow."""
    parser = argparse.ArgumentParser(description="Run the BATC robustness experiments.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    _ = load_yaml_config(args.config)
    raise NotImplementedError(
        "Robustness experiments are not yet implemented. "
        "Define the perturbation design before running analysis."
    )


if __name__ == "__main__":
    main()
