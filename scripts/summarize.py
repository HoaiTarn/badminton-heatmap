"""Pass 2a CLI: Generate heatmap.png, zones.csv, and summary.json from tracks.csv."""

from __future__ import annotations

import argparse

from src.config import load_config
from src.pipeline import run_summarize


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize tracks.csv into heatmap and zone stats.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    scale, summary_path = run_summarize(cfg)
    print(f"Summary written to: {summary_path} (vmax={scale.vmax:.4f} s/m^2)")


if __name__ == "__main__":
    main()
