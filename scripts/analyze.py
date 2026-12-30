"""Pass 1 CLI: Run detection, near-court tracking, projection, and write tracks.csv."""

from __future__ import annotations

import argparse

from src.config import load_config
from src.pipeline import run_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 10-minute video and write tracks.csv.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--preview-seconds", type=float, default=None, help="Optional short preview duration")
    parser.add_argument("--output-dir", default=None, help="Optional custom output directory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = cfg.resolve(args.output_dir) if args.output_dir else None
    tracks_path = run_analysis(cfg, preview_seconds=args.preview_seconds, output_dir=out_dir)
    print(f"Analysis complete: {tracks_path}")


if __name__ == "__main__":
    main()
