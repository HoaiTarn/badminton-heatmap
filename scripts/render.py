"""Pass 2b CLI: Render surveillance demo.mp4 (< 2 min) with progressive minimap."""

from __future__ import annotations

import argparse

from src.config import load_config
from src.pipeline import run_render


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 6x surveillance demo video.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_mp4 = run_render(cfg)
    print(f"Rendered surveillance demo video: {out_mp4}")


if __name__ == "__main__":
    main()
