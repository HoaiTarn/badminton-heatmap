"""Extract diverse candidate frames and build chronological YOLO splits + data.yaml."""

from __future__ import annotations

import argparse

from src.config import load_config
from src.curation import BadmintonCurator
from src.types import SplitPlan


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate frames and emit training/data.yaml.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--source-video", default=None, help="Explicit video path (avoids accidentally using demo input.video)")
    parser.add_argument("--output-dir", default="datasets/curated_clip", help="Target dataset root (defaults to isolated folder)")
    parser.add_argument("--manifest", default=None, help="Manifest CSV path (defaults to <output-dir>/manifest.csv)")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing dataset/manifest")
    parser.add_argument("--allow-test-source", action="store_true", help="Allow curating from held-out test match China Masters")
    args = parser.parse_args()

    cfg = load_config(args.config)
    inp = cfg.raw["input"]
    data = cfg.raw["data"]
    scene = cfg.raw["scene"]

    if args.source_video:
        video_path = cfg.resolve(args.source_video)
    else:
        curation_src = data.get("curation_video")
        if not curation_src:
            raise ValueError("Pass --source-video explicitly (or set data.curation_video) so demo input.video is never curated by mistake.")
        video_path = cfg.resolve(curation_src)

    if not args.allow_test_source and "china masters 2025" in video_path.name.lower():
        raise ValueError(f"Refusing to curate held-out test source '{video_path.name}' without --allow-test-source.")

    dataset_root = cfg.resolve(args.output_dir)
    manifest_path = cfg.resolve(args.manifest) if args.manifest else (dataset_root / "manifest.csv")
    data_yaml_path = dataset_root / "data.yaml"
    intervals_csv = cfg.resolve(scene["overrides"])

    curator = BadmintonCurator(
        dataset_root=dataset_root,
        manifest_path=manifest_path,
        data_yaml_path=data_yaml_path,
        start_s=float(inp["start_s"]),
        duration_s=float(inp["duration_s"]),
        intervals_csv=intervals_csv,
    )
    split_plan = SplitPlan(
        ratio=tuple(float(x) for x in data["split_ratio"]),  # type: ignore[arg-type]
        by=str(data["split_by"]),
        gap_s=float(data["split_gap_s"]),
        target_frames=int(data["target_frames"]),
        candidate_hz=float(data["candidate_hz"]),
    )

    out_manifest = curator.prepare(video_path, split_plan, allow_overwrite=args.overwrite)
    print(f"Curated frames manifest written to: {out_manifest}")
    print(f"YOLO data.yaml written to: {data_yaml_path}")


if __name__ == "__main__":
    main()
