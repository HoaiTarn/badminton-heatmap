"""Validate 2-class YOLO dataset labels, splits, and bounds prior to training."""

from __future__ import annotations

import argparse
import json
import sys

from src.config import load_config
from src.curation import audit_manifest_source_leaks, validate_yolo_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate YOLO player+foot dataset labels.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--allow-unlabeled", action="store_true", help="Do not fail if some images lack .txt labels")
    parser.add_argument("--allow-empty-splits", action="store_true", help="Allow empty val/test split folders")
    parser.add_argument("--source-map", default="configs/source_map.yaml", help="Canonical match/source offset YAML")
    parser.add_argument("--leak-report", default=None, help="Optional JSON path to save full source overlap pair report")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_yaml = cfg.resolve(cfg.raw["data"]["data_yaml"])
    manifest = cfg.resolve(cfg.raw["data"]["manifest"])
    source_map = cfg.resolve(args.source_map) if args.source_map else None
    audit_dir = cfg.root_dir / "datasets" / "audit"

    if args.leak_report and manifest.is_file():
        leak_data = audit_manifest_source_leaks(manifest, source_map_path=source_map)
        out_rep = cfg.resolve(args.leak_report)
        out_rep.parent.mkdir(parents=True, exist_ok=True)
        out_rep.write_text(json.dumps(leak_data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved source leakage report ({len(leak_data['source_pts_violations'])} pairs) -> {out_rep}")

    report = validate_yolo_dataset(
        data_yaml,
        manifest_path=manifest,
        audit_dir=audit_dir,
        source_map_path=source_map,
        require_all_splits_nonempty=not args.allow_empty_splits,
    )
    print(f"Images: {report.total_images} total | {report.labeled_images} labeled | {report.empty_label_files} negative/empty")
    for split, counts in report.class_counts.items():
        print(f"  {split:5s} -> player (0): {counts[0]:4d} | foot (1): {counts[1]:4d}")

    for w in report.warnings:
        print(f"[WARN] {w}")
    for e in report.errors:
        print(f"[ERROR] {e}")

    if report.errors or (report.missing_labels and not args.allow_unlabeled):
        sys.exit(1)
    print("Dataset check passed.")


if __name__ == "__main__":
    main()
