"""Scan a full match video to find the cleanest 10-minute fixed-camera window and optionally cut it."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.config import load_config
from src.video import cut_video_segment, probe_video, read_single_frame, scan_match_windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Find and optionally cut the best 600s singles window.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--source-video", required=True, help="Path to full downloaded match MP4")
    parser.add_argument("--top", type=int, default=5, help="Show top N candidate 600s windows")
    parser.add_argument("--cut-best", action="store_true", help="Cut the top-ranked window into --output or input.video")
    parser.add_argument("--output", default=None, help="Explicit output clip path (defaults to input.video)")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing destination video")
    parser.add_argument("--preview-dir", default="artifacts/preview", help="Where to save start/mid/end previews")
    args = parser.parse_args()

    cfg = load_config(args.config)
    src_path = Path(args.source_video).resolve()
    meta = probe_video(src_path)
    duration_s = float(cfg.raw["input"]["duration_s"])

    print(
        f"Probed {src_path.name}: {meta.width}x{meta.height} @ {meta.fps:.2f} fps, "
        f"duration={meta.duration_s:.1f}s ({meta.duration_s / 60:.1f} min), codec={meta.codec}"
    )

    windows = scan_match_windows(src_path, window_s=duration_s, step_s=15.0, scan_hz=1.0)
    if not windows:
        raise RuntimeError("No valid candidate windows found.")

    print(f"\nTop {min(args.top, len(windows))} candidate {duration_s:.0f}s windows:")
    for rank, w in enumerate(windows[: args.top], start=1):
        print(
            f"  #{rank}: [{w.start_s:7.1f}s .. {w.end_s:7.1f}s] "
            f"({w.start_s/60:5.2f}m .. {w.end_s/60:5.2f}m) | "
            f"court_vis={w.court_visibility_ratio*100:5.1f}% | cuts={w.cut_count:3d} | score={w.score:.2f}"
        )

    best = windows[0]
    preview_dir = cfg.resolve(args.preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    for tag, t in [
        ("start", best.start_s + 5.0),
        ("mid", best.start_s + duration_s / 2.0),
        ("end", best.end_s - 5.0),
    ]:
        frame = read_single_frame(src_path, t)
        out_img = preview_dir / f"best_window_{tag}_{t:.0f}s.jpg"
        cv2.imwrite(str(out_img), frame.image_bgr)
        print(f"Saved preview frame: {out_img}")

    if args.cut_best:
        dst_path = cfg.resolve(args.output or cfg.raw["input"]["video"]).resolve()
        if dst_path == src_path:
            raise ValueError(f"Refusing to overwrite source video in-place: {src_path}")
        if dst_path.exists() and not args.overwrite:
            raise FileExistsError(f"Destination exists ({dst_path}); pass --overwrite or --output to write safely.")
        print(f"\nCutting [{best.start_s:.1f}s .. {best.end_s:.1f}s] -> {dst_path} ...")
        cut_video_segment(src_path, dst_path, start_s=best.start_s, duration_s=duration_s)
        print("Cut complete! Set input.start_s: 0.0 if using the cut clip.")


if __name__ == "__main__":
    main()
