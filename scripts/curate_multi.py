"""Scan new/unused videos, filter out doubles segments, and curate diverse rear-court singles frames."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from src.calibration import auto_calibrate_court, build_clean_court_frame
from src.config import load_config
from src.curation import SinglesScanSummary, count_court_players, scan_singles_segments
from src.types import Homography
from src.video import _court_view_score, _hsv_histogram, probe_video, sample_sparse_frames


def _in_any_segment(t_abs: float, segments: tuple[tuple[float, float], ...]) -> bool:
    return any(s <= t_abs <= e for s, e in segments)


def _curate_singles_from_segments(
    video: Path,
    prefix: str,
    scan: SinglesScanSummary,
    person_detector: YOLO,
    target_frames: int,
    split_mode: str,
    dataset_root: Path,
    manifest_rows: list[dict[str, object]],
    device: int | str = 0,
    homography: Optional[Homography] = None,
    initial_ref_hist: Optional[np.ndarray] = None,
) -> int:
    if not scan.kept_segments:
        print(f"[WARN] No clean singles segments found in {video.name}; skipping.")
        return 0

    candidates: list[tuple[int, float, float, np.ndarray, float]] = []
    ref_hist: Optional[np.ndarray] = initial_ref_hist
    prev_gray: Optional[np.ndarray] = None

    for seg_s, seg_e in scan.kept_segments:
        seg_dur = max(0.0, seg_e - seg_s)
        if seg_dur < 6.0:
            continue
        for frame in sample_sparse_frames(video, seg_s, seg_dur, step_s=1.0):
            t_abs = frame.pts_s
            if not _in_any_segment(t_abs, scan.kept_segments):
                continue

            c_score = _court_view_score(frame.image_bgr)
            hist = _hsv_histogram(frame.image_bgr)
            if ref_hist is None:
                if c_score < 0.78:
                    continue
                ref_hist = hist
            if c_score < 0.62 or float(cv2.compareHist(ref_hist, hist, cv2.HISTCMP_BHATTACHARYYA)) > 0.38:
                continue

            # Final per-frame doubles guard (reject >= 2 near, >= 2 far, or >= 3 total players)
            near_n, far_n, total_n = count_court_players(
                frame.image_bgr, person_detector, conf=0.32, imgsz=640, device=device, homography=homography
            )
            if near_n >= 2 or far_n >= 2 or total_n >= 3 or near_n == 0:
                continue

            gray_s = cv2.resize(cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2GRAY), (160, 90))
            motion = (
                1.0
                if prev_gray is None
                else float(np.mean(np.abs(gray_s.astype(np.float32) - prev_gray.astype(np.float32))) / 255.0)
            )
            prev_gray = gray_s
            if motion < 0.008 and candidates:
                continue
            candidates.append((frame.idx, frame.pts_s, t_abs, frame.image_bgr, motion))

    if not candidates:
        print(f"[WARN] 0 clean singles frames passed per-frame filter for {prefix}")
        return 0

    chosen = [
        candidates[i]
        for i in np.linspace(0, len(candidates) - 1, num=min(target_frames, len(candidates)), dtype=int)
    ]

    # Remove previous files for this prefix only (preserve all existing labeled datasets!)
    manifest_rows[:] = [r for r in manifest_rows if str(r.get("video_id", "")) != prefix]
    for sp in ("train", "val", "test"):
        for old_f in (dataset_root / "images" / sp).glob(f"{prefix}_*.jpg"):
            old_f.unlink()
        for old_l in (dataset_root / "labels" / sp).glob(f"{prefix}_*.txt"):
            old_l.unlink()

    n_total = len(chosen)
    cut_idx = int(round(n_total * 0.78))
    cut_t = chosen[cut_idx][2] if 0 < cut_idx < n_total else -1.0

    added = 0
    for idx, (f_idx, pts_s, t_abs, bgr, motion) in enumerate(chosen):
        if split_mode == "train_only":
            sp = "train"
        elif split_mode == "test_only":
            sp = "test"
        elif split_mode == "train_val":
            if cut_t > 0 and abs(t_abs - cut_t) < 10.0:
                continue
            sp = "train" if idx < cut_idx else "val"
        else:
            sp = "train"

        fname = f"{prefix}_{idx:04d}_t{t_abs:07.2f}.jpg"
        out_img = dataset_root / "images" / sp / fname
        out_img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        manifest_rows.append(
            {
                "video_id": prefix,
                "rally_id": f"{prefix}_blk_{int(t_abs // 20.0):04d}",
                "frame_idx": f_idx,
                "pts_s": round(pts_s, 4),
                "t_s": round(t_abs, 4),
                "motion_score": round(motion, 5),
                "split": sp,
                "file": str(out_img.relative_to(dataset_root)),
            }
        )
        added += 1

    return added


def _collect_hard_negatives(
    videos: list[tuple[Path, str]],
    person_detector: YOLO,
    target_total: int,
    dataset_root: Path,
    manifest_rows: list[dict[str, object]],
    device: int | str = 0,
    homography: Optional[Homography] = None,
) -> int:
    """Collect verified zero-person non-court/replay/empty frames as hard negatives (empty .txt labels)."""
    prefix = "hard_neg"
    manifest_rows[:] = [r for r in manifest_rows if str(r.get("video_id", "")) != prefix]
    for sp in ("train", "val", "test"):
        for old_f in (dataset_root / "images" / sp).glob(f"{prefix}_*.jpg"):
            old_f.unlink()
        for old_l in (dataset_root / "labels" / sp).glob(f"{prefix}_*.txt"):
            old_l.unlink()

    collected: list[tuple[str, int, float, float, np.ndarray]] = []
    per_vid = max(4, target_total // max(1, len(videos)))
    for vp, vtag in videos:
        if not vp.is_file():
            continue
        meta = probe_video(vp)
        cnt = 0
        sample_times = np.linspace(30.0, max(35.0, meta.duration_s - 30.0), num=45)
        for t in sample_times:
            if cnt >= per_vid:
                break
            for fr in sample_sparse_frames(vp, float(t), 1.0, step_s=1.0):
                res = person_detector.predict(fr.image_bgr, classes=[0], conf=0.22, imgsz=640, device=device, verbose=False)[0]
                n_persons = 0 if res.boxes is None else len(res.boxes)
                if n_persons == 0:
                    collected.append((vtag, fr.idx, fr.pts_s, float(t), fr.image_bgr))
                    cnt += 1
                break

    added = 0
    for idx, (vtag, f_idx, pts_s, t_abs, bgr) in enumerate(collected[:target_total]):
        fname = f"{prefix}_{idx:04d}_{vtag}_t{t_abs:06.1f}.jpg"
        out_img = dataset_root / "images" / "train" / fname
        out_lbl = dataset_root / "labels" / "train" / f"{Path(fname).stem}.txt"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_lbl.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        out_lbl.write_text("", encoding="utf-8")
        manifest_rows.append(
            {
                "video_id": prefix,
                "rally_id": f"{prefix}_{vtag}_{idx:03d}",
                "frame_idx": f_idx,
                "pts_s": round(pts_s, 4),
                "t_s": round(t_abs, 4),
                "motion_score": 0.0,
                "split": "train",
                "file": str(out_img.relative_to(dataset_root)),
            }
        )
        added += 1
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter doubles, curate diverse singles frames, and keep 1 unseen test match.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output-dir", default="datasets/curated_multi", help="Isolated dataset root (never mutates datasets/singles by default)")
    parser.add_argument("--manifest", default=None, help="Output manifest CSV path (defaults to <output-dir>/manifest.csv)")
    parser.add_argument("--overwrite", action="store_true", help="Allow updating/overwriting an existing destination dataset")
    parser.add_argument("--include-test", action="store_true", help="Explicitly include test_only sources (excluded by default)")
    parser.add_argument("--scan-only", action="store_true", help="Only scan videos for singles vs doubles and write report")
    parser.add_argument("--hard-negatives", type=int, default=40, help="Target hard-negative frames in train")
    parser.add_argument("--only", nargs="*", default=None, help="Optional list of video prefixes to curate/update")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_root = cfg.resolve(args.output_dir)
    manifest_path = cfg.resolve(args.manifest) if args.manifest else (ds_root / "manifest.csv")
    if not args.scan_only and not args.overwrite:
        has_existing = manifest_path.is_file() or any(
            (ds_root / sub / sp).is_dir()
            and any(p.name != ".gitkeep" for p in (ds_root / sub / sp).iterdir())
            for sub in ("images", "labels")
            for sp in ("train", "val", "test")
        )
        if has_existing:
            raise FileExistsError(
                f"Destination {ds_root} already contains images, labels, or manifest; "
                "pass --overwrite or use a fresh --output-dir."
            )
    device = cfg.raw["model"]["device"]

    init_weights = cfg.resolve(cfg.raw["model"]["init"])
    person_detector = YOLO(str(init_weights if init_weights.is_file() else "yolo26m.pt"))

    # (filename, prefix, target_frames, split_mode, scan_start_s, scan_dur_s)
    # NOTE: why_lcy_cm2025 (China Masters 2025) is strictly held out in 'test_only'!
    sources = [
        ("F - MS - Kento MOMOTA (JPN) [1] vs. Viktor AXELSEN (DEN) [5] - BWF 2020.mp4", "v6_mom_axe", 80, "train_only", 300.0, 1100.0),
        ("YONEX Thailand Open - Day 4- Viktor Axelsen (DEN) [4] vs. Jonatan Christie (INA) [6].mp4", "v7_axe_chr", 50, "train_only", 300.0, 1000.0),
        ("HSBC BWF World Tour Finals 2023 - Shi Yu Qi (CHN) vs. Viktor Axelsen (DEN) - F.mp4", "v8_syq_wtf23", 110, "train_val", 300.0, 1200.0),
        ("Nice Angle 4K60 Shi Yu Qi Vs Viktor Axelsen BWF World Tour Finals 2023.mp4", "v9_nice_4k", 110, "train_val", 30.0, 1080.0),
        ("Men's Singles Badminton FULL FINAL - Paris Replays.mp4", "v10_paris24", 110, "train_val", 400.0, 1200.0),
        ("HSBC BWF World Tour Finals 2026 - Review Show.mp4", "v11_review26", 60, "train_only", 0.0, 1600.0),
        ("LI-NING China Masters 2025 - Weng Hong Yang (CHN) vs. Lin Chun-Yi (TPE) - F.mp4", "v12_cm25_test", 90, "test_only", 300.0, 1200.0),
    ]

    scan_report: list[dict[str, object]] = []
    scan_results: dict[str, SinglesScanSummary] = {}
    homogs: dict[str, Optional[Homography]] = {}
    ref_hists: dict[str, Optional[np.ndarray]] = {}

    only_set = set(args.only) if args.only else None
    for fname, prefix, _, split_mode, st, dur in sources:
        if split_mode == "test_only" and not args.include_test:
            continue
        if only_set is not None and prefix not in only_set:
            continue
        vp = cfg.root_dir / "datasets" / "raw" / fname
        if not vp.is_file():
            print(f"[SKIP] Missing raw video: {vp}")
            continue
        meta = probe_video(vp)
        eff_dur = min(dur, max(0.0, meta.duration_s - st))
        homog: Optional[Homography] = None
        ref_h: Optional[np.ndarray] = None
        if prefix != "v11_review26":
            preferred = {"v9_nice_4k": [550.0, 420.0, 700.0], "v6_mom_axe": [650.0, 420.0, 820.0]}
            cal_times = preferred.get(prefix, [st, st + 180.0, st + 320.0, st + 480.0])
            for t_try in cal_times:
                if t_try < 0.0 or t_try >= meta.duration_s - 10.0:
                    continue
                try:
                    clean_bgr, ref_t = build_clean_court_frame(vp, start_s=t_try, search_s=60.0)
                    calib = auto_calibrate_court(clean_bgr)
                    if calib.check_report.rmse_px <= 5.0:
                        homog = calib.homography
                        ref_h = _hsv_histogram(clean_bgr)
                        print(f"Auto-calib {prefix} @ {ref_t:.1f}s -> chk_RMSE={calib.check_report.rmse_px:.2f}px")
                        break
                except Exception:
                    continue
            if homog is None:
                print(f"[WARN] Auto-calib skipped for {prefix}")
        homogs[prefix] = homog
        ref_hists[prefix] = ref_h

        print(f"Scanning {prefix} ({fname}) [{st:.0f}s .. {st + eff_dur:.0f}s] ...")
        summary = scan_singles_segments(
            vp,
            person_detector=person_detector,
            start_s=st,
            duration_s=eff_dur,
            scan_hz=0.5,
            min_court_score=0.62,
            doubles_pad_s=5.0,
            min_segment_s=15.0,
            imgsz=640,
            device=device,
            homography=homog,
        )
        scan_results[prefix] = summary
        kept_sec = round(sum(e - s for s, e in summary.kept_segments), 1)
        rej_sec = round(sum(e - s for s, e in summary.rejected_doubles_segments), 1)
        print(
            f"  -> rear_samples={summary.rear_court_samples}/{summary.total_samples} | "
            f"singles={summary.singles_samples} | doubles={summary.doubles_samples} | "
            f"kept={len(summary.kept_segments)} segs ({kept_sec}s) | rejected_doubles={len(summary.rejected_doubles_segments)} segs ({rej_sec}s)"
        )
        scan_report.append(
            {
                "prefix": prefix,
                "file": fname,
                "total_samples": summary.total_samples,
                "rear_court_samples": summary.rear_court_samples,
                "singles_samples": summary.singles_samples,
                "doubles_samples": summary.doubles_samples,
                "kept_segments": summary.kept_segments,
                "rejected_doubles_segments": summary.rejected_doubles_segments,
            }
        )

    report_path = cfg.root_dir / "artifacts" / "preview" / "singles_scan_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(scan_report, indent=2), encoding="utf-8")
    print(f"Saved singles-vs-doubles scan report -> {report_path}")

    if args.scan_only:
        return

    existing_rows: list[dict[str, object]] = []
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8", newline="") as fh:
            existing_rows = list(csv.DictReader(fh))

    for fname, prefix, n_target, split_mode, _, _ in sources:
        vp = cfg.root_dir / "datasets" / "raw" / fname
        if prefix not in scan_results:
            continue
        cnt = _curate_singles_from_segments(
            video=vp,
            prefix=prefix,
            scan=scan_results[prefix],
            person_detector=person_detector,
            target_frames=n_target,
            split_mode=split_mode,
            dataset_root=ds_root,
            manifest_rows=existing_rows,
            device=device,
            homography=homogs.get(prefix),
            initial_ref_hist=ref_hists.get(prefix),
        )
        print(f"Curated {cnt} clean singles frames for {prefix} ({split_mode})")

    if args.hard_negatives > 0 and only_set is None:
        neg_sources = [
            (cfg.root_dir / "datasets" / "raw" / fname, prefix)
            for fname, prefix, _, split_mode, _, _ in sources
            if split_mode != "test_only"
        ]
        neg_cnt = _collect_hard_negatives(
            neg_sources, person_detector, args.hard_negatives, ds_root, existing_rows, device=device
        )
        print(f"Collected {neg_cnt} verified empty-court/replay hard negatives -> train")

    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["video_id", "rally_id", "frame_idx", "pts_s", "t_s", "motion_score", "split", "file"],
        )
        writer.writeheader()
        writer.writerows(existing_rows)
    print(f"Updated manifest ({len(existing_rows)} total rows) -> {manifest_path}")


if __name__ == "__main__":
    main()
