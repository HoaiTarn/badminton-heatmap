"""Dataset frame curation, chronological rally-block splitting, and YOLO label audit."""

from __future__ import annotations

import csv
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import yaml

from .calibration import warp_points
from .types import BgrImage, Homography, SplitPlan
from .video import PyAVFrameSource, _court_view_score, _hsv_histogram, probe_video, sample_sparse_frames


@dataclass(frozen=True, slots=True)
class SinglesScanSummary:
    """Summary of rear-court singles vs doubles scanning for a video."""

    video_path: Path
    duration_s: float
    sample_hz: float
    total_samples: int
    rear_court_samples: int
    singles_samples: int
    doubles_samples: int
    kept_segments: tuple[tuple[float, float], ...]
    rejected_doubles_segments: tuple[tuple[float, float], ...]


def _box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def count_court_players(
    bgr: BgrImage,
    person_detector: Any,
    conf: float = 0.35,
    imgsz: int = 960,
    device: int | str = 0,
    homography: Optional[Homography] = None,
) -> tuple[int, int, int]:
    """Count active near-court and far-court players via pure object detection (no pose)."""
    h, w = bgr.shape[:2]
    res = person_detector.predict(
        source=bgr,
        classes=[0],
        conf=conf,
        iou=0.50,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    if not res or res[0].boxes is None:
        return 0, 0, 0

    boxes = res[0].boxes.xyxy.detach().cpu().numpy()
    confs = res[0].boxes.conf.detach().cpu().numpy()
    order = confs.argsort()[::-1]

    kept: list[tuple[float, float, float, float]] = []
    near_count = 0
    far_count = 0
    for idx in order:
        x1, y1, x2, y2 = (float(v) for v in boxes[idx])
        bh = y2 - y1
        cx = (x1 + x2) / 2.0
        if bh < 0.08 * h or bh > 0.72 * h:
            continue
        box = (x1, y1, x2, y2)
        if any(_box_iou_xyxy(box, prev) > 0.55 for prev in kept):
            continue

        if homography is not None:
            try:
                xm, ym = warp_points([(cx, y2)], homography.h_px2m)[0]
            except ValueError:
                continue
            if not (-0.60 <= xm <= 5.78 and -6.95 <= ym <= 7.10):
                continue
            kept.append(box)
            if ym >= -0.25:
                near_count += 1
            else:
                far_count += 1
        else:
            if not (0.20 * w <= cx <= 0.80 * w):
                continue
            if y2 < 0.36 * h or bh < 0.13 * h or bh > 0.68 * h:
                continue
            kept.append(box)
            if y2 >= 0.56 * h and bh >= 0.15 * h:
                near_count += 1
            elif y2 < 0.56 * h and 0.25 * w <= cx <= 0.75 * w and bh >= 0.145 * h:
                far_count += 1

    return near_count, far_count, near_count + far_count


def _merge_intervals(spans: Sequence[tuple[float, float]], max_gap_s: float = 0.0) -> list[tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + max_gap_s:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def scan_singles_segments(
    video_path: Path,
    person_detector: Any,
    start_s: float = 0.0,
    duration_s: Optional[float] = None,
    scan_hz: float = 0.5,
    min_court_score: float = 0.62,
    doubles_pad_s: float = 4.0,
    min_segment_s: float = 12.0,
    imgsz: int = 960,
    device: int | str = 0,
    homography: Optional[Homography] = None,
) -> SinglesScanSummary:
    """Scan a video to isolate rear-court singles segments and reject doubles/non-court intervals."""
    meta = probe_video(video_path)
    dur = float(duration_s) if duration_s is not None else max(0.0, meta.duration_s - start_s)
    step_s = 1.0 / scan_hz
    times: list[float] = []
    court_ok: list[bool] = []
    is_doubles: list[bool] = []
    is_singles: list[bool] = []

    if scan_hz <= 0.5:
        frame_iter = sample_sparse_frames(video_path, start_s, dur, step_s=step_s)
    else:
        frame_iter = PyAVFrameSource(max_frame_age_s=0.5).samples(video_path, start_s, dur, int(round(scan_hz)))

    for frame in frame_iter:
        if frame is None:
            continue

        t_abs = frame.pts_s if scan_hz <= 0.5 else (start_s + frame.t_s)
        cscore = _court_view_score(frame.image_bgr)
        rear = cscore >= min_court_score
        dbl = False
        sgl = False
        if rear:
            near_n, far_n, total_n = count_court_players(
                frame.image_bgr, person_detector, conf=0.35, imgsz=imgsz, device=device, homography=homography
            )
            if near_n >= 2 or far_n >= 2 or total_n >= 3:
                dbl = True
            elif near_n == 1 and far_n <= 1:
                sgl = True

        times.append(t_abs)
        court_ok.append(rear)
        is_doubles.append(dbl)
        is_singles.append(sgl)

    doubles_spans = _merge_intervals(
        [(max(0.0, t - doubles_pad_s), t + step_s + doubles_pad_s) for t, d in zip(times, is_doubles) if d],
        max_gap_s=6.0,
    )

    def _in_spans(t: float, spans: Sequence[tuple[float, float]]) -> bool:
        return any(s <= t <= e for s, e in spans)

    singles_raw: list[tuple[float, float]] = []
    for t, rear, sgl in zip(times, court_ok, is_singles):
        if rear and sgl and not _in_spans(t, doubles_spans):
            singles_raw.append((t, t + step_s))

    kept_merged = [
        (round(s, 2), round(e, 2))
        for s, e in _merge_intervals(singles_raw, max_gap_s=max(4.0, step_s * 2.5))
        if (e - s) >= min_segment_s
    ]

    return SinglesScanSummary(
        video_path=video_path,
        duration_s=dur,
        sample_hz=scan_hz,
        total_samples=len(times),
        rear_court_samples=sum(court_ok),
        singles_samples=sum(is_singles),
        doubles_samples=sum(is_doubles),
        kept_segments=tuple(kept_merged),
        rejected_doubles_segments=tuple((round(s, 2), round(e, 2)) for s, e in doubles_spans),
    )


@dataclass(frozen=True, slots=True)
class LabelAuditReport:
    """Summary of YOLO 2-class dataset validation."""

    total_images: int
    labeled_images: int
    empty_label_files: int
    missing_labels: tuple[str, ...]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    class_counts: dict[str, dict[int, int]]


def load_excluded_intervals(csv_path: Path) -> list[tuple[float, float, str]]:
    """Load excluded relative intervals [start_s, end_s) from intervals.csv."""
    if not csv_path.is_file():
        return []
    rows: list[tuple[float, float, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if not row.get("start_s") or not row.get("end_s"):
                continue
            rows.append((float(row["start_s"]), float(row["end_s"]), str(row.get("reason", "excluded"))))
    return rows


def _is_excluded(t_s: float, intervals: list[tuple[float, float, str]]) -> bool:
    return any(s <= t_s < e for s, e, _ in intervals)


class BadmintonCurator:
    """Extract diverse active-court frames and split chronologically without leakage."""

    def __init__(
        self,
        dataset_root: Path,
        manifest_path: Path,
        data_yaml_path: Path,
        start_s: float = 0.0,
        duration_s: float = 600.0,
        intervals_csv: Optional[Path] = None,
    ) -> None:
        self.dataset_root = dataset_root
        self.manifest_path = manifest_path
        self.data_yaml_path = data_yaml_path
        self.start_s = start_s
        self.duration_s = duration_s
        self.intervals = load_excluded_intervals(intervals_csv) if intervals_csv else []

    def prepare(self, video: Path, split: SplitPlan, allow_overwrite: bool = False) -> Path:
        if not allow_overwrite:
            existing_imgs = any(
                (self.dataset_root / "images" / sub).is_dir()
                and any((self.dataset_root / "images" / sub).iterdir())
                for sub in ("train", "val", "test")
            )
            if self.manifest_path.is_file() or existing_imgs:
                raise FileExistsError(
                    f"Refusing to overwrite existing dataset/manifest at {self.dataset_root}; "
                    "pass allow_overwrite=True or choose a new output directory."
                )

        for sub in ("train", "val", "test"):
            img_sub = self.dataset_root / "images" / sub
            img_sub.mkdir(parents=True, exist_ok=True)
            for old_img in img_sub.glob("*.jpg"):
                old_img.unlink()
            (self.dataset_root / "labels" / sub).mkdir(parents=True, exist_ok=True)

        hz = max(1, int(round(split.candidate_hz)))
        src = PyAVFrameSource(max_frame_age_s=0.25)

        candidates: list[tuple[int, float, float, np.ndarray, float]] = []
        ref_hist: Optional[np.ndarray] = None
        prev_gray_small: Optional[np.ndarray] = None

        for frame in src.samples(video, self.start_s, self.duration_s, hz):
            if frame is None:
                continue
            if _is_excluded(frame.t_s, self.intervals):
                continue

            court_score = _court_view_score(frame.image_bgr)
            hist = _hsv_histogram(frame.image_bgr)
            if ref_hist is None:
                if court_score < 0.80:
                    continue
                ref_hist = hist

            ref_dist = float(cv2.compareHist(ref_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if court_score < 0.65 or ref_dist > 0.28:
                continue

            gray_small = cv2.resize(cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2GRAY), (160, 90))
            motion = (
                1.0
                if prev_gray_small is None
                else float(np.mean(np.abs(gray_small.astype(np.float32) - prev_gray_small.astype(np.float32))) / 255.0)
            )
            prev_gray_small = gray_small

            if motion < 0.008 and len(candidates) > 0:
                continue

            candidates.append((frame.idx, frame.pts_s, frame.t_s, frame.image_bgr, motion))

        if not candidates:
            raise RuntimeError("No candidate frames extracted; check video path, start_s, or court visibility.")

        # Uniformly subsample to target_frames while keeping temporal coverage
        target = min(split.target_frames, len(candidates))
        chosen_indices = np.linspace(0, len(candidates) - 1, num=target, dtype=int)
        selected = [candidates[i] for i in chosen_indices]

        # Chronological split snapped to 20s rally/time blocks with gap_s buffer at boundaries
        block_s = 20.0
        t_end = self.duration_s
        r_train, r_val, _ = split.ratio
        b1 = round((t_end * r_train) / block_s) * block_s
        b2 = round((t_end * (r_train + r_val)) / block_s) * block_s
        half_gap = split.gap_s / 2.0

        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_rows: list[dict[str, object]] = []

        for seq_idx, (f_idx, pts_s, t_s, bgr, motion) in enumerate(selected):
            if abs(t_s - b1) < half_gap or abs(t_s - b2) < half_gap:
                continue
            if t_s < b1:
                sp = "train"
            elif t_s < b2:
                sp = "val"
            else:
                sp = "test"

            rally_id = f"block_{int(t_s // 20.0):03d}"
            fname = f"frame_{seq_idx:05d}_t{t_s:06.2f}.jpg"
            out_img = self.dataset_root / "images" / sp / fname
            cv2.imwrite(str(out_img), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

            manifest_rows.append(
                {
                    "video_id": video.stem,
                    "rally_id": rally_id,
                    "frame_idx": f_idx,
                    "pts_s": round(pts_s, 4),
                    "t_s": round(t_s, 4),
                    "motion_score": round(motion, 5),
                    "split": sp,
                    "file": str(out_img.relative_to(self.dataset_root)),
                }
            )

        with self.manifest_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["video_id", "rally_id", "frame_idx", "pts_s", "t_s", "motion_score", "split", "file"],
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

        self.data_yaml_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            rel_ds = Path(os.path.relpath(self.dataset_root.resolve(), self.data_yaml_path.parent.resolve())).as_posix()
        except ValueError:
            rel_ds = str(self.dataset_root.resolve())
        data_yaml = {
            "path": rel_ds,
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {0: "player", 1: "foot"},
        }
        self.data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
        return self.manifest_path


def _canonical_split_id(raw_id: str) -> str:
    return re.sub(r"_(?:train|val|test)$", "", raw_id.strip(), flags=re.IGNORECASE)


def _load_source_map(source_map_path: Optional[Path]) -> dict[str, dict[str, Any]]:
    if source_map_path is None or not source_map_path.is_file():
        return {}
    raw = yaml.safe_load(source_map_path.read_text(encoding="utf-8")) or {}
    sources = raw.get("sources", {})
    return dict(sources) if isinstance(sources, dict) else {}


def audit_manifest_source_leaks(
    manifest_path: Path,
    source_map_path: Optional[Path] = None,
    min_split_gap_s: float = 2.0,
) -> dict[str, Any]:
    """Audit manifest rows across canonical source_id / match_id using offsets."""
    smap = _load_source_map(source_map_path)
    rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    by_source: dict[str, list[dict[str, Any]]] = {}
    by_video: dict[str, list[dict[str, Any]]] = {}
    by_match: dict[str, dict[str, set[str]]] = {}
    for row in rows:
        vid = _canonical_split_id(row.get("video_id", ""))
        sp = row.get("split", "").strip()
        frel = Path(row.get("file", "")).as_posix()
        meta = smap.get(vid, {})
        src_id = str(meta.get("source_id", vid))
        match_id = str(meta.get("match_id", vid))
        offset_s = float(meta.get("source_offset_s", 0.0))
        try:
            pts_val = float(row["pts_s"]) if row.get("pts_s") not in (None, "") else None
        except ValueError:
            pts_val = None
        try:
            t_val = float(row["t_s"]) if row.get("t_s") not in (None, "") else None
        except ValueError:
            t_val = None
        base_clock = pts_val if pts_val is not None else t_val
        src_pts = (base_clock + offset_s) if base_clock is not None else None
        rec = {
            "video_id": vid,
            "source_id": src_id,
            "match_id": match_id,
            "split": sp,
            "file": frel,
            "t_s": t_val,
            "pts_s": pts_val,
            "source_pts_s": src_pts,
        }
        if src_id and sp and src_pts is not None:
            by_source.setdefault(src_id, []).append(rec)
        if vid and sp and t_val is not None:
            by_video.setdefault(vid, []).append(rec)
        if match_id and sp:
            by_match.setdefault(match_id, {}).setdefault(sp, set()).add(vid)

    source_pts_pairs: list[dict[str, Any]] = []
    for src_id, items in by_source.items():
        if len({it["split"] for it in items}) <= 1:
            continue
        sorted_items = sorted(items, key=lambda x: float(x["source_pts_s"]))
        for i, a in enumerate(sorted_items):
            for b in sorted_items[i + 1 :]:
                dt = float(b["source_pts_s"]) - float(a["source_pts_s"])
                if dt >= min_split_gap_s:
                    break
                if a["split"] != b["split"]:
                    source_pts_pairs.append(
                        {
                            "source_id": src_id,
                            "gap_s": round(dt, 4),
                            "a": {k: a[k] for k in ("split", "video_id", "file", "source_pts_s", "pts_s", "t_s")},
                            "b": {k: b[k] for k in ("split", "video_id", "file", "source_pts_s", "pts_s", "t_s")},
                        }
                    )

    raw_t_pairs: list[dict[str, Any]] = []
    for vid, items in by_video.items():
        if len({it["split"] for it in items}) <= 1:
            continue
        sorted_items = sorted(items, key=lambda x: float(x["t_s"]))
        for i, a in enumerate(sorted_items):
            for b in sorted_items[i + 1 :]:
                dt = float(b["t_s"]) - float(a["t_s"])
                if dt >= min_split_gap_s:
                    break
                if a["split"] != b["split"]:
                    raw_t_pairs.append(
                        {
                            "video_id": vid,
                            "gap_s": round(dt, 4),
                            "a": {k: a[k] for k in ("split", "file", "t_s")},
                            "b": {k: b[k] for k in ("split", "file", "t_s")},
                        }
                    )

    return {
        "source_pts_violations": source_pts_pairs,
        "raw_t_violations": raw_t_pairs,
        "matches_by_split": {m: {sp: sorted(vs) for sp, vs in d.items()} for m, d in by_match.items() if len(d) > 1},
    }


def validate_yolo_dataset(
    data_yaml_path: Path,
    manifest_path: Optional[Path] = None,
    audit_dir: Optional[Path] = None,
    min_split_gap_s: float = 2.0,
    strict_match_isolation: bool = False,
    source_map_path: Optional[Path] = None,
    require_all_splits_nonempty: bool = False,
) -> LabelAuditReport:
    """Validate 2-class YOLO labels, file/manifest integrity, and source/temporal leakage."""
    if not data_yaml_path.is_file():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml_path}")

    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    names = cfg.get("names")
    errors: list[str] = []
    warnings: list[str] = []

    if names != {0: "player", 1: "foot"} and names != {"0": "player", "1": "foot"}:
        errors.append(f"Invalid names in data.yaml: expected {{0: 'player', 1: 'foot'}}, got {names}")

    root = Path(cfg["path"])
    if not root.is_absolute():
        root = (data_yaml_path.parent / root).resolve()
    if not root.is_dir():
        errors.append(f"Dataset root directory does not exist: {root}")

    if source_map_path is None:
        candidate_sm = data_yaml_path.parent.parent / "configs" / "source_map.yaml"
        if candidate_sm.is_file():
            source_map_path = candidate_sm

    total_images = 0
    labeled_images = 0
    empty_label_files = 0
    missing_labels: list[str] = []
    disk_images_rel: set[str] = set()
    class_counts: dict[str, dict[int, int]] = {"train": {0: 0, 1: 0}, "val": {0: 0, 1: 0}, "test": {0: 0, 1: 0}}
    preview_candidates: list[tuple[Path, Path, str]] = []

    for split in ("train", "val", "test"):
        rel_img_dir = cfg.get(split)
        if not rel_img_dir:
            if require_all_splits_nonempty:
                errors.append(f"Missing required split '{split}' in {data_yaml_path}")
            continue
        img_dir = root / rel_img_dir
        lbl_dir = root / rel_img_dir.replace("images", "labels", 1)
        if not img_dir.is_dir():
            errors.append(f"Missing image directory for split '{split}': {img_dir}")
            continue

        imgs = sorted(
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        if require_all_splits_nonempty and not imgs:
            errors.append(f"Split '{split}' contains 0 images: {img_dir}")

        img_stems = {p.stem for p in imgs}
        if lbl_dir.is_dir():
            orphan_lbls = [p.name for p in lbl_dir.glob("*.txt") if p.stem not in img_stems]
            if orphan_lbls:
                errors.append(f"Orphan label file(s) without image in '{split}': {orphan_lbls[:5]}")

        for img_path in imgs:
            total_images += 1
            if root.is_dir():
                disk_images_rel.add(img_path.relative_to(root).as_posix())
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                missing_labels.append(str(lbl_path))
                continue

            labeled_images += 1
            raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not raw_lines:
                empty_label_files += 1
                continue

            preview_candidates.append((img_path, lbl_path, split))
            for line_no, ln in enumerate(raw_lines, start=1):
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"{lbl_path}:{line_no}: expected 5 columns, got {len(parts)}")
                    continue
                try:
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = (float(x) for x in parts[1:])
                except ValueError:
                    errors.append(f"{lbl_path}:{line_no}: non-numeric token")
                    continue

                if cls_id not in (0, 1):
                    errors.append(f"{lbl_path}:{line_no}: invalid class id {cls_id} (allowed: 0, 1)")
                    continue
                if bw <= 0.0 or bh <= 0.0:
                    errors.append(f"{lbl_path}:{line_no}: non-positive box size w={bw}, h={bh}")
                x1, y1, x2, y2 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
                if x1 < -1e-4 or y1 < -1e-4 or x2 > 1.0 + 1e-4 or y2 > 1.0 + 1e-4:
                    errors.append(f"{lbl_path}:{line_no}: box out of [0,1] bounds ({x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f})")

                class_counts[split][cls_id] += 1

    if total_images == 0:
        errors.append(f"Empty dataset: 0 images found under {root}")
    if missing_labels:
        warnings.append(f"{len(missing_labels)} image(s) have no corresponding .txt label file yet")

    # Check manifest file reconciliation + rally_id / source_pts / raw t_s / match isolation
    if manifest_path is not None:
        if not manifest_path.is_file():
            errors.append(f"Manifest file not found: {manifest_path}")
        else:
            rally_splits: dict[str, set[str]] = {}
            manifest_files: list[str] = []
            with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    rid = _canonical_split_id(row.get("rally_id", ""))
                    sp = row.get("split", "").strip()
                    frel = Path(row.get("file", "")).as_posix() if row.get("file") else ""
                    if rid and sp:
                        rally_splits.setdefault(rid, set()).add(sp)
                    if frel:
                        manifest_files.append(frel)

            dup_paths = len(manifest_files) - len(set(manifest_files))
            if dup_paths > 0:
                errors.append(f"Duplicate file entries in manifest: {dup_paths}")
            if disk_images_rel:
                m_set = set(manifest_files)
                missing_disk = sorted(m_set - disk_images_rel)
                untracked_disk = sorted(disk_images_rel - m_set)
                if missing_disk:
                    errors.append(f"Manifest references {len(missing_disk)} missing image(s) on disk: {missing_disk[:3]}")
                if untracked_disk:
                    errors.append(f"Untracked image(s) on disk missing from manifest: {len(untracked_disk)} ({untracked_disk[:3]})")

            leaks = [rid for rid, sps in rally_splits.items() if len(sps) > 1]
            if leaks:
                errors.append(f"Split leakage: rally_id(s) appear in multiple splits: {leaks[:5]}")

            leak_audit = audit_manifest_source_leaks(manifest_path, source_map_path=source_map_path, min_split_gap_s=min_split_gap_s)
            if leak_audit["source_pts_violations"]:
                v0 = min(leak_audit["source_pts_violations"], key=lambda item: item["gap_s"])
                errors.append(
                    f"Split leakage: {len(leak_audit['source_pts_violations'])} canonical source_pts pair(s) "
                    f"< {min_split_gap_s:.1f}s on source '{v0['source_id']}' "
                    f"(min gap={v0['gap_s']:.4f}s: {v0['a']['file']} vs {v0['b']['file']})"
                )
            elif leak_audit["raw_t_violations"]:
                v0 = leak_audit["raw_t_violations"][0]
                errors.append(
                    f"Split leakage: video_id '{v0['video_id']}' has {len(leak_audit['raw_t_violations'])} frame pair(s) "
                    f"within {v0['gap_s']:.2f}s (< {min_split_gap_s:.1f}s) across splits"
                )

            for match_id, sp_map in leak_audit["matches_by_split"].items():
                sps = set(sp_map.keys())
                if "test" in sps and (sps & {"train", "val"}):
                    msg = f"Match '{match_id}' appears in both test and train/val splits: {sorted(sps)}"
                    if strict_match_isolation:
                        errors.append(f"Split leakage: {msg}")
                    else:
                        warnings.append(msg)
                elif len(sps) > 1 and sum(len(vs) for vs in sp_map.values()) > 1:
                    all_vids = sorted({v for vs in sp_map.values() for v in vs})
                    if len(all_vids) > 1:
                        warnings.append(f"Multi-source match '{match_id}' split across {sorted(sps)} via {all_vids}")

    # Draw audit sample images if requested
    if audit_dir and preview_candidates:
        audit_dir.mkdir(parents=True, exist_ok=True)
        step = max(1, len(preview_candidates) // 10)
        for img_path, lbl_path, split in preview_candidates[::step][:10]:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, bw, bh = (float(x) for x in parts[1:])
                x1, y1 = int((cx - bw / 2.0) * w), int((cy - bh / 2.0) * h)
                x2, y2 = int((cx + bw / 2.0) * w), int((cy + bh / 2.0) * h)
                color = (255, 225, 24) if cls_id == 0 else (74, 213, 255)
                label = "player" if cls_id == 0 else "foot"
                cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
                cv2.putText(bgr, label, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.imwrite(str(audit_dir / f"{split}_{img_path.name}"), bgr)

    return LabelAuditReport(
        total_images=total_images,
        labeled_images=labeled_images,
        empty_label_files=empty_label_files,
        missing_labels=tuple(missing_labels),
        errors=tuple(errors),
        warnings=tuple(warnings),
        class_counts=class_counts,
    )
