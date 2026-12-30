"""PTS-accurate video reading, full-match window scanning, and segment cutting via PyAV."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional

import av
import cv2
import numpy as np

from .types import BgrImage, Frame


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Probed video stream properties."""

    path: Path
    width: int
    height: int
    fps: float
    duration_s: float
    codec: str


@dataclass(frozen=True, slots=True)
class WindowScore:
    """Suitability summary for a candidate 10-minute match window."""

    start_s: float
    end_s: float
    court_visibility_ratio: float
    cut_count: int
    mean_hsv_stability: float
    score: float


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def probe_video(video_path: Path) -> VideoMetadata:
    """Inspect video resolution, nominal FPS, duration, and codec."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 30.0
        if stream.duration is not None and stream.time_base is not None:
            duration_s = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration_s = float(container.duration / av.time_base)
        else:
            duration_s = 0.0
        return VideoMetadata(
            path=video_path,
            width=int(stream.width),
            height=int(stream.height),
            fps=fps,
            duration_s=duration_s,
            codec=str(stream.codec_context.name),
        )


def read_single_frame(video_path: Path, time_s: float) -> Frame:
    """Decode the first frame at or just after time_s using PTS."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        if time_s > 0:
            seek_pts = int(max(0.0, time_s - 2.0) / time_base)
            container.seek(seek_pts, stream=stream, any_frame=False, backward=True)
        for idx, frame in enumerate(container.decode(video=0)):
            if frame.pts is None:
                continue
            pts_s = float(frame.pts * time_base)
            if pts_s >= time_s - 1e-3:
                return Frame(
                    idx=idx,
                    pts_s=pts_s,
                    t_s=0.0,
                    image_bgr=frame.to_ndarray(format="bgr24"),
                )
    raise RuntimeError(f"Could not decode frame at time_s={time_s} from {video_path}")


class PyAVFrameSource:
    """Sequential PTS-aligned video sampler."""

    def __init__(self, max_frame_age_s: float = 0.06) -> None:
        self.max_frame_age_s = max_frame_age_s

    def samples(
        self, video: Path, start_s: float, duration_s: float, hz: int
    ) -> Iterator[Optional[Frame]]:
        if not video.is_file():
            raise FileNotFoundError(f"Video not found: {video}")
        total_samples = int(round(duration_s * hz))
        if total_samples <= 0:
            return

        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            time_base = float(stream.time_base)
            if start_s > 0:
                seek_pts = int(max(0.0, start_s - 2.0) / time_base)
                container.seek(seek_pts, stream=stream, any_frame=False, backward=True)

            decoded_iter = container.decode(video=0)
            prev_frame: Optional[tuple[int, float, av.VideoFrame, Optional[BgrImage]]] = None
            next_frame: Optional[tuple[int, float, av.VideoFrame, Optional[BgrImage]]] = None
            frame_counter = 0

            def pull_next() -> Optional[tuple[int, float, av.VideoFrame, Optional[BgrImage]]]:
                nonlocal frame_counter
                for av_frame in decoded_iter:
                    if av_frame.pts is None:
                        continue
                    pts_s = float(av_frame.pts * time_base)
                    out = (frame_counter, pts_s, av_frame, None)
                    frame_counter += 1
                    return out
                return None

            next_frame = pull_next()

            for k in range(total_samples):
                t_rel = k / float(hz)
                t_target = start_s + t_rel

                while next_frame is not None and next_frame[1] <= t_target + 1e-6:
                    prev_frame = next_frame
                    next_frame = pull_next()

                if prev_frame is None:
                    yield None
                    continue

                f_idx, f_pts, av_fr, cached_bgr = prev_frame
                if t_target - f_pts > self.max_frame_age_s:
                    yield None
                    continue

                if cached_bgr is None:
                    cached_bgr = av_fr.to_ndarray(format="bgr24")
                    prev_frame = (f_idx, f_pts, av_fr, cached_bgr)

                yield Frame(idx=f_idx, pts_s=f_pts, t_s=t_rel, image_bgr=cached_bgr)


def sample_sparse_frames(
    video_path: Path,
    start_s: float,
    duration_s: float,
    step_s: float = 2.0,
) -> Iterator[Frame]:
    """Seek-based sparse frame sampler for fast multi-video scanning (avoids decoding every frame)."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if step_s <= 0.0 or duration_s <= 0.0:
        return
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = float(stream.time_base)
        end_s = start_s + duration_s
        t_target = float(start_s)
        idx = 0
        while t_target < end_s - 1e-3:
            seek_pts = int(max(0.0, t_target) / time_base)
            container.seek(seek_pts, stream=stream, any_frame=False, backward=True)
            for frame in container.decode(video=0):
                if frame.pts is None:
                    continue
                pts_s = float(frame.pts * time_base)
                if pts_s >= t_target - 0.15:
                    yield Frame(
                        idx=idx,
                        pts_s=pts_s,
                        t_s=pts_s - start_s,
                        image_bgr=frame.to_ndarray(format="bgr24"),
                    )
                    idx += 1
                    break
            t_target += step_s


def _hsv_histogram(bgr: BgrImage) -> np.ndarray:
    """Compute normalized 2D HS histogram ignoring top scoreboard strip."""
    h, w = bgr.shape[:2]
    roi = bgr[int(h * 0.12) : int(h * 0.95), int(w * 0.05) : int(w * 0.95)]
    small = cv2.resize(roi, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def _court_view_score(bgr: BgrImage) -> float:
    """Color-agnostic heuristic score in [0, 1] estimating full rear-court view."""
    small = cv2.resize(bgr, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Central-lower region where the main court mat and white lines sit
    roi_hsv = hsv[int(180 * 0.38) : int(180 * 0.94), int(320 * 0.14) : int(320 * 0.86)]
    roi_bgr = small[int(180 * 0.38) : int(180 * 0.94), int(320 * 0.14) : int(320 * 0.86)]

    # Estimate dominant mat color from the inner court patch (works for green, blue, red, purple, grey)
    core = roi_hsv[14:-14, 24:-24]
    non_white = core[~((core[..., 1] < 45) & (core[..., 2] > 165))]
    if len(non_white) < 50:
        return 0.0
    med_h = float(np.median(non_white[..., 0]))
    med_s = float(np.median(non_white[..., 1]))
    med_v = float(np.median(non_white[..., 2]))

    dh = np.abs(roi_hsv[..., 0].astype(np.float32) - med_h)
    dh = np.minimum(dh, 180.0 - dh)
    ds = np.abs(roi_hsv[..., 1].astype(np.float32) - med_s)
    dv = np.abs(roi_hsv[..., 2].astype(np.float32) - med_v)
    if med_s >= 45:
        mat_mask = (dh <= 18.0) & (ds <= 75.0) & (dv <= 85.0) & (roi_hsv[..., 2] >= 35)
    else:
        mat_mask = (roi_hsv[..., 1] <= 55) & (dv <= 55.0) & (roi_hsv[..., 2] >= 40)
    mat_ratio = float(np.mean(mat_mask))

    # White court lines via morphological top-hat (detects thin bright lines on any mat color)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    white_lines = (tophat > 22).astype(np.uint8) * 255
    h_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 1))
    v_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))
    h_lines = cv2.morphologyEx(white_lines, cv2.MORPH_OPEN, h_ker)
    v_lines = cv2.morphologyEx(white_lines, cv2.MORPH_OPEN, v_ker)
    has_h = float(np.mean(h_lines > 0))
    has_v = float(np.mean(v_lines > 0))
    hv_ratio = float(np.mean((h_lines > 0) | (v_lines > 0)))
    line_score = min(1.0, hv_ratio / 0.018)

    if has_h < 0.001 or has_v < 0.001 or hv_ratio < 0.0025:
        return 0.30 * min(1.0, mat_ratio / 0.55)
    return 0.55 * min(1.0, mat_ratio / 0.55) + 0.45 * line_score


def scan_match_windows(
    video_path: Path,
    window_s: float = 600.0,
    step_s: float = 15.0,
    scan_hz: float = 1.0,
    cut_hsv_threshold: float = 0.45,
) -> list[WindowScore]:
    """Scan a full match video and rank candidate continuous windows."""
    meta = probe_video(video_path)
    if meta.duration_s < window_s:
        raise ValueError(
            f"Video duration ({meta.duration_s:.1f}s) is shorter than required {window_s:.1f}s"
        )

    times: list[float] = []
    court_scores: list[float] = []
    hsv_dists: list[float] = []

    if scan_hz <= 1.0:
        frame_iter = sample_sparse_frames(video_path, 0.0, meta.duration_s, step_s=1.0 / max(0.2, scan_hz))
    else:
        frame_iter = PyAVFrameSource(max_frame_age_s=0.5).samples(
            video_path, 0.0, meta.duration_s, int(max(1, scan_hz))
        )
    prev_hist: Optional[np.ndarray] = None

    for k, frame in enumerate(frame_iter):
        if frame is None:
            continue
        hist = _hsv_histogram(frame.image_bgr)
        c_score = _court_view_score(frame.image_bgr)
        dist = 0.0 if prev_hist is None else float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        prev_hist = hist
        times.append(frame.pts_s)
        court_scores.append(c_score)
        hsv_dists.append(dist)

    t_arr = np.asarray(times, dtype=np.float64)
    c_arr = np.asarray(court_scores, dtype=np.float64)
    d_arr = np.asarray(hsv_dists, dtype=np.float64)

    candidates: list[WindowScore] = []
    t_start = float(t_arr[0]) if len(t_arr) else 0.0
    t_max = meta.duration_s - window_s
    cur = t_start
    while cur <= t_max + 1e-6:
        mask = (t_arr >= cur) & (t_arr < cur + window_s)
        if np.sum(mask) >= int(window_s * scan_hz * 0.8):
            c_sub = c_arr[mask]
            d_sub = d_arr[mask]
            vis_ratio = float(np.mean(c_sub >= 0.55))
            cuts = int(np.sum(d_sub > cut_hsv_threshold))
            mean_stab = float(1.0 - np.mean(np.minimum(1.0, d_sub)))
            # Reward high court visibility and few scene cuts
            total_score = vis_ratio * 100.0 - cuts * 1.5 + mean_stab * 10.0
            candidates.append(
                WindowScore(
                    start_s=round(cur, 2),
                    end_s=round(cur + window_s, 2),
                    court_visibility_ratio=round(vis_ratio, 4),
                    cut_count=cuts,
                    mean_hsv_stability=round(mean_stab, 4),
                    score=round(total_score, 3),
                )
            )
        cur += step_s

    candidates.sort(key=lambda w: w.score, reverse=True)
    return candidates


def cut_video_segment(
    src_video: Path,
    dst_video: Path,
    start_s: float,
    duration_s: float,
    crf: int = 18,
) -> Path:
    """Re-encode an exact [start_s, start_s + duration_s) MP4 segment with clean PTS."""
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    meta = probe_video(src_video)

    with av.open(str(src_video)) as in_container:
        in_stream = in_container.streams.video[0]
        time_base = float(in_stream.time_base)
        if start_s > 0:
            seek_pts = int(max(0.0, start_s - 2.0) / time_base)
            in_container.seek(seek_pts, stream=in_stream, any_frame=False, backward=True)

        with av.open(str(dst_video), mode="w") as out_container:
            fps_int = max(1, int(round(meta.fps)))
            tb = Fraction(1, fps_int)
            out_stream = out_container.add_stream("libx264", rate=fps_int)
            out_stream.width = meta.width
            out_stream.height = meta.height
            out_stream.pix_fmt = "yuv420p"
            out_stream.time_base = tb
            out_stream.options = {"crf": str(crf), "preset": "fast"}

            end_s = start_s + duration_s
            out_idx = 0
            for frame in in_container.decode(video=0):
                if frame.pts is None:
                    continue
                pts_s = float(frame.pts * time_base)
                if pts_s < start_s - 1e-3:
                    continue
                if pts_s >= end_s:
                    break
                out_frame = frame.reformat(format="yuv420p")
                out_frame.pts = out_idx
                out_frame.time_base = tb
                out_idx += 1
                for packet in out_stream.encode(out_frame):
                    out_container.mux(packet)

            for packet in out_stream.encode():
                out_container.mux(packet)

    return dst_video
