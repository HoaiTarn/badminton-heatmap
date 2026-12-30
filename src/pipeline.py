"""Two-pass pipeline orchestration: Pass 1 analyze -> tracks.csv; Pass 2 summarize & render."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Optional

from .calibration import load_homography_json
from .config import ProjectConfig
from .contact import CourtContactEstimator
from .detector import YoloFootPlayerDetector
from .heatmap import CourtHeatAccumulator, render_heatmap_png
from .near_court import SinglesNearCourtSelector
from .renderer import SurveillanceVideoRenderer
from .scenes import BadmintonSceneGate
from .storage import load_tracks_csv, save_tracks_csv
from .trajectory import SinglesTrajectoryFilter, compute_track_kinematics
from .types import ColorScale, Frame, Sample, SampleStatus, SceneState, TrackPoint
from .video import PyAVFrameSource, _court_view_score, read_single_frame
from .zones import CourtZoneCounter, save_zones_csv


def _resolve_scene_reference_frame(
    video_path: Path,
    start_s: float,
    duration_s: float,
    explicit_ref_s: Optional[float],
    landmarks_path: Optional[Path] = None,
) -> Frame:
    """Choose a clean rear-court reference frame for SceneGate instead of blindly trusting start_s."""
    if explicit_ref_s is not None:
        return read_single_frame(video_path, float(explicit_ref_s))

    if landmarks_path is not None and landmarks_path.is_file():
        try:
            payload = json.loads(landmarks_path.read_text(encoding="utf-8"))
            lm_ref = payload.get("reference_time_s")
            if lm_ref is not None:
                ref_t = float(lm_ref)
                fr = read_single_frame(video_path, ref_t)
                if _court_view_score(fr.image_bgr) >= 0.65:
                    return fr
        except (OSError, ValueError, TypeError):
            pass

    first = read_single_frame(video_path, start_s)
    best_frame = first
    best_score = _court_view_score(first.image_bgr)
    if best_score >= 0.72:
        return first

    scan_dur = min(45.0, max(1.0, duration_s))
    src = PyAVFrameSource(max_frame_age_s=0.35)
    for fr in src.samples(video_path, start_s, scan_dur, 1):
        if fr is None:
            continue
        sc = _court_view_score(fr.image_bgr)
        if sc > best_score:
            best_score = sc
            best_frame = fr
        if best_score >= 0.85:
            break
    return best_frame


def run_analysis(
    cfg: ProjectConfig,
    preview_seconds: Optional[float] = None,
    output_dir: Optional[Path] = None,
) -> Path:
    """Pass 1: Detect, associate, project, filter, and persist audited tracks.csv."""
    inp = cfg.raw["input"]
    mdl = cfg.raw["model"]
    det_cfg = cfg.raw["detect"]
    crt = cfg.raw["court"]
    trk_cfg = cfg.raw["tracking"]
    scn_cfg = cfg.raw["scene"]

    video_path = cfg.resolve(inp["video"])
    start_s = float(inp["start_s"])
    duration_s = float(preview_seconds) if preview_seconds is not None else float(inp["duration_s"])
    hz = int(inp["sample_hz"])
    dt_s = 1.0 / float(hz)

    homography = load_homography_json(cfg.resolve(cfg.raw["calibration"]["output"]))
    landmarks_path = cfg.resolve(cfg.raw["calibration"]["landmarks"])
    explicit_ref = scn_cfg.get("reference_time_s")
    ref_frame = _resolve_scene_reference_frame(
        video_path=video_path,
        start_s=start_s,
        duration_s=duration_s,
        explicit_ref_s=float(explicit_ref) if explicit_ref is not None else None,
        landmarks_path=landmarks_path,
    )

    detector = YoloFootPlayerDetector(
        weights_path=cfg.resolve(mdl["weights"]),
        imgsz=int(mdl["imgsz"]),
        conf=float(det_cfg["conf"]),
        iou=float(det_cfg["iou"]),
        max_det=int(det_cfg["max_det"]),
        device=mdl["device"],
    )
    selector = SinglesNearCourtSelector(
        player_conf=float(det_cfg["player_conf"]),
        foot_conf=float(det_cfg["foot_conf"]),
        player_low_conf=float(det_cfg.get("player_low_conf", 0.25)),
        foot_low_conf=float(det_cfg.get("foot_low_conf", 0.15)),
        court_width_m=float(crt["width_m"]),
        court_length_m=float(crt["length_m"]),
        margin_side_back_m=float(trk_cfg["margin_side_back_m"]),
        margin_net_m=float(trk_cfg["margin_net_m"]),
        foot_bottom_fraction=float(trk_cfg["foot_bottom_fraction"]),
        expand_x_fraction=float(trk_cfg["expand_x_fraction"]),
        expand_bottom_fraction=float(trk_cfg["expand_bottom_fraction"]),
        duplicate_foot_iou=float(trk_cfg["duplicate_foot_iou"]),
        max_feet=int(trk_cfg["max_feet"]),
    )
    estimator = CourtContactEstimator(max_stance_m=float(trk_cfg["max_stance_m"]))
    scene_gate = BadmintonSceneGate(
        reference_bgr=ref_frame.image_bgr,
        homography=homography,
        intervals_csv=cfg.resolve(scn_cfg["overrides"]),
        hsv_cut_distance=float(scn_cfg["hsv_cut_distance"]),
        min_anchor_matches=int(scn_cfg["min_anchor_matches"]),
        anchor_ncc_min=float(scn_cfg["anchor_ncc_min"]),
        resume_checks=int(scn_cfg["resume_checks"]),
    )
    traj_filter = SinglesTrajectoryFilter(
        width_m=float(crt["width_m"]),
        length_m=float(crt["length_m"]),
        fallback_samples=int(trk_cfg["fallback_samples"]),
        jump_window_s=float(trk_cfg["jump_window_s"]),
        jump_rise_fraction=float(trk_cfg["jump_rise_fraction"]),
        max_speed_mps=float(trk_cfg["max_speed_mps"]),
        jitter_allowance_m=float(trk_cfg["jitter_allowance_m"]),
        reset_gap_s=float(trk_cfg["reset_gap_s"]),
        smooth_kalman=bool(trk_cfg.get("smooth_kalman", True)),
    )

    frame_source = PyAVFrameSource(max_frame_age_s=float(inp["max_frame_age_s"]))
    tracks: list[TrackPoint] = []
    prev_tp: Optional[TrackPoint] = None
    reset_gap_s = float(trk_cfg["reset_gap_s"])
    checked_resolution = False

    for k, frame in enumerate(frame_source.samples(video_path, start_s, duration_s, hz)):
        t_k = k / float(hz)
        step_dt = min(dt_s, max(0.0, duration_s - t_k))
        if frame is None:
            if prev_tp is not None and (t_k - prev_tp.t_s) > reset_gap_s + 1e-4:
                prev_tp = None
                traj_filter.reset()
            sample = Sample(
                k=k,
                t_s=t_k,
                dt_s=step_dt,
                pts_s=None,
                frame_idx=None,
                scene=SceneState(status="valid", shot_id=scene_gate._current_shot_id()),
            )
            tp = traj_filter.update(sample, step_dt)
            tracks.append(tp)
            continue

        if not checked_resolution:
            fh, fw = frame.image_bgr.shape[:2]
            if (fw, fh) != (homography.image_width_px, homography.image_height_px):
                raise ValueError(
                    f"Homography resolution ({homography.image_width_px}x{homography.image_height_px}) "
                    f"does not match video frame ({fw}x{fh}); re-run scripts.calibrate."
                )
            checked_resolution = True

        scene_state = scene_gate.classify(frame)
        if scene_state.status != "valid":
            prev_tp = None
            sample = Sample(
                k=k,
                t_s=t_k,
                dt_s=step_dt,
                pts_s=frame.pts_s,
                frame_idx=frame.idx,
                scene=scene_state,
            )
            tp = traj_filter.update(sample, step_dt)
            tracks.append(tp)
            continue

        if prev_tp is not None and (
            (t_k - prev_tp.t_s) > reset_gap_s + 1e-4 or scene_state.shot_id != prev_tp.shot_id
        ):
            prev_tp = None
            traj_filter.reset()

        boxes = detector.detect(frame)
        athlete = selector.select(boxes, homography, prev_tp)
        candidate = estimator.estimate(athlete, homography) if athlete else None
        sample_status: SampleStatus = "valid"
        sample_reason = ""
        if athlete is None and selector.last_reject_reason == "out_of_margin":
            sample_status = "out_of_margin"
            sample_reason = "outside_tracking_margin"
        sample = Sample(
            k=k,
            t_s=t_k,
            dt_s=step_dt,
            pts_s=frame.pts_s,
            frame_idx=frame.idx,
            scene=scene_state,
            athlete=athlete,
            candidate=candidate,
            status=sample_status,
            reason=sample_reason,
        )
        tp = traj_filter.update(sample, step_dt)
        tracks.append(tp)
        if tp.valid:
            prev_tp = tp

    out_root = output_dir if output_dir is not None else cfg.resolve(cfg.raw["project"]["output_dir"])
    tracks_path = out_root / "tracks.csv"
    save_tracks_csv(tracks, tracks_path)
    return tracks_path


def _sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_summarize(cfg: ProjectConfig, tracks_path: Optional[Path] = None) -> tuple[ColorScale, Path]:
    """Pass 2a: Generate heatmap.png, zones.csv, and summary.json from tracks.csv."""
    out_dir = cfg.resolve(cfg.raw["project"]["output_dir"])
    t_path = tracks_path or (out_dir / "tracks.csv")
    tracks = load_tracks_csv(t_path)

    crt = cfg.raw["court"]
    hm_cfg = cfg.raw["heatmap"]
    trk_cfg = cfg.raw["tracking"]
    duration_s = float(cfg.raw["input"]["duration_s"])
    active_speed_mps = float(hm_cfg.get("active_speed_mps", 0.55))
    reset_gap_s = float(trk_cfg.get("reset_gap_s", 0.40))

    acc = CourtHeatAccumulator(
        width_m=float(crt["width_m"]),
        length_m=float(crt["length_m"]),
        cells_per_m=int(hm_cfg["cells_per_m"]),
        sigma_m=float(hm_cfg["sigma_m"]),
        boundary=str(hm_cfg["boundary"]),
    )
    acc_active = CourtHeatAccumulator(
        width_m=float(crt["width_m"]),
        length_m=float(crt["length_m"]),
        cells_per_m=int(hm_cfg["cells_per_m"]),
        sigma_m=float(hm_cfg["sigma_m"]),
        boundary=str(hm_cfg["boundary"]),
    )
    zc = CourtZoneCounter(
        total_window_s=duration_s,
        width_m=float(crt["width_m"]),
        length_m=float(crt["length_m"]),
        short_service_m=float(crt["short_service_m"]),
        rear_from_net_m=float(crt["rear_from_net_m"]),
    )
    zc_active = CourtZoneCounter(
        total_window_s=duration_s,
        width_m=float(crt["width_m"]),
        length_m=float(crt["length_m"]),
        short_service_m=float(crt["short_service_m"]),
        rear_from_net_m=float(crt["rear_from_net_m"]),
    )

    kin = compute_track_kinematics(
        tracks,
        max_gap_s=reset_gap_s,
        active_speed_mps=active_speed_mps,
        speed_limit_mps=float(trk_cfg.get("max_speed_mps", 9.0)),
    )

    status_sec: Counter[str] = Counter()
    source_sec: Counter[str] = Counter()
    off_view_reason_sec: Counter[str] = Counter()
    active_sec = 0.0
    feet_observed_sec = 0.0
    fallback_sec = 0.0
    scene_open_sec = 0.0
    decoded_frame_count = 0

    seg_count = 0
    cur_seg_s = 0.0
    longest_seg_s = 0.0
    in_seg = False
    prev_seg_shot: Optional[str] = None

    foot_seg_count = 0
    cur_foot_seg_s = 0.0
    longest_foot_seg_s = 0.0
    in_foot_seg = False
    prev_foot_shot: Optional[str] = None

    for tp, is_active in zip(tracks, kin.active_mask):
        status_sec[tp.status] += tp.dt_s
        has_decoded_frame = tp.frame_idx is not None and tp.pts_s is not None
        if has_decoded_frame:
            decoded_frame_count += 1

        if tp.status in ("off_view", "replay", "drift"):
            cat = tp.reason.split("_", 2)
            rkey = "_".join(cat[:2]) if len(cat) >= 2 and cat[0] in ("anchor", "hsv", "resume", "missing") else (tp.reason or tp.status)
            off_view_reason_sec[rkey] += tp.dt_s
        elif has_decoded_frame and tp.status != "no_frame":
            scene_open_sec += tp.dt_s

        if tp.valid:
            source_sec[tp.source] += tp.dt_s
            if tp.source in ("two_feet", "one_foot"):
                feet_observed_sec += tp.dt_s
            elif tp.source == "player_base":
                fallback_sec += tp.dt_s

            if not in_seg or tp.shot_id != prev_seg_shot:
                if in_seg and cur_seg_s > longest_seg_s:
                    longest_seg_s = cur_seg_s
                seg_count += 1
                cur_seg_s = tp.dt_s
                in_seg = True
            else:
                cur_seg_s += tp.dt_s
            prev_seg_shot = tp.shot_id
        else:
            if in_seg and cur_seg_s > longest_seg_s:
                longest_seg_s = cur_seg_s
            in_seg = False
            cur_seg_s = 0.0

        is_foot_valid = bool(tp.valid and has_decoded_frame and tp.source in ("two_feet", "one_foot"))
        if is_foot_valid:
            if not in_foot_seg or tp.shot_id != prev_foot_shot:
                if in_foot_seg and cur_foot_seg_s > longest_foot_seg_s:
                    longest_foot_seg_s = cur_foot_seg_s
                foot_seg_count += 1
                cur_foot_seg_s = tp.dt_s
                in_foot_seg = True
            else:
                cur_foot_seg_s += tp.dt_s
            prev_foot_shot = tp.shot_id
        else:
            if in_foot_seg and cur_foot_seg_s > longest_foot_seg_s:
                longest_foot_seg_s = cur_foot_seg_s
            in_foot_seg = False
            cur_foot_seg_s = 0.0

        acc.add(tp, tp.dt_s)
        zc.add(tp, tp.dt_s)
        if is_active:
            acc_active.add(tp, tp.dt_s)
            zc_active.add(tp, tp.dt_s)
            active_sec += tp.dt_s

    if in_seg and cur_seg_s > longest_seg_s:
        longest_seg_s = cur_seg_s
    if in_foot_seg and cur_foot_seg_s > longest_foot_seg_s:
        longest_foot_seg_s = cur_foot_seg_s

    density = acc.density()
    vmax = float(density.max())
    scale = ColorScale(cmap=str(hm_cfg["cmap"]), vmin=0.0, vmax=vmax)
    z_report = zc.summary()

    hm_path = out_dir / "heatmap.png"
    render_heatmap_png(
        density=density,
        scale=scale,
        zone_report=z_report,
        output_path=hm_path,
        width_m=float(crt["width_m"]),
        length_m=float(crt["length_m"]),
        short_service_m=float(crt["short_service_m"]),
        rear_from_net_m=float(crt["rear_from_net_m"]),
        dpi=int(hm_cfg["dpi"]),
        allow_empty=True,
    )

    density_active = acc_active.density()
    vmax_active = float(density_active.max())
    scale_active = ColorScale(cmap=str(hm_cfg["cmap"]), vmin=0.0, vmax=vmax_active)
    z_active = zc_active.summary()
    hm_active_path = out_dir / "heatmap_active.png"
    render_heatmap_png(
        density=density_active,
        scale=scale_active,
        zone_report=z_active,
        output_path=hm_active_path,
        width_m=float(crt["width_m"]),
        length_m=float(crt["length_m"]),
        short_service_m=float(crt["short_service_m"]),
        rear_from_net_m=float(crt["rear_from_net_m"]),
        dpi=int(hm_cfg["dpi"]),
        title="Heatmap — Di chuyển tích cực",
        panel_header=f"Thống kê (>= {active_speed_mps:.2f} m/s)",
        allow_empty=True,
    )
    save_zones_csv(z_report, out_dir / "zones.csv")

    denom_w = max(duration_s, 1e-9)
    total_track_dt = sum(tp.dt_s for tp in tracks)
    sample_hz = int(cfg.raw["input"].get("sample_hz", 15))
    expected_samples = int(round(duration_s * sample_hz))
    dt_tol = max((1.0 / max(1, sample_hz)) * 0.5, 0.05)

    scene_cfg = cfg.raw["scene"]
    raw_same_player = scene_cfg.get("same_player_verified", False)
    if not isinstance(raw_same_player, bool):
        raise ValueError("scene.same_player_verified must strictly be a boolean (true/false)")
    ver_log = scene_cfg.get("player_verification_log")
    same_player_verified = bool(raw_same_player and ver_log and cfg.resolve(ver_log).is_file())

    continuous_window_feet = bool(
        len(tracks) == expected_samples
        and decoded_frame_count == len(tracks)
        and foot_seg_count == 1
        and fallback_sec == 0.0
        and abs(feet_observed_sec - duration_s) <= dt_tol
    )
    continuous_600s_feet = bool(duration_s >= 600.0 - 1e-6 and continuous_window_feet)
    has_observations = bool(decoded_frame_count > 0 and z_report.valid_seconds > 0.0)

    h_json_path = cfg.resolve(cfg.raw["calibration"]["output"])
    summary_payload = {
        "schema_version": "2.1",
        "clock_mode": kin.clock_mode,
        "source_video": Path(str(cfg.raw["input"]["video"])).name,
        "sample_hz": sample_hz,
        "expected_sample_count": expected_samples,
        "decoded_frame_count": decoded_frame_count,
        "total_window_s": duration_s,
        "valid_seconds": round(z_report.valid_seconds, 4),
        "coverage_pct": round(100.0 * z_report.valid_seconds / denom_w, 2),
        "feet_observed_seconds": round(feet_observed_sec, 4),
        "feet_coverage_pct": round(100.0 * feet_observed_sec / denom_w, 2),
        "fallback_seconds": round(fallback_sec, 4),
        "fallback_pct": round(100.0 * fallback_sec / denom_w, 2),
        "scene_open_seconds": round(scene_open_sec, 4),
        "valid_pct_given_scene_open": round(100.0 * z_report.valid_seconds / scene_open_sec, 2) if scene_open_sec > 0 else None,
        "valid_segment_count": seg_count,
        "longest_valid_segment_s": round(longest_seg_s, 4),
        "foot_segment_count": foot_seg_count,
        "longest_foot_segment_s": round(longest_foot_seg_s, 4),
        "off_view_reason_seconds": {k: round(v, 4) for k, v in off_view_reason_sec.items()},
        "vmax_s_per_m2": round(vmax, 4),
        "seconds_by_status": {k: round(v, 4) for k, v in status_sec.items()},
        "valid_seconds_by_source": {k: round(v, 4) for k, v in source_sec.items()},
        "artifacts_sha256": {
            "tracks_csv": _sha256_file(t_path),
            "h_json": _sha256_file(h_json_path),
            "heatmap_png": _sha256_file(hm_path),
            "heatmap_active_png": _sha256_file(hm_active_path),
        },
        "verification_flags": {
            "full_window_processed": bool(len(tracks) == expected_samples and abs(total_track_dt - duration_s) <= 0.05),
            "decoded_frames_complete": bool(len(tracks) == expected_samples and decoded_frame_count == len(tracks)),
            "has_observations": has_observations,
            "same_player_side_verified": same_player_verified,
            "continuous_window_feet_observed": continuous_window_feet,
            "continuous_600s_feet_observed": continuous_600s_feet,
        },
        "analytics": {
            "definition": "strict_adjacent_valid_pairs",
            "total_distance_m": round(kin.distance_adjacent_m, 2),
            "motion_seconds": round(kin.motion_seconds_adjacent, 4),
            "avg_speed_mps": round(kin.avg_speed_adjacent_mps, 3) if kin.avg_speed_adjacent_mps is not None else None,
            "p95_speed_mps": round(kin.p95_speed_mps, 3) if kin.p95_speed_mps is not None else None,
            "peak_speed_mps": round(kin.peak_speed_mps, 3) if kin.peak_speed_mps is not None else None,
            "peak_over_limit_count": kin.peak_over_limit_count,
            "source_switch_over_limit_count": kin.source_switch_over_limit_count,
            "active_movement_seconds": round(active_sec, 4),
            "active_speed_threshold_mps": active_speed_mps,
            "active_has_data": active_sec > 0.0,
            "active_vmax_s_per_m2": round(vmax_active, 4),
            "bridged_estimate": {
                "max_gap_s": round(reset_gap_s, 4),
                "total_distance_m": round(kin.distance_bridged_m, 2),
                "motion_seconds": round(kin.motion_seconds_bridged, 4),
                "avg_speed_mps": round(kin.avg_speed_bridged_mps, 3) if kin.avg_speed_bridged_mps is not None else None,
                "bridged_gap_count": kin.bridged_gap_count,
                "bridged_gap_seconds": round(kin.bridged_gap_seconds, 4),
                "bridged_extra_distance_m": round(kin.bridged_extra_distance_m, 2),
            },
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return scale, summary_path


def run_render(cfg: ProjectConfig, tracks_path: Optional[Path] = None) -> Path:
    """Pass 2b: Render surveillance demo.mp4 synchronized with final ColorScale."""
    out_dir = cfg.resolve(cfg.raw["project"]["output_dir"])
    t_path = tracks_path or (out_dir / "tracks.csv")
    tracks = load_tracks_csv(t_path)
    scale, summary_path = run_summarize(cfg, t_path)

    inp = cfg.raw["input"]
    hm_cfg = cfg.raw["heatmap"]
    trk_cfg = cfg.raw["tracking"]
    rnd = cfg.raw["render"]
    h_json_path = cfg.resolve(cfg.raw["calibration"]["output"])
    homography = load_homography_json(h_json_path)

    renderer = SurveillanceVideoRenderer(
        homography=homography,
        start_s=float(inp["start_s"]),
        duration_s=float(inp["duration_s"]),
        size_px=(int(rnd["size_px"][0]), int(rnd["size_px"][1])),
        fps=int(rnd["fps"]),
        speed=float(rnd["speed"]),
        crf=int(rnd["crf"]),
        cells_per_m=int(hm_cfg["cells_per_m"]),
        sigma_m=float(hm_cfg["sigma_m"]),
        boundary=str(hm_cfg["boundary"]),
        minimap_width_px=int(rnd["minimap_width_px"]),
        margin_px=int(rnd["margin_px"]),
        player_square_scale=float(rnd["player_square_scale"]),
        line_width_px=int(rnd["line_width_px"]),
        player_color=str(rnd["player_color"]),
        foot_color=str(rnd["foot_color"]),
        contact_color=str(rnd["contact_color"]),
        representative_color=str(rnd["representative_color"]),
        max_gap_s=float(trk_cfg.get("reset_gap_s", 0.40)),
        active_speed_mps=float(hm_cfg.get("active_speed_mps", 0.55)),
    )
    out_mp4 = cfg.resolve(rnd["output"])
    renderer.render(cfg.resolve(inp["video"]), tracks, scale, out_mp4)

    receipt = {
        "schema_version": "2.1",
        "source_video": Path(str(inp["video"])).name,
        "duration_s": float(inp["duration_s"]),
        "fps": int(rnd["fps"]),
        "speed": float(rnd["speed"]),
        "size_px": [int(rnd["size_px"][0]), int(rnd["size_px"][1])],
        "expected_demo_duration_s": round(float(inp["duration_s"]) / float(rnd["speed"]), 4),
        "out_frames": renderer.last_out_frames,
        "rendered_valid_frames": renderer.last_valid_frames,
        "pts_mismatches": renderer.last_pts_mismatches,
        "artifacts_sha256": {
            "tracks_csv": _sha256_file(t_path),
            "h_json": _sha256_file(h_json_path),
            "summary_json": _sha256_file(summary_path),
            "heatmap_png": _sha256_file(out_dir / "heatmap.png"),
            "heatmap_active_png": _sha256_file(out_dir / "heatmap_active.png"),
            "demo_mp4": _sha256_file(out_mp4),
        },
    }
    (out_dir / "render_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return out_mp4
