"""Regression suite covering Codex adversarial probes: P0-A flags, P0-B verify integrity, P1-B reset consistency."""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pytest
import yaml

from scripts import calibrate, verify
from src.calibration import CourtCalibrator, save_homography_json
from src.config import load_config, validate_config_dict
from src.pipeline import run_render, run_summarize
from src.trajectory import SinglesTrajectoryFilter, compute_track_kinematics
from src.types import Athlete, Candidate, Detection, Landmark, Sample, SceneState, TrackPoint


def _build_fixture_run(tmp_path: Path, sample_hz: int = 15, duration_s: float = 2.0, fps: int = 25, speed: float = 1.0):
    vid = tmp_path / "clip.mp4"
    n_vid = int(round((duration_s + 0.5) * fps))
    with av.open(str(vid), mode="w") as container:
        st = container.add_stream("libx264", rate=fps)
        st.width = 640
        st.height = 360
        st.pix_fmt = "yuv420p"
        st.time_base = Fraction(1, fps)
        for i in range(n_vid):
            bgr = np.full((360, 640, 3), 50, dtype=np.uint8)
            fr = av.VideoFrame.from_ndarray(bgr, format="bgr24").reformat(format="yuv420p")
            fr.pts = i
            for pkt in st.encode(fr):
                container.mux(pkt)
        for pkt in st.encode():
            container.mux(pkt)

    import cv2
    from src.calibration import warp_points

    h_true = cv2.getPerspectiveTransform(
        np.array([[0.0, 1.98], [5.18, 1.98], [5.18, 6.70], [0.0, 6.70]], dtype=np.float32),
        np.array([[120.0, 120.0], [520.0, 120.0], [560.0, 320.0], [80.0, 320.0]], dtype=np.float32),
    ).astype(np.float64)
    fit_coords = [("f0", 0.0, 1.98), ("f1", 5.18, 1.98), ("f2", 5.18, 6.70), ("f3", 0.0, 6.70), ("f4", 0.0, 0.0)]
    chk_coords = [("c0", 2.59, 1.98), ("c1", 2.59, 6.70)]
    f_uv = warp_points([(x, y) for _, x, y in fit_coords], h_true)
    c_uv = warp_points([(x, y) for _, x, y in chk_coords], h_true)
    fit_pts = [Landmark(i, x, y, float(u), float(v), "fit", "observed") for (i, x, y), (u, v) in zip(fit_coords, f_uv)]
    chk_pts = [Landmark(i, x, y, float(u), float(v), "check", "observed") for (i, x, y), (u, v) in zip(chk_coords, c_uv)]
    hom = CourtCalibrator(640, 360, min_inliers=5).fit(fit_pts)
    lm_path = tmp_path / "court_points.json"
    lm_path.write_text(
        json.dumps(
            {
                "image_width_px": 640,
                "image_height_px": 360,
                "method": "auto",
                "video_name": vid.name,
                "video_fps": fps,
                "video_duration_s": round(n_vid / fps, 3),
                "landmarks": [
                    {"id": p.id, "x_m": p.x_m, "y_m": p.y_m, "u_px": p.u_px, "v_px": p.v_px, "split": p.split, "origin": p.origin}
                    for p in (*fit_pts, *chk_pts)
                ],
            }
        ),
        encoding="utf-8",
    )
    h_path = tmp_path / "H.json"
    save_homography_json(hom, h_path, source_video=vid.name)

    base = copy.deepcopy(load_config(Path("configs/config.yaml")).raw)
    base["project"]["output_dir"] = str(tmp_path)
    base["input"].update(video=str(vid), start_s=0.0, duration_s=duration_s, sample_hz=sample_hz)
    base["calibration"].update(landmarks=str(lm_path), output=str(h_path))
    base["render"].update(output=str(tmp_path / "demo.mp4"), size_px=[640, 360], fps=fps, speed=speed, minimap_width_px=120)
    base["heatmap"]["dpi"] = 60
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(base), encoding="utf-8")

    # Build valid moving tracks matching exact decoded ticks
    n_rows = int(round(duration_s * sample_hz))
    pts: list[TrackPoint] = []
    for k in range(n_rows):
        t_k = k / float(sample_hz)
        x_m = 2.0 + 0.05 * (k % 10)
        y_m = 3.2 + 0.03 * (k % 10)
        pts.append(
            TrackPoint(
                k=k, t_s=t_k, dt_s=1.0 / sample_hz, pts_s=int(round(t_k * fps)) / float(fps), frame_idx=k, shot_id="shot_0001",
                player_xyxy=(280.0, 140.0, 340.0, 250.0), feet_xyxy=((295.0, 235.0, 315.0, 250.0),),
                contacts_uv=((305.0, 250.0),), source="two_feet", x_raw_m=x_m, y_raw_m=y_m, x_m=x_m, y_m=y_m,
                status="valid", reason="ok", valid=True,
            )
        )
    return cfg_path, base, pts


def test_p0a_flags_2s_fallback_no_frame_and_string_false(tmp_path: Path) -> None:
    cfg_path, raw, pts = _build_fixture_run(tmp_path, sample_hz=15, duration_s=2.0)
    from src.storage import save_tracks_csv

    # 1) 2s clip with 100% feet must NOT mark continuous_600s_feet_observed=True
    save_tracks_csv(pts, tmp_path / "tracks.csv")
    run_summarize(load_config(cfg_path))
    js = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert js["verification_flags"]["continuous_window_feet_observed"] is True
    assert js["verification_flags"]["continuous_600s_feet_observed"] is False

    # 2) 600s clip with 1 mid player_base fallback must NOT mark continuous_600s_feet_observed=True
    raw600 = copy.deepcopy(raw)
    raw600["input"]["duration_s"] = 600.0
    raw600["render"]["speed"] = 6.0
    cfg600 = tmp_path / "cfg600.yaml"
    cfg600.write_text(yaml.safe_dump(raw600), encoding="utf-8")
    pts600 = [
        replace(pts[0], k=k, t_s=k / 15.0, dt_s=1.0 / 15.0, pts_s=k / 15.0, frame_idx=k, source="player_base" if k == 4500 else "two_feet")
        for k in range(9000)
    ]
    save_tracks_csv(pts600, tmp_path / "tracks.csv")
    run_summarize(load_config(cfg600))
    js600 = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert js600["foot_segment_count"] == 2
    assert js600["verification_flags"]["continuous_600s_feet_observed"] is False

    # 3) 9,000 no_frame rows -> scene_open_seconds=0.0 and has_observations=False
    pts_nf = [
        TrackPoint(k, k / 15.0, 1.0 / 15.0, None, None, "shot_0001", None, (), (), "none", None, None, None, None, "no_frame", "missing", False)
        for k in range(9000)
    ]
    save_tracks_csv(pts_nf, tmp_path / "tracks.csv")
    run_summarize(load_config(cfg600))
    js_nf = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert js_nf["scene_open_seconds"] == 0.0
    assert js_nf["decoded_frame_count"] == 0
    assert js_nf["verification_flags"]["has_observations"] is False

    # 4) String "false" for same_player_verified must be rejected by config validation
    bad_cfg = copy.deepcopy(raw)
    bad_cfg["scene"]["same_player_verified"] = "false"
    with pytest.raises(ValueError, match="same_player_verified"):
        validate_config_dict(bad_cfg)


def test_p0b_verify_rejects_tampered_outputs(tmp_path: Path) -> None:
    from shutil import copyfile
    from src.storage import load_tracks_csv, save_tracks_csv

    cfg_path, raw, pts = _build_fixture_run(tmp_path, sample_hz=15, duration_s=2.0)
    save_tracks_csv(pts, tmp_path / "tracks.csv")
    cfg = load_config(cfg_path)
    run_render(cfg)

    # Baseline passes
    with patch.object(sys, "argv", ["verify", "--config", str(cfg_path)]):
        verify.main()

    def _expect_fail(cfg_file: Path) -> None:
        with patch.object(sys, "argv", ["verify", "--config", str(cfg_file)]):
            with pytest.raises(SystemExit) as se:
                verify.main()
            assert se.value.code != 0

    # Tamper summary distance -> FAIL
    orig_summary = (tmp_path / "summary.json").read_text(encoding="utf-8")
    js = json.loads(orig_summary)
    js["analytics"]["total_distance_m"] = 99999.0
    (tmp_path / "summary.json").write_text(json.dumps(js), encoding="utf-8")
    _expect_fail(cfg_path)
    (tmp_path / "summary.json").write_text(orig_summary, encoding="utf-8")

    # Duplicate PTS -> FAIL
    orig_csv = (tmp_path / "tracks.csv").read_bytes()
    bad_pts = [pts[0], replace(pts[1], pts_s=pts[0].pts_s), *pts[2:]]
    save_tracks_csv(bad_pts, tmp_path / "tracks.csv")
    _expect_fail(cfg_path)
    (tmp_path / "tracks.csv").write_bytes(orig_csv)

    # Copy heatmap.png -> heatmap_active.png -> FAIL
    orig_act = (tmp_path / "heatmap_active.png").read_bytes()
    copyfile(tmp_path / "heatmap.png", tmp_path / "heatmap_active.png")
    _expect_fail(cfg_path)
    (tmp_path / "heatmap_active.png").write_bytes(orig_act)

    # Missing H.json / wrong video binding / wrong fps / wrong speed -> FAIL
    raw_bad_h = copy.deepcopy(raw)
    raw_bad_h["calibration"]["output"] = str(tmp_path / "absent_H.json")
    bad_h_cfg = tmp_path / "bad_h.yaml"
    bad_h_cfg.write_text(yaml.safe_dump(raw_bad_h), encoding="utf-8")
    _expect_fail(bad_h_cfg)

    raw_fps = copy.deepcopy(raw)
    raw_fps["render"]["fps"] = 30
    bad_fps_cfg = tmp_path / "bad_fps.yaml"
    bad_fps_cfg.write_text(yaml.safe_dump(raw_fps), encoding="utf-8")
    _expect_fail(bad_fps_cfg)

    raw_spd = copy.deepcopy(raw)
    raw_spd["render"]["speed"] = 2.0
    bad_spd_cfg = tmp_path / "bad_spd.yaml"
    bad_spd_cfg.write_text(yaml.safe_dump(raw_spd), encoding="utf-8")
    _expect_fail(bad_spd_cfg)

    # Missing flags in summary -> FAIL
    js2 = json.loads(orig_summary)
    js2.pop("verification_flags")
    (tmp_path / "summary.json").write_text(json.dumps(js2), encoding="utf-8")
    _expect_fail(cfg_path)


def test_p1b_12hz_and_15hz_exact_reset_gap_consistency() -> None:
    # 1) At 15 Hz, 6-step gap (67/15 - 61/15 = 0.40000000000000036) must match reset_gap_s=0.40 consistently
    flt15 = SinglesTrajectoryFilter(reset_gap_s=0.40, smooth_kalman=True, jitter_allowance_m=1.0)
    dt15 = 1.0 / 15.0
    s_a = Sample(
        61, 61 / 15.0, dt15, 61 / 15.0, 61, SceneState(status="valid"),
        Athlete(Detection(0, 0.9, (200, 300, 260, 500)), (Detection(1, 0.8, (220, 480, 240, 500)),)),
        Candidate(((230.0, 500.0),), "one_foot", 2.5, 4.0),
    )
    assert flt15.update(s_a, dt15).valid
    s_b = Sample(
        67, 67 / 15.0, dt15, 67 / 15.0, 67, SceneState(status="valid"),
        Athlete(Detection(0, 0.9, (200, 300, 260, 500)), (Detection(1, 0.8, (220, 480, 240, 500)),)),
        Candidate(((230.0, 500.0),), "one_foot", 2.9, 4.0),
    )
    tp_b = flt15.update(s_b, dt15)
    assert tp_b.valid and tp_b.x_m != 2.9  # Kept continuous (did not spurious-reset on float epsilon!)

    # 2) At 12 Hz, 5-step gap (5/12 = 0.4167s > 0.40s) MUST reset AND NOT be bridged in kinematics!
    dt12 = 1.0 / 12.0
    pts12 = [
        TrackPoint(0, 0.0, dt12, 0.0, 0, "shot_0001", None, (), (), "one_foot", 2.0, 3.0, 2.0, 3.0, "valid", "ok", True),
        *[TrackPoint(k, k * dt12, dt12, k * dt12, k, "shot_0001", None, (), (), "none", None, None, None, None, "no_contact", "gap", False) for k in range(1, 5)],
        TrackPoint(5, 5 * dt12, dt12, 5 * dt12, 5, "shot_0001", None, (), (), "one_foot", 3.0, 3.0, 3.0, 3.0, "valid", "ok", True),
    ]
    kin12 = compute_track_kinematics(pts12, max_gap_s=0.40)
    assert kin12.bridged_gap_count == 0 and kin12.distance_bridged_m == 0.0
