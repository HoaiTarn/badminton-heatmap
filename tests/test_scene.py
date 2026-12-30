"""Tests for scene-cut, override replay, and resume streak logic."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.calibration import CourtCalibrator
from src.scenes import BadmintonSceneGate
from src.types import Frame, Homography, Landmark


def _make_homog() -> Homography:
    pts = [
        Landmark("a", 0.0, 0.0, 200.0, 100.0),
        Landmark("b", 5.18, 0.0, 600.0, 100.0),
        Landmark("c", 5.18, 6.70, 700.0, 500.0),
        Landmark("d", 0.0, 6.70, 100.0, 500.0),
    ]
    return CourtCalibrator(800, 600).fit(pts)


def test_scene_gate_override_cut_and_resume(tmp_path: Path) -> None:
    ref = np.full((600, 800, 3), 80, dtype=np.uint8)
    # Add distinct textured corners at the 4 anchors so template match is non-zero
    for cx, cy in ((276, 218), (524, 218), (700, 500), (100, 500)):
        ref[cy - 20 : cy + 20, cx - 20 : cx + 20] = 240

    intervals = tmp_path / "intervals.csv"
    intervals.write_text("start_s,end_s,reason,shot_id\n1.0,2.0,replay,main\n", encoding="utf-8")

    gate = BadmintonSceneGate(
        reference_bgr=ref,
        homography=_make_homog(),
        intervals_csv=intervals,
        hsv_cut_distance=0.45,
        min_anchor_matches=2,
        anchor_ncc_min=0.70,
        resume_checks=2,
    )

    st0 = gate.classify(Frame(0, 0.5, 0.5, ref.copy()))
    assert st0.status == "valid"

    st_rep = gate.classify(Frame(1, 1.5, 1.5, ref.copy()))
    assert st_rep.status == "replay"

    # First valid frame after replay waits for resume_checks=2 consecutive matches
    st_wait = gate.classify(Frame(2, 2.2, 2.2, ref.copy()))
    assert st_wait.status == "off_view"
    assert st_wait.reason == "resume_wait"

    st_ok = gate.classify(Frame(3, 2.4, 2.4, ref.copy()))
    assert st_ok.status == "valid"


def test_color_agnostic_court_view_score() -> None:
    import cv2
    from src.video import _court_view_score

    # Red court mat with white lines (Hangzhou style)
    red_court = np.full((360, 640, 3), (45, 50, 165), dtype=np.uint8)
    for y in (160, 230, 310):
        cv2.line(red_court, (120, y), (520, y), (245, 245, 245), 3)
    for x in (140, 320, 500):
        cv2.line(red_court, (x, 150), (x, 320), (245, 245, 245), 3)
    assert _court_view_score(red_court) >= 0.65

    # Blank uniform frame without court lines must score low
    blank = np.full((360, 640, 3), (120, 120, 120), dtype=np.uint8)
    assert _court_view_score(blank) < 0.35


def test_p11_insufficient_anchors_and_shot_id_increment(tmp_path: Path) -> None:
    ref = np.full((600, 800, 3), 80, dtype=np.uint8)
    # Build homography whose anchor points sit near/outside frame bounds so < min_anchor_matches are usable
    pts_oob = [
        Landmark("a", 0.0, 0.0, 5.0, 5.0),
        Landmark("b", 5.18, 0.0, 795.0, 5.0),
        Landmark("c", 5.18, 6.70, 795.0, 595.0),
        Landmark("d", 0.0, 6.70, 5.0, 595.0),
    ]
    h_oob = CourtCalibrator(800, 600).fit(pts_oob)
    gate_bad = BadmintonSceneGate(reference_bgr=ref, homography=h_oob, min_anchor_matches=3)
    assert gate_bad.insufficient_anchors
    st_bad = gate_bad.classify(Frame(0, 0.0, 0.0, ref.copy()))
    assert st_bad.status == "off_view" and st_bad.reason == "insufficient_anchors"

    # Valid gate increments shot_id across a cut and prevents same shot_id before/after cut
    for cx, cy in ((276, 218), (524, 218), (700, 500), (100, 500)):
        ref[cy - 20 : cy + 20, cx - 20 : cx + 20] = 240
    gate = BadmintonSceneGate(
        reference_bgr=ref, homography=_make_homog(), min_anchor_matches=2, anchor_ncc_min=0.70, resume_checks=2
    )
    st1 = gate.classify(Frame(0, 0.0, 0.0, ref.copy()))
    assert st1.status == "valid"
    blank = np.full((600, 800, 3), 20, dtype=np.uint8)
    st_cut = gate.classify(Frame(1, 0.1, 0.1, blank))
    assert st_cut.status == "off_view"
    gate.classify(Frame(2, 0.2, 0.2, ref.copy()))
    st2 = gate.classify(Frame(3, 0.3, 0.3, ref.copy()))
    assert st2.status == "valid" and st2.shot_id != st1.shot_id


def test_p1c_cross_dissolve_keeps_resume_wait() -> None:
    import cv2

    ref = np.full((600, 800, 3), 80, dtype=np.uint8)
    for cx, cy in ((276, 218), (524, 218), (700, 500), (100, 500)):
        ref[cy - 20 : cy + 20, cx - 20 : cx + 20] = 240
    # Add colorful overlay so HSV distance tracks blending smoothly
    alt = np.full((600, 800, 3), (20, 40, 210), dtype=np.uint8)

    gate = BadmintonSceneGate(
        reference_bgr=ref, homography=_make_homog(), min_anchor_matches=2, anchor_ncc_min=0.70, resume_checks=2
    )
    assert gate.classify(Frame(0, 0.0, 0.0, ref.copy())).status == "valid"
    assert gate.classify(Frame(1, 0.1, 0.1, alt.copy())).status == "off_view"

    # Simulated slow dissolve blending back from alt -> ref: changing HSV > 0.045 keeps off_view/resume_wait
    fade1 = cv2.addWeighted(ref, 0.70, alt, 0.30, 0.0)
    fade2 = cv2.addWeighted(ref, 0.85, alt, 0.15, 0.0)
    fade3 = cv2.addWeighted(ref, 0.92, alt, 0.08, 0.0)
    assert gate.classify(Frame(2, 0.2, 0.2, fade1)).status == "off_view"
    assert gate.classify(Frame(3, 0.3, 0.3, fade2)).status == "off_view"
    assert gate.classify(Frame(4, 0.4, 0.4, fade3)).status == "off_view"

    # First clean settled frame still differs in HSV from fade3 -> starts settled streak on consecutive clean frames
    assert gate.classify(Frame(5, 0.5, 0.5, ref.copy())).status == "off_view"
    assert gate.classify(Frame(6, 0.6, 0.6, ref.copy())).status == "off_view"
    assert gate.classify(Frame(7, 0.7, 0.7, ref.copy())).status == "valid"
