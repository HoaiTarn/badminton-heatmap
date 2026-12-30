"""Tests for planar court homography calibration and independent reprojection check."""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration import CourtCalibrator, auto_calibrate_court, warp_points
from src.types import Landmark


def _synthetic_perspective_matrix() -> np.ndarray:
    # Realistic camera trapezoid projecting [0..5.18] x [-6.70..6.70] into 1920x1080
    import cv2

    src_m = np.array([[0.0, 1.98], [5.18, 1.98], [5.18, 6.70], [0.0, 6.70]], dtype=np.float32)
    dst_px = np.array([[590.0, 742.0], [1330.0, 742.0], [1400.0, 982.0], [520.0, 982.0]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src_m, dst_px).astype(np.float64)


def test_fit_and_independent_check_roundtrip() -> None:
    h_true = _synthetic_perspective_matrix()
    fit_coords = [
        ("short_l", 0.0, 1.98),
        ("short_r", 5.18, 1.98),
        ("back_r", 5.18, 6.70),
        ("back_l", 0.0, 6.70),
        ("far_l", 0.0, -1.98),
        ("far_r", 5.18, -1.98),
    ]
    chk_coords = [
        ("short_c", 2.59, 1.98),
        ("back_c", 2.59, 6.70),
    ]

    fit_uv = warp_points([(x, y) for _, x, y in fit_coords], h_true)
    chk_uv = warp_points([(x, y) for _, x, y in chk_coords], h_true)

    fit_lms = [Landmark(id=i, x_m=x, y_m=y, u_px=float(u), v_px=float(v), split="fit") for (i, x, y), (u, v) in zip(fit_coords, fit_uv)]
    chk_lms = [Landmark(id=i, x_m=x, y_m=y, u_px=float(u), v_px=float(v), split="check") for (i, x, y), (u, v) in zip(chk_coords, chk_uv)]

    cal = CourtCalibrator(1920, 1080)
    h = cal.fit(fit_lms)
    rep = cal.check(h, chk_lms)
    assert rep.rmse_px < 1e-3
    assert rep.rmse_m < 1e-5

    # Perturbing one check landmark by 15 px must increase error
    bad_chk = [chk_lms[0], Landmark(id="back_c", x_m=2.59, y_m=6.70, u_px=chk_lms[1].u_px + 15.0, v_px=chk_lms[1].v_px, split="check")]
    bad_rep = cal.check(h, bad_chk)
    assert bad_rep.rmse_px > 5.0
    assert bad_rep.rmse_m > rep.rmse_m


def test_reject_swapped_corners_and_collinear_points() -> None:
    cal = CourtCalibrator(1920, 1080)
    swapped = [
        Landmark("a", 0.0, 1.98, 1360.0, 560.0),  # swapped left/right
        Landmark("b", 5.18, 1.98, 560.0, 560.0),
        Landmark("c", 5.18, 6.70, 280.0, 980.0),
        Landmark("d", 0.0, 6.70, 1640.0, 980.0),
    ]
    with pytest.raises(ValueError, match="orientation"):
        cal.fit(swapped)

    collinear = [
        Landmark("a", 0.0, 0.0, 100.0, 100.0),
        Landmark("b", 2.0, 0.0, 200.0, 100.0),
        Landmark("c", 4.0, 0.0, 300.0, 100.0),
        Landmark("d", 0.0, 5.0, 100.0, 500.0),
    ]
    with pytest.raises(ValueError, match="collinear"):
        cal.fit(collinear)


def test_auto_calibrate_court_synthetic_bwf_court() -> None:
    import cv2

    h_true = _synthetic_perspective_matrix()
    canvas = np.full((1080, 1920, 3), (45, 50, 165), dtype=np.uint8)  # red court surround
    mat_poly = warp_points([(-0.46, -6.70), (5.64, -6.70), (5.64, 6.70), (-0.46, 6.70)], h_true).astype(np.int32)
    cv2.fillPoly(canvas, [mat_poly], (75, 130, 55))

    lines_m = [
        ((-0.46, -6.70), (-0.46, 6.70)),
        ((0.0, -6.70), (0.0, 6.70)),
        ((2.59, 1.98), (2.59, 6.70)),
        ((2.59, -6.70), (2.59, -1.98)),
        ((5.18, -6.70), (5.18, 6.70)),
        ((5.64, -6.70), (5.64, 6.70)),
        ((-0.46, -6.70), (5.64, -6.70)),
        ((-0.46, -5.94), (5.64, -5.94)),
        ((-0.46, -1.98), (5.64, -1.98)),
        ((-0.46, 1.98), (5.64, 1.98)),
        ((-0.46, 5.94), (5.64, 5.94)),
        ((-0.46, 6.70), (5.64, 6.70)),
    ]
    for p1, p2 in lines_m:
        uv = warp_points([p1, p2], h_true).astype(np.int32)
        cv2.line(canvas, tuple(uv[0]), tuple(uv[1]), (245, 245, 245), 4, cv2.LINE_AA)

    res = auto_calibrate_court(canvas)
    assert res.template_score >= 0.80
    assert res.fit_report.rmse_px <= 5.0
    assert res.check_report.rmse_px <= 5.0
    for lm in (*res.fit_points, *res.check_points):
        gt_u, gt_v = warp_points([(lm.x_m, lm.y_m)], h_true)[0]
        assert np.hypot(lm.u_px - gt_u, lm.v_px - gt_v) < 5.0


def test_p12_reject_projected_checks_and_missing_center_line() -> None:
    import cv2

    h_true = _synthetic_perspective_matrix()
    cal = CourtCalibrator(1920, 1080)
    fit_pts = [
        Landmark("a", 0.0, 1.98, 590.0, 742.0, "fit", "observed"),
        Landmark("b", 5.18, 1.98, 1330.0, 742.0, "fit", "observed"),
        Landmark("c", 5.18, 6.70, 1400.0, 982.0, "fit", "observed"),
        Landmark("d", 0.0, 6.70, 520.0, 982.0, "fit", "observed"),
    ]
    hom = cal.fit(fit_pts)
    proj_chk = [Landmark("chk_short_center", 2.59, 1.98, 960.0, 742.0, "check", "projected")]
    with pytest.raises(ValueError, match="projected"):
        cal.check(hom, proj_chk, require_observed=True)

    # Synthetic court missing the near center line -> must refuse H-projected check points
    canvas = np.full((1080, 1920, 3), (45, 50, 165), dtype=np.uint8)
    mat_poly = warp_points([(-0.46, -6.70), (5.64, -6.70), (5.64, 6.70), (-0.46, 6.70)], h_true).astype(np.int32)
    cv2.fillPoly(canvas, [mat_poly], (75, 130, 55))
    lines_no_ctr = [
        ((-0.46, -6.70), (-0.46, 6.70)),
        ((0.0, -6.70), (0.0, 6.70)),
        ((2.59, -6.70), (2.59, -1.98)),
        ((5.18, -6.70), (5.18, 6.70)),
        ((5.64, -6.70), (5.64, 6.70)),
        ((-0.46, -6.70), (5.64, -6.70)),
        ((-0.46, -5.94), (5.64, -5.94)),
        ((-0.46, -1.98), (5.64, -1.98)),
        ((-0.46, 1.98), (5.64, 1.98)),
        ((-0.46, 5.94), (5.64, 5.94)),
        ((-0.46, 6.70), (5.64, 6.70)),
    ]
    for p1, p2 in lines_no_ctr:
        uv = warp_points([p1, p2], h_true).astype(np.int32)
        cv2.line(canvas, tuple(uv[0]), tuple(uv[1]), (245, 245, 245), 4, cv2.LINE_AA)
    with pytest.raises(ValueError, match="observed center-line|could not match BWF court"):
        auto_calibrate_court(canvas)


def test_p1a_strict_min_inliers_duplicate_check_and_unknown_origin(tmp_path: Path) -> None:
    import json
    from pathlib import Path as _P

    cal5 = CourtCalibrator(1920, 1080, min_inliers=5)
    four = [
        Landmark("a", 0.0, 1.98, 590.0, 742.0),
        Landmark("b", 5.18, 1.98, 1330.0, 742.0),
        Landmark("c", 5.18, 6.70, 1400.0, 982.0),
        Landmark("d", 0.0, 6.70, 520.0, 982.0),
    ]
    with pytest.raises(ValueError, match="min_inliers=5"):
        cal5.fit(four)

    cal4 = CourtCalibrator(1920, 1080, min_inliers=4)
    hom = cal4.fit(four)
    dup_chk = [
        Landmark("chk0", 0.0, 1.98, 590.0, 742.0, "check", "observed"),
        Landmark("chk1", 5.18, 1.98, 1330.0, 742.0, "check", "observed"),
    ]
    with pytest.raises(ValueError, match="duplicates fit landmark"):
        cal4.check(hom, dup_chk, require_observed=True, fit_points=four)

    bad_json = tmp_path / "bad_points.json"
    bad_json.write_text(
        json.dumps(
            {
                "method": "auto",
                "landmarks": [{"id": "c0", "x_m": 2.59, "y_m": 1.98, "u_px": 960, "v_px": 742, "split": "check", "origin": "unknown"}],
            }
        ),
        encoding="utf-8",
    )
    _, chk = __import__("src.calibration", fromlist=["load_landmarks_json"]).load_landmarks_json(_P(bad_json))
    with pytest.raises(ValueError, match="Observed/manual check landmarks required"):
        cal4.check(hom, chk, require_observed=True)
