"""Tests for foot-to-court contact fusion and fallback limits."""

from __future__ import annotations

import pytest

from src.calibration import CourtCalibrator, warp_points
from src.contact import CourtContactEstimator
from src.near_court import SinglesNearCourtSelector
from src.trajectory import SinglesTrajectoryFilter
from src.types import Athlete, Detection, Landmark, Sample, SceneState, TrackPoint


def _identity_homography():
    pts = [
        Landmark("a", 0.0, 0.0, 0.0, 0.0),
        Landmark("b", 5.18, 0.0, 518.0, 0.0),
        Landmark("c", 5.18, 6.70, 518.0, 670.0),
        Landmark("d", 0.0, 6.70, 0.0, 670.0),
    ]
    return CourtCalibrator(1920, 1080).fit(pts)


def test_two_feet_midpoint_and_fallback_limit() -> None:
    h = _identity_homography()
    est = CourtContactEstimator()
    p = Detection(cls=0, conf=0.9, xyxy_px=(100.0, 100.0, 300.0, 400.0))
    f1 = Detection(cls=1, conf=0.8, xyxy_px=(90.0, 180.0, 110.0, 200.0))   # bottom (100, 200) -> (1.0, 2.0)m
    f2 = Detection(cls=1, conf=0.8, xyxy_px=(290.0, 380.0, 310.0, 400.0))  # bottom (300, 400) -> (3.0, 4.0)m

    # Distance between (1,2) and (3,4) is sqrt(8) = 2.828m > 2.20m -> falls back to 1 foot;
    # test within 2.20m: (1,2) and (2,3) -> dist = 1.414m -> midpoint (1.5, 2.5)
    f2_close = Detection(cls=1, conf=0.8, xyxy_px=(190.0, 280.0, 210.0, 300.0))
    cand = est.estimate(Athlete(player=p, feet=(f1, f2_close)), h)
    assert cand.source == "two_feet"
    assert cand.x_raw_m == pytest.approx(1.5)
    assert cand.y_raw_m == pytest.approx(2.5)

    # 3 consecutive player_base fallback samples -> first 2 valid, 3rd rejected as no_contact
    tf = SinglesTrajectoryFilter(fallback_samples=2)
    base_cand = est.estimate(Athlete(player=p, feet=()), h)
    assert base_cand.source == "player_base"
    results = []
    for k in range(3):
        s = Sample(k=k, t_s=k * 0.1, dt_s=0.1, pts_s=k * 0.1, frame_idx=k, scene=SceneState("valid"), athlete=Athlete(player=p), candidate=base_cand)
        results.append(tf.update(s, 0.1))
    assert [r.valid for r in results] == [True, True, False]
    assert results[2].status == "no_contact"


def test_two_stage_confidence_player_and_foot_recovery() -> None:
    h = _identity_homography()
    sel = SinglesNearCourtSelector(player_conf=0.45, foot_conf=0.25, player_low_conf=0.25, foot_low_conf=0.15)

    # Low-conf player (0.30) must be rejected when no valid previous track exists
    low_p = Detection(cls=0, conf=0.30, xyxy_px=(200.0, 100.0, 300.0, 350.0))
    assert sel.select([low_p], h, previous=None) is None

    # With valid previous track nearby, Stage-2 player (0.30) + Stage-2 foot (0.18) in tight shoe ROI recover cleanly
    prev_tp = TrackPoint(
        k=0,
        t_s=0.0,
        dt_s=0.066,
        pts_s=0.0,
        frame_idx=0,
        shot_id="main",
        player_xyxy=(202.0, 102.0, 302.0, 352.0),
        feet_xyxy=(),
        contacts_uv=(),
        source="two_feet",
        x_raw_m=2.5,
        y_raw_m=3.5,
        x_m=2.5,
        y_m=3.5,
        status="valid",
        reason="ok",
        valid=True,
    )
    high_foot = Detection(cls=1, conf=0.35, xyxy_px=(215.0, 330.0, 235.0, 350.0))
    low_shoe = Detection(cls=1, conf=0.18, xyxy_px=(265.0, 330.0, 285.0, 350.0))
    low_knee_noise = Detection(cls=1, conf=0.20, xyxy_px=(250.0, 240.0, 270.0, 260.0))
    ath = sel.select([low_p, high_foot, low_shoe, low_knee_noise], h, previous=prev_tp)
    assert ath is not None
    assert ath.player.conf == pytest.approx(0.30)
    assert len(ath.feet) == 2
    assert {round(f.conf, 2) for f in ath.feet} == {0.35, 0.18}
