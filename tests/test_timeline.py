"""Tests for timeline conservation, scene resets, and speed outlier rejection."""

from __future__ import annotations

from src.trajectory import SinglesTrajectoryFilter
from src.types import Athlete, Candidate, Detection, Sample, SceneState


def test_speed_outlier_and_scene_reset() -> None:
    tf = SinglesTrajectoryFilter(max_speed_mps=9.0, jitter_allowance_m=0.20)
    p = Detection(cls=0, conf=0.9, xyxy_px=(500.0, 300.0, 600.0, 600.0))
    f = Detection(cls=1, conf=0.9, xyxy_px=(540.0, 580.0, 560.0, 600.0))
    ath = Athlete(player=p, feet=(f,))

    s0 = Sample(0, 0.0, 0.1, 0.0, 0, SceneState("valid"), ath, Candidate(((550.0, 600.0),), "one_foot", 2.5, 3.0))
    tp0 = tf.update(s0, 0.1)
    assert tp0.valid

    # Instant 4m jump in 0.1s must be rejected as outlier
    s1 = Sample(1, 0.1, 0.1, 0.1, 1, SceneState("valid"), ath, Candidate(((550.0, 600.0),), "one_foot", 2.5, 6.5))
    tp1 = tf.update(s1, 0.1)
    assert not tp1.valid
    assert tp1.status == "outlier"

    # Scene replay resets tracker and does not count time
    s2 = Sample(2, 0.2, 0.1, 0.2, 2, SceneState("replay", "override:replay"))
    tp2 = tf.update(s2, 0.1)
    assert not tp2.valid
    assert tp2.status == "replay"


def test_airborne_requires_head_and_foot_rise() -> None:
    tf = SinglesTrajectoryFilter(jump_window_s=0.40, jump_rise_fraction=0.08)
    p0 = Detection(cls=0, conf=0.9, xyxy_px=(500.0, 300.0, 600.0, 600.0))  # h=300
    f0 = Detection(cls=1, conf=0.9, xyxy_px=(540.0, 580.0, 560.0, 600.0))
    tp0 = tf.update(Sample(0, 0.0, 0.1, 0.0, 0, SceneState("valid"), Athlete(p0, (f0,)), Candidate(((550.0, 600.0),), "one_foot", 2.5, 4.0)), 0.1)
    assert tp0.valid

    # Lunge forward: foot_y rises 30px (10%), head stays at 302 (does not jump) -> valid
    p1 = Detection(cls=0, conf=0.9, xyxy_px=(500.0, 302.0, 600.0, 570.0))
    f1 = Detection(cls=1, conf=0.9, xyxy_px=(540.0, 550.0, 560.0, 570.0))
    tp1 = tf.update(Sample(1, 0.1, 0.1, 0.1, 1, SceneState("valid"), Athlete(p1, (f1,)), Candidate(((550.0, 570.0),), "one_foot", 2.5, 3.8)), 0.1)
    assert tp1.valid

    # Real jump: both head (300 -> 260) and foot (570 -> 510) rise sharply -> airborne
    p2 = Detection(cls=0, conf=0.9, xyxy_px=(500.0, 260.0, 600.0, 510.0))
    f2 = Detection(cls=1, conf=0.9, xyxy_px=(540.0, 490.0, 560.0, 510.0))
    tp2 = tf.update(Sample(2, 0.2, 0.1, 0.2, 2, SceneState("valid"), Athlete(p2, (f2,)), Candidate(((550.0, 510.0),), "one_foot", 2.5, 3.5)), 0.1)
    assert not tp2.valid
    assert tp2.status == "airborne"


def test_kalman_smoothing_reduces_jitter_and_resets() -> None:
    import numpy as np
    from src.trajectory import SinglesTrajectoryFilter
    from src.types import Athlete, Candidate, Detection, Sample, SceneState

    flt = SinglesTrajectoryFilter(max_speed_mps=9.0, jitter_allowance_m=0.5, smooth_kalman=True)
    raw_xs: list[float] = []
    smooth_xs: list[float] = []
    dt = 1.0 / 15.0
    for k in range(12):
        xr = 2.5 + (0.12 if k % 2 == 0 else -0.12)
        raw_xs.append(xr)
        s = Sample(
            k=k,
            t_s=k * dt,
            dt_s=dt,
            pts_s=k * dt,
            frame_idx=k,
            scene=SceneState(status="valid"),
            athlete=Athlete(
                player=Detection(cls=0, conf=0.9, xyxy_px=(100, 100, 160, 260)),
                feet=(Detection(cls=1, conf=0.8, xyxy_px=(120, 240, 140, 260)),),
            ),
            candidate=Candidate(contacts_uv=((130.0, 260.0),), source="one_foot", x_raw_m=xr, y_raw_m=3.5),
        )
        tp = flt.update(s, dt)
        assert tp.valid and tp.x_m is not None
        smooth_xs.append(tp.x_m)

    assert np.std(smooth_xs[2:]) < np.std(raw_xs[2:])

    # After reset gap (>0.40s), filter re-initializes directly at raw point
    s_jump = Sample(
        k=30,
        t_s=2.5,
        dt_s=dt,
        pts_s=2.5,
        frame_idx=30,
        scene=SceneState(status="valid"),
        athlete=Athlete(
            player=Detection(cls=0, conf=0.9, xyxy_px=(100, 100, 160, 260)),
            feet=(Detection(cls=1, conf=0.8, xyxy_px=(120, 240, 140, 260)),),
        ),
        candidate=Candidate(contacts_uv=((130.0, 260.0),), source="one_foot", x_raw_m=1.1, y_raw_m=5.0),
    )
    tp_jump = flt.update(s_jump, dt)
    assert tp_jump.valid and tp_jump.x_m == 1.1 and tp_jump.y_m == 5.0


def test_out_of_margin_status_and_kinematics() -> None:
    import numpy as np
    from src.near_court import SinglesNearCourtSelector
    from src.trajectory import SinglesTrajectoryFilter, compute_track_kinematics
    from src.types import Detection, Homography, Sample, SceneState, TrackPoint

    # 1px -> 0.01m (1000px x 800px image); margin allows x in [-0.60, 5.78]
    h_px2m = np.diag([0.01, 0.01, 1.0])
    h_m2px = np.diag([100.0, 100.0, 1.0])
    hom = Homography(h_m2px=h_m2px, h_px2m=h_px2m, inlier_mask=(True,), image_width_px=1000, image_height_px=800)
    sel = SinglesNearCourtSelector(margin_side_back_m=0.60, margin_net_m=0.10)

    # Near-court player (y2=600 >= 0.56*800) standing far right at x=8.0m -> out_of_margin
    far_player = Detection(cls=0, conf=0.90, xyxy_px=(770.0, 350.0, 830.0, 600.0))
    assert sel.select([far_player], hom, None) is None
    assert sel.last_reject_reason == "out_of_margin"

    flt = SinglesTrajectoryFilter()
    tp = flt.update(
        Sample(
            k=0,
            t_s=0.0,
            dt_s=0.1,
            pts_s=0.0,
            frame_idx=0,
            scene=SceneState(status="valid"),
            athlete=None,
            status="out_of_margin",
            reason="outside_tracking_margin",
        ),
        0.1,
    )
    assert tp.status == "out_of_margin" and not tp.valid

    pts = [
        TrackPoint(0, 0.0, 0.5, 0.0, 0, "s1", None, (), (), "two_feet", 2.0, 3.0, 2.0, 3.0, "valid", "ok", True),
        TrackPoint(1, 0.5, 0.5, 0.5, 1, "s1", None, (), (), "two_feet", 2.0, 4.0, 2.0, 4.0, "valid", "ok", True),
        TrackPoint(2, 1.0, 0.5, 1.0, 2, "s2", None, (), (), "two_feet", 4.0, 4.0, 4.0, 4.0, "valid", "ok", True),
    ]
    kin = compute_track_kinematics(pts, max_gap_s=0.6)
    assert kin.cum_distance_adjacent_m == (0.0, 1.0, 1.0)
    assert kin.speed_adjacent_mps[1] == 2.0 and kin.speed_adjacent_mps[2] is None


def test_p03_kinematics_exact_numerical_cases() -> None:
    import pytest
    from src.trajectory import compute_track_kinematics
    from src.types import TrackPoint

    # Case A: [0.0, 0.1, 0.2(invalid), 0.3] with X = [1.0, 1.2, None, 1.5]
    pts = [
        TrackPoint(0, 0.0, 0.1, 0.0, 0, "s1", None, (), (), "two_feet", 1.0, 3.0, 1.0, 3.0, "valid", "ok", True),
        TrackPoint(1, 0.1, 0.1, 0.1, 1, "s1", None, (), (), "two_feet", 1.2, 3.0, 1.2, 3.0, "valid", "ok", True),
        TrackPoint(2, 0.2, 0.1, 0.2, 2, "s1", None, (), (), "none", None, None, None, None, "airborne", "jump", False),
        TrackPoint(3, 0.3, 0.1, 0.3, 3, "s1", None, (), (), "two_feet", 1.5, 3.0, 1.5, 3.0, "valid", "ok", True),
    ]
    kin = compute_track_kinematics(pts, max_gap_s=0.45, active_speed_mps=0.55)
    assert kin.distance_adjacent_m == pytest.approx(0.20)
    assert kin.motion_seconds_adjacent == pytest.approx(0.10)
    assert kin.avg_speed_adjacent_mps == pytest.approx(2.00)
    assert kin.speed_adjacent_mps[0] is None and kin.speed_adjacent_mps[3] is None
    assert kin.distance_bridged_m == pytest.approx(0.50)
    assert kin.motion_seconds_bridged == pytest.approx(0.30)
    assert kin.avg_speed_bridged_mps == pytest.approx(0.50 / 0.30, rel=1e-4)
    assert kin.bridged_gap_count == 1
    assert kin.bridged_gap_seconds == pytest.approx(0.10)

    # Case B: changing invalid sample to off_view / new shot_id stops bridging
    pts_cut = [
        pts[0],
        pts[1],
        TrackPoint(2, 0.2, 0.1, 0.2, 2, "s1", None, (), (), "none", None, None, None, None, "off_view", "hsv_cut", False),
        TrackPoint(3, 0.3, 0.1, 0.3, 3, "s2", None, (), (), "two_feet", 1.5, 3.0, 1.5, 3.0, "valid", "ok", True),
    ]
    kin_cut = compute_track_kinematics(pts_cut, max_gap_s=0.45)
    assert kin_cut.distance_bridged_m == pytest.approx(0.20)
    assert kin_cut.motion_seconds_bridged == pytest.approx(0.10)

    # Case C & D: single point and duplicate timestamp
    kin_one = compute_track_kinematics([pts[0]])
    assert kin_one.distance_adjacent_m == 0.0 and kin_one.avg_speed_adjacent_mps is None and kin_one.p95_speed_mps is None

    dup = [
        pts[0],
        TrackPoint(1, 0.0, 0.1, 0.0, 1, "s1", None, (), (), "two_feet", 2.0, 3.0, 2.0, 3.0, "valid", "ok", True),
    ]
    kin_dup = compute_track_kinematics(dup)
    assert kin_dup.distance_adjacent_m == 0.0 and kin_dup.avg_speed_adjacent_mps is None


def test_p11_reset_boundary_and_low_conf_after_reset() -> None:
    import numpy as np
    from src.near_court import SinglesNearCourtSelector
    from src.trajectory import SinglesTrajectoryFilter
    from src.types import Athlete, Candidate, Detection, Homography, Sample, SceneState

    h_px2m = np.diag([0.01, 0.01, 1.0])
    h_m2px = np.diag([100.0, 100.0, 1.0])
    hom = Homography(h_m2px=h_m2px, h_px2m=h_px2m, inlier_mask=(True,), image_width_px=1000, image_height_px=800)
    sel = SinglesNearCourtSelector(player_conf=0.45, player_low_conf=0.25)

    # Low-confidence box (0.30) accepted ONLY when valid previous TP is fresh
    low_det = Detection(cls=0, conf=0.30, xyxy_px=(200.0, 300.0, 260.0, 520.0))
    assert sel.select([low_det], hom, None) is None

    flt = SinglesTrajectoryFilter(reset_gap_s=0.40, smooth_kalman=True, jitter_allowance_m=0.5)
    dt = 0.05
    s0 = Sample(
        0, 0.0, dt, 0.0, 0, SceneState(status="valid"),
        athlete=Athlete(Detection(cls=0, conf=0.9, xyxy_px=(200.0, 300.0, 260.0, 520.0)), (Detection(cls=1, conf=0.8, xyxy_px=(220.0, 500.0, 240.0, 520.0)),)),
        candidate=Candidate(((230.0, 520.0),), "one_foot", 2.3, 5.2),
    )
    tp0 = flt.update(s0, dt)
    assert tp0.valid

    # Exactly 0.40s stays continuous (within reset_gap_s); > 0.40s resets
    s_edge = Sample(
        1, 0.40, dt, 0.40, 1, SceneState(status="valid"),
        athlete=Athlete(Detection(cls=0, conf=0.9, xyxy_px=(200.0, 300.0, 260.0, 520.0)), (Detection(cls=1, conf=0.8, xyxy_px=(220.0, 500.0, 240.0, 520.0)),)),
        candidate=Candidate(((230.0, 520.0),), "one_foot", 2.6, 5.2),
    )
    tp_edge = flt.update(s_edge, dt)
    assert tp_edge.valid and tp_edge.x_m != 2.6  # Kalman smoothed with prior state

    s_after = Sample(
        2, 0.85, dt, 0.85, 2, SceneState(status="valid"),
        athlete=Athlete(Detection(cls=0, conf=0.9, xyxy_px=(200.0, 300.0, 260.0, 520.0)), (Detection(cls=1, conf=0.8, xyxy_px=(220.0, 500.0, 240.0, 520.0)),)),
        candidate=Candidate(((230.0, 520.0),), "one_foot", 1.2, 5.2),
    )
    tp_after = flt.update(s_after, dt)
    assert tp_after.valid and tp_after.x_m == 1.2  # Fresh reset -> unsmoothed initial state
