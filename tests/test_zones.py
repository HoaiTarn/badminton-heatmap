"""Tests for court zone counting and boundary edge rules."""

from __future__ import annotations

import pytest

from src.types import TrackPoint
from src.zones import CourtZoneCounter


def _pt(x: float | None, y: float | None, valid: bool = True) -> TrackPoint:
    return TrackPoint(
        k=0,
        t_s=0.0,
        dt_s=1.0,
        pts_s=0.0,
        frame_idx=0,
        shot_id="main",
        player_xyxy=None,
        feet_xyxy=(),
        contacts_uv=(),
        source="two_feet" if valid else "none",
        x_raw_m=x,
        y_raw_m=y,
        x_m=x,
        y_m=y,
        status="valid" if valid else "outside",
        reason="",
        valid=valid,
    )


def test_zone_boundaries_and_percentages() -> None:
    zc = CourtZoneCounter(total_window_s=600.0)
    # Boundary checks from PLAN.md: X=2.59, Y=1.98 -> Giữa + Phải; Y=4.72 -> Cuối; X=5.18, Y=6.70 valid
    zc.add(_pt(2.59, 1.98), 108.0)
    zc.add(_pt(1.00, 1.00), 108.0)
    zc.add(_pt(3.00, 3.00), 162.0)
    zc.add(_pt(5.18, 6.70), 162.0)
    # Negative X must be ignored
    zc.add(_pt(-0.10, 2.00), 60.0)

    rep = zc.summary()
    assert rep.valid_seconds == pytest.approx(540.0)
    v_rows = {r.zone: r for r in rep.rows if r.axis == "vertical"}
    h_rows = {r.zone: r for r in rep.rows if r.axis == "horizontal"}

    assert v_rows["Trên lưới"].pct_valid == pytest.approx(20.0)
    assert v_rows["Giữa sân"].pct_valid == pytest.approx(50.0)
    assert v_rows["Cuối sân"].pct_valid == pytest.approx(30.0)
    assert v_rows["Giữa sân"].pct_window == pytest.approx(45.0)
    assert sum(r.pct_valid for r in v_rows.values()) == pytest.approx(100.0)
    assert sum(r.pct_valid for r in h_rows.values()) == pytest.approx(100.0)
