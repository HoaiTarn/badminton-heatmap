"""Tests for Gaussian dwell-time accumulation and mass preservation."""

from __future__ import annotations

import numpy as np
import pytest

from src.heatmap import CourtHeatAccumulator
from src.types import TrackPoint


def _valid_pt(x: float, y: float) -> TrackPoint:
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
        source="two_feet",
        x_raw_m=x,
        y_raw_m=y,
        x_m=x,
        y_m=y,
        status="valid",
        reason="",
        valid=True,
    )


def test_dwell_mass_preserved_after_gaussian_blur() -> None:
    acc = CourtHeatAccumulator(width_m=5.18, length_m=6.70, cells_per_m=50, sigma_m=0.25, boundary="reflect")
    acc.add(_valid_pt(0.0, 0.0), 10.0)
    acc.add(_valid_pt(2.59, 3.35), 10.0)

    assert np.sum(acc.grid) == pytest.approx(20.0)
    blurred = acc.smoothed_seconds()
    assert np.sum(blurred) == pytest.approx(20.0, rel=1e-4)
    assert np.sum(acc.density() * acc.cell_area_m2) == pytest.approx(20.0, rel=1e-4)


def test_render_heatmap_png_custom_titles(tmp_path) -> None:
    from src.heatmap import CourtHeatAccumulator, render_heatmap_png
    from src.types import ColorScale, TrackPoint
    from src.zones import CourtZoneCounter

    acc = CourtHeatAccumulator(cells_per_m=20, sigma_m=0.25)
    zc = CourtZoneCounter(total_window_s=10.0)
    tp = TrackPoint(0, 0.0, 1.0, 0.0, 0, "main", None, (), (), "two_feet", 2.59, 4.5, 2.59, 4.5, "valid", "ok", True)
    acc.add(tp, 1.0)
    zc.add(tp, 1.0)
    density = acc.density()
    out = tmp_path / "heatmap_active.png"
    render_heatmap_png(
        density=density,
        scale=ColorScale(cmap="YlOrRd", vmin=0.0, vmax=float(density.max())),
        zone_report=zc.summary(),
        output_path=out,
        dpi=100,
        title="Active Heatmap Test",
        panel_header="ACTIVE TEST",
    )
    assert out.exists() and out.stat().st_size > 1000


def test_empty_active_heatmap_diagnostics(tmp_path) -> None:
    import pytest
    from src.heatmap import CourtHeatAccumulator, render_heatmap_png
    from src.types import ColorScale
    from src.zones import CourtZoneCounter

    acc = CourtHeatAccumulator(cells_per_m=20, sigma_m=0.25)
    zc = CourtZoneCounter(total_window_s=10.0)
    empty_density = acc.density()
    out = tmp_path / "empty_active.png"

    with pytest.raises(ValueError):
        render_heatmap_png(
            density=empty_density,
            scale=ColorScale(cmap="YlOrRd", vmin=0.0, vmax=0.0),
            zone_report=zc.summary(),
            output_path=out,
            allow_empty=False,
        )

    render_heatmap_png(
        density=empty_density,
        scale=ColorScale(cmap="YlOrRd", vmin=0.0, vmax=0.0),
        zone_report=zc.summary(),
        output_path=out,
        dpi=100,
        title="Empty Active Test",
        panel_header="EMPTY TEST",
        allow_empty=True,
    )
    assert out.exists() and out.stat().st_size > 1000


def test_default_heatmap_vietnamese_font_and_concise_titles(tmp_path) -> None:
    import inspect
    from src.heatmap import _pick_mono_font, render_heatmap_png
    from src.types import ColorScale
    from src.zones import CourtZoneCounter

    sig = inspect.signature(render_heatmap_png)
    assert sig.parameters["title"].default == "Heatmap"
    assert sig.parameters["panel_header"].default == "Thống kê"
    font_name = _pick_mono_font()
    assert font_name != "DejaVu Sans Mono"

    acc = CourtHeatAccumulator(cells_per_m=20, sigma_m=0.25)
    zc = CourtZoneCounter(total_window_s=600.0)
    for x, y in ((1.1, 2.9), (3.4, 3.6), (4.1, 5.8)):
        tp = _valid_pt(x, y)
        acc.add(tp, 11.1)
        zc.add(tp, 11.1)
    density = acc.density()
    out = tmp_path / "heatmap_vi.png"
    render_heatmap_png(
        density=density,
        scale=ColorScale(cmap="YlOrRd", vmin=0.0, vmax=float(density.max())),
        zone_report=zc.summary(),
        output_path=out,
        dpi=150,
    )
    assert out.exists() and out.stat().st_size > 1000
