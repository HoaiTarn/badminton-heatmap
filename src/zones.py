"""Exact BWF singles half-court 3x2 and axial zone occupancy counter."""

from __future__ import annotations

import csv
from pathlib import Path

from .types import TrackPoint, ZoneReport, ZoneSummaryRow


class CourtZoneCounter:
    """Count valid dwell seconds across 3x2 court zones prior to smoothing."""

    def __init__(
        self,
        total_window_s: float = 600.0,
        width_m: float = 5.18,
        length_m: float = 6.70,
        short_service_m: float = 1.98,
        rear_from_net_m: float = 4.72,
    ) -> None:
        self.total_window_s = float(total_window_s)
        self.width_m = float(width_m)
        self.length_m = float(length_m)
        self.short_service_m = float(short_service_m)
        self.rear_from_net_m = float(rear_from_net_m)
        self.center_x_m = self.width_m / 2.0

        self.valid_seconds: float = 0.0
        self.grid_seconds: dict[tuple[str, str], float] = {
            (v, h): 0.0
            for v in ("Trên lưới", "Giữa sân", "Cuối sân")
            for h in ("Trái", "Phải")
        }

    def add(self, point: TrackPoint, seconds: float) -> None:
        if not point.valid or seconds <= 0.0:
            return
        if point.x_m is None or point.y_m is None:
            return
        x, y = float(point.x_m), float(point.y_m)
        if x < 0.0 or x > self.width_m or y < 0.0 or y > self.length_m:
            return

        if y < self.short_service_m:
            v_band = "Trên lưới"
        elif y < self.rear_from_net_m:
            v_band = "Giữa sân"
        else:
            v_band = "Cuối sân"

        h_band = "Trái" if x < self.center_x_m else "Phải"

        self.grid_seconds[(v_band, h_band)] += float(seconds)
        self.valid_seconds += float(seconds)

    def summary(self) -> ZoneReport:
        denom_v = self.valid_seconds if self.valid_seconds > 0 else 1.0
        denom_w = self.total_window_s if self.total_window_s > 0 else 1.0
        rows: list[ZoneSummaryRow] = []

        for v in ("Trên lưới", "Giữa sân", "Cuối sân"):
            sec = self.grid_seconds[(v, "Trái")] + self.grid_seconds[(v, "Phải")]
            rows.append(
                ZoneSummaryRow(
                    axis="vertical",
                    zone=v,
                    seconds=sec,
                    pct_valid=(100.0 * sec / denom_v) if self.valid_seconds > 0 else 0.0,
                    pct_window=(100.0 * sec / denom_w),
                )
            )

        for h in ("Trái", "Phải"):
            sec = sum(self.grid_seconds[(v, h)] for v in ("Trên lưới", "Giữa sân", "Cuối sân"))
            rows.append(
                ZoneSummaryRow(
                    axis="horizontal",
                    zone=h,
                    seconds=sec,
                    pct_valid=(100.0 * sec / denom_v) if self.valid_seconds > 0 else 0.0,
                    pct_window=(100.0 * sec / denom_w),
                )
            )

        for (v, h), sec in self.grid_seconds.items():
            rows.append(
                ZoneSummaryRow(
                    axis="grid_3x2",
                    zone=f"{v} - {h}",
                    seconds=sec,
                    pct_valid=(100.0 * sec / denom_v) if self.valid_seconds > 0 else 0.0,
                    pct_window=(100.0 * sec / denom_w),
                )
            )

        return ZoneReport(
            total_window_s=self.total_window_s,
            valid_seconds=self.valid_seconds,
            rows=tuple(rows),
        )


def save_zones_csv(report: ZoneReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["axis", "zone", "seconds", "pct_valid", "pct_window"])
        for row in report.rows:
            writer.writerow(
                [
                    row.axis,
                    row.zone,
                    f"{row.seconds:.4f}",
                    f"{row.pct_valid:.4f}",
                    f"{row.pct_window:.4f}",
                ]
            )
