"""Gaussian-smoothed 2D dwell-time heatmap accumulator and BWF court PNG renderer."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from .types import ColorScale, FloatGrid, TrackPoint, ZoneReport


class CourtHeatAccumulator:
    """Accumulate valid dwell seconds on a 50-cells/m BWF singles half-court grid."""

    def __init__(
        self,
        width_m: float = 5.18,
        length_m: float = 6.70,
        cells_per_m: int = 50,
        sigma_m: float = 0.25,
        boundary: str = "reflect",
    ) -> None:
        self.width_m = float(width_m)
        self.length_m = float(length_m)
        self.cells_per_m = int(cells_per_m)
        self.sigma_m = float(sigma_m)
        self.boundary = str(boundary)

        self.cols = int(round(self.width_m * self.cells_per_m))
        self.rows = int(round(self.length_m * self.cells_per_m))
        self.cell_size_m = 1.0 / float(self.cells_per_m)
        self.cell_area_m2 = self.cell_size_m * self.cell_size_m
        self.grid: FloatGrid = np.zeros((self.rows, self.cols), dtype=np.float64)
        self.total_valid_s: float = 0.0

    def add(self, point: TrackPoint, seconds: float) -> None:
        if not point.valid or seconds <= 0.0:
            return
        if point.x_m is None or point.y_m is None:
            return
        x, y = float(point.x_m), float(point.y_m)
        if x < 0.0 or x > self.width_m or y < 0.0 or y > self.length_m:
            return

        col = min(self.cols - 1, max(0, int(np.floor(x * self.cells_per_m))))
        row = min(self.rows - 1, max(0, int(np.floor(y * self.cells_per_m))))
        self.grid[row, col] += float(seconds)
        self.total_valid_s += float(seconds)

    def smoothed_seconds(self) -> FloatGrid:
        """Apply Gaussian smoothing preserving total dwell seconds."""
        sigma_cells = self.sigma_m * self.cells_per_m
        if sigma_cells <= 0.0:
            return self.grid.copy()
        return gaussian_filter(self.grid, sigma=sigma_cells, mode=self.boundary)

    def density(self) -> FloatGrid:
        """Return smoothed density in seconds / m^2."""
        return self.smoothed_seconds() / self.cell_area_m2


def _pick_mono_font() -> str:
    """Select a monospace font with complete Vietnamese diacritic coverage."""
    available = {f.name for f in fm.fontManager.ttflist}
    for candidate in ("Consolas", "Cascadia Mono", "DejaVu Sans", "DejaVu Sans Mono"):
        if candidate in available:
            return candidate
    return "monospace"


def render_heatmap_png(
    density: FloatGrid,
    scale: ColorScale,
    zone_report: ZoneReport,
    output_path: Path,
    width_m: float = 5.18,
    length_m: float = 6.70,
    short_service_m: float = 1.98,
    rear_from_net_m: float = 4.72,
    dpi: int = 200,
    title: str = "Heatmap",
    panel_header: str = "Thống kê",
    allow_empty: bool = False,
) -> None:
    """Render BWF-proportioned singles half-court heatmap PNG with zone statistics."""
    max_density = float(np.max(density))
    if max_density <= 0.0 and not allow_empty:
        raise ValueError("Cannot render heatmap: zero valid dwell density")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(9.5, 7.2), dpi=dpi)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 0.95], wspace=0.25)

    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#1E6B47")

    # Build RGBA overlay so low/zero areas show the green court cleanly while intensity grows light -> dark
    norm = Normalize(vmin=scale.vmin, vmax=max(scale.vmax, 1e-9), clip=True)
    cmap_obj = plt.get_cmap(scale.cmap)
    norm_vals = norm(density)
    rgba: NDArray[np.float64] = cmap_obj(norm_vals)
    alpha = np.where(norm_vals <= 0.01, 0.0, np.clip(0.25 + 0.72 * np.sqrt(norm_vals), 0.0, 0.97))
    rgba[..., 3] = alpha

    ax.imshow(
        rgba,
        origin="upper",
        extent=[0.0, width_m, length_m, 0.0],
        aspect="equal",
        zorder=2,
    )

    # Real-life BWF half-court lines (with doubles alleys ±0.46m and doubles long service 5.94m; no dashed line)
    alley_m = 0.46
    doubles_long_m = length_m - 0.76  # 5.94 m
    line_kw = dict(color="white", linewidth=2.0, zorder=3)
    # Outer doubles perimeter + back boundary
    ax.plot([-alley_m, width_m + alley_m, width_m + alley_m, -alley_m, -alley_m], [0, 0, length_m, length_m, 0], **line_kw)
    # Singles inner sidelines
    ax.plot([0, 0], [0, length_m], **line_kw)
    ax.plot([width_m, width_m], [0, length_m], **line_kw)
    # Short service line, doubles long service line, and center line
    ax.plot([-alley_m, width_m + alley_m], [short_service_m, short_service_m], **line_kw)
    ax.plot([-alley_m, width_m + alley_m], [doubles_long_m, doubles_long_m], **line_kw)
    ax.plot([width_m / 2.0, width_m / 2.0], [short_service_m, length_m], **line_kw)

    ax.set_xlim(-alley_m - 0.25, width_m + alley_m + 0.25)
    ax.set_ylim(length_m + 0.30, -0.30)
    ax.set_xlabel("X (m) — Trái → Phải theo góc camera")
    ax.set_ylabel("Y (m) — Lưới (0m) → Biên cuối (6.70m)")

    if max_density <= 0.0:
        ax.text(
            width_m / 2.0,
            length_m / 2.0,
            "KHÔNG CÓ DỮ LIỆU ĐẠT NGƯỠNG",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#B71C1C", edgecolor="#FFFFFF", alpha=0.92),
            zorder=5,
        )

    sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Mật độ thời gian (giây / m²)")

    # Side panel with zone statistics
    ax_tbl = fig.add_subplot(gs[0, 1])
    ax_tbl.axis("off")
    cov_pct = 100.0 * zone_report.valid_seconds / max(zone_report.total_window_s, 1e-6)
    lines = [
        panel_header,
        f"Cửa sổ nguồn: {zone_report.total_window_s:.1f} s",
        f"Thời gian hợp lệ: {zone_report.valid_seconds:.1f} s ({cov_pct:.1f}%)",
        "",
        "Theo chiều dọc (so với thời gian hợp lệ):",
    ]
    for r in zone_report.rows:
        if r.axis == "vertical":
            lines.append(f"  • {r.zone:14s}: {r.seconds:6.1f} s ({r.pct_valid:5.1f}%)")
    lines.append("")
    lines.append("Theo chiều ngang:")
    for r in zone_report.rows:
        if r.axis == "horizontal":
            lines.append(f"  • {r.zone:14s}: {r.seconds:6.1f} s ({r.pct_valid:5.1f}%)")
    lines.append("")
    lines.append("Chi tiết 6 ô (3 × 2):")
    for r in zone_report.rows:
        if r.axis == "grid_3x2":
            lines.append(f"  • {r.zone:14s}: {r.seconds:6.1f} s ({r.pct_valid:5.1f}%)")

    ax_tbl.text(0.0, 0.96, "\n".join(lines), va="top", ha="left", fontsize=9.5, family=_pick_mono_font())
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.savefig(str(output_path), bbox_inches="tight", dpi=dpi)
    plt.close(fig)
