"""Immutable domain types shared across the badminton heatmap pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from numpy.typing import NDArray

BgrImage = NDArray[np.uint8]
FloatGrid = NDArray[np.float64]

ContactSource = Literal["two_feet", "one_foot", "player_base", "none"]
SampleStatus = Literal[
    "valid",
    "off_view",
    "replay",
    "drift",
    "no_frame",
    "no_player",
    "out_of_margin",
    "no_contact",
    "airborne",
    "outlier",
    "outside",
]


@dataclass(frozen=True, slots=True)
class SplitPlan:
    """Dataset split ratios and rally gap configuration."""

    ratio: tuple[float, float, float] = (0.70, 0.15, 0.15)
    by: str = "rally_id"
    gap_s: float = 2.0
    target_frames: int = 300
    candidate_hz: float = 2.0


@dataclass(frozen=True, slots=True)
class Frame:
    """Decoded video frame paired with source PTS and relative window time."""

    idx: int
    pts_s: float
    t_s: float
    image_bgr: BgrImage


@dataclass(frozen=True, slots=True)
class Detection:
    """Single 2D object detection in original pixel coordinates."""

    cls: int
    conf: float
    xyxy_px: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Athlete:
    """Selected near-court athlete and 0..2 associated foot detections."""

    player: Detection
    feet: tuple[Detection, ...] = ()


@dataclass(frozen=True, slots=True)
class Candidate:
    """Raw projected court coordinate candidate prior to temporal filtering."""

    contacts_uv: tuple[tuple[float, float], ...]
    source: ContactSource
    x_raw_m: Optional[float]
    y_raw_m: Optional[float]


@dataclass(frozen=True, slots=True)
class SceneState:
    """Scene-gate classification for a frame."""

    status: Literal["valid", "off_view", "replay", "drift"]
    reason: str = ""
    shot_id: str = "main"
    anchor_matches: int = 0
    hsv_distance: float = 0.0


@dataclass(frozen=True, slots=True)
class Sample:
    """Single temporal sample before kinematic/jump/boundary filtering."""

    k: int
    t_s: float
    dt_s: float
    pts_s: Optional[float]
    frame_idx: Optional[int]
    scene: SceneState
    athlete: Optional[Athlete] = None
    candidate: Optional[Candidate] = None
    status: SampleStatus = "valid"
    reason: str = ""


@dataclass(frozen=True, slots=True)
class TrackPoint:
    """Audited sample row written to tracks.csv and consumed by heatmap/renderers."""

    k: int
    t_s: float
    dt_s: float
    pts_s: Optional[float]
    frame_idx: Optional[int]
    shot_id: str
    player_xyxy: Optional[tuple[float, float, float, float]]
    feet_xyxy: tuple[tuple[float, float, float, float], ...]
    contacts_uv: tuple[tuple[float, float], ...]
    source: ContactSource
    x_raw_m: Optional[float]
    y_raw_m: Optional[float]
    x_m: Optional[float]
    y_m: Optional[float]
    status: SampleStatus
    reason: str
    valid: bool


@dataclass(frozen=True, slots=True)
class Landmark:
    """Correspondence point between court meters (X, Y) and image pixels (u, v)."""

    id: str
    x_m: float
    y_m: float
    u_px: float
    v_px: float
    split: Literal["fit", "check"] = "fit"
    origin: Literal["observed", "manual", "projected"] = "observed"


@dataclass(frozen=True, slots=True)
class Homography:
    """Bidirectional planar homography between court meters and original pixels."""

    h_m2px: NDArray[np.float64]
    h_px2m: NDArray[np.float64]
    inlier_mask: tuple[bool, ...]
    image_width_px: int
    image_height_px: int
    landmark_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PointError:
    """Per-landmark geometric reprojection error."""

    id: str
    split: str
    err_px: float
    err_m: float


@dataclass(frozen=True, slots=True)
class ErrorReport:
    """Summary geometric calibration error across fit or held-out check points."""

    split: str
    count: int
    mean_px: float
    rmse_px: float
    max_px: float
    mean_m: float
    rmse_m: float
    max_m: float
    per_point: tuple[PointError, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ZoneSummaryRow:
    """Occupancy summary for one court zone or axis band."""

    axis: str
    zone: str
    seconds: float
    pct_valid: float
    pct_window: float


@dataclass(frozen=True, slots=True)
class ZoneReport:
    """Structured 3x2 + axial court occupancy breakdown."""

    total_window_s: float
    valid_seconds: float
    rows: tuple[ZoneSummaryRow, ...]


@dataclass(frozen=True, slots=True)
class ColorScale:
    """Fixed colormap range shared between final heatmap PNG and video minimap."""

    cmap: str
    vmin: float
    vmax: float
