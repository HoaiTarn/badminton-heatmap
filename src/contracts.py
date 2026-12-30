"""Protocol contracts between pipeline modules."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Optional, Protocol

from .types import (
    Athlete,
    Candidate,
    ColorScale,
    Detection,
    ErrorReport,
    FloatGrid,
    Frame,
    Homography,
    Landmark,
    Sample,
    SceneState,
    SplitPlan,
    TrackPoint,
    ZoneReport,
)


class Curator(Protocol):
    def prepare(self, video: Path, split: SplitPlan) -> Path:
        """Extract candidate frames and emit a split manifest CSV."""
        ...


class FrameSource(Protocol):
    def samples(
        self, video: Path, start_s: float, duration_s: float, hz: int
    ) -> Iterator[Optional[Frame]]:
        """Yield sampled frames aligned to source PTS timestamps."""
        ...


class SceneGate(Protocol):
    def classify(self, frame: Frame) -> SceneState:
        """Classify frame as valid court view, off_view, replay, or drift."""
        ...


class Calibrator(Protocol):
    def fit(self, fit_points: Sequence[Landmark]) -> Homography:
        """Fit bidirectional planar homography between meters and pixels."""
        ...

    def check(self, h: Homography, held_out: Sequence[Landmark]) -> ErrorReport:
        """Evaluate geometric error on independent held-out landmarks."""
        ...


class Detector(Protocol):
    def detect(self, frame: Frame) -> list[Detection]:
        """Run 2-class object detection (player, foot) in pixel coordinates."""
        ...


class NearCourtSelector(Protocol):
    def select(
        self,
        boxes: Sequence[Detection],
        h: Homography,
        previous: Optional[TrackPoint],
    ) -> Optional[Athlete]:
        """Select the near-court singles player and associate up to two feet."""
        ...


class ContactEstimator(Protocol):
    def estimate(self, athlete: Athlete, h: Homography) -> Candidate:
        """Project foot contacts into court meters and fuse stance point."""
        ...


class TrajectoryFilter(Protocol):
    def update(self, sample: Sample, dt_s: float) -> TrackPoint:
        """Apply jump, boundary, and speed outlier filtering to a sample."""
        ...

    def reset(self) -> None:
        """Reset temporal state after a scene cut or extended track loss."""
        ...


class HeatAccumulator(Protocol):
    def add(self, point: TrackPoint, seconds: float) -> None:
        """Accumulate dwell time in seconds at a valid court coordinate."""
        ...

    def density(self) -> FloatGrid:
        """Return smoothed density in seconds / m^2."""
        ...


class ZoneCounter(Protocol):
    def add(self, point: TrackPoint, seconds: float) -> None:
        """Accumulate valid dwell time into the 3x2 singles court grid."""
        ...

    def summary(self) -> ZoneReport:
        """Compute axial and 3x2 occupancy percentages."""
        ...


class Renderer(Protocol):
    def render(
        self,
        video: Path,
        track: Iterable[TrackPoint],
        scale: ColorScale,
        output: Path,
    ) -> None:
        """Render surveillance-style demo video with progressive minimap."""
        ...
