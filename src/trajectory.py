"""Temporal trajectory filtering: fallback limits, jump detection, speed outliers, and court bounds."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from .types import Sample, TrackPoint


class _CourtKalman2D:
    """Constant-velocity 2D Kalman filter [x, y, vx, vy] in court meters."""

    def __init__(self, accel_sigma_mps2: float = 12.0) -> None:
        self.accel_var = float(accel_sigma_mps2) ** 2
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.x = None
        self.P = None

    def step(self, xm: float, ym: float, dt: float, meas_sigma_m: float) -> tuple[float, float]:
        z = np.array([xm, ym], dtype=np.float64)
        if self.x is None or self.P is None or dt <= 0.0:
            self.x = np.array([xm, ym, 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([meas_sigma_m**2, meas_sigma_m**2, 4.0, 4.0])
            return xm, ym

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = self.accel_var
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q

        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([meas_sigma_m**2, meas_sigma_m**2])
        y_res = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ y_res
        self.P = (np.eye(4, dtype=np.float64) - K @ H) @ P_pred
        return float(self.x[0]), float(self.x[1])


class SinglesTrajectoryFilter:
    """Apply temporal audit rules and 2D Kalman smoothing to each sampled frame."""

    def __init__(
        self,
        width_m: float = 5.18,
        length_m: float = 6.70,
        fallback_samples: int = 2,
        jump_window_s: float = 0.40,
        jump_rise_fraction: float = 0.08,
        max_speed_mps: float = 9.0,
        jitter_allowance_m: float = 0.20,
        reset_gap_s: float = 0.40,
        smooth_kalman: bool = True,
    ) -> None:
        self.width_m = float(width_m)
        self.length_m = float(length_m)
        self.fallback_samples = int(fallback_samples)
        self.jump_window_s = float(jump_window_s)
        self.jump_rise_fraction = float(jump_rise_fraction)
        self.max_speed_mps = float(max_speed_mps)
        self.jitter_allowance_m = float(jitter_allowance_m)
        self.reset_gap_s = float(reset_gap_s)
        self.smooth_kalman = bool(smooth_kalman)

        self._last_valid_t: Optional[float] = None
        self._last_valid_xy: Optional[tuple[float, float]] = None
        self._fallback_streak: int = 0
        self._base_history: deque[tuple[float, float, float, float]] = deque()  # (t_s, foot_y, py1, ph)
        self._kalman = _CourtKalman2D()

    def reset(self) -> None:
        self._last_valid_t = None
        self._last_valid_xy = None
        self._fallback_streak = 0
        self._base_history.clear()
        self._kalman.reset()

    def _is_airborne(self, sample: Sample) -> bool:
        if sample.athlete is None or sample.candidate is None:
            return False
        if sample.candidate.source not in ("two_feet", "one_foot"):
            return False
        _, py1, _, py2 = sample.athlete.player.xyxy_px
        ph = max(1.0, py2 - py1)
        foot_y = max(f.xyxy_px[3] for f in sample.athlete.feet)

        # Keep recent baseline inside jump_window_s
        while self._base_history and sample.t_s - self._base_history[0][0] > self.jump_window_s:
            self._base_history.popleft()

        foot_rise = 0.0
        head_rise = 0.0
        if self._base_history:
            baseline_foot = float(max(item[1] for item in self._base_history))
            baseline_head = float(max(item[2] for item in self._base_history))
            foot_rise = baseline_foot - foot_y
            head_rise = baseline_head - py1

        self._base_history.append((sample.t_s, foot_y, py1, ph))
        # A real jump lifts BOTH the feet and the top of the player box simultaneously
        return foot_rise > self.jump_rise_fraction * ph and head_rise > 0.06 * ph

    def _make_point(
        self,
        sample: Sample,
        status: str,
        reason: str,
        valid: bool,
        x_m: Optional[float] = None,
        y_m: Optional[float] = None,
    ) -> TrackPoint:
        p_xyxy = sample.athlete.player.xyxy_px if sample.athlete else None
        f_xyxy = tuple(f.xyxy_px for f in sample.athlete.feet) if sample.athlete else ()
        c_uv = sample.candidate.contacts_uv if sample.candidate else ()
        src = sample.candidate.source if sample.candidate else "none"
        xr = sample.candidate.x_raw_m if sample.candidate else None
        yr = sample.candidate.y_raw_m if sample.candidate else None
        return TrackPoint(
            k=sample.k,
            t_s=sample.t_s,
            dt_s=sample.dt_s,
            pts_s=sample.pts_s,
            frame_idx=sample.frame_idx,
            shot_id=sample.scene.shot_id,
            player_xyxy=p_xyxy,
            feet_xyxy=f_xyxy,
            contacts_uv=c_uv,
            source=src,  # type: ignore[arg-type]
            x_raw_m=xr,
            y_raw_m=yr,
            x_m=x_m,
            y_m=y_m,
            status=status,  # type: ignore[arg-type]
            reason=reason,
            valid=valid,
        )

    def update(self, sample: Sample, dt_s: float) -> TrackPoint:
        if sample.scene.status != "valid":
            self.reset()
            return self._make_point(sample, sample.scene.status, sample.scene.reason, valid=False)

        if sample.frame_idx is None:
            self._fallback_streak = 0
            return self._make_point(sample, "no_frame", "missing_pts_frame", valid=False)

        if sample.athlete is None:
            self._fallback_streak = 0
            st = "out_of_margin" if sample.status == "out_of_margin" else "no_player"
            rsn = sample.reason or ("outside_tracking_margin" if st == "out_of_margin" else "no_near_player")
            return self._make_point(sample, st, rsn, valid=False)

        if sample.candidate is None or sample.candidate.x_raw_m is None or sample.candidate.y_raw_m is None:
            self._fallback_streak = 0
            return self._make_point(sample, "no_contact", "projection_failed", valid=False)

        if self._is_airborne(sample):
            self._fallback_streak = 0
            return self._make_point(sample, "airborne", "jump_rise_detected", valid=False)

        if sample.candidate.source == "player_base":
            self._fallback_streak += 1
            if self._fallback_streak > self.fallback_samples:
                return self._make_point(sample, "no_contact", "fallback_limit_exceeded", valid=False)
        else:
            self._fallback_streak = 0

        xr, yr = float(sample.candidate.x_raw_m), float(sample.candidate.y_raw_m)

        gap = 0.0
        if self._last_valid_t is not None and self._last_valid_xy is not None:
            gap = sample.t_s - self._last_valid_t
            if gap > self.reset_gap_s + 1e-4:
                self._last_valid_t = None
                self._last_valid_xy = None
                self._kalman.reset()
                gap = 0.0
            else:
                dist = math.hypot(xr - self._last_valid_xy[0], yr - self._last_valid_xy[1])
                limit = self.max_speed_mps * max(gap, dt_s) + self.jitter_allowance_m
                if dist > limit:
                    return self._make_point(sample, "outlier", f"speed_jump_{dist:.2f}m", valid=False)

        if not (0.0 <= xr <= self.width_m and 0.0 <= yr <= self.length_m):
            return self._make_point(sample, "outside", "outside_singles_court", valid=False)

        if self.smooth_kalman:
            sigma = 0.08 if sample.candidate.source == "two_feet" else (0.14 if sample.candidate.source == "one_foot" else 0.28)
            xs, ys = self._kalman.step(xr, yr, gap, sigma)
            xm = min(self.width_m, max(0.0, xs))
            ym = min(self.length_m, max(0.0, ys))
        else:
            xm, ym = xr, yr

        self._last_valid_t = sample.t_s
        self._last_valid_xy = (xr, yr)
        return self._make_point(sample, "valid", "ok", valid=True, x_m=xm, y_m=ym)


@dataclass(frozen=True, slots=True)
class TrackKinematics:
    """Unified speed, distance, and active-motion telemetry aligned with TrackPoints."""

    cum_distance_adjacent_m: tuple[float, ...]
    speed_adjacent_mps: tuple[Optional[float], ...]
    cum_distance_bridged_m: tuple[float, ...]
    speed_bridged_mps: tuple[Optional[float], ...]
    active_mask: tuple[bool, ...]
    distance_adjacent_m: float
    motion_seconds_adjacent: float
    avg_speed_adjacent_mps: Optional[float]
    distance_bridged_m: float
    motion_seconds_bridged: float
    avg_speed_bridged_mps: Optional[float]
    bridged_gap_count: int
    bridged_gap_seconds: float
    bridged_extra_distance_m: float
    p95_speed_mps: Optional[float]
    peak_speed_mps: Optional[float]
    peak_over_limit_count: int
    source_switch_over_limit_count: int
    clock_mode: str


def _sample_clock(tp: TrackPoint, clock_mode: Literal["t_s", "pts_s"]) -> Optional[float]:
    if clock_mode == "pts_s":
        return tp.pts_s
    return tp.t_s


def compute_track_kinematics(
    tracks: list[TrackPoint],
    max_gap_s: float = 0.45,
    active_speed_mps: float = 0.55,
    speed_limit_mps: float = 9.0,
    clock_mode: Literal["t_s", "pts_s"] = "t_s",
) -> TrackKinematics:
    """Compute strict-adjacent and bounded-gap bridged kinematics from the same sample set."""
    n = len(tracks)
    cum_adj: list[float] = [0.0] * n
    spd_adj: list[Optional[float]] = [None] * n
    cum_br: list[float] = [0.0] * n
    spd_br: list[Optional[float]] = [None] * n
    active_mask: list[bool] = [False] * n

    dist_adj = 0.0
    dt_adj = 0.0
    dist_br = 0.0
    dt_br = 0.0
    bridged_gap_count = 0
    bridged_gap_sec = 0.0
    bridged_extra_dist = 0.0
    peak_over = 0
    switch_over = 0

    prev_valid_idx: Optional[int] = None
    last_shot_id: Optional[str] = None

    for i, tp in enumerate(tracks):
        if last_shot_id is not None and tp.shot_id != last_shot_id:
            prev_valid_idx = None
        last_shot_id = tp.shot_id

        if tp.status in ("off_view", "replay", "drift", "out_of_margin"):
            prev_valid_idx = None

        t_cur = _sample_clock(tp, clock_mode)
        if tp.valid and tp.x_m is not None and tp.y_m is not None and t_cur is not None:
            # 1) Strict adjacent valid pair (no intervening invalid sample)
            if i > 0:
                prev = tracks[i - 1]
                t_prev = _sample_clock(prev, clock_mode)
                if (
                    prev.valid
                    and prev.x_m is not None
                    and prev.y_m is not None
                    and t_prev is not None
                    and prev.shot_id == tp.shot_id
                ):
                    dt = t_cur - t_prev
                    if 1e-9 < dt <= max_gap_s + 1e-4:
                        d = math.hypot(tp.x_m - prev.x_m, tp.y_m - prev.y_m)
                        spd = d / dt
                        dist_adj += d
                        dt_adj += dt
                        spd_adj[i] = spd
                        if spd >= active_speed_mps:
                            active_mask[i] = True
                        if spd > speed_limit_mps:
                            peak_over += 1
                            if tp.source != prev.source:
                                switch_over += 1

            # 2) Bounded short-gap bridged estimate (reports extra bridged distance separately)
            if prev_valid_idx is not None:
                pv = tracks[prev_valid_idx]
                t_pv = _sample_clock(pv, clock_mode)
                if pv.x_m is not None and pv.y_m is not None and t_pv is not None and pv.shot_id == tp.shot_id:
                    dt_b = t_cur - t_pv
                    if 1e-9 < dt_b <= max_gap_s + 1e-4:
                        d_b = math.hypot(tp.x_m - pv.x_m, tp.y_m - pv.y_m)
                        dist_br += d_b
                        dt_br += dt_b
                        spd_br[i] = d_b / dt_b
                        if prev_valid_idx != i - 1:
                            bridged_gap_count += 1
                            bridged_gap_sec += sum(tracks[m].dt_s for m in range(prev_valid_idx + 1, i))
                            bridged_extra_dist += d_b

            prev_valid_idx = i

        cum_adj[i] = dist_adj
        cum_br[i] = dist_br

    valid_speeds = [s for s in spd_adj if s is not None]
    avg_adj = (dist_adj / dt_adj) if dt_adj > 1e-9 else None
    avg_br = (dist_br / dt_br) if dt_br > 1e-9 else None
    p95 = float(np.percentile(valid_speeds, 95)) if valid_speeds else None
    peak = max(valid_speeds) if valid_speeds else None

    return TrackKinematics(
        cum_distance_adjacent_m=tuple(cum_adj),
        speed_adjacent_mps=tuple(spd_adj),
        cum_distance_bridged_m=tuple(cum_br),
        speed_bridged_mps=tuple(spd_br),
        active_mask=tuple(active_mask),
        distance_adjacent_m=dist_adj,
        motion_seconds_adjacent=dt_adj,
        avg_speed_adjacent_mps=avg_adj,
        distance_bridged_m=dist_br,
        motion_seconds_bridged=dt_br,
        avg_speed_bridged_mps=avg_br,
        bridged_gap_count=bridged_gap_count,
        bridged_gap_seconds=bridged_gap_sec,
        bridged_extra_distance_m=bridged_extra_dist,
        p95_speed_mps=p95,
        peak_speed_mps=peak,
        peak_over_limit_count=peak_over,
        source_switch_over_limit_count=switch_over,
        clock_mode=clock_mode,
    )
