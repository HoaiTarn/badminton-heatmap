"""Surveillance-style demo video renderer with progressive BWF 2D minimap heatmap."""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from typing import Optional

import av
import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from .calibration import warp_points
from .heatmap import CourtHeatAccumulator
from .trajectory import compute_track_kinematics
from .types import BgrImage, ColorScale, Homography, TrackPoint


def _hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    s = hex_str.lstrip("#")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


def _draw_corner_square(
    img: BgrImage,
    xyxy: tuple[float, float, float, float],
    scale: float,
    color: tuple[int, int, int],
    thickness: int,
    label: str,
) -> None:
    x1, y1, x2, y2 = xyxy
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = scale * max(x2 - x1, y2 - y1)
    half = side / 2.0
    sx1, sy1 = int(round(cx - half)), int(round(cy - half))
    sx2, sy2 = int(round(cx + half)), int(round(cy + half))
    h, w = img.shape[:2]

    # Shift inside frame if possible; clip otherwise
    if sx1 < 0:
        sx2 = min(w - 1, sx2 - sx1)
        sx1 = 0
    if sy1 < 0:
        sy2 = min(h - 1, sy2 - sy1)
        sy1 = 0
    if sx2 >= w:
        sx1 = max(0, sx1 - (sx2 - (w - 1)))
        sx2 = w - 1
    if sy2 >= h:
        sy1 = max(0, sy1 - (sy2 - (h - 1)))
        sy2 = h - 1

    corner = max(14, int(round(side * 0.20)))
    # 4 corner surveillance brackets
    cv2.line(img, (sx1, sy1), (min(sx2, sx1 + corner), sy1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (sx1, sy1), (sx1, min(sy2, sy1 + corner)), color, thickness, cv2.LINE_AA)
    cv2.line(img, (sx2, sy1), (max(sx1, sx2 - corner), sy1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (sx2, sy1), (sx2, min(sy2, sy1 + corner)), color, thickness, cv2.LINE_AA)
    cv2.line(img, (sx1, sy2), (min(sx2, sx1 + corner), sy2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (sx1, sy2), (sx1, max(sy1, sy2 - corner)), color, thickness, cv2.LINE_AA)
    cv2.line(img, (sx2, sy2), (max(sx1, sx2 - corner), sy2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (sx2, sy2), (sx2, max(sy1, sy2 - corner)), color, thickness, cv2.LINE_AA)

    cv2.putText(
        img,
        label,
        (sx1, max(22, sy1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


class SurveillanceVideoRenderer:
    """Render synchronized 6x surveillance MP4 with accumulating court minimap."""

    def __init__(
        self,
        homography: Homography,
        start_s: float = 0.0,
        duration_s: float = 600.0,
        size_px: tuple[int, int] = (1920, 1080),
        fps: int = 25,
        speed: float = 6.0,
        crf: int = 18,
        cells_per_m: int = 50,
        sigma_m: float = 0.25,
        boundary: str = "reflect",
        minimap_width_px: int = 300,
        margin_px: int = 24,
        player_square_scale: float = 1.04,
        line_width_px: int = 3,
        player_color: str = "#18E1FF",
        foot_color: str = "#FFD54A",
        contact_color: str = "#FFFFFF",
        representative_color: str = "#55FF87",
        max_gap_s: float = 0.40,
        active_speed_mps: float = 0.55,
    ) -> None:
        self.homography = homography
        self.start_s = float(start_s)
        self.duration_s = float(duration_s)
        self.width_px, self.height_px = int(size_px[0]), int(size_px[1])
        self.fps = int(fps)
        self.speed = float(speed)
        self.crf = int(crf)
        self.cells_per_m = int(cells_per_m)
        self.sigma_m = float(sigma_m)
        self.boundary = str(boundary)
        self.minimap_width_px = int(minimap_width_px)
        self.margin_px = int(margin_px)
        self.player_square_scale = float(player_square_scale)
        self.line_width_px = int(line_width_px)
        self.player_bgr = _hex_to_bgr(player_color)
        self.foot_bgr = _hex_to_bgr(foot_color)
        self.contact_bgr = _hex_to_bgr(contact_color)
        self.rep_bgr = _hex_to_bgr(representative_color)
        self.max_gap_s = float(max_gap_s)
        self.active_speed_mps = float(active_speed_mps)
        self.last_pts_mismatches: int = 0
        self.last_out_frames: int = 0
        self.last_valid_frames: int = 0

        self.mini_h_px = int(round(self.minimap_width_px * (6.70 / 5.18)))

    def _draw_minimap(
        self,
        acc: CourtHeatAccumulator,
        scale: ColorScale,
        cur_point: Optional[TrackPoint],
        trail_xy: Iterable[tuple[float, float]] = (),
    ) -> BgrImage:
        mw, mh = self.minimap_width_px, self.mini_h_px
        canvas = np.full((mh, mw, 3), (71, 107, 30), dtype=np.uint8)  # dark green BWF court (#1E6B47 in BGR)

        density = acc.density()
        norm = Normalize(vmin=scale.vmin, vmax=max(scale.vmax, 1e-9), clip=True)
        cmap_obj = plt.get_cmap(scale.cmap)
        norm_vals = norm(density)
        rgba = cmap_obj(norm_vals)
        alpha = np.where(norm_vals <= 0.01, 0.0, np.clip(0.30 + 0.68 * np.sqrt(norm_vals), 0.0, 96e-2))

        heat_rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
        heat_bgr = cv2.cvtColor(heat_rgb, cv2.COLOR_RGB2BGR)
        heat_bgr_rz = cv2.resize(heat_bgr, (mw, mh), interpolation=cv2.INTER_LINEAR)
        alpha_rz = cv2.resize(alpha.astype(np.float32), (mw, mh), interpolation=cv2.INTER_LINEAR)[..., None]

        canvas = (canvas.astype(np.float32) * (1.0 - alpha_rz) + heat_bgr_rz.astype(np.float32) * alpha_rz).astype(np.uint8)

        def m2mini(xm: float, ym: float) -> tuple[int, int]:
            return (
                int(round(xm / 5.18 * (mw - 1))),
                int(round(ym / 6.70 * (mh - 1))),
            )

        white = (245, 245, 245)
        cv2.rectangle(canvas, m2mini(0.0, 0.0), m2mini(5.18, 6.70), white, 2)
        cv2.line(canvas, m2mini(0.0, 1.98), m2mini(5.18, 1.98), white, 2)
        cv2.line(canvas, m2mini(0.0, 5.94), m2mini(5.18, 5.94), white, 2)
        cv2.line(canvas, m2mini(2.59, 1.98), m2mini(2.59, 6.70), white, 2)

        trail_pts = [m2mini(xm, ym) for xm, ym in trail_xy]
        if len(trail_pts) >= 2:
            n_seg = len(trail_pts) - 1
            b1 = n_seg // 3
            b2 = (2 * n_seg) // 3
            bands = [(0, b1, 0.30, 2), (b1, b2, 0.58, 2), (b2, n_seg, 0.88, 3)]
            for s_idx, e_idx, b_alpha, thick in bands:
                if s_idx >= e_idx:
                    continue
                layer = canvas.copy()
                for idx in range(s_idx, e_idx):
                    cv2.line(layer, trail_pts[idx], trail_pts[idx + 1], self.rep_bgr, thick, cv2.LINE_AA)
                cv2.addWeighted(layer, b_alpha, canvas, 1.0 - b_alpha, 0.0, dst=canvas)

        if cur_point and cur_point.valid and cur_point.x_m is not None and cur_point.y_m is not None:
            dot = m2mini(cur_point.x_m, cur_point.y_m)
            cv2.circle(canvas, dot, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, dot, 4, self.rep_bgr, -1, cv2.LINE_AA)

        return canvas

    def render(
        self,
        video: Path,
        track: Iterable[TrackPoint],
        scale: ColorScale,
        output: Path,
    ) -> None:
        points = list(track)
        if not points:
            raise ValueError("Cannot render empty track list")

        output.parent.mkdir(parents=True, exist_ok=True)
        total_out_frames = int(round((self.duration_s / self.speed) * self.fps))

        acc = CourtHeatAccumulator(
            width_m=5.18,
            length_m=6.70,
            cells_per_m=self.cells_per_m,
            sigma_m=self.sigma_m,
            boundary=self.boundary,
        )

        # Open video sequentially once for Pass 2
        with av.open(str(video)) as in_container:
            in_stream = in_container.streams.video[0]
            in_stream.thread_type = "AUTO"
            time_base = float(in_stream.time_base)
            if self.start_s > 0:
                seek_pts = int(max(0.0, self.start_s - 2.0) / time_base)
                in_container.seek(seek_pts, stream=in_stream, any_frame=False, backward=True)
            decoded_iter = in_container.decode(video=0)

            cur_av: Optional[tuple[float, av.VideoFrame, Optional[BgrImage]]] = None
            nxt_av: Optional[tuple[float, av.VideoFrame, Optional[BgrImage]]] = None

            def pull() -> Optional[tuple[float, av.VideoFrame, Optional[BgrImage]]]:
                for fr in decoded_iter:
                    if fr.pts is None:
                        continue
                    return (float(fr.pts * time_base), fr, None)
                return None

            nxt_av = pull()

            with av.open(str(output), mode="w") as out_container:
                tb = Fraction(1, self.fps)
                out_stream = out_container.add_stream("libx264", rate=self.fps)
                out_stream.width = self.width_px
                out_stream.height = self.height_px
                out_stream.pix_fmt = "yuv420p"
                out_stream.time_base = tb
                out_stream.options = {"crf": str(self.crf), "preset": "fast"}

                kin = compute_track_kinematics(
                    points,
                    max_gap_s=self.max_gap_s,
                    active_speed_mps=self.active_speed_mps,
                )
                self.last_pts_mismatches = 0
                self.last_out_frames = total_out_frames
                self.last_valid_frames = 0
                pt_idx = 0
                acc_idx = 0
                tau_prev = 0.0

                for j in range(total_out_frames):
                    tau = min(self.duration_s, (j + 1) * self.speed / float(self.fps))

                    # Accumulate exact fractional dwell overlap in [tau_prev, tau)
                    while acc_idx < len(points):
                        tp = points[acc_idx]
                        seg_s = tp.t_s
                        seg_e = tp.t_s + tp.dt_s
                        if seg_s >= tau:
                            break
                        ov_s = max(tau_prev, seg_s)
                        ov_e = min(tau, seg_e)
                        if ov_e > ov_s:
                            acc.add(tp, ov_e - ov_s)
                        if seg_e <= tau + 1e-9:
                            acc_idx += 1
                        else:
                            break

                    # Display sample with largest t_k < tau
                    while pt_idx + 1 < len(points) and points[pt_idx + 1].t_s < tau:
                        pt_idx += 1
                    cur_tp = points[pt_idx]

                    # Align strictly to inferred source pts_s (no fixed +20ms bias that shifts 25fps frames!)
                    target_pts = cur_tp.pts_s if cur_tp.pts_s is not None else (self.start_s + cur_tp.t_s)
                    while nxt_av is not None and nxt_av[0] <= target_pts + 1e-4:
                        cur_av = nxt_av
                        nxt_av = pull()

                    pts_aligned = (
                        cur_tp.pts_s is not None
                        and cur_av is not None
                        and abs(cur_av[0] - cur_tp.pts_s) <= 2e-3
                    )
                    if cur_tp.valid and not pts_aligned:
                        self.last_pts_mismatches += 1

                    if cur_av is not None:
                        if cur_av[2] is None:
                            cur_av = (cur_av[0], cur_av[1], cur_av[1].to_ndarray(format="bgr24"))
                        frame_bgr = cur_av[2].copy()
                    else:
                        frame_bgr = np.zeros((self.height_px, self.width_px, 3), dtype=np.uint8)

                    if frame_bgr.shape[1] != self.width_px or frame_bgr.shape[0] != self.height_px:
                        sx = self.width_px / float(frame_bgr.shape[1])
                        sy = self.height_px / float(frame_bgr.shape[0])
                        frame_bgr = cv2.resize(frame_bgr, (self.width_px, self.height_px))
                    else:
                        sx = sy = 1.0

                    # Draw detections & foot contact markers ONLY on the exact inferred source frame
                    if cur_tp.valid and pts_aligned and cur_tp.player_xyxy is not None:
                        self.last_valid_frames += 1
                        px1, py1, px2, py2 = cur_tp.player_xyxy
                        _draw_corner_square(
                            frame_bgr,
                            (px1 * sx, py1 * sy, px2 * sx, py2 * sy),
                            self.player_square_scale,
                            self.player_bgr,
                            self.line_width_px,
                            "PLAYER [NEAR]" if cur_tp.source != "player_base" else "PLAYER [EST]",
                        )
                        for fx1, fy1, fx2, fy2 in cur_tp.feet_xyxy:
                            cv2.rectangle(
                                frame_bgr,
                                (int(round(fx1 * sx)), int(round(fy1 * sy))),
                                (int(round(fx2 * sx)), int(round(fy2 * sy))),
                                self.foot_bgr,
                                2,
                            )
                        for cu, cv_y in cur_tp.contacts_uv:
                            cv2.circle(
                                frame_bgr,
                                (int(round(cu * sx)), int(round(cv_y * sy))),
                                5,
                                self.contact_bgr,
                                -1,
                                cv2.LINE_AA,
                            )
                        if cur_tp.x_m is not None and cur_tp.y_m is not None:
                            rep_uv = warp_points([(cur_tp.x_m, cur_tp.y_m)], self.homography.h_m2px)[0]
                            cv2.drawMarker(
                                frame_bgr,
                                (int(round(rep_uv[0] * sx)), int(round(rep_uv[1] * sy))),
                                self.rep_bgr,
                                cv2.MARKER_CROSS,
                                18,
                                2,
                            )

                    # Top-left HUD
                    cv2.rectangle(frame_bgr, (16, 16), (520, 140), (15, 20, 25), -1)
                    mm, ss = divmod(int(cur_tp.t_s), 60)
                    tot_m, tot_s = divmod(int(self.duration_s), 60)
                    xy_txt = (
                        f"X={cur_tp.x_m:.2f}m  Y={cur_tp.y_m:.2f}m"
                        if cur_tp.valid and cur_tp.x_m is not None and cur_tp.y_m is not None
                        else "X=--  Y=--"
                    )
                    cur_speed = kin.speed_adjacent_mps[pt_idx]
                    cur_dist = kin.cum_distance_adjacent_m[pt_idx]
                    spd_txt = f"{cur_speed:4.2f} m/s" if (cur_tp.valid and cur_speed is not None) else "--"
                    cv2.putText(
                        frame_bgr,
                        f"TIME {mm:02d}:{ss:02d} / {tot_m:02d}:{tot_s:02d}  ({self.speed:.0f}x)",
                        (28, 46),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame_bgr,
                        f"{xy_txt}  |  {cur_tp.status.upper()} ({cur_tp.source})",
                        (28, 82),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        self.rep_bgr if cur_tp.valid else (90, 140, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        frame_bgr,
                        f"SPEED {spd_txt}  |  DIST {cur_dist:6.1f} m",
                        (28, 118),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (210, 230, 245),
                        2,
                        cv2.LINE_AA,
                    )

                    # Top-right progressive minimap with ~2.5s fading trajectory trail
                    trail_pts: list[tuple[float, float]] = []
                    prev_trail_t = cur_tp.t_s
                    for k in range(pt_idx, -1, -1):
                        pt_k = points[k]
                        if cur_tp.t_s - pt_k.t_s > 2.5 or pt_k.shot_id != cur_tp.shot_id:
                            break
                        if pt_k.status in ("off_view", "replay", "drift", "out_of_margin"):
                            break
                        if pt_k.valid and pt_k.x_m is not None and pt_k.y_m is not None:
                            if prev_trail_t - pt_k.t_s > self.max_gap_s + 1e-4:
                                break
                            trail_pts.append((pt_k.x_m, pt_k.y_m))
                            prev_trail_t = pt_k.t_s
                    trail_pts.reverse()
                    mini = self._draw_minimap(acc, scale, cur_tp, trail_pts)
                    x_off = self.width_px - self.margin_px - self.minimap_width_px
                    y_off = self.margin_px
                    cv2.rectangle(
                        frame_bgr,
                        (x_off - 3, y_off - 3),
                        (x_off + self.minimap_width_px + 3, y_off + self.mini_h_px + 3),
                        (255, 255, 255),
                        2,
                    )
                    frame_bgr[y_off : y_off + self.mini_h_px, x_off : x_off + self.minimap_width_px] = mini

                    av_out = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
                    av_out = av_out.reformat(format="yuv420p")
                    av_out.pts = j
                    av_out.time_base = tb
                    for pkt in out_stream.encode(av_out):
                        out_container.mux(pkt)

                    tau_prev = tau

                for pkt in out_stream.encode():
                    out_container.mux(pkt)
