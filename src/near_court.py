"""Near-court singles player selection and foot bounding-box association."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np

from .calibration import warp_points
from .types import Athlete, Detection, Homography, TrackPoint


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


class SinglesNearCourtSelector:
    """Filter detections to the single near-court athlete and up to two feet (2-stage confidence)."""

    def __init__(
        self,
        player_conf: float = 0.45,
        foot_conf: float = 0.25,
        player_low_conf: float = 0.25,
        foot_low_conf: float = 0.15,
        court_width_m: float = 5.18,
        court_length_m: float = 6.70,
        margin_side_back_m: float = 0.60,
        margin_net_m: float = 0.10,
        foot_bottom_fraction: float = 0.45,
        expand_x_fraction: float = 0.15,
        expand_bottom_fraction: float = 0.08,
        duplicate_foot_iou: float = 0.60,
        max_feet: int = 2,
    ) -> None:
        self.player_conf = float(player_conf)
        self.foot_conf = float(foot_conf)
        self.player_low_conf = float(player_low_conf)
        self.foot_low_conf = float(foot_low_conf)
        self.court_width_m = float(court_width_m)
        self.court_length_m = float(court_length_m)
        self.margin_side_back_m = float(margin_side_back_m)
        self.margin_net_m = float(margin_net_m)
        self.foot_bottom_fraction = float(foot_bottom_fraction)
        self.expand_x_fraction = float(expand_x_fraction)
        self.expand_bottom_fraction = float(expand_bottom_fraction)
        self.duplicate_foot_iou = float(duplicate_foot_iou)
        self.max_feet = int(max_feet)
        self.last_reject_reason: str = "no_near_player"

    def _in_near_zone(self, det: Detection, h: Homography) -> Optional[tuple[float, float]]:
        x1, _, x2, y2 = det.xyxy_px
        u, v = (x1 + x2) / 2.0, y2
        try:
            xm, ym = warp_points([(u, v)], h.h_px2m)[0]
        except ValueError:
            return None
        if (
            -self.margin_side_back_m <= xm <= self.court_width_m + self.margin_side_back_m
            and -self.margin_net_m <= ym <= self.court_length_m + self.margin_side_back_m
        ):
            return float(xm), float(ym)
        return None

    def select(
        self,
        boxes: Sequence[Detection],
        h: Homography,
        previous: Optional[TrackPoint],
    ) -> Optional[Athlete]:
        has_prev = (
            previous is not None
            and previous.valid
            and previous.x_m is not None
            and previous.y_m is not None
        )

        # Stage 1: High-confidence near-court player selection
        stage1_players = [b for b in boxes if b.cls == 0 and b.conf >= self.player_conf]
        candidates: list[tuple[Detection, tuple[float, float]]] = []
        for p in stage1_players:
            pos = self._in_near_zone(p, h)
            if pos is not None:
                candidates.append((p, pos))

        if not candidates and not (has_prev and self.player_low_conf < self.player_conf):
            near_bottom_players = [p for p in stage1_players if p.xyxy_px[3] >= 0.56 * h.image_height_px]
            self.last_reject_reason = "out_of_margin" if near_bottom_players else "no_near_player"
            return None

        chosen_player: Optional[Detection] = None
        if candidates:
            if has_prev:
                assert previous is not None and previous.x_m is not None and previous.y_m is not None
                prev_xy = np.array([previous.x_m, previous.y_m], dtype=np.float64)

                def track_score(item: tuple[Detection, tuple[float, float]]) -> float:
                    det, (xm, ym) = item
                    dist = float(np.linalg.norm(np.array([xm, ym]) - prev_xy))
                    iou = _bbox_iou(det.xyxy_px, previous.player_xyxy) if previous.player_xyxy else 0.0
                    return -dist + 1.2 * iou + 0.4 * det.conf

                chosen_player, _ = max(candidates, key=track_score)
            else:
                def init_score(item: tuple[Detection, tuple[float, float]]) -> float:
                    det, (_, ym) = item
                    area = max(1.0, (det.xyxy_px[2] - det.xyxy_px[0]) * (det.xyxy_px[3] - det.xyxy_px[1]))
                    return det.conf * 2.0 + ym * 0.25 + (area / 50000.0)

                chosen_player, _ = max(candidates, key=init_score)
        elif has_prev and self.player_low_conf < self.player_conf:
            # Stage 2: Low-confidence player recovery strictly gated by spatial continuity
            assert previous is not None and previous.x_m is not None and previous.y_m is not None
            prev_xy = np.array([previous.x_m, previous.y_m], dtype=np.float64)
            stage2_cands: list[tuple[float, Detection]] = []
            for p in boxes:
                if p.cls != 0 or not (self.player_low_conf <= p.conf < self.player_conf):
                    continue
                pos = self._in_near_zone(p, h)
                if pos is None:
                    continue
                dist = float(np.linalg.norm(np.array(pos) - prev_xy))
                iou = _bbox_iou(p.xyxy_px, previous.player_xyxy) if previous.player_xyxy else 0.0
                if dist <= 1.25 or iou >= 0.25:
                    stage2_cands.append((-dist + 1.2 * iou + 0.4 * p.conf, p))
            if stage2_cands:
                _, chosen_player = max(stage2_cands, key=lambda t: t[0])

        if chosen_player is None:
            near_bottom_players = [
                b for b in boxes if b.cls == 0 and b.conf >= self.player_conf and b.xyxy_px[3] >= 0.56 * h.image_height_px
            ]
            self.last_reject_reason = "out_of_margin" if near_bottom_players else "no_near_player"
            return None
        self.last_reject_reason = "ok"

        px1, py1, px2, py2 = chosen_player.xyxy_px
        pw = max(1.0, px2 - px1)
        ph = max(1.0, py2 - py1)
        roi_x1 = px1 - self.expand_x_fraction * pw
        roi_x2 = px2 + self.expand_x_fraction * pw
        roi_y1 = py2 - self.foot_bottom_fraction * ph
        roi_y2 = py2 + self.expand_bottom_fraction * ph

        # Stage 1: High-confidence foot boxes within standard lower-body ROI
        high_feet = sorted(
            (b for b in boxes if b.cls == 1 and b.conf >= self.foot_conf),
            key=lambda d: d.conf,
            reverse=True,
        )
        matched: list[Detection] = []
        for f in high_feet:
            fcx = (f.xyxy_px[0] + f.xyxy_px[2]) / 2.0
            fcy = (f.xyxy_px[1] + f.xyxy_px[3]) / 2.0
            if not (roi_x1 <= fcx <= roi_x2 and roi_y1 <= fcy <= roi_y2):
                continue
            if any(_bbox_iou(f.xyxy_px, prev_f.xyxy_px) > self.duplicate_foot_iou for prev_f in matched):
                continue
            matched.append(f)
            if len(matched) >= self.max_feet:
                break

        # Stage 2: Low-confidence foot recovery in tighter shoe/ankle ROI when < max_feet found
        if len(matched) < self.max_feet and self.foot_low_conf < self.foot_conf:
            tight_x1 = px1 - min(0.08, self.expand_x_fraction) * pw
            tight_x2 = px2 + min(0.08, self.expand_x_fraction) * pw
            tight_y1 = py2 - min(0.28, self.foot_bottom_fraction) * ph
            tight_y2 = py2 + min(0.06, self.expand_bottom_fraction) * ph
            low_feet = sorted(
                (b for b in boxes if b.cls == 1 and self.foot_low_conf <= b.conf < self.foot_conf),
                key=lambda d: d.conf,
                reverse=True,
            )
            for f in low_feet:
                fcx = (f.xyxy_px[0] + f.xyxy_px[2]) / 2.0
                fcy = (f.xyxy_px[1] + f.xyxy_px[3]) / 2.0
                if not (tight_x1 <= fcx <= tight_x2 and tight_y1 <= fcy <= tight_y2):
                    continue
                if any(_bbox_iou(f.xyxy_px, prev_f.xyxy_px) > self.duplicate_foot_iou for prev_f in matched):
                    continue
                matched.append(f)
                if len(matched) >= self.max_feet:
                    break

        return Athlete(player=chosen_player, feet=tuple(matched))
