"""Foot-to-court contact point projection and multi-foot stance fusion."""

from __future__ import annotations

import math

from .calibration import warp_points
from .types import Athlete, Candidate, Homography


class CourtContactEstimator:
    """Project each detected shoe bottom-center to court meters before fusing."""

    def __init__(
        self,
        max_stance_m: float = 2.20,
        edge_margin_px: float = 4.0,
    ) -> None:
        self.max_stance_m = float(max_stance_m)
        self.edge_margin_px = float(edge_margin_px)

    def estimate(self, athlete: Athlete, h: Homography) -> Candidate:
        feet = athlete.feet
        if len(feet) >= 2:
            uv1 = ((feet[0].xyxy_px[0] + feet[0].xyxy_px[2]) / 2.0, feet[0].xyxy_px[3])
            uv2 = ((feet[1].xyxy_px[0] + feet[1].xyxy_px[2]) / 2.0, feet[1].xyxy_px[3])
            try:
                pts_m = warp_points([uv1, uv2], h.h_px2m)
                x1, y1 = float(pts_m[0, 0]), float(pts_m[0, 1])
                x2, y2 = float(pts_m[1, 0]), float(pts_m[1, 1])
                stance = math.hypot(x2 - x1, y2 - y1)
                if stance <= self.max_stance_m:
                    return Candidate(
                        contacts_uv=(uv1, uv2),
                        source="two_feet",
                        x_raw_m=(x1 + x2) / 2.0,
                        y_raw_m=(y1 + y2) / 2.0,
                    )
                # Keep higher-confidence foot if stance exceeds physical limit
                return Candidate(
                    contacts_uv=(uv1,),
                    source="one_foot",
                    x_raw_m=x1,
                    y_raw_m=y1,
                )
            except ValueError:
                pass

        if len(feet) == 1:
            uv1 = ((feet[0].xyxy_px[0] + feet[0].xyxy_px[2]) / 2.0, feet[0].xyxy_px[3])
            try:
                pt_m = warp_points([uv1], h.h_px2m)[0]
                return Candidate(
                    contacts_uv=(uv1,),
                    source="one_foot",
                    x_raw_m=float(pt_m[0]),
                    y_raw_m=float(pt_m[1]),
                )
            except ValueError:
                pass

        # Fallback to player bbox bottom-center if not truncated at frame bottom edge
        px1, _, px2, py2 = athlete.player.xyxy_px
        if py2 >= h.image_height_px - self.edge_margin_px:
            return Candidate(contacts_uv=(), source="none", x_raw_m=None, y_raw_m=None)

        uv_base = ((px1 + px2) / 2.0, py2)
        try:
            pt_m = warp_points([uv_base], h.h_px2m)[0]
            return Candidate(
                contacts_uv=(uv_base,),
                source="player_base",
                x_raw_m=float(pt_m[0]),
                y_raw_m=float(pt_m[1]),
            )
        except ValueError:
            return Candidate(contacts_uv=(), source="none", x_raw_m=None, y_raw_m=None)
