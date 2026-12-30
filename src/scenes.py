"""Scene-cut, replay, and camera-anchor gate across the 10-minute match window."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .curation import load_excluded_intervals
from .types import BgrImage, Frame, Homography, SceneState
from .video import _hsv_histogram


class BadmintonSceneGate:
    """Combine manual interval overrides, HSV cut checks, and court-line anchors."""

    def __init__(
        self,
        reference_bgr: BgrImage,
        homography: Homography,
        intervals_csv: Optional[Path] = None,
        hsv_cut_distance: float = 0.55,
        min_anchor_matches: int = 3,
        anchor_ncc_min: float = 0.72,
        resume_checks: int = 3,
        patch_half_px: int = 28,
    ) -> None:
        self.intervals = load_excluded_intervals(intervals_csv) if intervals_csv else []
        self.hsv_cut_distance = float(hsv_cut_distance)
        self.min_anchor_matches = int(min_anchor_matches)
        self.anchor_ncc_min = float(anchor_ncc_min)
        self.resume_checks = int(resume_checks)
        self.patch_half_px = int(patch_half_px)

        self._prev_hist: Optional[np.ndarray] = None
        self._in_cut: bool = False
        self._had_valid: bool = False
        self._shot_idx: int = 1
        self._resume_streak: int = 0

        # Build fixed court-line intersection anchor templates from reference frame
        # (including far short service and center-T points so low-angle crops or player occlusion never drop < 3 matches)
        from .calibration import warp_points

        corners_m = [
            (0.0, 1.98),
            (5.18, 1.98),
            (5.18, 6.70),
            (0.0, 6.70),
            (2.59, 1.98),
            (0.0, -1.98),
            (5.18, -1.98),
            (2.59, -1.98),
        ]
        corners_uv = warp_points(corners_m, homography.h_m2px)
        ref_gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
        h_img, w_img = ref_gray.shape[:2]

        self._anchors: list[tuple[int, int, np.ndarray]] = []
        r = self.patch_half_px
        for u_f, v_f in corners_uv:
            u, v = int(round(float(u_f))), int(round(float(v_f)))
            if r <= u < w_img - r and r <= v < h_img - r:
                patch = ref_gray[v - r : v + r, u - r : u + r].copy()
                if float(np.std(patch)) >= 5.0:
                    self._anchors.append((u, v, patch))
        self.insufficient_anchors: bool = len(self._anchors) < self.min_anchor_matches

    def _current_shot_id(self) -> str:
        return f"shot_{self._shot_idx:04d}"

    def _enter_cut(self) -> None:
        if not self._in_cut and self._had_valid:
            self._shot_idx += 1
        self._in_cut = True
        self._resume_streak = 0

    def _count_anchor_matches(self, bgr: BgrImage) -> tuple[int, float]:
        if not self._anchors:
            return 0, 0.0
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h_img, w_img = gray.shape[:2]
        r = self.patch_half_px
        pad = 16
        matches = 0
        scores: list[float] = []
        for u, v, tmpl in self._anchors:
            x1 = max(0, u - r - pad)
            y1 = max(0, v - r - pad)
            x2 = min(w_img, u + r + pad)
            y2 = min(h_img, v + r + pad)
            search = gray[y1:y2, x1:x2]
            if search.shape[0] < tmpl.shape[0] or search.shape[1] < tmpl.shape[1]:
                continue
            if float(np.std(search)) < 3.0:
                continue
            res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            mv = float(max_val)
            scores.append(mv)
            if mv >= self.anchor_ncc_min:
                matches += 1
        med = float(np.median(scores)) if scores else 0.0
        return matches, med

    def classify(self, frame: Frame) -> SceneState:
        for s, e, reason in self.intervals:
            if s <= frame.t_s < e:
                self._enter_cut()
                status = "replay" if "replay" in reason.lower() else ("drift" if "drift" in reason.lower() else "off_view")
                return SceneState(status=status, reason=f"override:{reason}", shot_id=self._current_shot_id())  # type: ignore[arg-type]

        hist = _hsv_histogram(frame.image_bgr)
        hsv_dist = (
            0.0
            if self._prev_hist is None
            else float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        )
        self._prev_hist = hist

        if self.insufficient_anchors:
            self._enter_cut()
            return SceneState(
                status="off_view",
                reason="insufficient_anchors",
                shot_id=self._current_shot_id(),
                anchor_matches=0,
                hsv_distance=hsv_dist,
            )

        matches, med_ncc = self._count_anchor_matches(frame.image_bgr)
        anchors_ok = matches >= self.min_anchor_matches

        if hsv_dist > self.hsv_cut_distance or not anchors_ok:
            self._enter_cut()
            return SceneState(
                status="off_view",
                reason="hsv_cut" if hsv_dist > self.hsv_cut_distance else "anchor_loss",
                shot_id=self._current_shot_id(),
                anchor_matches=matches,
                hsv_distance=hsv_dist,
            )

        if self._in_cut:
            # Cross-dissolve guard: stay in resume_wait while frame histogram still fades or anchors remain weak
            min_resume_ncc = max(self.anchor_ncc_min + 0.04, 0.76)
            if hsv_dist > 0.045 or med_ncc < min_resume_ncc:
                self._resume_streak = 0
                return SceneState(
                    status="off_view",
                    reason="resume_wait",
                    shot_id=self._current_shot_id(),
                    anchor_matches=matches,
                    hsv_distance=hsv_dist,
                )
            self._resume_streak += 1
            if self._resume_streak < self.resume_checks:
                return SceneState(
                    status="off_view",
                    reason="resume_wait",
                    shot_id=self._current_shot_id(),
                    anchor_matches=matches,
                    hsv_distance=hsv_dist,
                )
            self._in_cut = False

        self._had_valid = True
        return SceneState(
            status="valid",
            reason="ok",
            shot_id=self._current_shot_id(),
            anchor_matches=matches,
            hsv_distance=hsv_dist,
        )
