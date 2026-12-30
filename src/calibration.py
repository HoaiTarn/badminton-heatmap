"""Planar court homography fitting, held-out verification, and reprojection overlay."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from .types import BgrImage, ErrorReport, Homography, Landmark, PointError


@dataclass(frozen=True, slots=True)
class AutoCalibrationResult:
    """Result of automatic court line detection, homography fitting, and held-out validation."""

    homography: Homography
    fit_points: tuple[Landmark, ...]
    check_points: tuple[Landmark, ...]
    fit_report: ErrorReport
    check_report: ErrorReport
    template_score: float


def warp_points(points: Sequence[tuple[float, float]] | NDArray[np.float64], matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project 2D points through a 3x3 homography while guarding against degenerate w."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    ones = np.ones((len(pts), 1), dtype=np.float64)
    homog = np.hstack([pts, ones])
    proj = homog @ matrix.T
    w = proj[:, 2]
    if np.any(np.abs(w) < 1e-8) or not np.all(np.isfinite(proj)):
        raise ValueError("Degenerate homography projection (homogeneous w near zero or non-finite)")
    return proj[:, :2] / w[:, None]


def _has_collinear_triplet(pts: NDArray[np.float64], tol: float = 1e-4) -> bool:
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                area2 = abs(
                    (pts[j, 0] - pts[i, 0]) * (pts[k, 1] - pts[i, 1])
                    - (pts[j, 1] - pts[i, 1]) * (pts[k, 0] - pts[i, 0])
                )
                if area2 <= tol:
                    return True
    return False


class CourtCalibrator:
    """Fit and validate BWF singles half-court planar homography."""

    def __init__(
        self,
        image_width_px: int,
        image_height_px: int,
        ransac_px: float = 4.0,
        min_inliers: int = 4,
    ) -> None:
        self.image_width_px = image_width_px
        self.image_height_px = image_height_px
        self.ransac_px = ransac_px
        self.min_inliers = min_inliers

    def fit(self, fit_points: Sequence[Landmark]) -> Homography:
        req = max(4, self.min_inliers)
        if len(fit_points) < req:
            raise ValueError(f"At least {req} fit landmarks required (min_inliers={self.min_inliers}), got {len(fit_points)}")

        xy = np.asarray([(p.x_m, p.y_m) for p in fit_points], dtype=np.float64)
        uv = np.asarray([(p.u_px, p.v_px) for p in fit_points], dtype=np.float64)

        # Reject duplicate coordinates
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                if np.linalg.norm(xy[i] - xy[j]) < 1e-4 or np.linalg.norm(uv[i] - uv[j]) < 1.0:
                    raise ValueError(f"Duplicate landmarks detected: {fit_points[i].id} and {fit_points[j].id}")

        if len(fit_points) == 4:
            if _has_collinear_triplet(xy, tol=1e-3) or _has_collinear_triplet(uv, tol=10.0):
                raise ValueError("Degenerate 4-point configuration: collinear points detected")
            h_m2px = cv2.getPerspectiveTransform(xy.astype(np.float32), uv.astype(np.float32)).astype(np.float64)
            inlier_mask = (True, True, True, True)
        else:
            h_m2px, mask = cv2.findHomography(xy, uv, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_px)
            if h_m2px is None or mask is None:
                raise ValueError("cv2.findHomography failed to find a valid matrix")
            inliers = [bool(m[0]) for m in mask]
            if sum(inliers) < self.min_inliers:
                raise ValueError(f"Insufficient RANSAC inliers: {sum(inliers)} < {self.min_inliers}")
            inlier_mask = tuple(inliers)

        det = float(np.linalg.det(h_m2px))
        if abs(det) < 1e-9 or not np.all(np.isfinite(h_m2px)):
            raise ValueError("Fitted homography matrix is singular or non-finite")
        h_px2m = np.linalg.inv(h_m2px)

        # Verify court orientation (left < right in u, net Y=0 above baseline Y=6.70 in v)
        corners_uv = warp_points([(0.0, 0.0), (5.18, 0.0), (5.18, 6.70), (0.0, 6.70)], h_m2px)
        if corners_uv[0, 0] >= corners_uv[1, 0] or corners_uv[3, 0] >= corners_uv[2, 0]:
            raise ValueError("Invalid left/right court orientation; check landmark X coordinates")
        if corners_uv[0, 1] >= corners_uv[3, 1] or corners_uv[1, 1] >= corners_uv[2, 1]:
            raise ValueError("Invalid net-to-baseline court orientation; check landmark Y coordinates")

        return Homography(
            h_m2px=h_m2px,
            h_px2m=h_px2m,
            inlier_mask=inlier_mask,
            image_width_px=self.image_width_px,
            image_height_px=self.image_height_px,
            landmark_ids=tuple(p.id for p in fit_points),
        )

    def check(
        self,
        h: Homography,
        held_out: Sequence[Landmark],
        require_observed: bool = False,
        fit_points: Optional[Sequence[Landmark]] = None,
    ) -> ErrorReport:
        if not held_out:
            raise ValueError("At least 1 held-out landmark is required for check()")
        if require_observed:
            bad_origins = [(p.id, p.origin) for p in held_out if p.origin not in ("observed", "manual")]
            if bad_origins:
                raise ValueError(f"Observed/manual check landmarks required; rejected invalid/projected origin: {bad_origins}")

        xy = np.asarray([(p.x_m, p.y_m) for p in held_out], dtype=np.float64)
        uv = np.asarray([(p.u_px, p.v_px) for p in held_out], dtype=np.float64)
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                if np.linalg.norm(xy[i] - xy[j]) < 1e-4 or np.linalg.norm(uv[i] - uv[j]) < 2.0:
                    raise ValueError(f"Duplicate check landmarks detected: {held_out[i].id} and {held_out[j].id}")
        if fit_points:
            fit_xy = np.asarray([(p.x_m, p.y_m) for p in fit_points], dtype=np.float64)
            fit_uv = np.asarray([(p.u_px, p.v_px) for p in fit_points], dtype=np.float64)
            for i, p_chk in enumerate(held_out):
                for j, p_fit in enumerate(fit_points):
                    if np.linalg.norm(xy[i] - fit_xy[j]) < 1e-4 or np.linalg.norm(uv[i] - fit_uv[j]) < 2.0:
                        raise ValueError(
                            f"Check landmark '{p_chk.id}' duplicates fit landmark '{p_fit.id}' coordinates"
                        )

        pred_uv = warp_points(xy, h.h_m2px)
        pred_xy = warp_points(uv, h.h_px2m)

        errs_px = np.linalg.norm(pred_uv - uv, axis=1)
        errs_m = np.linalg.norm(pred_xy - xy, axis=1)

        per_point = tuple(
            PointError(
                id=p.id,
                split=p.split,
                err_px=float(errs_px[i]),
                err_m=float(errs_m[i]),
            )
            for i, p in enumerate(held_out)
        )

        return ErrorReport(
            split=held_out[0].split,
            count=len(held_out),
            mean_px=float(np.mean(errs_px)),
            rmse_px=float(np.sqrt(np.mean(errs_px**2))),
            max_px=float(np.max(errs_px)),
            mean_m=float(np.mean(errs_m)),
            rmse_m=float(np.sqrt(np.mean(errs_m**2))),
            max_m=float(np.max(errs_m)),
            per_point=per_point,
        )


def load_landmarks_json(path: Path) -> tuple[list[Landmark], list[Landmark]]:
    """Load fit and check landmarks from configs/court_points.json with strict origin validation."""
    data = json.loads(path.read_text(encoding="utf-8"))
    method = str(data.get("method", "")).lower()
    fit_pts: list[Landmark] = []
    check_pts: list[Landmark] = []
    for item in data["landmarks"]:
        raw_origin = item.get("origin")
        if raw_origin is None:
            origin = "manual" if method == "manual" else "unknown"
        else:
            origin = str(raw_origin)
        if origin not in ("observed", "manual", "projected", "unknown"):
            raise ValueError(f"Unsupported landmark origin '{origin}' on '{item.get('id')}'")
        lm = Landmark(
            id=str(item["id"]),
            x_m=float(item["x_m"]),
            y_m=float(item["y_m"]),
            u_px=float(item["u_px"]),
            v_px=float(item["v_px"]),
            split=str(item.get("split", "fit")),  # type: ignore[arg-type]
            origin=origin,  # type: ignore[arg-type]
        )
        if lm.split == "check":
            check_pts.append(lm)
        else:
            fit_pts.append(lm)
    return fit_pts, check_pts


def save_homography_json(
    h: Homography,
    path: Path,
    source_video: Optional[str] = None,
    metadata: Optional[dict[str, object]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "image_width_px": h.image_width_px,
        "image_height_px": h.image_height_px,
        "landmark_ids": list(h.landmark_ids),
        "inlier_mask": list(h.inlier_mask),
        "h_m2px": h.h_m2px.tolist(),
        "h_px2m": h.h_px2m.tolist(),
    }
    if source_video:
        payload["source_video"] = source_video
    if metadata:
        payload.update(metadata)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_homography_json(path: Path) -> Homography:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return Homography(
        h_m2px=np.asarray(payload["h_m2px"], dtype=np.float64),
        h_px2m=np.asarray(payload["h_px2m"], dtype=np.float64),
        inlier_mask=tuple(bool(x) for x in payload["inlier_mask"]),
        image_width_px=int(payload["image_width_px"]),
        image_height_px=int(payload["image_height_px"]),
        landmark_ids=tuple(payload.get("landmark_ids", [])),
    )


def save_reprojection_csv(reports: Sequence[ErrorReport], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "id", "err_px", "err_m"])
        for rep in reports:
            for pt in rep.per_point:
                writer.writerow([pt.split, pt.id, f"{pt.err_px:.3f}", f"{pt.err_m:.4f}"])


def draw_calibration_overlay(
    image_bgr: BgrImage,
    h: Homography,
    fit_points: Sequence[Landmark],
    check_points: Sequence[Landmark],
    output_path: Path,
) -> None:
    """Reproject BWF singles half-court lines onto original image for visual inspection."""
    canvas = image_bgr.copy()
    line_segments = [
        ((0.0, 0.0), (5.18, 0.0)),      # net projection
        ((0.0, 1.98), (5.18, 1.98)),    # short service line
        ((0.0, 4.72), (5.18, 4.72)),    # rear analysis boundary
        ((0.0, 6.70), (5.18, 6.70)),    # back boundary line
        ((0.0, 0.0), (0.0, 6.70)),      # left singles sideline
        ((5.18, 0.0), (5.18, 6.70)),    # right singles sideline
        ((2.59, 1.98), (2.59, 6.70)),   # center line
    ]
    for p1, p2 in line_segments:
        # Sample intermediate points along line for crisp alignment inspection
        ts = np.linspace(0.0, 1.0, 20)
        pts_m = [(p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])) for t in ts]
        pts_px = warp_points(pts_m, h.h_m2px).astype(np.int32)
        is_dashed = abs(p1[1] - 4.72) < 1e-3 and abs(p2[1] - 4.72) < 1e-3
        color = (255, 180, 0) if is_dashed else (0, 255, 120)
        for i in range(len(pts_px) - 1):
            if is_dashed and i % 2 == 1:
                continue
            cv2.line(canvas, tuple(pts_px[i]), tuple(pts_px[i + 1]), color, 2, cv2.LINE_AA)

    for lm in fit_points:
        pt = (int(round(lm.u_px)), int(round(lm.v_px)))
        cv2.circle(canvas, pt, 6, (0, 255, 0), -1)
        cv2.putText(canvas, lm.id, (pt[0] + 8, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    for lm in check_points:
        pt = (int(round(lm.u_px)), int(round(lm.v_px)))
        cv2.drawMarker(canvas, pt, (0, 230, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(canvas, f"{lm.id} (chk)", (pt[0] + 8, pt[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)


def _line_from_points(pts: NDArray[np.float64], weights: Optional[NDArray[np.float64]] = None) -> tuple[float, float, float]:
    """Fit normalized line (nx, ny, d) satisfying nx*u + ny*v + d = 0."""
    if len(pts) < 2:
        raise ValueError("Need at least 2 points to fit a line")
    if weights is not None and len(pts) >= 2:
        w = np.maximum(weights, 1e-3)
        w_sum = float(np.sum(w))
        mean = np.sum(pts * w[:, None], axis=0) / w_sum
        centered = pts - mean
        cov = (centered * w[:, None]).T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        direction = eigvecs[:, int(np.argmax(eigvals))]
        vx, vy = float(direction[0]), float(direction[1])
        ux, uy = float(mean[0]), float(mean[1])
    else:
        fitted = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).reshape(4)
        vx, vy, ux, uy = (float(x) for x in fitted)
    nx, ny = -vy, vx
    norm = float(np.hypot(nx, ny))
    if norm < 1e-12:
        raise ValueError("Degenerate fitted line")
    nx, ny = nx / norm, ny / norm
    if ny < 0 or (abs(ny) < 1e-6 and nx < 0):
        nx, ny = -nx, -ny
    d = -(nx * ux + ny * uy)
    return nx, ny, d


def _intersect_lines(l1: tuple[float, float, float], l2: tuple[float, float, float]) -> Optional[tuple[float, float]]:
    """Intersect two lines nx*u + ny*v + d = 0."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-7:
        return None
    u = (b1 * c2 - b2 * c1) / det
    v = (c1 * a2 - c2 * a1) / det
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return float(u), float(v)


def _eval_u_at_v(line: tuple[float, float, float], v: float) -> Optional[float]:
    nx, ny, d = line
    if abs(nx) < 1e-6:
        return None
    return -(ny * v + d) / nx


def _eval_v_at_u(line: tuple[float, float, float], u: float) -> Optional[float]:
    nx, ny, d = line
    if abs(ny) < 1e-6:
        return None
    return -(nx * u + d) / ny


def _extract_court_line_maps(bgr: BgrImage) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.float32]]:
    """Return clean binary Hough segment mask, response image, and Chamfer distance map."""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k_sz = max(9, int(round(17 * w / 1920.0)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
    sat = hls[..., 2]

    # Court lines are locally brighter than mat and relatively low saturation (or strong tophat)
    raw_mask = (((tophat >= 20) & (gray >= 110) & (sat <= 135)) | (tophat >= 36)).astype(np.uint8) * 255
    raw_mask[: int(0.14 * h), :] = 0
    raw_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

    min_len = max(24, int(round(0.040 * w)))
    max_gap = max(8, int(round(0.015 * w)))
    thresh = max(30, int(round(0.025 * w)))
    segs = cv2.HoughLinesP(raw_mask, 1, np.pi / 180.0, threshold=thresh, minLineLength=min_len, maxLineGap=max_gap)

    seg_mask = np.zeros((h, w), dtype=np.uint8)
    if segs is not None:
        thick = max(2, int(round(2.5 * w / 1920.0)))
        for x1, y1, x2, y2 in segs.reshape(-1, 4):
            cv2.line(seg_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, thick)

    inv = np.where(seg_mask > 0, 0, 255).astype(np.uint8)
    dist_map = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32)
    dist_map = np.minimum(dist_map, max(12.0, 0.010 * w))
    return seg_mask, tophat.astype(np.float32), dist_map


def _cluster_court_lines(
    seg_mask: NDArray[np.uint8], w: int, h: int
) -> tuple[list[tuple[float, tuple[float, float, float]]], list[tuple[float, tuple[float, float, float]]], list[tuple[float, tuple[float, float, float]]]]:
    """Extract and cluster horizontal, left-sloping, and right-sloping court line candidates."""
    min_len = max(24, int(round(0.040 * w)))
    max_gap = max(10, int(round(0.020 * w)))
    thresh = max(30, int(round(0.025 * w)))
    segs = cv2.HoughLinesP(seg_mask, 1, np.pi / 180.0, threshold=thresh, minLineLength=min_len, maxLineGap=max_gap)
    if segs is None:
        return [], [], []

    horiz_raw: list[tuple[float, float, float, float, float, float]] = []
    vert_raw: list[tuple[float, float, float, float, float, float, float]] = []

    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 12.0:
            continue
        ang = abs(float(np.degrees(np.arctan2(dy, dx))))
        if ang > 90.0:
            ang = 180.0 - ang
        if ang <= 10.0:
            line = _line_from_points(np.array([[x1, y1], [x2, y2]], dtype=np.float64))
            vmid = _eval_v_at_u(line, w * 0.5)
            if vmid is None or not (0.22 * h <= vmid <= 0.992 * h):
                continue
            slope = -line[0] / line[1]
            horiz_raw.append((length, vmid, slope, float(x1), float(y1), float(x2)))
            # store segment endpoints cleanly below
        elif 25.0 <= ang <= 89.5:
            line = _line_from_points(np.array([[x1, y1], [x2, y2]], dtype=np.float64))
            ubot = _eval_u_at_v(line, h * 0.90)
            utop = _eval_u_at_v(line, h * 0.45)
            if ubot is None or utop is None:
                continue
            if not (-0.15 * w <= ubot <= 1.15 * w):
                continue
            vert_raw.append((length, ubot, utop, float(x1), float(y1), float(x2), float(y2)))

    # Re-collect horizontal endpoints cleanly for clustering
    horiz_segs: list[tuple[float, float, float, tuple[float, float], tuple[float, float]]] = []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 12.0:
            continue
        ang = abs(float(np.degrees(np.arctan2(dy, dx))))
        if ang > 90.0:
            ang = 180.0 - ang
        if ang <= 10.0:
            line = _line_from_points(np.array([[x1, y1], [x2, y2]], dtype=np.float64))
            vmid = _eval_v_at_u(line, w * 0.5)
            if vmid is not None and (0.22 * h <= vmid <= 0.992 * h):
                slope = -line[0] / line[1]
                horiz_segs.append((length, vmid, slope, (float(x1), float(y1)), (float(x2), float(y2))))

    h_tol = max(6.0, 0.008 * h)
    horiz_clusters: list[list[tuple[float, float, float, tuple[float, float], tuple[float, float]]]] = []
    for item in sorted(horiz_segs, key=lambda t: t[0], reverse=True):
        placed = False
        for cl in horiz_clusters:
            if abs(item[1] - cl[0][1]) <= h_tol and abs(item[2] - cl[0][2]) <= 0.035:
                cl.append(item)
                placed = True
                break
        if not placed:
            horiz_clusters.append([item])

    horiz_lines: list[tuple[float, tuple[float, float, float]]] = []
    for cl in horiz_clusters:
        tot_len = sum(it[0] for it in cl)
        if tot_len < max(40.0, 0.09 * w):
            continue
        pts = np.asarray([p for it in cl for p in (it[3], it[4])], dtype=np.float64)
        wts = np.asarray([w_i for it in cl for w_i in (it[0], it[0])], dtype=np.float64)
        horiz_lines.append((tot_len, _line_from_points(pts, wts)))
    horiz_lines.sort(key=lambda t: t[0], reverse=True)

    v_tol = max(9.0, 0.011 * w)
    vert_clusters: list[list[tuple[float, float, float, float, float, float, float]]] = []
    for item in sorted(vert_raw, key=lambda t: t[0], reverse=True):
        placed = False
        for cl in vert_clusters:
            if abs(item[1] - cl[0][1]) <= v_tol and abs(item[2] - cl[0][2]) <= v_tol:
                cl.append(item)
                placed = True
                break
        if not placed:
            vert_clusters.append([item])

    left_lines: list[tuple[float, tuple[float, float, float]]] = []
    right_lines: list[tuple[float, tuple[float, float, float]]] = []
    for cl in vert_clusters:
        tot_len = sum(it[0] for it in cl)
        if tot_len < max(40.0, 0.11 * h):
            continue
        pts = np.asarray([p for it in cl for p in ((it[3], it[4]), (it[5], it[6]))], dtype=np.float64)
        wts = np.asarray([w_i for it in cl for w_i in (it[0], it[0])], dtype=np.float64)
        line = _line_from_points(pts, wts)
        ubot = _eval_u_at_v(line, h * 0.90)
        utop = _eval_u_at_v(line, h * 0.45)
        if ubot is None or utop is None:
            continue
        if ubot < 0.48 * w and utop > ubot - 0.015 * w:
            left_lines.append((tot_len, line))
        elif ubot > 0.52 * w and utop < ubot + 0.015 * w:
            right_lines.append((tot_len, line))

    left_lines.sort(key=lambda t: t[0], reverse=True)
    right_lines.sort(key=lambda t: t[0], reverse=True)
    return horiz_lines, left_lines, right_lines


def _bwf_template_segments(width_m: float = 5.18, length_m: float = 6.70, short_m: float = 1.98, center_x_m: float = 2.59) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    """Return weighted BWF floor line segments (p1_m, p2_m, weight) for template scoring."""
    alley = 0.46
    x_l_dbl = -alley
    x_r_dbl = width_m + alley
    y_dbl_back = length_m - 0.76
    return [
        # Core singles lines (weight 1.0)
        ((0.0, -length_m), (0.0, length_m), 1.0),
        ((width_m, -length_m), (width_m, length_m), 1.0),
        ((center_x_m, short_m), (center_x_m, length_m), 1.0),
        ((center_x_m, -length_m), (center_x_m, -short_m), 0.7),
        ((0.0, short_m), (width_m, short_m), 1.0),
        ((0.0, length_m), (width_m, length_m), 1.0),
        ((0.0, -short_m), (width_m, -short_m), 0.9),
        # Doubles alleys & long service lines (weight 0.65 — disambiguates 5.18m singles vs 6.10m doubles)
        ((x_l_dbl, -length_m), (x_l_dbl, length_m), 0.65),
        ((x_r_dbl, -length_m), (x_r_dbl, length_m), 0.65),
        ((x_l_dbl, y_dbl_back), (x_r_dbl, y_dbl_back), 0.65),
        ((x_l_dbl, -y_dbl_back), (x_r_dbl, -y_dbl_back), 0.45),
        ((x_l_dbl, -length_m), (x_r_dbl, -length_m), 0.55),
        ((x_l_dbl, short_m), (0.0, short_m), 0.4),
        ((width_m, short_m), (x_r_dbl, short_m), 0.4),
        ((x_l_dbl, length_m), (0.0, length_m), 0.4),
        ((width_m, length_m), (x_r_dbl, length_m), 0.4),
    ]


def _score_homography_template(
    h_m2px: NDArray[np.float64],
    dist_map: NDArray[np.float32],
    w: int,
    h: int,
    width_m: float = 5.18,
    length_m: float = 6.70,
    short_m: float = 1.98,
    center_x_m: float = 2.59,
) -> float:
    """Score candidate homography by soft Chamfer alignment over the full BWF court template."""
    sigma = max(4.0, 0.0038 * w)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    ts = np.linspace(0.0, 1.0, 22)
    segs = _bwf_template_segments(width_m=width_m, length_m=length_m, short_m=short_m, center_x_m=center_x_m)

    total_score = 0.0
    total_weight = 0.0
    near_short_support = 0.0
    near_center_support = 0.0
    far_short_support = 0.0
    near_dbl_back_support = -1.0
    for idx_s, (p1, p2, wt) in enumerate(segs):
        pts_m = np.column_stack([p1[0] + ts * (p2[0] - p1[0]), p1[1] + ts * (p2[1] - p1[1])])
        try:
            pts_uv = warp_points(pts_m, h_m2px)
        except ValueError:
            return -1.0
        us = np.round(pts_uv[:, 0]).astype(np.int32)
        vs = np.round(pts_uv[:, 1]).astype(np.int32)
        inside = (us >= 2) & (us < w - 2) & (vs >= int(0.14 * h)) & (vs < h - 2)
        if np.sum(inside) < 4:
            continue
        dists = dist_map[vs[inside], us[inside]]
        support = float(np.mean(np.exp(-(dists * dists) * inv_2s2)))
        if idx_s == 4:  # near short service line (y = short_m)
            near_short_support = support
        elif idx_s == 2:  # near center service line (x = center_x_m)
            near_center_support = support
        elif idx_s == 6:  # far short service line (y = -short_m)
            far_short_support = support
        elif idx_s == 9:  # doubles back service line (y = length_m - 0.76)
            near_dbl_back_support = support
        total_score += wt * support
        total_weight += wt
    if near_short_support < 0.45 or near_center_support < 0.35 or far_short_support < 0.40:
        return -1.0
    if near_dbl_back_support >= 0.0 and near_dbl_back_support < 0.35:
        return -1.0
    return total_score / max(total_weight, 1e-6)


def _snap_bwf_line(
    response_img: NDArray[np.float32],
    h_m2px: NDArray[np.float64],
    p1_m: tuple[float, float],
    p2_m: tuple[float, float],
    w: int,
    h: int,
    band_px: int = 9,
) -> Optional[tuple[float, float, float]]:
    """Refine a court line in pixel space via sub-pixel centroid snapping around projected H."""
    ts = np.linspace(0.03, 0.97, 45)
    pts_m = np.column_stack([p1_m[0] + ts * (p2_m[0] - p1_m[0]), p1_m[1] + ts * (p2_m[1] - p1_m[1])])
    try:
        pts_uv = warp_points(pts_m, h_m2px)
    except ValueError:
        return None
    if len(pts_uv) < 10:
        return None

    du = float(pts_uv[-1, 0] - pts_uv[0, 0])
    dv = float(pts_uv[-1, 1] - pts_uv[0, 1])
    norm = float(np.hypot(du, dv))
    if norm < 20.0:
        return None
    nu, nv = -dv / norm, du / norm

    snapped: list[tuple[float, float]] = []
    weights: list[float] = []
    offsets = np.arange(-band_px, band_px + 1, dtype=np.float64)
    for u0, v0 in pts_uv:
        if not (2 <= u0 < w - 2 and int(0.14 * h) <= v0 < h - 2):
            continue
        su = np.clip(np.round(u0 + offsets * nu).astype(np.int32), 0, w - 1)
        sv = np.clip(np.round(v0 + offsets * nv).astype(np.int32), 0, h - 1)
        vals = response_img[sv, su]
        max_v = float(np.max(vals))
        if max_v < 16.0:
            continue
        # Sub-pixel centroid around local maximum
        peak_i = int(np.argmax(vals))
        lo = max(0, peak_i - 2)
        hi = min(len(offsets), peak_i + 3)
        sub_vals = np.maximum(0.0, vals[lo:hi] - 0.35 * max_v)
        w_sum = float(np.sum(sub_vals))
        if w_sum <= 1e-3:
            continue
        d_sub = float(np.sum(offsets[lo:hi] * sub_vals) / w_sum)
        snapped.append((float(u0 + d_sub * nu), float(v0 + d_sub * nv)))
        weights.append(max_v)

    if len(snapped) < 10:
        return None
    return _line_from_points(np.asarray(snapped, dtype=np.float64), np.asarray(weights, dtype=np.float64))


def build_clean_court_frame(
    video_path: Path,
    start_s: float = 0.0,
    search_s: float = 60.0,
    num_frames: int = 9,
) -> tuple[BgrImage, float]:
    """Compute a player-free temporal median court frame from clean rear-court samples."""
    from .video import PyAVFrameSource, _court_view_score, _hsv_histogram, probe_video

    meta = probe_video(video_path)
    dur = min(float(search_s), max(1.0, meta.duration_s - start_s))
    src = PyAVFrameSource(max_frame_age_s=0.35)

    scored: list[tuple[float, float, NDArray[np.float32], BgrImage]] = []
    for frame in src.samples(video_path, start_s, dur, 1):
        if frame is None:
            continue
        sc = _court_view_score(frame.image_bgr)
        if sc >= 0.68:
            scored.append((sc, start_s + frame.t_s, _hsv_histogram(frame.image_bgr), frame.image_bgr))
        if len(scored) >= num_frames * 3:
            break

    if not scored:
        from .video import read_single_frame

        fr = read_single_frame(video_path, start_s)
        return fr.image_bgr, start_s

    scored.sort(key=lambda t: t[0], reverse=True)
    ref_score, ref_t, ref_hist, ref_bgr = scored[0]
    aligned = [
        bgr
        for _, _, hst, bgr in scored
        if float(cv2.compareHist(ref_hist, hst, cv2.HISTCMP_BHATTACHARYYA)) <= 0.16
    ][:num_frames]
    if len(aligned) < 3:
        return ref_bgr, ref_t
    median_bgr = np.median(np.stack(aligned, axis=0), axis=0).astype(np.uint8)
    return median_bgr, ref_t


def auto_calibrate_court(
    image_bgr: BgrImage,
    width_m: float = 5.18,
    length_m: float = 6.70,
    short_service_m: float = 1.98,
    center_x_m: float = 2.59,
    ransac_px: float = 4.0,
    min_inliers: int = 5,
) -> AutoCalibrationResult:
    """Automatically detect BWF singles court lines, fit homography, and verify held-out error."""
    h, w = image_bgr.shape[:2]
    seg_mask, response_img, dist_map = _extract_court_line_maps(image_bgr)
    horiz_lines, left_lines, right_lines = _cluster_court_lines(seg_mask, w, h)

    if len(horiz_lines) < 2 or not left_lines or not right_lines:
        raise ValueError(
            f"Insufficient court line candidates found (horiz={len(horiz_lines)}, left={len(left_lines)}, right={len(right_lines)})"
        )

    top_h = horiz_lines[:14]
    top_l = left_lines[:6]
    top_r = right_lines[:6]

    best_score = -1.0
    best_h: Optional[NDArray[np.float64]] = None

    xy_quad = np.asarray(
        [(0.0, short_service_m), (width_m, short_service_m), (width_m, length_m), (0.0, length_m)],
        dtype=np.float32,
    )

    for _, hl_short in top_h:
        v_short = _eval_v_at_u(hl_short, w * 0.5)
        if v_short is None or not (0.54 * h <= v_short <= 0.86 * h):
            continue
        for _, hl_back in top_h:
            v_back = _eval_v_at_u(hl_back, w * 0.5)
            if v_back is None or v_back < max(0.76 * h, v_short + 0.12 * h):
                continue
            for _, ll in top_l:
                for _, rl in top_r:
                    vp = _intersect_lines(ll, rl)
                    if vp is None or vp[1] >= v_short - 0.04 * h or not (0.15 * w <= vp[0] <= 0.85 * w):
                        continue
                    p_sl = _intersect_lines(ll, hl_short)
                    p_sr = _intersect_lines(rl, hl_short)
                    p_br = _intersect_lines(rl, hl_back)
                    p_bl = _intersect_lines(ll, hl_back)
                    if None in (p_sl, p_sr, p_br, p_bl):
                        continue
                    assert p_sl and p_sr and p_br and p_bl
                    if p_sr[0] - p_sl[0] < 0.16 * w or p_br[0] - p_bl[0] < 0.18 * w:
                        continue
                    if p_bl[0] < -0.15 * w or p_br[0] > 1.15 * w:
                        continue
                    uv_quad = np.asarray([p_sl, p_sr, p_br, p_bl], dtype=np.float32)
                    h_cand = cv2.getPerspectiveTransform(xy_quad, uv_quad).astype(np.float64)
                    if abs(float(np.linalg.det(h_cand))) < 1e-9:
                        continue
                    try:
                        far_pts = warp_points([(0.0, -short_service_m), (width_m, -short_service_m)], h_cand)
                    except ValueError:
                        continue
                    if not (
                        0.05 * w <= far_pts[0, 0] < far_pts[1, 0] <= 0.95 * w
                        and 0.16 * h <= min(far_pts[0, 1], far_pts[1, 1])
                        and max(far_pts[0, 1], far_pts[1, 1]) < v_short - 0.04 * h
                        and (far_pts[1, 0] - far_pts[0, 0]) >= 0.12 * w
                    ):
                        continue
                    sc = _score_homography_template(
                        h_cand,
                        dist_map,
                        w,
                        h,
                        width_m=width_m,
                        length_m=length_m,
                        short_m=short_service_m,
                        center_x_m=center_x_m,
                    )
                    if sc > best_score:
                        best_score = sc
                        best_h = h_cand

    if best_h is None or best_score < 0.80:
        raise ValueError(f"Auto-calibration could not match BWF court geometry (best_score={best_score:.3f})")

    # Pass 1 & 2: sub-pixel line snapping and joint homography refinement
    # Exclude ctr_near from h_ref refinement so center-line checks remain structurally held-out from H refinement
    h_ref = best_h
    x_specs_fit = [
        ("l_dbl", -0.46, -length_m, length_m),
        ("l_sgl", 0.0, -length_m, length_m),
        ("r_sgl", width_m, -length_m, length_m),
        ("r_dbl", width_m + 0.46, -length_m, length_m),
    ]
    y_specs = [
        ("y_far_short", -short_service_m, 0.0, width_m),
        ("y_short", short_service_m, -0.46, width_m + 0.46),
        ("y_dbl_back", length_m - 0.76, -0.46, width_m + 0.46),
        ("y_back", length_m, -0.46, width_m + 0.46),
    ]

    snapped_x: dict[str, tuple[float, tuple[float, float, float]]] = {}
    snapped_y: dict[str, tuple[float, tuple[float, float, float]]] = {}
    for _pass in range(2):
        snapped_x.clear()
        snapped_y.clear()
        for name, xm, y1, y2 in x_specs_fit:
            ln = _snap_bwf_line(response_img, h_ref, (xm, y1), (xm, y2), w, h, band_px=9 if _pass == 0 else 6)
            if ln is not None:
                snapped_x[name] = (xm, ln)
        for name, ym, x1, x2 in y_specs:
            ln = _snap_bwf_line(response_img, h_ref, (x1, ym), (x2, ym), w, h, band_px=9 if _pass == 0 else 6)
            if ln is not None:
                snapped_y[name] = (ym, ln)

        grid_xy: list[tuple[float, float]] = []
        grid_uv: list[tuple[float, float]] = []
        for xm, xl in snapped_x.values():
            for ym, yl in snapped_y.values():
                pt = _intersect_lines(xl, yl)
                if pt is not None and -10.0 <= pt[0] <= w + 10.0 and -10.0 <= pt[1] <= h + 10.0:
                    grid_xy.append((xm, ym))
                    grid_uv.append(pt)
        if len(grid_xy) >= 4:
            h_new, _ = cv2.findHomography(
                np.asarray(grid_xy, dtype=np.float64),
                np.asarray(grid_uv, dtype=np.float64),
                method=cv2.RANSAC,
                ransacReprojThreshold=ransac_px,
            )
            if h_new is not None and abs(float(np.linalg.det(h_new))) > 1e-9:
                h_ref = h_new

    # Snap held-out center line AFTER h_ref refinement
    ctr_ln = _snap_bwf_line(response_img, h_ref, (center_x_m, short_service_m), (center_x_m, length_m), w, h, band_px=6)
    if ctr_ln is not None:
        snapped_x["ctr_near"] = (center_x_m, ctr_ln)

    def _landmark_pt(x_key: str, y_key: str, xm: float, ym: float) -> tuple[tuple[float, float], str]:
        if x_key in snapped_x and y_key in snapped_y:
            pt = _intersect_lines(snapped_x[x_key][1], snapped_y[y_key][1])
            if pt is not None:
                return pt, "observed"
        proj = warp_points([(xm, ym)], h_ref)[0]
        return (float(proj[0]), float(proj[1])), "projected"

    fit_specs = [
        ("fit_short_left", "l_sgl", "y_short", 0.0, short_service_m, "fit"),
        ("fit_short_right", "r_sgl", "y_short", width_m, short_service_m, "fit"),
        ("fit_back_right", "r_sgl", "y_back", width_m, length_m, "fit"),
        ("fit_back_left", "l_sgl", "y_back", 0.0, length_m, "fit"),
        ("fit_far_short_left", "l_sgl", "y_far_short", 0.0, -short_service_m, "fit"),
        ("fit_far_short_right", "r_sgl", "y_far_short", width_m, -short_service_m, "fit"),
    ]
    chk_specs = [
        ("chk_short_center", "ctr_near", "y_short", center_x_m, short_service_m, "check"),
        ("chk_back_center", "ctr_near", "y_back", center_x_m, length_m, "check"),
    ]

    fit_pts = tuple(
        Landmark(id=lid, x_m=xm, y_m=ym, u_px=uv[0], v_px=uv[1], split=sp, origin=orig)  # type: ignore[arg-type]
        for lid, xk, yk, xm, ym, sp in fit_specs
        for uv, orig in [_landmark_pt(xk, yk, xm, ym)]
    )
    chk_pts = tuple(
        Landmark(id=lid, x_m=xm, y_m=ym, u_px=uv[0], v_px=uv[1], split=sp, origin=orig)  # type: ignore[arg-type]
        for lid, xk, yk, xm, ym, sp in chk_specs
        for uv, orig in [_landmark_pt(xk, yk, xm, ym)]
    )

    if any(lm.origin == "projected" for lm in chk_pts):
        missing = [lm.id for lm in chk_pts if lm.origin == "projected"]
        raise ValueError(f"Missing observed center-line checks (refusing H-projected check points): {missing}")

    calibrator = CourtCalibrator(w, h, ransac_px=ransac_px, min_inliers=min_inliers)
    homog = calibrator.fit(fit_pts)
    fit_rep = calibrator.check(homog, fit_pts)
    chk_rep = calibrator.check(homog, chk_pts, require_observed=True)
    final_score = _score_homography_template(
        homog.h_m2px, dist_map, w, h, width_m=width_m, length_m=length_m, short_m=short_service_m, center_x_m=center_x_m
    )

    return AutoCalibrationResult(
        homography=homog,
        fit_points=fit_pts,
        check_points=chk_pts,
        fit_report=fit_rep,
        check_report=chk_rep,
        template_score=final_score,
    )
