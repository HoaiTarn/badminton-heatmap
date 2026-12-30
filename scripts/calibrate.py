"""Fit and verify BWF singles court homography from landmarks or interactive clicks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from src.calibration import (
    CourtCalibrator,
    auto_calibrate_court,
    build_clean_court_frame,
    draw_calibration_overlay,
    load_landmarks_json,
    save_homography_json,
    save_reprojection_csv,
)
from src.config import load_config
from src.video import probe_video, read_single_frame

DEFAULT_LANDMARKS = [
    ("fit_short_left", 0.0, 1.98, "fit"),
    ("fit_short_right", 5.18, 1.98, "fit"),
    ("fit_back_right", 5.18, 6.70, "fit"),
    ("fit_back_left", 0.0, 6.70, "fit"),
    ("fit_far_short_left", 0.0, -1.98, "fit"),
    ("fit_far_short_right", 5.18, -1.98, "fit"),
    ("chk_short_center", 2.59, 1.98, "check"),
    ("chk_back_center", 2.59, 6.70, "check"),
]


def interactive_pick_points(image_bgr, out_json: Path) -> None:
    """Interactive OpenCV click tool to record court landmark pixel coordinates."""
    clicked: list[dict[str, object]] = []
    idx = 0

    def redraw():
        vis = image_bgr.copy()
        for pt in clicked:
            u, v = int(round(float(pt["u_px"]))), int(round(float(pt["v_px"])))
            color = (0, 255, 0) if pt["split"] == "fit" else (0, 230, 255)
            cv2.circle(vis, (u, v), 5, color, -1)
            cv2.putText(vis, str(pt["id"]), (u + 8, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if idx < len(DEFAULT_LANDMARKS):
            lm_id, xm, ym, sp = DEFAULT_LANDMARKS[idx]
            msg = f"Click [{idx+1}/{len(DEFAULT_LANDMARKS)}]: {lm_id} ({xm:.2f}m, {ym:.2f}m) [{sp}] | 'z'=undo, 'q'=save"
        else:
            msg = "All landmarks clicked! Press 's' or 'q' to save, 'z' to undo."
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (20, 20, 20), -1)
        cv2.putText(vis, msg, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        return vis

    win = "Court Calibration (Click landmarks)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, _flags, _param):
        nonlocal idx
        if event == cv2.EVENT_LBUTTONDOWN and idx < len(DEFAULT_LANDMARKS):
            lm_id, xm, ym, sp = DEFAULT_LANDMARKS[idx]
            clicked.append(
                {"id": lm_id, "x_m": xm, "y_m": ym, "u_px": float(x), "v_px": float(y), "split": sp, "origin": "manual"}
            )
            idx += 1
            cv2.imshow(win, redraw())

    cv2.setMouseCallback(win, on_mouse)
    cv2.imshow(win, redraw())

    cancelled = False
    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord("z") and clicked:
            clicked.pop()
            idx -= 1
            cv2.imshow(win, redraw())
        elif key == 27:  # Esc
            cancelled = True
            break
        elif key in (ord("q"), ord("s"), 13):
            if key == ord("q") and len(clicked) < len(DEFAULT_LANDMARKS):
                cancelled = True
                break
            if len(clicked) >= len(DEFAULT_LANDMARKS):
                break

    cv2.destroyAllWindows()
    if cancelled:
        raise RuntimeError("Interactive calibration cancelled before completion; existing file untouched.")
    if len(clicked) < len(DEFAULT_LANDMARKS):
        raise RuntimeError(f"Need all {len(DEFAULT_LANDMARKS)} landmarks (fit + check), got {len(clicked)}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_width_px": int(image_bgr.shape[1]),
        "image_height_px": int(image_bgr.shape[0]),
        "method": "manual",
        "verification_level": "manual_landmarks",
        "landmarks": clicked,
    }
    tmp_json = out_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_json.replace(out_json)
    print(f"Saved {len(clicked)} landmarks to {out_json}")


def _save_landmarks_json(
    out_json: Path,
    w_px: int,
    h_px: int,
    landmarks: list[dict[str, object]],
    method: str,
    reference_time_s: float,
    video_name: str = "",
    video_fps: float = 0.0,
    video_duration_s: float = 0.0,
) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_width_px": int(w_px),
        "image_height_px": int(h_px),
        "method": method,
        "verification_level": "internal_line_geometry" if method == "auto" else "manual_landmarks",
        "video_name": video_name,
        "video_fps": round(float(video_fps), 4),
        "video_duration_s": round(float(video_duration_s), 3),
        "reference_time_s": round(float(reference_time_s), 3),
        "landmarks": landmarks,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate court homography (auto-detect or interactive pick).")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--time-s", type=float, default=None, help="Timestamp offset in seconds for reference frame")
    parser.add_argument("--auto", action="store_true", help="Automatically detect singles court lines without clicking")
    parser.add_argument("--pick", action="store_true", help="Launch interactive OpenCV landmark picker (fallback)")
    parser.add_argument(
        "--fallback-pick",
        action="store_true",
        help="If --auto fails or exceeds RMSE threshold, launch interactive --pick",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    inp = cfg.raw["input"]
    cal_cfg = cfg.raw["calibration"]
    out_dir = cfg.resolve(cfg.raw["project"]["output_dir"])

    video_path = cfg.resolve(inp["video"])
    ref_time = float(inp["start_s"]) if args.time_s is None else float(args.time_s)
    landmarks_path = cfg.resolve(cal_cfg["landmarks"])
    max_rmse_px = float(cal_cfg.get("max_check_rmse_px", 5.0))
    max_rmse_m = float(cal_cfg.get("max_check_rmse_m", 0.10))
    min_check = int(cal_cfg.get("min_check", 2))
    min_inliers = int(cal_cfg.get("min_inliers", 5))

    use_auto = bool(args.auto or (not args.pick and not landmarks_path.is_file()))
    frame_bgr = None
    vid_meta = probe_video(video_path)

    if args.pick:
        frame = read_single_frame(video_path, ref_time)
        frame_bgr = frame.image_bgr
        interactive_pick_points(frame_bgr, landmarks_path)
        lm_tmp = json.loads(landmarks_path.read_text(encoding="utf-8"))
        lm_tmp["video_name"] = video_path.name
        lm_tmp["video_fps"] = round(float(vid_meta.fps), 4)
        lm_tmp["video_duration_s"] = round(float(vid_meta.duration_s), 3)
        lm_tmp["reference_time_s"] = round(float(ref_time), 3)
        landmarks_path.write_text(json.dumps(lm_tmp, indent=2), encoding="utf-8")
    elif use_auto:
        try:
            court_w = float(cfg.raw["court"]["width_m"])
            court_l = float(cfg.raw["court"]["length_m"])
            short_m = float(cfg.raw["court"]["short_service_m"])
            center_m = float(cfg.raw["court"]["center_x_m"])
            ransac_px = float(cal_cfg["ransac_px"])

            auto_res = None
            clean_bgr = None
            chosen_ref_t = ref_time
            last_err: Exception | None = None
            for offset in (0.0, 90.0, 210.0, 330.0):
                cand_t = ref_time + offset
                if cand_t >= max(1.0, vid_meta.duration_s - 5.0):
                    continue
                try:
                    cand_bgr, cand_rt = build_clean_court_frame(video_path, start_s=cand_t, search_s=60.0)
                    cand_res = auto_calibrate_court(
                        cand_bgr,
                        width_m=court_w,
                        length_m=court_l,
                        short_service_m=short_m,
                        center_x_m=center_m,
                        ransac_px=ransac_px,
                        min_inliers=min_inliers,
                    )
                    if (
                        cand_res.fit_report.rmse_px > max_rmse_px
                        or cand_res.check_report.rmse_px > max_rmse_px
                        or cand_res.check_report.rmse_m > max_rmse_m
                    ):
                        raise RuntimeError(
                            f"RMSE exceeded gate: fit={cand_res.fit_report.rmse_px:.2f}px, "
                            f"check={cand_res.check_report.rmse_px:.2f}px ({cand_res.check_report.rmse_m:.4f}m)"
                        )
                    auto_res = cand_res
                    clean_bgr = cand_bgr
                    chosen_ref_t = cand_rt
                    break
                except Exception as inner_exc:
                    last_err = inner_exc

            if auto_res is None or clean_bgr is None:
                raise RuntimeError(str(last_err or "No valid court frame found"))
            frame_bgr = clean_bgr
            lm_dicts = [
                {
                    "id": lm.id,
                    "x_m": lm.x_m,
                    "y_m": lm.y_m,
                    "u_px": round(lm.u_px, 2),
                    "v_px": round(lm.v_px, 2),
                    "split": lm.split,
                    "origin": lm.origin,
                }
                for lm in (*auto_res.fit_points, *auto_res.check_points)
            ]
            h_px, w_px = clean_bgr.shape[:2]
            _save_landmarks_json(
                landmarks_path,
                w_px,
                h_px,
                lm_dicts,
                method="auto",
                reference_time_s=chosen_ref_t,
                video_name=video_path.name,
                video_fps=vid_meta.fps,
                video_duration_s=vid_meta.duration_s,
            )
            print(
                f"Auto-calibrated from ref_t={chosen_ref_t:.1f}s (template={auto_res.template_score:.3f}, "
                f"verification=internal_line_geometry) -> saved {landmarks_path}"
            )
        except Exception as exc:
            if not args.fallback_pick:
                raise RuntimeError(f"Auto-calibration failed ({exc}). Re-run with --pick to calibrate manually.") from exc
            print(f"[WARN] Auto-calibration failed ({exc}); launching manual --pick fallback.")
            frame = read_single_frame(video_path, ref_time)
            frame_bgr = frame.image_bgr
            interactive_pick_points(frame_bgr, landmarks_path)
            lm_tmp = json.loads(landmarks_path.read_text(encoding="utf-8"))
            lm_tmp["video_name"] = video_path.name
            lm_tmp["video_fps"] = round(float(vid_meta.fps), 4)
            lm_tmp["video_duration_s"] = round(float(vid_meta.duration_s), 3)
            lm_tmp["reference_time_s"] = round(float(ref_time), 3)
            landmarks_path.write_text(json.dumps(lm_tmp, indent=2), encoding="utf-8")

    if frame_bgr is None:
        frame = read_single_frame(video_path, ref_time)
        frame_bgr = frame.image_bgr
    h_px, w_px = frame_bgr.shape[:2]

    lm_payload = json.loads(landmarks_path.read_text(encoding="utf-8"))
    if lm_payload.get("video_name") and lm_payload["video_name"] != video_path.name:
        raise ValueError(
            f"Landmarks bound to video '{lm_payload['video_name']}' != configured '{video_path.name}'; re-run with --auto or --pick."
        )
    if lm_payload.get("video_fps") and abs(float(lm_payload["video_fps"]) - vid_meta.fps) > 0.2:
        raise ValueError(f"Landmarks fps {lm_payload['video_fps']} != video fps {vid_meta.fps:.2f}")
    if lm_payload.get("video_duration_s") and abs(float(lm_payload["video_duration_s"]) - vid_meta.duration_s) > 1.0:
        raise ValueError(f"Landmarks duration {lm_payload['video_duration_s']}s != video duration {vid_meta.duration_s:.1f}s")

    lm_w = int(lm_payload.get("image_width_px", w_px))
    lm_h = int(lm_payload.get("image_height_px", h_px))
    if (lm_w, lm_h) != (w_px, h_px):
        raise ValueError(f"Landmarks resolution ({lm_w}x{lm_h}) != video frame ({w_px}x{h_px})")

    fit_pts, check_pts = load_landmarks_json(landmarks_path)
    observed_checks = [p for p in check_pts if p.origin in ("observed", "manual")]
    if len(observed_checks) < min_check:
        raise ValueError(
            f"Insufficient observed/manual check landmarks: got {len(observed_checks)} < min_check={min_check}"
        )

    calibrator = CourtCalibrator(
        image_width_px=w_px,
        image_height_px=h_px,
        ransac_px=float(cal_cfg["ransac_px"]),
        min_inliers=min_inliers,
    )
    homog = calibrator.fit(fit_pts)
    fit_rep = calibrator.check(homog, fit_pts)
    chk_rep = calibrator.check(homog, observed_checks, require_observed=True, fit_points=fit_pts)
    if fit_rep.rmse_px > max_rmse_px or chk_rep.rmse_px > max_rmse_px or chk_rep.rmse_m > max_rmse_m:
        raise ValueError(
            f"Calibration accuracy gate failed: fit_rmse={fit_rep.rmse_px:.2f}px, "
            f"check_rmse={chk_rep.rmse_px:.2f}px ({chk_rep.rmse_m:.4f}m)"
        )
    reports = [fit_rep, chk_rep]
    print(f"Fit error ({fit_rep.count} pts): RMSE={fit_rep.rmse_px:.2f} px ({fit_rep.rmse_m:.4f} m)")
    print(
        f"Check error ({chk_rep.count} observed/manual pts): "
        f"mean={chk_rep.mean_px:.2f} px, RMSE={chk_rep.rmse_px:.2f} px ({chk_rep.rmse_m:.4f} m), max={chk_rep.max_px:.2f} px"
    )

    lm_sha = hashlib.sha256(landmarks_path.read_bytes()).hexdigest()
    save_homography_json(
        homog,
        cfg.resolve(cal_cfg["output"]),
        source_video=video_path.name,
        metadata={
            "video_fps": round(float(vid_meta.fps), 4),
            "video_duration_s": round(float(vid_meta.duration_s), 3),
            "reference_time_s": lm_payload.get("reference_time_s", round(float(ref_time), 3)),
            "verification_level": lm_payload.get("verification_level", "unknown"),
            "landmarks_sha256": lm_sha,
        },
    )
    save_reprojection_csv(reports, out_dir / "reprojection.csv")
    draw_calibration_overlay(frame_bgr, homog, fit_pts, observed_checks, out_dir / "overlay.png")
    print(f"Saved H.json, reprojection.csv, and overlay.png in {out_dir}")


if __name__ == "__main__":
    main()
