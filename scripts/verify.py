"""Strict integrity and assignment-readiness verification for pipeline outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2

from src.calibration import load_homography_json
from src.config import load_config
from src.heatmap import CourtHeatAccumulator
from src.storage import load_tracks_csv
from src.trajectory import compute_track_kinematics
from src.video import probe_video
from src.zones import CourtZoneCounter


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify outputs, independent CSV/heatmap consistency, and demo MP4.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--allow-empty-diagnostic", action="store_true", help="Allow valid_seconds=0 when diagnosing empty clips")
    parser.add_argument("--strict-submission", action="store_true", help="Fail unless assignment_ready is True")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = cfg.resolve(cfg.raw["project"]["output_dir"])
    inp = cfg.raw["input"]
    crt = cfg.raw["court"]
    hm_cfg = cfg.raw["heatmap"]
    trk_cfg = cfg.raw["tracking"]
    rnd = cfg.raw["render"]

    duration_s = float(inp["duration_s"])
    sample_hz = int(inp["sample_hz"])
    raw_limit = rnd.get("duration_limit_s")
    limit_s = float(raw_limit) if raw_limit is not None else 0.0
    reset_gap_s = float(trk_cfg["reset_gap_s"])
    active_speed_mps = float(hm_cfg.get("active_speed_mps", 0.55))

    def fail(msg: str) -> None:
        print(f"[ERROR] {msg}")
        sys.exit(1)

    # 1. Require schema v2.1 summary and strict verification_flags
    summary_path = out_dir / "summary.json"
    if not summary_path.is_file():
        fail(f"Missing summary.json: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema_version") != "2.1":
        fail(f"Unsupported or missing summary schema_version: {summary.get('schema_version')!r}")
    for req_key in ("feet_observed_seconds", "verification_flags", "analytics", "seconds_by_status", "valid_seconds_by_source"):
        if req_key not in summary:
            fail(f"summary.json missing required key: {req_key}")
    flags = summary["verification_flags"]
    for fk in ("full_window_processed", "same_player_side_verified", "continuous_600s_feet_observed"):
        if fk not in flags or not isinstance(flags[fk], bool):
            fail(f"verification_flags.{fk} must exist and be boolean, got {flags.get(fk)!r}")

    # 2. Require and validate H.json against video + landmarks provenance
    h_path = cfg.resolve(cfg.raw["calibration"]["output"])
    if not h_path.is_file():
        fail(f"Missing homography H.json: {h_path}")
    hom_payload = json.loads(h_path.read_text(encoding="utf-8"))
    hom = load_homography_json(h_path)
    src_video_path = cfg.resolve(inp["video"])
    src_meta = probe_video(src_video_path)
    if (hom.image_width_px, hom.image_height_px) != (src_meta.width, src_meta.height):
        fail(f"H resolution {hom.image_width_px}x{hom.image_height_px} != source video {src_meta.width}x{src_meta.height}")
    if "source_video" in hom_payload and hom_payload["source_video"] and hom_payload["source_video"] != src_video_path.name:
        fail(f"H.json bound to '{hom_payload['source_video']}' != configured '{src_video_path.name}'")
    lm_path = cfg.resolve(cfg.raw["calibration"]["landmarks"])
    if lm_path.is_file():
        lm_payload = json.loads(lm_path.read_text(encoding="utf-8"))
        if lm_payload.get("video_name") and lm_payload["video_name"] != src_video_path.name:
            fail(f"Landmarks bound to '{lm_payload['video_name']}' != configured '{src_video_path.name}'")

    # 3. Validate tracks.csv structure, finite bounds, strictly monotonic PTS, and dt conservation
    tracks_path = out_dir / "tracks.csv"
    tracks = load_tracks_csv(tracks_path)
    expected_rows = int(round(duration_s * sample_hz))
    if len(tracks) != expected_rows:
        fail(f"Track row count mismatch: got {len(tracks)}, expected {expected_rows}")

    total_dt = sum(tp.dt_s for tp in tracks)
    if abs(total_dt - duration_s) > 1e-3:
        fail(f"Time conservation failed: sum(dt_s)={total_dt:.4f} vs expected {duration_s:.4f}")

    w_m = float(crt["width_m"])
    l_m = float(crt["length_m"])
    prev_pts: float | None = None
    decoded_count = 0
    for idx, tp in enumerate(tracks):
        if tp.k != idx or abs(tp.t_s - idx / float(sample_hz)) > 1e-4 or tp.dt_s <= 0.0:
            fail(f"Invalid grid index/timing at row {idx}: k={tp.k}, t_s={tp.t_s}, dt_s={tp.dt_s}")
        if tp.pts_s is not None:
            if not math.isfinite(tp.pts_s):
                fail(f"Non-finite pts_s at row k={tp.k}")
            if prev_pts is not None and tp.pts_s <= prev_pts:
                fail(f"Non-increasing / duplicate pts_s at k={tp.k}: {tp.pts_s} <= {prev_pts}")
            prev_pts = tp.pts_s
        if tp.frame_idx is not None and tp.pts_s is not None:
            decoded_count += 1
        if tp.valid:
            if tp.x_m is None or tp.y_m is None or tp.source == "none" or tp.pts_s is None or tp.frame_idx is None:
                fail(f"Valid row k={tp.k} missing coordinate/source/pts/frame_idx")
            if not (math.isfinite(tp.x_m) and math.isfinite(tp.y_m)):
                fail(f"Non-finite coordinates at valid row k={tp.k}")
            if not (0.0 <= tp.x_m <= w_m and 0.0 <= tp.y_m <= l_m):
                fail(f"Valid row k={tp.k} out of court bounds: ({tp.x_m}, {tp.y_m})")
        else:
            if tp.x_m is not None or tp.y_m is not None:
                fail(f"Invalid row k={tp.k} carries non-null court coordinates")

    # 4. Independently recompute counts, zones, heatmaps, and kinematics from tracks.csv
    kin = compute_track_kinematics(
        tracks,
        max_gap_s=reset_gap_s,
        active_speed_mps=active_speed_mps,
        speed_limit_mps=float(trk_cfg.get("max_speed_mps", 9.0)),
    )
    acc = CourtHeatAccumulator(w_m, l_m, int(hm_cfg["cells_per_m"]), float(hm_cfg["sigma_m"]), str(hm_cfg["boundary"]))
    acc_active = CourtHeatAccumulator(w_m, l_m, int(hm_cfg["cells_per_m"]), float(hm_cfg["sigma_m"]), str(hm_cfg["boundary"]))
    zc = CourtZoneCounter(duration_s, w_m, l_m, float(crt["short_service_m"]), float(crt["rear_from_net_m"]))

    status_sec: Counter[str] = Counter()
    source_sec: Counter[str] = Counter()
    feet_sec = 0.0
    fallback_sec = 0.0
    active_sec = 0.0
    for tp, is_act in zip(tracks, kin.active_mask):
        status_sec[tp.status] += tp.dt_s
        if tp.valid:
            source_sec[tp.source] += tp.dt_s
            if tp.source in ("two_feet", "one_foot"):
                feet_sec += tp.dt_s
            elif tp.source == "player_base":
                fallback_sec += tp.dt_s
        acc.add(tp, tp.dt_s)
        zc.add(tp, tp.dt_s)
        if is_act:
            acc_active.add(tp, tp.dt_s)
            active_sec += tp.dt_s

    if abs(summary["valid_seconds"] - zc.valid_seconds) > 1e-2:
        fail(f"summary valid_seconds={summary['valid_seconds']} != recomputed {zc.valid_seconds:.4f}")
    if abs(summary["feet_observed_seconds"] - feet_sec) > 1e-2:
        fail(f"summary feet_observed_seconds={summary['feet_observed_seconds']} != recomputed {feet_sec:.4f}")
    for st_k, st_v in status_sec.items():
        if abs(float(summary["seconds_by_status"].get(st_k, -1.0)) - st_v) > 1e-2:
            fail(f"seconds_by_status[{st_k}] mismatch vs tracks.csv")
    for src_k, src_v in source_sec.items():
        if abs(float(summary["valid_seconds_by_source"].get(src_k, -1.0)) - src_v) > 1e-2:
            fail(f"valid_seconds_by_source[{src_k}] mismatch vs tracks.csv")

    an = summary["analytics"]
    if abs(float(an["total_distance_m"]) - kin.distance_adjacent_m) > 0.05:
        fail(f"analytics total_distance_m={an['total_distance_m']} != recomputed {kin.distance_adjacent_m:.2f}")
    if abs(float(an["motion_seconds"]) - kin.motion_seconds_adjacent) > 1e-2:
        fail(f"analytics motion_seconds={an['motion_seconds']} != recomputed {kin.motion_seconds_adjacent:.4f}")
    if abs(float(an["active_movement_seconds"]) - active_sec) > 1e-2:
        fail(f"analytics active_movement_seconds={an['active_movement_seconds']} != recomputed {active_sec:.4f}")

    vmax_exp = float(acc.density().max())
    vmax_act_exp = float(acc_active.density().max())
    if abs(float(summary["vmax_s_per_m2"]) - vmax_exp) > 0.02:
        fail(f"summary vmax_s_per_m2={summary['vmax_s_per_m2']} != recomputed {vmax_exp:.4f}")
    if abs(float(an["active_vmax_s_per_m2"]) - vmax_act_exp) > 0.02:
        fail(f"analytics active_vmax_s_per_m2={an['active_vmax_s_per_m2']} != recomputed {vmax_act_exp:.4f}")

    z_rep = zc.summary()
    with (out_dir / "zones.csv").open("r", encoding="utf-8") as fh:
        z_rows = list(csv.DictReader(fh))
    if len(z_rows) != len(z_rep.rows):
        fail(f"zones.csv row count {len(z_rows)} != {len(z_rep.rows)}")
    for r_csv, r_exp in zip(z_rows, z_rep.rows):
        if r_csv["axis"] != r_exp.axis or r_csv["zone"] != r_exp.zone or abs(float(r_csv["seconds"]) - r_exp.seconds) > 1e-2:
            fail(f"zones.csv mismatch on {r_exp.axis}/{r_exp.zone}: csv={r_csv['seconds']} vs exp={r_exp.seconds:.4f}")

    # 5. Validate heatmap PNGs (readable, matching hashes, distinct total vs active when active != valid)
    hm_path = out_dir / "heatmap.png"
    hm_act_path = out_dir / "heatmap_active.png"
    for p in (hm_path, hm_act_path):
        if not p.is_file() or p.stat().st_size < 1024 or cv2.imread(str(p)) is None:
            fail(f"Missing or unreadable heatmap image: {p}")
    hm_sha = _sha256_file(hm_path)
    hm_act_sha = _sha256_file(hm_act_path)
    if (abs(vmax_exp - vmax_act_exp) > 1e-2 or abs(active_sec - zc.valid_seconds) > 0.1) and hm_sha == hm_act_sha:
        fail("heatmap.png and heatmap_active.png are byte-identical despite distinct total vs active dwell density")
    art_sha = summary.get("artifacts_sha256", {})
    if art_sha.get("tracks_csv") and art_sha["tracks_csv"] != _sha256_file(tracks_path):
        fail("tracks.csv SHA-256 mismatch vs summary.json")
    if art_sha.get("h_json") and art_sha["h_json"] != _sha256_file(h_path):
        fail("H.json SHA-256 mismatch vs summary.json")
    if art_sha.get("heatmap_png") and art_sha["heatmap_png"] != hm_sha:
        fail("heatmap.png SHA-256 mismatch vs summary.json")
    if art_sha.get("heatmap_active_png") and art_sha["heatmap_active_png"] != hm_act_sha:
        fail("heatmap_active.png SHA-256 mismatch vs summary.json")

    has_observations = bool(decoded_count > 0 and zc.valid_seconds > 0.0)
    if not has_observations and not args.allow_empty_diagnostic:
        fail(f"No valid player/court observations in tracks.csv (decoded={decoded_count}, valid={zc.valid_seconds:.2f}s)")

    # 6. Verify demo.mp4 + render_receipt.json exact linkage and timing
    demo_path = cfg.resolve(rnd["output"])
    meta = probe_video(demo_path)
    exp_fps = int(rnd["fps"])
    exp_speed = float(rnd["speed"])
    exp_demo_dur = duration_s / exp_speed
    if limit_s > 0.0 and meta.duration_s >= limit_s:
        fail(f"Demo MP4 duration {meta.duration_s:.2f}s >= limit {limit_s:.2f}s")
    if abs(meta.duration_s - exp_demo_dur) > max(0.15, 2.0 / max(1, exp_fps)):
        fail(f"Demo MP4 duration {meta.duration_s:.2f}s != expected {exp_demo_dur:.2f}s (duration_s/speed)")
    if abs(meta.fps - exp_fps) > 0.2:
        fail(f"Demo MP4 fps {meta.fps:.2f} != configured {exp_fps}")
    exp_w, exp_h = int(rnd["size_px"][0]), int(rnd["size_px"][1])
    if (meta.width, meta.height) != (exp_w, exp_h):
        fail(f"Demo MP4 size {meta.width}x{meta.height} != configured {exp_w}x{exp_h}")

    receipt_path = out_dir / "render_receipt.json"
    if not receipt_path.is_file():
        fail(f"Missing render_receipt.json (run scripts.render to bind demo.mp4 to current tracks/H): {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if int(receipt.get("pts_mismatches", -1)) != 0:
        fail(f"Non-zero PTS frame mismatches recorded during render: {receipt.get('pts_mismatches')}")
    rec_sha = receipt.get("artifacts_sha256", {})
    if rec_sha.get("tracks_csv") != _sha256_file(tracks_path):
        fail("render_receipt.json tracks_csv hash does not match tracks.csv (stale demo.mp4)")
    if rec_sha.get("h_json") != _sha256_file(h_path):
        fail("render_receipt.json h_json hash does not match H.json (stale demo.mp4)")
    if rec_sha.get("demo_mp4") != _sha256_file(demo_path):
        fail("render_receipt.json demo_mp4 hash does not match demo.mp4")

    assignment_ready = bool(
        has_observations
        and flags["full_window_processed"]
        and flags["continuous_600s_feet_observed"]
        and flags["same_player_side_verified"]
    )
    submission_demo_ok = bool(0.0 < limit_s <= 120.0 and meta.duration_s < 120.0)
    if args.strict_submission and (not assignment_ready or not submission_demo_ok):
        fail(
            f"Submission readiness check FAILED (continuous_600s_feet_observed={flags['continuous_600s_feet_observed']}, "
            f"same_player_side_verified={flags['same_player_side_verified']}, "
            f"demo_under_120s={submission_demo_ok})"
        )

    if not flags["continuous_600s_feet_observed"]:
        print(
            f"[NOTE] Processed full {duration_s:.0f}s window: total observed foot time = "
            f"{feet_sec:.4f}s across {summary.get('foot_segment_count')} foot segment(s) "
            f"(longest foot segment = {summary.get('longest_foot_segment_s')}s, "
            f"valid={zc.valid_seconds:.4f}s, off_view={status_sec.get('off_view', 0.0):.4f}s)."
        )
    if not flags["same_player_side_verified"]:
        print("[NOTE] same_player_side_verified=False (no manual side-lock verification log recorded).")

    print(
        f"Verification PASSED! integrity_ok=True, has_observations={has_observations}, assignment_ready={assignment_ready} | "
        f"valid={summary['valid_seconds']}s ({summary['coverage_pct']}%), feet={feet_sec:.4f}s, "
        f"demo={meta.duration_s:.2f}s ({meta.width}x{meta.height} @ {meta.fps:.1f}fps)"
    )


if __name__ == "__main__":
    main()
