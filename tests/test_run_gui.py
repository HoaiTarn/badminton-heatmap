"""Unit and smoke tests for scripts.run_gui helpers and GUI initialization."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path

import pytest

from scripts.run_gui import (
    PipelineRunnerApp,
    build_pipeline_commands,
    build_run_config,
    is_protected_run_name,
    load_run_metrics,
    parse_best_window_start,
    sanitize_run_name,
    suggest_run_name,
)


def test_run_name_sanitization_and_protection() -> None:
    assert sanitize_run_name("  My Match #1 (CM25)! ") == "My_Match_1_CM25"
    assert is_protected_run_name("verify_v3_cm25")
    assert is_protected_run_name("FINAL")
    assert is_protected_run_name("config")
    assert not is_protected_run_name("gui_cm25_t360")

    suggested = suggest_run_name(Path("LI-NING China Masters 2025.mp4"), 360.0)
    assert suggested == "gui_li_ning_china_masters_t360"


def test_build_run_config_isolates_paths_and_blocks_protected(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    tpl = repo / "configs" / "verify_v3_cm25.yaml"
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"")

    with pytest.raises(ValueError, match="đối chứng"):
        build_run_config(
            template_path=tpl,
            repo_root=repo,
            run_name="verify_v3_cm25",
            video_path=video,
            start_s=10.0,
            duration_s=30.0,
            device="0",
            demo_speed=2.0,
        )

    cfg, cfg_path, out_dir = build_run_config(
        template_path=tpl,
        repo_root=repo,
        run_name="unit_test_clip",
        video_path=video,
        start_s=12.5,
        duration_s=30.0,
        device="cpu",
        demo_speed=2.0,
    )
    assert cfg_path == repo / "configs" / "gui_unit_test_clip.yaml"
    assert out_dir == repo / "artifacts" / "unit_test_clip"
    assert cfg["project"]["output_dir"] == "artifacts/unit_test_clip"
    assert cfg["calibration"]["output"] == "artifacts/unit_test_clip/H.json"
    assert cfg["render"]["output"] == "artifacts/unit_test_clip/demo.mp4"
    assert cfg["render"]["duration_limit_s"] is None
    assert cfg["model"]["device"] == "cpu"
    assert cfg["scene"]["same_player_verified"] is False

    # Allow 600s at 1x/2x when duration_limit_s is unbounded, and enforce when limit is set
    cfg_rt, cfg_rt_path, _ = build_run_config(
        template_path=tpl,
        repo_root=repo,
        run_name="gui_realtime_check",
        video_path=video,
        start_s=0.0,
        duration_s=600.0,
        device="0",
        demo_speed=1.0,
        demo_limit_s=None,
    )
    assert cfg_rt_path == repo / "configs" / "gui_realtime_check.yaml"
    assert cfg_rt["render"]["speed"] == 1.0
    assert cfg_rt["render"]["duration_limit_s"] is None

    with pytest.raises(ValueError, match="duration_limit_s"):
        build_run_config(
            template_path=tpl,
            repo_root=repo,
            run_name="gui_strict_limit",
            video_path=video,
            start_s=0.0,
            duration_s=600.0,
            device="0",
            demo_speed=2.0,
            demo_limit_s=120.0,
        )


def test_parse_scan_output_and_pipeline_commands(tmp_path: Path) -> None:
    out = (
        "Top 3 candidate 600s windows:\n"
        "  #1: [  505.0s ..  1105.0s] ( 8.42m .. 18.42m) | court_vis= 68.0% | cuts= 12 | score=91.50\n"
        "  #2: [  100.0s ..   700.0s] ( 1.67m .. 11.67m) | court_vis= 62.0% | cuts= 18 | score=84.10\n"
    )
    assert parse_best_window_start(out) == pytest.approx(505.0)
    assert parse_best_window_start("No windows") is None

    py = Path("python.exe")
    with pytest.raises(FileNotFoundError):
        build_pipeline_commands(py, "configs/gui_x.yaml", "reuse", None, True, True, True, True, tmp_path)

    (tmp_path / "H.json").write_text("{}", encoding="utf-8")
    reused = build_pipeline_commands(py, "configs/gui_x.yaml", "reuse", None, True, True, True, True, tmp_path)
    assert [label for label, _ in reused] == [
        "Phân tích YOLO26m + Kalman (analyze)",
        "Tổng hợp Heatmap & Render Demo MP4 (render)",
        "Kiểm định tính toàn vẹn (verify)",
    ]

    pick_steps = build_pipeline_commands(py, "configs/gui_x.yaml", "pick", 420.5, True, True, True, True, tmp_path)
    assert len(pick_steps) == 4
    assert pick_steps[0][1][-4:] == ["--pick", "--time-s", "420.500"] or "--pick" in pick_steps[0][1]


def test_load_run_metrics_reads_summary_and_reprojection(tmp_path: Path) -> None:
    (tmp_path / "reprojection.csv").write_text(
        "split,id,err_px,err_m\n"
        "fit,fit_short_left,1.731,0.0413\n"
        "fit,fit_short_right,0.983,0.0238\n"
        "fit,fit_back_right,0.380,0.0061\n"
        "fit,fit_back_left,0.544,0.0090\n"
        "fit,fit_far_short_left,1.319,0.0382\n"
        "fit,fit_far_short_right,0.785,0.0194\n"
        "check,chk_short_center,1.257,0.0325\n"
        "check,chk_back_center,0.559,0.0076\n",
        encoding="utf-8",
    )
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "valid_seconds": 192.47,
                "feet_observed_seconds": 187.47,
                "coverage_pct": 32.08,
                "analytics": {"total_distance_m": 282.04, "avg_speed_mps": 1.561, "active_seconds": 132.27},
                "verification_flags": {
                    "full_window_processed": True,
                    "continuous_600s_feet_observed": False,
                    "same_player_side_verified": False,
                },
            }
        ),
        encoding="utf-8",
    )
    m = load_run_metrics(tmp_path)
    assert "fit 1.06 px (6 pts)" in m["rmse"] and "check 0.97 px / 0.0236 m (2 pts)" in m["rmse"]
    assert "192.47s" in m["coverage"] and "187.47s" in m["coverage"]
    assert "282.04 m" in m["motion"] and "1.561 m/s" in m["motion"]
    assert "full_window=True" in m["flags"]


def test_gui_app_smoke_construction(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No GUI display available: {exc}")
    try:
        root.withdraw()
        app = PipelineRunnerApp(root, repo_root=repo)
        assert app.preset_var.get().endswith("verify_v3_cm25.yaml")
        expected_out = (repo / "artifacts" / "verify_v3_cm25").resolve()
        if (expected_out / "heatmap.png").is_file():
            assert app.current_out_dir == expected_out
            assert app.existing_run_var.get() == "verify_v3_cm25"
            assert app.preview_pil is not None
        else:
            assert app.preview_pil is None
            assert app.current_out_dir is None
        app.video_var.set("datasets/raw/sample_match.mp4")
        app._on_video_changed()
        assert app.start_s_var.get() == "0.0"
        assert app.run_name_var.get() == "gui_sample_match_t0"
        root.update_idletasks()
    finally:
        root.destroy()

    # Empty repo root without prior artifacts must initialize cleanly with empty preview
    try:
        empty_root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No GUI display available: {exc}")
    try:
        empty_root.withdraw()
        app_empty = PipelineRunnerApp(empty_root, repo_root=tmp_path)
        assert app_empty.preview_pil is None
        assert app_empty.current_out_dir is None
        assert app_empty.existing_run_var.get() == ""
        empty_root.update_idletasks()
    finally:
        empty_root.destroy()
