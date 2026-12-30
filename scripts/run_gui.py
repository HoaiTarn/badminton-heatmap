"""Lightweight Tkinter + PIL desktop launcher to run the singles pipeline end-to-end."""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any, Optional

import yaml
from PIL import Image, ImageTk

from src.config import load_config, validate_config_dict

REPO_ROOT = Path(__file__).resolve().parents[1]

PROTECTED_RUN_NAMES = frozenset(
    {
        "final",
        "verify_v3_cm25",
        "verify_v3_bwf20",
        "check_cm25",
        "check_bwf20",
        "codex_recheck",
        "review_v2plus",
        "cache",
        "preview",
        "audit",
        "tests",
    }
)

PROTECTED_CONFIG_STEMS = frozenset(
    {
        "config",
        "verify_v3_cm25",
        "verify_v3_bwf20",
        "check_cm25",
        "check_bwf20",
    }
)

CALIBRATION_MODES = (
    ("auto_fallback", "Tự động + Click tay nếu lỗi (--auto --fallback-pick)"),
    ("auto", "Chỉ tự động tìm vạch sân (--auto)"),
    ("pick", "Click tay thủ công 8 điểm (--pick)"),
    ("reuse", "Dùng lại H.json đã có (nếu đã hiệu chuẩn)"),
)


def sanitize_run_name(raw_name: str) -> str:
    """Normalize a user run name into a safe filesystem folder name."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_name.strip()).strip("_-")
    if not cleaned:
        raise ValueError("Tên thư mục kết quả không được để trống.")
    return cleaned[:64]


def is_protected_run_name(run_name: str) -> bool:
    """Return True if run_name points to a frozen/reference artifact folder or config."""
    low = run_name.strip().lower()
    return low in PROTECTED_RUN_NAMES or low in PROTECTED_CONFIG_STEMS


def suggest_run_name(video_path: Path, start_s: float) -> str:
    """Build a short default artifact folder name from video stem and start offset."""
    raw_tokens = re.findall(r"[A-Za-z0-9]+", video_path.stem.lower())
    short = "_".join(raw_tokens[:4])[:28] or "match"
    return sanitize_run_name(f"gui_{short}_t{int(round(start_s))}")


def resolve_cli_python(repo_root: Path) -> Path:
    """Return console python.exe (never pythonw.exe) for streaming CLI subprocess logs."""
    venv_py = repo_root / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return venv_py
    cur = Path(sys.executable)
    if cur.name.lower() == "pythonw.exe":
        sibling = cur.with_name("python.exe")
        if sibling.is_file():
            return sibling
    return cur


def list_raw_videos(repo_root: Path) -> list[Path]:
    """Return video files under datasets/raw sorted alphabetically."""
    raw_dir = repo_root / "datasets" / "raw"
    if not raw_dir.is_dir():
        return []
    exts = {".mp4", ".mkv", ".mov", ".avi"}
    return sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)


def list_template_configs(repo_root: Path) -> list[Path]:
    """Return YAML templates under configs/, preferring V3 verified templates first."""
    cfg_dir = repo_root / "configs"
    if not cfg_dir.is_dir():
        return []
    preferred = [
        cfg_dir / "verify_v3_cm25.yaml",
        cfg_dir / "verify_v3_bwf20.yaml",
        cfg_dir / "config.yaml",
    ]
    out: list[Path] = [p for p in preferred if p.is_file()]
    seen = {p.resolve() for p in out}
    for p in sorted(cfg_dir.glob("*.yaml")):
        if p.resolve() not in seen:
            out.append(p)
    return out


def list_artifact_runs(repo_root: Path) -> list[Path]:
    """List existing artifact directories containing summary, overlay, or H outputs."""
    art_dir = repo_root / "artifacts"
    if not art_dir.is_dir():
        return []
    runs: list[Path] = []
    for d in sorted(art_dir.iterdir()):
        if not d.is_dir():
            continue
        if any((d / f).is_file() for f in ("summary.json", "heatmap.png", "overlay.png", "H.json")):
            runs.append(d)
    return runs


def parse_best_window_start(scan_output: str) -> Optional[float]:
    """Extract the top-ranked #1 window start timestamp in seconds from scan_video output."""
    match = re.search(r"#1:\s*\[\s*([0-9]+(?:\.[0-9]+)?)s\s*\.\.", scan_output)
    if not match:
        return None
    return float(match.group(1))


def _relative_or_abs(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def build_run_config(
    template_path: Path,
    repo_root: Path,
    run_name: str,
    video_path: Path,
    start_s: float,
    duration_s: float,
    device: str,
    demo_speed: float = 6.0,
    demo_limit_s: Optional[float] = None,
    intervals_csv: Optional[Path] = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Build and validate an isolated per-run YAML configuration from a template."""
    safe_name = sanitize_run_name(run_name)
    if is_protected_run_name(safe_name):
        raise ValueError(
            f"Tên '{safe_name}' trùng thư mục đối chứng được khóa. Hãy dùng tên khác (vd: gui_{safe_name})."
        )
    if start_s < 0.0:
        raise ValueError("Start (s) phải >= 0.")
    if duration_s <= 0.0:
        raise ValueError("Duration (s) phải > 0.")
    if demo_speed <= 0.0:
        raise ValueError("Demo speed phải > 0.")

    with template_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Template YAML không hợp lệ: {template_path}")

    cfg = copy.deepcopy(raw)
    out_rel = f"artifacts/{safe_name}"
    out_dir = (repo_root / out_rel).resolve()
    cfg_stem = safe_name if safe_name.lower().startswith("gui_") else f"gui_{safe_name}"
    cfg_rel = f"configs/{cfg_stem}.yaml"
    cfg_path = (repo_root / cfg_rel).resolve()
    if cfg_path.stem.lower() in PROTECTED_CONFIG_STEMS:
        raise ValueError(f"Không được phép ghi đè cấu hình gốc: {cfg_path.name}")

    cfg["project"]["output_dir"] = out_rel
    cfg["project"]["cache_dir"] = f"{out_rel}/cache"
    cfg["input"]["video"] = _relative_or_abs(video_path, repo_root)
    cfg["input"]["start_s"] = float(start_s)
    cfg["input"]["duration_s"] = float(duration_s)
    cfg["model"]["device"] = 0 if str(device).strip() == "0" else str(device).strip()
    cfg["calibration"]["landmarks"] = f"{out_rel}/court_points.json"
    cfg["calibration"]["output"] = f"{out_rel}/H.json"
    if intervals_csv is not None:
        cfg["scene"]["overrides"] = _relative_or_abs(intervals_csv, repo_root)
    else:
        cfg["scene"]["overrides"] = f"{out_rel}/intervals.csv"
    # Always require explicit real evidence before enabling identity certification on custom runs.
    cfg["scene"]["same_player_verified"] = False
    cfg["scene"].pop("player_verification_log", None)
    cfg["render"]["speed"] = float(demo_speed)
    cfg["render"]["duration_limit_s"] = float(demo_limit_s) if (demo_limit_s is not None and demo_limit_s > 0.0) else None
    cfg["render"]["output"] = f"{out_rel}/demo.mp4"

    validate_config_dict(cfg)
    return cfg, cfg_path, out_dir


def write_run_config(cfg_dict: dict[str, Any], cfg_path: Path, out_dir: Path) -> None:
    """Persist validated YAML atomically and ensure output directories exist."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg_path.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True), encoding="utf-8")
    tmp.replace(cfg_path)


def build_pipeline_commands(
    python_exe: Path,
    cfg_arg: str,
    cal_mode: str,
    cal_time_s: Optional[float],
    run_cal: bool,
    run_analyze: bool,
    run_render: bool,
    run_verify: bool,
    out_dir: Path,
) -> list[tuple[str, list[str]]]:
    """Assemble ordered CLI steps for the selected pipeline stages."""
    py = str(python_exe)
    steps: list[tuple[str, list[str]]] = []

    if run_cal:
        h_exists = (out_dir / "H.json").is_file()
        if cal_mode == "reuse":
            if not h_exists:
                raise FileNotFoundError(
                    f"Chưa có {out_dir / 'H.json'} để dùng lại. Hãy chọn --auto hoặc --pick."
                )
        else:
            cmd = [py, "-u", "-m", "scripts.calibrate", "--config", cfg_arg]
            if cal_mode == "auto_fallback":
                cmd.extend(["--auto", "--fallback-pick"])
            elif cal_mode == "auto":
                cmd.append("--auto")
            elif cal_mode == "pick":
                cmd.append("--pick")
            else:
                raise ValueError(f"Chế độ hiệu chuẩn không hợp lệ: {cal_mode}")
            if cal_time_s is not None:
                cmd.extend(["--time-s", f"{float(cal_time_s):.3f}"])
            steps.append(("Hiệu chuẩn sân (calibrate)", cmd))

    if run_analyze:
        steps.append(("Phân tích YOLO26m + Kalman (analyze)", [py, "-u", "-m", "scripts.analyze", "--config", cfg_arg]))

    if run_render:
        steps.append(
            ("Tổng hợp Heatmap & Render Demo MP4 (render)", [py, "-u", "-m", "scripts.render", "--config", cfg_arg])
        )

    if run_verify:
        steps.append(("Kiểm định tính toàn vẹn (verify)", [py, "-u", "-m", "scripts.verify", "--config", cfg_arg]))

    if not steps:
        raise ValueError("Chưa chọn bước nào để chạy.")
    return steps


def load_run_metrics(out_dir: Path) -> dict[str, str]:
    """Load key calibration and analytics metrics from out_dir if available."""
    metrics = {
        "rmse": "—",
        "coverage": "—",
        "motion": "—",
        "flags": "—",
    }
    reproj = out_dir / "reprojection.csv"
    if reproj.is_file():
        by_split: dict[str, list[tuple[float, float]]] = {"fit": [], "check": []}
        with reproj.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                sp = str(r.get("split", "")).strip()
                if sp in by_split and r.get("err_px") is not None and r.get("err_m") is not None:
                    by_split[sp].append((float(r["err_px"]), float(r["err_m"])))
        if by_split["fit"] and by_split["check"]:
            fit_rmse_px = math.sqrt(sum(px * px for px, _ in by_split["fit"]) / len(by_split["fit"]))
            chk_rmse_px = math.sqrt(sum(px * px for px, _ in by_split["check"]) / len(by_split["check"]))
            chk_rmse_m = math.sqrt(sum(m * m for _, m in by_split["check"]) / len(by_split["check"]))
            metrics["rmse"] = (
                f"fit {fit_rmse_px:.2f} px ({len(by_split['fit'])} pts) | "
                f"check {chk_rmse_px:.2f} px / {chk_rmse_m:.4f} m ({len(by_split['check'])} pts)"
            )

    summary_path = out_dir / "summary.json"
    if summary_path.is_file():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        valid_s = float(data.get("valid_seconds", 0.0))
        feet_s = float(data.get("feet_observed_seconds", 0.0))
        cov = float(data.get("coverage_pct", 0.0))
        metrics["coverage"] = f"Hợp lệ: {valid_s:.2f}s ({cov:.2f}%) | Có giày: {feet_s:.2f}s"

        ana = data.get("analytics", {})
        dist = float(ana.get("total_distance_m", 0.0))
        spd = float(ana.get("avg_speed_mps", 0.0))
        act_s = float(ana.get("active_movement_seconds", ana.get("active_seconds", 0.0)))
        metrics["motion"] = f"Quãng đường: {dist:.2f} m | TB: {spd:.3f} m/s | Hoạt động: {act_s:.2f}s"

        fl = data.get("verification_flags", {})
        metrics["flags"] = (
            f"full_window={fl.get('full_window_processed')} | "
            f"600s_feet={fl.get('continuous_600s_feet_observed')} | "
            f"side_verified={fl.get('same_player_side_verified')}"
        )
    return metrics


def _open_with_default_app(path: Path) -> None:
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
        return
    subprocess.Popen(["xdg-open", str(path)])


class PipelineRunnerApp:
    """Tkinter desktop GUI to configure, run, monitor, and inspect pipeline runs."""

    def __init__(self, root: tk.Tk, repo_root: Path, initial_config: Optional[Path] = None) -> None:
        self.root = root
        self.repo_root = repo_root
        self.python_exe = resolve_cli_python(repo_root)

        self.templates = list_template_configs(repo_root)
        self.raw_videos = list_raw_videos(repo_root)
        self.event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.worker: Optional[threading.Thread] = None
        self.current_proc: Optional[subprocess.Popen[str]] = None
        self.stop_requested = False

        self.current_out_dir: Optional[Path] = None
        self.preview_photo: Optional[ImageTk.PhotoImage] = None
        self.preview_pil: Optional[Image.Image] = None
        self.preview_path: Optional[Path] = None

        self._init_vars(initial_config)
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._apply_preset(self.preset_var.get())
        self._refresh_existing_runs()
        self.root.after(100, self._poll_queue)

    def _init_vars(self, initial_config: Optional[Path]) -> None:
        default_tpl = (
            str(initial_config.relative_to(self.repo_root).as_posix())
            if initial_config and initial_config.is_file()
            else (self.templates[0].relative_to(self.repo_root).as_posix() if self.templates else "configs/config.yaml")
        )
        self.preset_var = tk.StringVar(value=default_tpl)
        self.video_var = tk.StringVar(value="")
        self.start_s_var = tk.StringVar(value="360.0")
        self.duration_s_var = tk.StringVar(value="600.0")
        self.demo_speed_var = tk.StringVar(value="6.0")
        self.cal_time_s_var = tk.StringVar(value="")
        self.run_name_var = tk.StringVar(value="gui_run")
        self.device_var = tk.StringVar(value="0")
        self.intervals_var = tk.StringVar(value="")
        self.cal_mode_var = tk.StringVar(value="auto_fallback")

        self.step_cal_var = tk.BooleanVar(value=True)
        self.step_analyze_var = tk.BooleanVar(value=True)
        self.step_render_var = tk.BooleanVar(value=True)
        self.step_verify_var = tk.BooleanVar(value=True)

        self.status_var = tk.StringVar(value="Sẵn sàng. Chọn video hoặc preset rồi bấm ▶ CHẠY TẤT CẢ.")
        self.existing_run_var = tk.StringVar(value="")
        self.image_kind_var = tk.StringVar(value="heatmap.png")

        self.m_rmse_var = tk.StringVar(value="—")
        self.m_cov_var = tk.StringVar(value="—")
        self.m_motion_var = tk.StringVar(value="—")
        self.m_flags_var = tk.StringVar(value="—")

    def _build_ui(self) -> None:
        self.root.title("Badminton Singles Heatmap")
        self.root.geometry("1400x880")
        self.root.minsize(1160, 740)
        self.root.configure(bg="#181C22")

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Dark.TNotebook", background="#181C22", borderwidth=0)
        style.configure("Dark.TNotebook.Tab", background="#232A34", foreground="#DCE4EE", padding=(12, 6))
        style.map("Dark.TNotebook.Tab", background=[("selected", "#2D5A88")], foreground=[("selected", "#FFFFFF")])
        style.configure("TCombobox", fieldbackground="#1F252D", background="#2B3440", foreground="#F0F4F8")
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", "#12161B")],
            foreground=[("readonly", "#F0F4F8")],
            selectbackground=[("readonly", "#2D5A88")],
            selectforeground=[("readonly", "#FFFFFF")],
        )

        header = tk.Frame(self.root, bg="#1F252D", padx=12, pady=8)
        header.pack(fill=tk.X)
        tk.Label(
            header,
            text="Badminton Singles Heatmap",
            fg="#F0F4F8",
            bg="#1F252D",
            font=("Segoe UI", 12, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            header,
            text=f"Python: {self.python_exe.name}",
            fg="#9FB3C8",
            bg="#1F252D",
            font=("Consolas", 9),
        ).pack(side=tk.RIGHT)

        body = tk.Frame(self.root, bg="#181C22")
        body.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        left = tk.Frame(body, bg="#1F252D", width=500, padx=12, pady=10)
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        right = tk.Frame(body, bg="#181C22")
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))

        self._build_left_panel(left)
        self._build_right_panel(right)

    def _build_left_panel(self, parent: tk.Frame) -> None:
        def sec_title(text: str) -> None:
            tk.Label(
                parent,
                text=text,
                fg="#7CC4FA",
                bg="#1F252D",
                font=("Segoe UI", 10, "bold"),
                anchor="w",
            ).pack(fill=tk.X, pady=(8, 4))

        sec_title("1. Preset & Nguồn Video")
        row_p = tk.Frame(parent, bg="#1F252D")
        row_p.pack(fill=tk.X, pady=2)
        tk.Label(row_p, text="Template YAML:", fg="#DCE4EE", bg="#1F252D", width=13, anchor="w").pack(side=tk.LEFT)
        tpl_vals = [str(p.relative_to(self.repo_root).as_posix()) for p in self.templates]
        self.preset_cb = ttk.Combobox(row_p, textvariable=self.preset_var, values=tpl_vals, state="readonly")
        self.preset_cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.preset_cb.bind("<<ComboboxSelected>>", lambda _e: self._apply_preset(self.preset_var.get()))

        row_v = tk.Frame(parent, bg="#1F252D")
        row_v.pack(fill=tk.X, pady=2)
        tk.Label(row_v, text="Video MP4:", fg="#DCE4EE", bg="#1F252D", width=13, anchor="w").pack(side=tk.LEFT)
        vid_vals = [str(p.relative_to(self.repo_root).as_posix()) for p in self.raw_videos]
        self.video_cb = ttk.Combobox(row_v, textvariable=self.video_var, values=vid_vals)
        self.video_cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.video_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_video_changed())
        tk.Button(
            row_v,
            text="Chọn...",
            command=self._browse_video,
            bg="#2B3440",
            fg="#FFFFFF",
            padx=8,
        ).pack(side=tk.LEFT, padx=(4, 0))

        row_scan = tk.Frame(parent, bg="#1F252D")
        row_scan.pack(fill=tk.X, pady=3)
        tk.Button(
            row_scan,
            text="🔍 Quét đoạn 10p đẹp nhất (scan_video)",
            command=self._on_scan_video,
            bg="#314E6E",
            fg="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=3,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        sec_title("2. Cửa sổ thời gian & Thư mục lưu")
        grid = tk.Frame(parent, bg="#1F252D")
        grid.pack(fill=tk.X)

        def add_entry(r: int, label: str, var: tk.StringVar) -> tk.Entry:
            tk.Label(grid, text=label, fg="#DCE4EE", bg="#1F252D", anchor="w").grid(
                row=r, column=0, sticky="w", pady=2, padx=(0, 6)
            )
            e = tk.Entry(
                grid,
                textvariable=var,
                bg="#12161B",
                fg="#F0F4F8",
                insertbackground="#FFFFFF",
                relief=tk.FLAT,
                font=("Consolas", 10),
            )
            e.grid(row=r, column=1, sticky="ew", pady=2)
            return e

        grid.columnconfigure(1, weight=1)
        add_entry(0, "Start (giây):", self.start_s_var)
        add_entry(1, "Duration (giây):", self.duration_s_var)
        add_entry(2, "Tua Demo (x):", self.demo_speed_var)
        add_entry(3, "Calib time (tùy chọn):", self.cal_time_s_var)
        add_entry(4, "Tên thư mục chạy:", self.run_name_var)

        row_preset_dur = tk.Frame(parent, bg="#1F252D")
        row_preset_dur.pack(fill=tk.X, pady=3)
        tk.Label(row_preset_dur, text="Nhanh:", fg="#9FB3C8", bg="#1F252D", font=("Segoe UI", 8)).pack(side=tk.LEFT)
        for label, dur in (("30s", 30.0), ("120s", 120.0), ("600s", 600.0)):
            tk.Button(
                row_preset_dur,
                text=label,
                command=lambda d=dur: self.duration_s_var.set(f"{d:.1f}"),
                bg="#2B3440",
                fg="#DCE4EE",
                font=("Segoe UI", 8),
                padx=5,
            ).pack(side=tk.LEFT, padx=(3, 0))
        tk.Label(row_preset_dur, text="Tua:", fg="#9FB3C8", bg="#1F252D", font=("Segoe UI", 8)).pack(
            side=tk.LEFT, padx=(8, 0)
        )
        for label, spd in (("1x", 1.0), ("2x", 2.0), ("4x", 4.0), ("6x", 6.0)):
            tk.Button(
                row_preset_dur,
                text=label,
                command=lambda s=spd: self.demo_speed_var.set(f"{s:.1f}"),
                bg="#2B3440",
                fg="#DCE4EE",
                font=("Segoe UI", 8),
                padx=5,
            ).pack(side=tk.LEFT, padx=(3, 0))
        tk.Button(
            row_preset_dur,
            text="Gợi ý tên",
            command=self._refresh_suggested_name,
            bg="#2B3440",
            fg="#9FB3C8",
            font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT)

        row_dev = tk.Frame(parent, bg="#1F252D")
        row_dev.pack(fill=tk.X, pady=3)
        tk.Label(row_dev, text="Thiết bị:", fg="#DCE4EE", bg="#1F252D", width=10, anchor="w").pack(side=tk.LEFT)
        tk.Radiobutton(
            row_dev,
            text="GPU CUDA (0)",
            variable=self.device_var,
            value="0",
            bg="#1F252D",
            fg="#DCE4EE",
            selectcolor="#12161B",
            activebackground="#1F252D",
        ).pack(side=tk.LEFT, padx=4)
        tk.Radiobutton(
            row_dev,
            text="CPU",
            variable=self.device_var,
            value="cpu",
            bg="#1F252D",
            fg="#DCE4EE",
            selectcolor="#12161B",
            activebackground="#1F252D",
        ).pack(side=tk.LEFT, padx=4)

        row_int = tk.Frame(parent, bg="#1F252D")
        row_int.pack(fill=tk.X, pady=2)
        tk.Label(row_int, text="intervals.csv:", fg="#DCE4EE", bg="#1F252D", width=11, anchor="w").pack(side=tk.LEFT)
        tk.Entry(
            row_int,
            textvariable=self.intervals_var,
            bg="#12161B",
            fg="#F0F4F8",
            insertbackground="#FFFFFF",
            relief=tk.FLAT,
            font=("Consolas", 9),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(row_int, text="...", command=self._browse_intervals, bg="#2B3440", fg="#FFF", width=3).pack(
            side=tk.LEFT, padx=(4, 0)
        )

        sec_title("3. Chế độ Hiệu chuẩn sân (Calibration)")
        for key, label in CALIBRATION_MODES:
            tk.Radiobutton(
                parent,
                text=label,
                variable=self.cal_mode_var,
                value=key,
                bg="#1F252D",
                fg="#DCE4EE",
                selectcolor="#12161B",
                activebackground="#1F252D",
                anchor="w",
            ).pack(fill=tk.X)

        sec_title("4. Các bước tự động chạy")
        steps_f = tk.Frame(parent, bg="#1F252D")
        steps_f.pack(fill=tk.X)
        for txt, var in (
            ("1. Calibrate", self.step_cal_var),
            ("2. Analyze", self.step_analyze_var),
            ("3. Render + Heatmap", self.step_render_var),
            ("4. Verify", self.step_verify_var),
        ):
            tk.Checkbutton(
                steps_f,
                text=txt,
                variable=var,
                bg="#1F252D",
                fg="#DCE4EE",
                selectcolor="#12161B",
                activebackground="#1F252D",
            ).pack(side=tk.LEFT, padx=3)

        sec_title("5. Điều khiển")
        btn_row1 = tk.Frame(parent, bg="#1F252D")
        btn_row1.pack(fill=tk.X, pady=4)
        self.run_btn = tk.Button(
            btn_row1,
            text="▶ CHẠY TẤT CẢ",
            command=self._on_run_all,
            bg="#1F6F43",
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            pady=7,
        )
        self.run_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.stop_btn = tk.Button(
            btn_row1,
            text="■ Dừng",
            command=self._on_stop,
            bg="#8B2635",
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            pady=7,
            width=9,
            state=tk.DISABLED,
        )
        self.stop_btn.pack(side=tk.RIGHT)

        btn_row2 = tk.Frame(parent, bg="#1F252D")
        btn_row2.pack(fill=tk.X, pady=2)
        tk.Button(
            btn_row2,
            text="Mở thư mục KQ",
            command=self._open_out_dir,
            bg="#2B3440",
            fg="#FFFFFF",
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            btn_row2,
            text="Mở Video Demo",
            command=self._open_demo_mp4,
            bg="#2D5A88",
            fg="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            btn_row2,
            text="Check Snapshot",
            command=self._on_check_snapshot,
            bg="#4B3B6B",
            fg="#FFFFFF",
            font=("Segoe UI", 9),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.progress = ttk.Progressbar(parent, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(8, 3))
        tk.Label(
            parent,
            textvariable=self.status_var,
            fg="#9FB3C8",
            bg="#1F252D",
            font=("Segoe UI", 9),
            anchor="w",
            wraplength=470,
            justify=tk.LEFT,
        ).pack(fill=tk.X)

    def _build_right_panel(self, parent: tk.Frame) -> None:
        top_bar = tk.Frame(parent, bg="#232A34", padx=10, pady=8)
        top_bar.pack(fill=tk.X)

        tk.Label(top_bar, text="Xem kết quả đã chạy:", fg="#DCE4EE", bg="#232A34", font=("Segoe UI", 9, "bold")).pack(
            side=tk.LEFT
        )
        self.runs_cb = ttk.Combobox(top_bar, textvariable=self.existing_run_var, state="readonly", width=26)
        self.runs_cb.pack(side=tk.LEFT, padx=6)
        self.runs_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_select_existing_run())
        tk.Button(top_bar, text="Làm mới", command=self._refresh_existing_runs, bg="#39414C", fg="#FFF").pack(
            side=tk.LEFT, padx=(0, 12)
        )

        for img_name, label in (
            ("heatmap.png", "Heatmap tổng"),
            ("heatmap_active.png", "Heatmap di chuyển"),
            ("overlay.png", "Overlay hiệu chuẩn"),
        ):
            tk.Radiobutton(
                top_bar,
                text=label,
                variable=self.image_kind_var,
                value=img_name,
                command=self._load_selected_preview_image,
                bg="#232A34",
                fg="#F0F4F8",
                selectcolor="#181C22",
                activebackground="#232A34",
            ).pack(side=tk.LEFT, padx=4)

        metrics_f = tk.Frame(parent, bg="#1F252D", padx=10, pady=6)
        metrics_f.pack(fill=tk.X, pady=(6, 6))
        for title, var in (
            ("Hiệu chuẩn:", self.m_rmse_var),
            ("Độ phủ:", self.m_cov_var),
            ("Chuyển động:", self.m_motion_var),
            ("Cờ kiểm định:", self.m_flags_var),
        ):
            r = tk.Frame(metrics_f, bg="#1F252D")
            r.pack(fill=tk.X)
            tk.Label(r, text=title, fg="#7CC4FA", bg="#1F252D", width=13, anchor="w", font=("Segoe UI", 9, "bold")).pack(
                side=tk.LEFT
            )
            tk.Label(r, textvariable=var, fg="#F0F4F8", bg="#1F252D", anchor="w", font=("Consolas", 9)).pack(
                side=tk.LEFT, fill=tk.X, expand=True
            )

        self.tabs = ttk.Notebook(parent, style="Dark.TNotebook")
        self.tabs.pack(fill=tk.BOTH, expand=True)

        preview_tab = tk.Frame(self.tabs, bg="#101317")
        log_tab = tk.Frame(self.tabs, bg="#101317")
        self.tabs.add(preview_tab, text="Ảnh Kết Quả / Preview")
        self.tabs.add(log_tab, text="Nhật ký chạy (Live Log)")

        self.canvas = tk.Canvas(preview_tab, bg="#101317", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._redraw_preview())

        log_top = tk.Frame(log_tab, bg="#181C22", padx=6, pady=4)
        log_top.pack(fill=tk.X)
        tk.Button(
            log_top,
            text="Xóa log",
            command=self._clear_log,
            bg="#2B3440",
            fg="#DCE4EE",
            font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT)

        self.log_box = scrolledtext.ScrolledText(
            log_tab,
            bg="#0D1014",
            fg="#DCE4EE",
            font=("Consolas", 9),
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _apply_preset(self, rel_path: str) -> None:
        cfg_path = (self.repo_root / rel_path).resolve()
        if not cfg_path.is_file():
            return
        try:
            cfg = load_config(cfg_path).raw
        except Exception as exc:
            self._append_log(f"[WARN] Không đọc được preset {rel_path}: {exc}\n")
            return

        self.video_var.set(str(cfg["input"]["video"]))
        self.start_s_var.set(str(cfg["input"]["start_s"]))
        self.duration_s_var.set(str(cfg["input"]["duration_s"]))
        self.demo_speed_var.set(str(cfg["render"]["speed"]))
        self.device_var.set(str(cfg["model"].get("device", "0")))
        self.cal_time_s_var.set("")
        self._refresh_suggested_name()
        out_dir = (self.repo_root / str(cfg["project"]["output_dir"])).resolve()
        if out_dir.is_dir():
            self._inspect_output_dir(out_dir)
            self.existing_run_var.set(out_dir.name)

    def _refresh_suggested_name(self) -> None:
        raw_vid = self.video_var.get().strip()
        vid_path = Path(raw_vid) if raw_vid else Path("match.mp4")
        try:
            start_val = float(self.start_s_var.get().strip() or "0")
        except ValueError:
            start_val = 0.0
        self.run_name_var.set(suggest_run_name(vid_path, start_val))

    def _on_video_changed(self) -> None:
        self.start_s_var.set("0.0")
        self.cal_time_s_var.set("")
        self._refresh_suggested_name()

    def _browse_video(self) -> None:
        init_dir = self.repo_root / "datasets" / "raw"
        chosen = filedialog.askopenfilename(
            title="Chọn file video cầu lông (MP4/MKV/MOV/AVI)",
            initialdir=str(init_dir if init_dir.is_dir() else self.repo_root),
            filetypes=[("Video files", "*.mp4 *.mkv *.mov *.avi"), ("All files", "*.*")],
        )
        if chosen:
            self.video_var.set(_relative_or_abs(Path(chosen), self.repo_root))
            self._on_video_changed()

    def _browse_intervals(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Chọn file intervals.csv tùy chọn",
            initialdir=str(self.repo_root / "configs"),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if chosen:
            self.intervals_var.set(_relative_or_abs(Path(chosen), self.repo_root))

    def _prepare_validated_config(self, check_video_bounds: bool = True) -> tuple[dict[str, Any], Path, Path]:
        tpl_path = (self.repo_root / self.preset_var.get()).resolve()
        vid_txt = self.video_var.get().strip()
        if not vid_txt:
            raise ValueError("Chưa chọn file video đầu vào.")
        vid_path = Path(vid_txt)
        if not vid_path.is_absolute():
            vid_path = (self.repo_root / vid_path).resolve()
        if not vid_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy video: {vid_path}")

        start_s = float(self.start_s_var.get().strip())
        duration_s = float(self.duration_s_var.get().strip())
        demo_speed = float(self.demo_speed_var.get().strip())
        if check_video_bounds:
            from src.video import probe_video

            vid_meta = probe_video(vid_path)
            if start_s >= vid_meta.duration_s:
                raise ValueError(
                    f"Mốc Start ({start_s:.1f}s) vượt quá độ dài video ({vid_meta.duration_s:.1f}s). "
                    "Hãy đặt lại Start (vd 0.0) hoặc bấm Quét đoạn 10p đẹp nhất."
                )
            if start_s + duration_s > vid_meta.duration_s + 0.5:
                avail = max(1.0, vid_meta.duration_s - start_s)
                raise ValueError(
                    f"Đoạn [{start_s:.1f}s .. {start_s + duration_s:.1f}s] vượt quá độ dài video ({vid_meta.duration_s:.1f}s). "
                    f"Với Start={start_s:.1f}s, Duration tối đa là {avail:.1f}s."
                )
        int_txt = self.intervals_var.get().strip()
        intervals_csv: Optional[Path] = None
        if int_txt:
            p = Path(int_txt)
            intervals_csv = p if p.is_absolute() else (self.repo_root / p).resolve()
            if not intervals_csv.is_file():
                raise FileNotFoundError(f"Không tìm thấy intervals.csv: {intervals_csv}")

        return build_run_config(
            template_path=tpl_path,
            repo_root=self.repo_root,
            run_name=self.run_name_var.get(),
            video_path=vid_path,
            start_s=start_s,
            duration_s=duration_s,
            device=self.device_var.get(),
            demo_speed=demo_speed,
            demo_limit_s=None,
            intervals_csv=intervals_csv,
        )

    def _on_scan_video(self) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showwarning("Đang bận", "Một tiến trình đang chạy. Hãy đợi xong hoặc bấm Dừng.")
            return
        try:
            cfg_dict, cfg_path, out_dir = self._prepare_validated_config(check_video_bounds=False)
            write_run_config(cfg_dict, cfg_path, out_dir)
        except Exception as exc:
            messagebox.showerror("Lỗi cấu hình", str(exc))
            return

        vid_arg = cfg_dict["input"]["video"]
        preview_dir = out_dir / "preview"
        cfg_rel = _relative_or_abs(cfg_path, self.repo_root)
        cmd = [
            str(self.python_exe),
            "-u",
            "-m",
            "scripts.scan_video",
            "--config",
            cfg_rel,
            "--source-video",
            vid_arg,
            "--top",
            "5",
            "--preview-dir",
            _relative_or_abs(preview_dir, self.repo_root),
        ]
        self.current_out_dir = out_dir
        self.tabs.select(1)
        self._launch_steps([("Quét đoạn sân đẹp (scan_video)", cmd)], out_dir=out_dir, on_scan=True)

    def _on_run_all(self) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showwarning("Đang bận", "Một tiến trình đang chạy. Hãy đợi xong hoặc bấm Dừng.")
            return
        try:
            cfg_dict, cfg_path, out_dir = self._prepare_validated_config()
            cal_time_txt = self.cal_time_s_var.get().strip()
            cal_time_s = float(cal_time_txt) if cal_time_txt else None
            cfg_rel = _relative_or_abs(cfg_path, self.repo_root)
            steps = build_pipeline_commands(
                python_exe=self.python_exe,
                cfg_arg=cfg_rel,
                cal_mode=self.cal_mode_var.get(),
                cal_time_s=cal_time_s,
                run_cal=self.step_cal_var.get(),
                run_analyze=self.step_analyze_var.get(),
                run_render=self.step_render_var.get(),
                run_verify=self.step_verify_var.get(),
                out_dir=out_dir,
            )
            write_run_config(cfg_dict, cfg_path, out_dir)
        except Exception as exc:
            messagebox.showerror("Không thể bắt đầu", str(exc))
            return

        self.current_out_dir = out_dir
        self.tabs.select(1)
        self._append_log(f"=== Cấu hình đã lưu: {cfg_rel} -> Thư mục đầu ra: artifacts/{out_dir.name} ===\n")
        self._launch_steps(steps, out_dir=out_dir, on_scan=False)

    def _on_check_snapshot(self) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showwarning("Đang bận", "Một tiến trình đang chạy. Hãy đợi xong hoặc bấm Dừng.")
            return
        cmd = [str(self.python_exe), "-u", "-m", "scripts.check_snapshot"]
        self.tabs.select(1)
        self._launch_steps([("Kiểm tra Snapshot đóng gói (check_snapshot)", cmd)], out_dir=None, on_scan=False)

    def _launch_steps(self, steps: list[tuple[str, list[str]]], out_dir: Optional[Path], on_scan: bool) -> None:
        self.stop_requested = False
        self.run_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.progress.start(12)

        def worker() -> None:
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            total = len(steps)
            collected: list[str] = []

            for idx, (label, cmd) in enumerate(steps, start=1):
                if self.stop_requested:
                    self.event_queue.put(("done", (False, "Đã dừng theo yêu cầu người dùng.")))
                    return
                self.event_queue.put(("status", f"[{idx}/{total}] Đang chạy: {label}..."))
                self.event_queue.put(("log", f"\n>>> [{idx}/{total}] {label}\n$ {' '.join(cmd)}\n"))
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(self.repo_root),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        bufsize=1,
                        env=env,
                        creationflags=flags,
                    )
                    self.current_proc = proc
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        collected.append(line)
                        self.event_queue.put(("log", line))
                    rc = proc.wait()
                except Exception as exc:
                    self.event_queue.put(("done", (False, f"Lỗi khi chạy {label}: {exc}")))
                    return
                finally:
                    self.current_proc = None

                if self.stop_requested:
                    self.event_queue.put(("done", (False, "Đã dừng tiến trình.")))
                    return
                if rc != 0:
                    self.event_queue.put(("done", (False, f"Thất bại ở bước [{idx}/{total}] {label} (mã lỗi {rc}).")))
                    return
                if out_dir is not None:
                    self.event_queue.put(("step_refresh", out_dir))

            if on_scan and out_dir is not None:
                best_start = parse_best_window_start("".join(collected))
                self.event_queue.put(("scan_done", (out_dir, best_start)))
            else:
                self.event_queue.put(("done", (True, f"Hoàn tất {total}/{total} bước thành công!")))

        self.worker = threading.Thread(target=worker, daemon=True)
        self.worker.start()

    def _on_stop(self) -> None:
        self.stop_requested = True
        proc = self.current_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                self._append_log("\n[WARN] Đang gửi tín hiệu dừng tiến trình...\n")
            except Exception:
                pass

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.event_queue.get_nowait()
                if kind == "log":
                    self._append_log(str(payload))
                elif kind == "status":
                    self.status_var.set(str(payload))
                elif kind == "step_refresh":
                    self._inspect_output_dir(payload)
                elif kind == "scan_done":
                    out_dir, best_start = payload
                    self._finish_worker()
                    if best_start is not None:
                        self.start_s_var.set(f"{best_start:.1f}")
                        self._refresh_suggested_name()
                        self.status_var.set(f"Quét xong! Tự động điền Start = {best_start:.1f}s.")
                    else:
                        self.status_var.set("Quét xong (xem log chi tiết).")
                    preview_imgs = sorted((out_dir / "preview").glob("best_window_mid_*.jpg"))
                    if preview_imgs:
                        self._display_image(preview_imgs[0])
                        self.tabs.select(0)
                elif kind == "done":
                    ok, msg = payload
                    self._finish_worker()
                    self.status_var.set(msg)
                    self._append_log(f"\n=== {msg} ===\n")
                    self._refresh_existing_runs()
                    if self.current_out_dir is not None and self.current_out_dir.is_dir():
                        self._inspect_output_dir(self.current_out_dir)
                    if ok and self.current_out_dir and (self.current_out_dir / "heatmap.png").is_file():
                        self.image_kind_var.set("heatmap.png")
                        self._load_selected_preview_image()
                        self.tabs.select(0)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _finish_worker(self) -> None:
        self.progress.stop()
        self.run_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)

    def _append_log(self, text: str) -> None:
        self.log_box.config(state=tk.NORMAL)
        self.log_box.insert(tk.END, text)
        self.log_box.see(tk.END)
        self.log_box.config(state=tk.DISABLED)

    def _clear_log(self) -> None:
        self.log_box.config(state=tk.NORMAL)
        self.log_box.delete("1.0", tk.END)
        self.log_box.config(state=tk.DISABLED)

    def _refresh_existing_runs(self) -> None:
        runs = list_artifact_runs(self.repo_root)
        names = [d.name for d in runs]
        self.runs_cb["values"] = names
        if self.current_out_dir and self.current_out_dir.name in names:
            self.existing_run_var.set(self.current_out_dir.name)
        elif self.existing_run_var.get() not in names:
            self.existing_run_var.set(names[0] if names else "")

    def _on_select_existing_run(self) -> None:
        name = self.existing_run_var.get().strip()
        if not name:
            return
        out_dir = (self.repo_root / "artifacts" / name).resolve()
        if out_dir.is_dir():
            self.current_out_dir = out_dir
            self._inspect_output_dir(out_dir)

    def _inspect_output_dir(self, out_dir: Path) -> None:
        self.current_out_dir = out_dir
        metrics = load_run_metrics(out_dir)
        self.m_rmse_var.set(metrics["rmse"])
        self.m_cov_var.set(metrics["coverage"])
        self.m_motion_var.set(metrics["motion"])
        self.m_flags_var.set(metrics["flags"])
        self._load_selected_preview_image()

    def _load_selected_preview_image(self) -> None:
        if self.current_out_dir is None:
            return
        candidates = [self.image_kind_var.get(), "heatmap.png", "overlay.png", "heatmap_active.png"]
        for name in candidates:
            p = self.current_out_dir / name
            if p.is_file():
                self._display_image(p)
                return
        self.preview_pil = None
        self.preview_photo = None
        self.preview_path = None
        self.canvas.delete("all")

    def _on_close(self) -> None:
        proc = self.current_proc
        if proc is not None and proc.poll() is None:
            if not messagebox.askyesno(
                "Đang chạy pipeline",
                "Tiến trình vẫn đang chạy. Bạn có muốn dừng tiến trình và đóng cửa sổ không?",
            ):
                return
            self.stop_requested = True
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self.root.destroy()

    def _display_image(self, img_path: Path) -> None:
        self.preview_path = img_path
        with Image.open(img_path) as im:
            self.preview_pil = im.convert("RGB")
        self._redraw_preview()

    def _redraw_preview(self) -> None:
        if self.preview_pil is None:
            return
        cw = max(120, self.canvas.winfo_width())
        ch = max(120, self.canvas.winfo_height())
        iw, ih = self.preview_pil.size
        scale = min((cw - 16) / max(1, iw), (ch - 16) / max(1, ih))
        tw = max(1, int(round(iw * scale)))
        th = max(1, int(round(ih * scale)))
        resized = self.preview_pil.resize((tw, th), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.preview_photo, anchor=tk.CENTER)

    def _open_out_dir(self) -> None:
        target = self.current_out_dir
        if target is None or not target.is_dir():
            messagebox.showinfo("Chưa có thư mục", "Hãy chạy pipeline hoặc chọn một thư mục kết quả ở góc trên phải.")
            return
        _open_with_default_app(target)

    def _open_demo_mp4(self) -> None:
        if self.current_out_dir is None:
            messagebox.showinfo("Chưa có video", "Chưa chọn thư mục kết quả.")
            return
        demo = self.current_out_dir / "demo.mp4"
        if not demo.is_file():
            messagebox.showinfo("Chưa có demo.mp4", f"Chưa thấy file {demo}. Hãy chạy bước Render trước.")
            return
        _open_with_default_app(demo)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Launch interactive Badminton Heatmap pipeline runner GUI.")
    parser.add_argument("--config", default=None, help="Optional initial YAML template path")
    args = parser.parse_args()

    init_cfg = Path(args.config) if args.config else None
    if init_cfg and not init_cfg.is_absolute():
        init_cfg = (REPO_ROOT / init_cfg).resolve()

    root = tk.Tk()
    PipelineRunnerApp(root, repo_root=REPO_ROOT, initial_config=init_cfg)
    root.mainloop()


if __name__ == "__main__":
    main()
