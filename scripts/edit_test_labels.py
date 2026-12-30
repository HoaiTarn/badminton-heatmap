"""Lightweight Tkinter + PIL YOLO bounding-box editor for reviewing the 90 China Masters test images."""

from __future__ import annotations

import argparse
import csv
import shutil
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Optional

from PIL import Image, ImageTk


CLASS_NAMES = {0: "player", 1: "foot"}
CLASS_COLORS = {0: "#FFD800", 1: "#FF3B1F"}


def load_yolo_boxes(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not lbl_path.is_file():
        return []
    boxes: list[tuple[int, float, float, float, float]] = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        if cls_id not in (0, 1):
            continue
        cx, cy, bw, bh = (float(x) for x in parts[1:])
        boxes.append((cls_id, cx, cy, bw, bh))
    return boxes


def save_yolo_boxes(lbl_path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    lbl_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for cls_id, cx, cy, bw, bh in boxes:
        cx_c = min(1.0, max(0.0, cx))
        cy_c = min(1.0, max(0.0, cy))
        bw_c = min(1.0, max(1e-5, bw))
        bh_c = min(1.0, max(1e-5, bh))
        lines.append(f"{cls_id} {cx_c:.6f} {cy_c:.6f} {bw_c:.6f} {bh_c:.6f}")
    lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def canvas_rect_to_yolo(
    x1_c: float,
    y1_c: float,
    x2_c: float,
    y2_c: float,
    view_box_px: tuple[int, int, int, int],
    scale: float,
    img_w: int,
    img_h: int,
) -> Optional[tuple[float, float, float, float]]:
    """Convert canvas drag rectangle to full-image normalized YOLO (cx, cy, bw, bh)."""
    vx1, vy1, vx2, vy2 = view_box_px
    xa, xb = min(x1_c, x2_c), max(x1_c, x2_c)
    ya, yb = min(y1_c, y2_c), max(y1_c, y2_c)
    if (xb - xa) < 4.0 or (yb - ya) < 4.0:
        return None
    px1 = max(float(vx1), min(float(vx2), vx1 + xa / scale))
    py1 = max(float(vy1), min(float(vy2), vy1 + ya / scale))
    px2 = max(float(vx1), min(float(vx2), vx1 + xb / scale))
    py2 = max(float(vy1), min(float(vy2), vy1 + yb / scale))
    if (px2 - px1) < 2.0 or (py2 - py1) < 2.0:
        return None
    cx = ((px1 + px2) * 0.5) / float(img_w)
    cy = ((py1 + py2) * 0.5) / float(img_h)
    bw = (px2 - px1) / float(img_w)
    bh = (py2 - py1) / float(img_h)
    return cx, cy, bw, bh


def yolo_to_canvas_rect(
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    view_box_px: tuple[int, int, int, int],
    scale: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    vx1, vy1, _, _ = view_box_px
    px1 = (cx - bw * 0.5) * img_w
    py1 = (cy - bh * 0.5) * img_h
    px2 = (cx + bw * 0.5) * img_w
    py2 = (cy + bh * 0.5) * img_h
    return (
        (px1 - vx1) * scale,
        (py1 - vy1) * scale,
        (px2 - vx1) * scale,
        (py2 - vy1) * scale,
    )


class TestLabelReviewerApp:
    def __init__(self, root: tk.Tk, repo_root: Path, review_csv: Path, backup_dir: Path) -> None:
        self.root = root
        self.repo_root = repo_root
        self.ds_root = repo_root / "datasets" / "singles"
        self.review_csv = review_csv
        self.backup_dir = backup_dir

        with review_csv.open("r", encoding="utf-8", newline="") as fh:
            self.rows = list(csv.DictReader(fh))
        if not self.rows:
            raise RuntimeError(f"No rows found in {review_csv}")

        self._ensure_backup()

        self.idx = 0
        for idx, r in enumerate(self.rows):
            if r.get("reviewer_status", "pending_human_review") == "pending_human_review":
                self.idx = idx
                break

        self.active_cls = 1  # Default to foot (most commonly missing), toggle 1/2
        self.court_crop = True
        self.dirty = False
        self.boxes: list[tuple[int, float, float, float, float]] = []
        self.undo_stack: list[list[tuple[int, float, float, float, float]]] = []

        self.cur_img: Optional[Image.Image] = None
        self.cur_tk: Optional[ImageTk.PhotoImage] = None
        self.view_box_px = (0, 0, 1920, 1080)
        self.scale = 1.0
        self.drag_start: Optional[tuple[float, float]] = None
        self.drag_rect_id: Optional[int] = None

        self._build_ui()
        self._load_item(self.idx)

    def _ensure_backup(self) -> None:
        if self.backup_dir.is_dir() and any(self.backup_dir.glob("*.txt")):
            return
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        for r in self.rows:
            stem = Path(r["file"]).stem
            src = self.ds_root / "labels" / "test" / f"{stem}.txt"
            if src.is_file():
                shutil.copy2(src, self.backup_dir / src.name)

    def _build_ui(self) -> None:
        self.root.title("Badminton Test Label Reviewer (v12_cm25_test — 90 ảnh)")
        self.root.geometry("1360x840")
        self.root.configure(bg="#181C22")

        top = tk.Frame(self.root, bg="#1F252D", padx=10, pady=6)
        top.pack(fill=tk.X)

        self.info_var = tk.StringVar()
        tk.Label(
            top, textvariable=self.info_var, fg="#F0F4F8", bg="#1F252D", font=("Consolas", 11, "bold")
        ).pack(side=tk.LEFT)

        ctrl = tk.Frame(self.root, bg="#232A34", padx=10, pady=6)
        ctrl.pack(fill=tk.X)

        self.cls_var = tk.IntVar(value=self.active_cls)
        tk.Radiobutton(
            ctrl,
            text=" [1] Player (Vàng) ",
            variable=self.cls_var,
            value=0,
            command=self._on_cls_change,
            bg="#3A3516",
            fg="#FFD800",
            selectcolor="#1F252D",
            font=("Segoe UI", 10, "bold"),
            indicatoron=0,
            padx=8,
            pady=4,
        ).pack(side=tk.LEFT, padx=4)
        tk.Radiobutton(
            ctrl,
            text=" [2] Foot / Giày (Đỏ) ",
            variable=self.cls_var,
            value=1,
            command=self._on_cls_change,
            bg="#3D1C16",
            fg="#FF6B4A",
            selectcolor="#1F252D",
            font=("Segoe UI", 10, "bold"),
            indicatoron=0,
            padx=8,
            pady=4,
        ).pack(side=tk.LEFT, padx=4)

        self.crop_btn = tk.Button(
            ctrl,
            text="[C] Zoom Sân: BẬT",
            command=self._toggle_crop,
            bg="#2B4257",
            fg="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            padx=8,
        )
        self.crop_btn.pack(side=tk.LEFT, padx=8)

        tk.Button(
            ctrl, text="[Z] Hoàn tác", command=self._undo, bg="#39414C", fg="#FFFFFF", font=("Segoe UI", 9), padx=8
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            ctrl, text="[A / ←] Trước", command=lambda: self._step(-1), bg="#39414C", fg="#FFFFFF", font=("Segoe UI", 9), padx=8
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            ctrl,
            text="[S / Enter] Lưu & Xác nhận",
            command=lambda: self._save_current(mark_reviewed=True),
            bg="#1F6F43",
            fg="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            padx=10,
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            ctrl, text="[D / →] Tiếp (tự lưu)", command=lambda: self._step(1), bg="#2D5A88", fg="#FFFFFF", font=("Segoe UI", 9, "bold"), padx=10
        ).pack(side=tk.LEFT, padx=4)
        tk.Button(
            ctrl, text="Ảnh chưa duyệt kế", command=self._jump_next_pending, bg="#5A3E7A", fg="#FFFFFF", font=("Segoe UI", 9), padx=8
        ).pack(side=tk.LEFT, padx=4)

        help_txt = "Kéo chuột trái: vẽ box | Chuột phải vào box: xóa box đó | 1: Player, 2: Foot | C: Zoom sân | S: Xác nhận | A/D: Chuyển ảnh"
        tk.Label(self.root, text=help_txt, fg="#9FB3C8", bg="#181C22", font=("Segoe UI", 9)).pack(fill=tk.X, padx=10, pady=2)

        self.canvas = tk.Canvas(self.root, bg="#101317", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        self.canvas.bind("<Configure>", lambda _e: self._redraw())
        self.canvas.bind("<ButtonPress-1>", self._on_left_down)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_up)
        self.canvas.bind("<Button-3>", self._on_right_click)

        self.root.bind("1", lambda _e: self._set_cls(0))
        self.root.bind("2", lambda _e: self._set_cls(1))
        self.root.bind("c", lambda _e: self._toggle_crop())
        self.root.bind("C", lambda _e: self._toggle_crop())
        self.root.bind("z", lambda _e: self._undo())
        self.root.bind("Z", lambda _e: self._undo())
        self.root.bind("<Control-z>", lambda _e: self._undo())
        self.root.bind("s", lambda _e: self._save_current(mark_reviewed=True))
        self.root.bind("S", lambda _e: self._save_current(mark_reviewed=True))
        self.root.bind("<Return>", lambda _e: self._save_and_next())
        self.root.bind("a", lambda _e: self._step(-1))
        self.root.bind("A", lambda _e: self._step(-1))
        self.root.bind("<Left>", lambda _e: self._step(-1))
        self.root.bind("d", lambda _e: self._step(1))
        self.root.bind("D", lambda _e: self._step(1))
        self.root.bind("<Right>", lambda _e: self._step(1))
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _set_cls(self, cls_id: int) -> None:
        self.active_cls = cls_id
        self.cls_var.set(cls_id)

    def _on_cls_change(self) -> None:
        self.active_cls = int(self.cls_var.get())

    def _toggle_crop(self) -> None:
        self.court_crop = not self.court_crop
        self.crop_btn.config(text=f"[C] Zoom Sân: {'BẬT' if self.court_crop else 'TẮT'}")
        self._redraw()

    def _current_paths(self) -> tuple[Path, Path, dict[str, str]]:
        row = self.rows[self.idx]
        rel = Path(row["file"])
        img_p = self.ds_root / rel
        lbl_p = self.ds_root / "labels" / "test" / f"{rel.stem}.txt"
        return img_p, lbl_p, row

    def _load_item(self, idx: int) -> None:
        self.idx = idx % len(self.rows)
        img_p, lbl_p, _ = self._current_paths()
        self.cur_img = Image.open(img_p).convert("RGB")
        self.boxes = load_yolo_boxes(lbl_p)
        self.undo_stack.clear()
        self.dirty = False
        self._update_header()
        self._redraw()

    def _update_header(self) -> None:
        _, _, row = self._current_paths()
        p_cnt = sum(1 for b in self.boxes if b[0] == 0)
        f_cnt = sum(1 for b in self.boxes if b[0] == 1)
        st = row.get("reviewer_status", "pending_human_review")
        dirty_tag = " [CHƯA LƯU*]" if self.dirty else ""
        self.info_var.set(
            f"[{self.idx + 1:02d}/{len(self.rows)}] {Path(row['file']).name} | "
            f"player={p_cnt} foot={f_cnt} | {row.get('review_reason', '')} | {st}{dirty_tag}"
        )

    def _redraw(self) -> None:
        if self.cur_img is None:
            return
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        iw, ih = self.cur_img.size

        if self.court_crop:
            vx1, vy1 = int(round(0.15 * iw)), int(round(0.22 * ih))
            vx2, vy2 = int(round(0.85 * iw)), int(round(0.96 * ih))
        else:
            vx1, vy1, vx2, vy2 = 0, 0, iw, ih

        self.view_box_px = (vx1, vy1, vx2, vy2)
        vw, vh = vx2 - vx1, vy2 - vy1
        self.scale = min(cw / float(vw), ch / float(vh))
        dw = max(1, int(round(vw * self.scale)))
        dh = max(1, int(round(vh * self.scale)))

        cropped = self.cur_img.crop((vx1, vy1, vx2, vy2)).resize((dw, dh), Image.Resampling.BILINEAR)
        self.cur_tk = ImageTk.PhotoImage(cropped)

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.cur_tk)

        for idx_b, (cls_id, cx, cy, bw, bh) in enumerate(self.boxes):
            x1, y1, x2, y2 = yolo_to_canvas_rect(cx, cy, bw, bh, self.view_box_px, self.scale, iw, ih)
            col = CLASS_COLORS[cls_id]
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=col, width=2)
            tag = f"{'P' if cls_id == 0 else 'F'}{idx_b + 1}"
            self.canvas.create_text(x1 + 3, max(10, y1 - 8), text=tag, fill=col, anchor=tk.SW, font=("Consolas", 9, "bold"))

    def _on_left_down(self, event: tk.Event) -> None:
        self.drag_start = (float(event.x), float(event.y))
        if self.drag_rect_id is not None:
            self.canvas.delete(self.drag_rect_id)
        self.drag_rect_id = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline=CLASS_COLORS[self.active_cls], width=2, dash=(4, 2)
        )

    def _on_left_drag(self, event: tk.Event) -> None:
        if self.drag_start is None or self.drag_rect_id is None:
            return
        self.canvas.coords(self.drag_rect_id, self.drag_start[0], self.drag_start[1], float(event.x), float(event.y))

    def _on_left_up(self, event: tk.Event) -> None:
        if self.drag_start is None or self.cur_img is None:
            return
        x1_c, y1_c = self.drag_start
        self.drag_start = None
        if self.drag_rect_id is not None:
            self.canvas.delete(self.drag_rect_id)
            self.drag_rect_id = None
        iw, ih = self.cur_img.size
        yolo_box = canvas_rect_to_yolo(x1_c, y1_c, float(event.x), float(event.y), self.view_box_px, self.scale, iw, ih)
        if yolo_box is None:
            return
        self.undo_stack.append(list(self.boxes))
        self.boxes.append((self.active_cls, *yolo_box))
        self.dirty = True
        self._update_header()
        self._redraw()

    def _on_right_click(self, event: tk.Event) -> None:
        if self.cur_img is None or not self.boxes:
            return
        iw, ih = self.cur_img.size
        cx_click, cy_click = float(event.x), float(event.y)
        best_i: Optional[int] = None
        best_area = float("inf")
        for i, (_, cx, cy, bw, bh) in enumerate(self.boxes):
            x1, y1, x2, y2 = yolo_to_canvas_rect(cx, cy, bw, bh, self.view_box_px, self.scale, iw, ih)
            if x1 <= cx_click <= x2 and y1 <= cy_click <= y2:
                area = (x2 - x1) * (y2 - y1)
                if area < best_area:
                    best_area = area
                    best_i = i
        if best_i is not None:
            self.undo_stack.append(list(self.boxes))
            self.boxes.pop(best_i)
            self.dirty = True
            self._update_header()
            self._redraw()

    def _undo(self) -> None:
        if not self.undo_stack:
            return
        self.boxes = self.undo_stack.pop()
        self.dirty = True
        self._update_header()
        self._redraw()

    def _write_review_csv(self) -> None:
        fieldnames = list(self.rows[0].keys())
        with self.review_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)

    def _save_current(self, mark_reviewed: bool = True) -> None:
        _, lbl_p, row = self._current_paths()
        was_dirty = self.dirty
        if was_dirty:
            save_yolo_boxes(lbl_p, self.boxes)
            row["player_boxes"] = str(sum(1 for b in self.boxes if b[0] == 0))
            row["foot_boxes"] = str(sum(1 for b in self.boxes if b[0] == 1))
            row["reviewer_status"] = "human_edited"
            self.dirty = False
        elif mark_reviewed and row.get("reviewer_status", "pending_human_review") == "pending_human_review":
            row["reviewer_status"] = "human_confirmed"
        self._write_review_csv()
        self._update_header()

    def _save_and_next(self) -> None:
        self._save_current(mark_reviewed=True)
        self._load_item(self.idx + 1)

    def _step(self, delta: int) -> None:
        if self.dirty:
            self._save_current(mark_reviewed=True)
        self._load_item(self.idx + delta)

    def _jump_next_pending(self) -> None:
        if self.dirty:
            self._save_current(mark_reviewed=True)
        n = len(self.rows)
        for off in range(1, n + 1):
            cand = (self.idx + off) % n
            if self.rows[cand].get("reviewer_status", "pending_human_review") == "pending_human_review":
                self._load_item(cand)
                return
        messagebox.showinfo("Hoàn tất", "Cả 90 ảnh đều đã được duyệt hoặc chỉnh sửa!")

    def _on_close(self) -> None:
        if self.dirty:
            self._save_current(mark_reviewed=True)
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Tkinter editor for reviewing the 90 test labels.")
    parser.add_argument("--csv", default="artifacts/check_cm25/test_review_list_v12_cm25.csv")
    parser.add_argument("--backup-dir", default="artifacts/check_cm25/labels_test_backup")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    review_csv = (repo_root / args.csv).resolve()
    backup_dir = (repo_root / args.backup_dir).resolve()

    root = tk.Tk()
    ttk.Style().theme_use("clam")
    TestLabelReviewerApp(root, repo_root=repo_root, review_csv=review_csv, backup_dir=backup_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
