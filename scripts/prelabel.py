"""Object-detection-only pre-labeling assistant for 2-class (player, foot) YOLO labels.

Uses custom fine-tuned `models/best.pt` (detect-only) cross-checked by COCO `yolo26m.pt`
(person detect-only) and optional `yolov8s-worldv2.pt` (shoe crop fallback) — strictly NO pose
or skeleton estimation — to bootstrap clean .txt labels for new matches while leaving
existing verified labels untouched unless --overwrite is passed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO, YOLOWorld

from src.config import load_config


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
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


def _xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, w_img: int, h_img: int) -> tuple[float, float, float, float]:
    x1c = max(0.0, min(float(w_img), x1))
    y1c = max(0.0, min(float(h_img), y1))
    x2c = max(0.0, min(float(w_img), x2))
    y2c = max(0.0, min(float(h_img), y2))
    bw = max(1e-4, (x2c - x1c) / w_img)
    bh = max(1e-4, (y2c - y1c) / h_img)
    cx = ((x1c + x2c) / 2.0) / w_img
    cy = ((y1c + y2c) / 2.0) / h_img
    return cx, cy, bw, bh


def _select_court_players(
    boxes_xyxy: np.ndarray,
    boxes_conf: np.ndarray,
    w_img: int,
    h_img: int,
) -> list[tuple[float, float, float, float, float]]:
    cands: list[tuple[float, float, float, float, float, float]] = []
    for (x1, y1, x2, y2), cf in zip(boxes_xyxy, boxes_conf):
        x1f, y1f, x2f, y2f, cff = float(x1), float(y1), float(x2), float(y2), float(cf)
        cx_p = (x1f + x2f) / 2.0
        bh = y2f - y1f
        if 0.20 * w_img <= cx_p <= 0.80 * w_img and y2f >= 0.36 * h_img and 0.09 * h_img <= bh <= 0.68 * h_img:
            area = max(1.0, (x2f - x1f) * bh)
            cands.append((area, x1f, y1f, x2f, y2f, cff))
    near_cands = [p for p in cands if p[4] >= 0.56 * h_img]
    far_cands = [p for p in cands if p[4] < 0.56 * h_img]
    out: list[tuple[float, float, float, float, float]] = []
    if near_cands:
        _, x1, y1, x2, y2, cf = max(near_cands, key=lambda t: t[0])
        out.append((x1, y1, x2, y2, cf))
    if far_cands:
        _, x1, y1, x2, y2, cf = max(far_cands, key=lambda t: t[0])
        out.append((x1, y1, x2, y2, cf))
    elif len(near_cands) >= 2:
        # Low-angle fallback: far player may have y2 >= 0.56*h but significantly smaller area/height
        by_area = sorted(near_cands, key=lambda t: t[0], reverse=True)
        _, nx1, ny1, nx2, ny2, _ = by_area[0]
        for _, fx1, fy1, fx2, fy2, fcf in by_area[1:]:
            if _box_iou((nx1, ny1, nx2, ny2), (fx1, fy1, fx2, fy2)) < 0.25 and fy2 < ny2 - 0.08 * h_img:
                out.append((fx1, fy1, fx2, fy2, fcf))
                break
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-label player + foot YOLO boxes using models/best.pt (detect-only).")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--dataset-root", default=None, help="Dataset root override (defaults to config data.dataset_root)")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"], help="Splits to pre-label (excludes test by default)")
    parser.add_argument("--weights", default=None, help="Fine-tuned 2-class detect weights (defaults to config model.weights)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .txt labels")
    parser.add_argument("--no-shoe-fallback", action="store_true", help="Disable YOLOWorld shoe crop recovery")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_root = cfg.resolve(args.dataset_root or cfg.raw["data"]["dataset_root"])
    device = cfg.raw["model"]["device"]

    best_path = cfg.resolve(args.weights or cfg.raw["model"]["weights"])
    det_best = YOLO(str(best_path))
    if getattr(det_best, "task", None) != "detect":
        raise ValueError(f"Expected detect model, got {getattr(det_best, 'task', None)}")

    init_path = cfg.resolve(cfg.raw["model"]["init"])
    det_person = YOLO(str(init_path if init_path.is_file() else "yolo26m.pt"))
    det_shoe = None if args.no_shoe_fallback else YOLOWorld("yolov8s-worldv2.pt")
    if det_shoe is not None:
        det_shoe.set_classes(["shoe", "sneaker", "athletic shoe", "badminton shoe"])

    total_imgs = 0
    total_players = 0
    total_feet = 0
    recovered_players = 0
    recovered_feet = 0
    near_zero_foot = 0

    for split in args.splits:
        img_dir = ds_root / "images" / split
        lbl_dir = ds_root / "labels" / split
        if not img_dir.is_dir():
            continue
        lbl_dir.mkdir(parents=True, exist_ok=True)
        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for img_path in imgs:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.is_file() and not args.overwrite:
                continue

            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h_img, w_img = bgr.shape[:2]

            r_best = det_best.predict(bgr, conf=0.08, iou=0.50, imgsz=960, device=device, verbose=False)[0]
            b_xyxy = r_best.boxes.xyxy.cpu().numpy() if r_best.boxes is not None else np.empty((0, 4))
            b_conf = r_best.boxes.conf.cpu().numpy() if r_best.boxes is not None else np.empty((0,))
            b_cls = r_best.boxes.cls.cpu().numpy().astype(int) if r_best.boxes is not None else np.empty((0,), dtype=int)

            best_p_mask = (b_cls == 0) & (b_conf >= 0.30)
            best_f_mask = (b_cls == 1) & (b_conf >= 0.16)
            best_f_low_mask = (b_cls == 1) & (b_conf >= 0.08) & (b_conf < 0.16)
            best_players = _select_court_players(b_xyxy[best_p_mask], b_conf[best_p_mask], w_img, h_img)

            r_coco = det_person.predict(bgr, classes=[0], conf=0.35, imgsz=960, device=device, verbose=False)[0]
            c_xyxy = r_coco.boxes.xyxy.cpu().numpy() if r_coco.boxes is not None else np.empty((0, 4))
            c_conf = r_coco.boxes.conf.cpu().numpy() if r_coco.boxes is not None else np.empty((0,))
            coco_players = _select_court_players(c_xyxy, c_conf, w_img, h_img)

            # Reconcile best.pt players with COCO person detections (reject corner hallucinations, recover missed low-angle players)
            chosen_players: list[tuple[float, float, float, float]] = []
            for px1, py1, px2, py2, pconf in best_players:
                pbox = (px1, py1, px2, py2)
                if pconf >= 0.72 or any(_box_iou(pbox, c[:4]) >= 0.25 for c in coco_players):
                    chosen_players.append(pbox)
            for cx1, cy1, cx2, cy2, _ in coco_players:
                cbox = (cx1, cy1, cx2, cy2)
                if not any(_box_iou(cbox, p) >= 0.25 for p in chosen_players):
                    chosen_players.append(cbox)
                    recovered_players += 1

            best_feet = [
                (float(x1), float(y1), float(x2), float(y2), float(cf))
                for (x1, y1, x2, y2), cf in zip(b_xyxy[best_f_mask], b_conf[best_f_mask])
            ]
            best_feet.sort(key=lambda t: t[4], reverse=True)
            best_feet_low = [
                (float(x1), float(y1), float(x2), float(y2), float(cf))
                for (x1, y1, x2, y2), cf in zip(b_xyxy[best_f_low_mask], b_conf[best_f_low_mask])
            ]
            best_feet_low.sort(key=lambda t: t[4], reverse=True)

            lines: list[str] = []
            for x1, y1, x2, y2 in chosen_players:
                pcx, pcy, pbw, pbh = _xyxy_to_yolo(x1, y1, x2, y2, w_img, h_img)
                lines.append(f"0 {pcx:.6f} {pcy:.6f} {pbw:.6f} {pbh:.6f}")
                total_players += 1

                bw = float(x2 - x1)
                bh = float(y2 - y1)
                roi_x1 = x1 - 0.14 * bw
                roi_x2 = x2 + 0.14 * bw
                roi_y1 = y2 - 0.42 * bh
                roi_y2 = y2 + 0.08 * bh

                player_feet: list[tuple[float, float, float, float]] = []
                for fx1, fy1, fx2, fy2, _ in best_feet:
                    fcx, fcy = (fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0
                    if not (roi_x1 <= fcx <= roi_x2 and roi_y1 <= fcy <= roi_y2):
                        continue
                    fbox = (fx1, fy1, fx2, fy2)
                    if any(_box_iou(fbox, prev) > 0.55 for prev in player_feet):
                        continue
                    player_feet.append(fbox)
                    if len(player_feet) >= 2:
                        break

                if len(player_feet) == 0 and y2 >= 0.52 * h_img:
                    for fx1, fy1, fx2, fy2, _ in best_feet_low:
                        fcx, fcy = (fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0
                        if not (roi_x1 <= fcx <= roi_x2 and (y2 - 0.30 * bh) <= fcy <= (y2 + 0.05 * bh)):
                            continue
                        fbox = (fx1, fy1, fx2, fy2)
                        if any(_box_iou(fbox, prev) > 0.55 for prev in player_feet):
                            continue
                        player_feet.append(fbox)
                        recovered_feet += 1
                        if len(player_feet) >= 2:
                            break

                # Fallback shoe crop recovery if near-court player has < 1 foot detected by best.pt
                if det_shoe is not None and len(player_feet) == 0 and y2 >= 0.52 * h_img:
                    cy1 = max(0, int(y2 - 0.30 * bh))
                    cy2 = min(h_img, int(y2 + 0.05 * bh))
                    cx1 = max(0, int(x1 - 0.10 * bw))
                    cx2 = min(w_img, int(x2 + 0.10 * bw))
                    crop = bgr[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        r_f = det_shoe.predict(crop, conf=0.03, iou=0.45, imgsz=640, device=device, verbose=False)[0]
                        if r_f.boxes is not None:
                            s_xyxy = r_f.boxes.xyxy.cpu().numpy()
                            s_conf = r_f.boxes.conf.cpu().numpy()
                            for idx_s in s_conf.argsort()[::-1]:
                                fx1, fy1, fx2, fy2 = (float(v) for v in s_xyxy[idx_s])
                                sw, sh = fx2 - fx1, fy2 - fy1
                                if sh > 0.19 * bh or sw > 0.42 * bw:
                                    continue
                                fbox = (cx1 + fx1, cy1 + fy1, cx1 + fx2, cy1 + fy2)
                                if any(_box_iou(fbox, prev) > 0.55 for prev in player_feet):
                                    continue
                                player_feet.append(fbox)
                                recovered_feet += 1
                                if len(player_feet) >= 2:
                                    break

                if len(player_feet) == 0 and y2 >= 0.56 * h_img:
                    near_zero_foot += 1

                for fx1, fy1, fx2, fy2 in player_feet:
                    fcx, fcy, fbw, fbh = _xyxy_to_yolo(fx1, fy1, fx2, fy2, w_img, h_img)
                    lines.append(f"1 {fcx:.6f} {fcy:.6f} {fbw:.6f} {fbh:.6f}")
                    total_feet += 1

            lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            total_imgs += 1

    print(
        f"Pre-labeled {total_imgs} new images -> {total_players} player boxes "
        f"(+{recovered_players} COCO-recovered), {total_feet} foot boxes "
        f"(+{recovered_feet} shoe-recovered), near_players_with_0_feet={near_zero_foot}."
    )


if __name__ == "__main__":
    main()
