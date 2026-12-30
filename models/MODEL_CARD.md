# Model Card — `models/best.pt` (YOLO26m Singles Player & Foot Detector V2)

- **Model Architecture**: Ultralytics `yolo26m.pt` (`task == "detect"`, 130 layers fused, 20,350,994 params, 68.1 GFLOPs)
- **Classes (`model.names`)**: `{0: "player", 1: "foot"}`
- **Pose / Keypoint Compliance**: **None.** Strictly 2-class bounding-box object detection only (zero pose/skeleton libraries used in training, pre-labeling, or inference).
- **Input Resolution**: `imgsz = 960`
- **Weights File**: `models/best.pt` (`SHA-256: 5ca9230000e918c221357e27656f155eab5b93f621d5ab0b9c77efd708e67627`, locked `2026-12-28`)
- **Backup of V1 Baseline**: `backups/demo_20261224/models/best.pt` + `training/runs/singles_yolo26m_960_v1/`

---

## Training Dataset (`datasets/singles/`, 951 images)
- **Split breakdown**:
  - `train`: `735` images (`1,360` `player` boxes, `1,803` `foot` boxes, `13` hard negatives with no target boxes)
  - `val`: `96` images (`187` `player` boxes, `225` `foot` boxes)
  - `test` *(historical V1-assisted pre-review, superseded)*: `120` images (`192` `player`, `281` `foot` = `473` boxes)
  - `test` *(human-reviewed `2026-12-28`, `69 edited / 21 confirmed` on `v12_cm25_test`)*: `120` images (`227` `player`, `389` `foot` = **`616` boxes**; includes `90` `v12_cm25_test` images with `171` `player` + `317` `foot` = `488` boxes, CM25 labels LF SHA-256: `8fe704d3cf8466068f4f4c93ccf4eca5a7c406912030e4c8f9a3aa9ed46fb633`)
- **Data Integrity & Leakage Disclosure (`configs/source_map.yaml`)**:
  - `v12_cm25_test` (`90` images) is strictly absent from `train` and `val` (`50/90` belong to the `[360, 960)` s evaluation clip).
  - The other 30 test images come from `match` (9) and `v5_nkl_axe` (21). Both sources also appear in training.
  - **Train–Val Temporal Overlap Audit**: `match.mp4` (`source_offset_s = +405.0s`) and `v7_axe_chr` share the Thailand Open Axelsen–Christie broadcast source; **`26/96` `val` images** fall within `0.2333–1.7667 s` (`< 2.0s`) of `train` samples. Sensitivity evaluation on the remaining **`70` `val` images** (`292` boxes) yields `mAP50 = 0.8559`, `mAP50-95 = 0.7224`, `foot AP50 = 0.8103` (vs `0.8824` on full 96 `val`).
- **Domain coverage**:
  - High-angle TV BWF green/blue courts (`match`, `v2_syq_axe`, `v3_asy_int`, `v5_nkl_axe`, `v6_mom_axe`, `v7_axe_chr`)
  - Red court mat (`v8_syq_wtf23`, `v11_review26` singles-only filtered)
  - Low-angle 1080p60 red court (`v9_nice_4k`, same match as `v8_syq_wtf23` from court-level viewpoint)
  - Purple surround Olympic arena (`v10_paris24`)
  - Unseen held-out tournament (`v12_cm25_test`: `LI-NING China Masters 2025`)

---

## Training Configuration & Evaluation (`training/runs/singles_yolo26m_960/`)
- **Actual Training Run vs Default Config**: Trained on Google Colab Tesla T4 (`batch=8`, `optimizer=AdamW`, `close_mosaic=10`, `mosaic=0.20`, `epochs=80`, `patience=15`, `seed=42`, `amp=True`). Early-stopped at **epoch 64**; best checkpoint selected at **epoch 49**. *(Note: `configs/config.yaml` defaults `batch=16, optimizer=auto, close_mosaic=8` target Colab A100 40GB+.)*
- **Validation (`val`, 96 images / 412 boxes; includes 26 temporal-overlap samples)**:
  - `all`: `P = 0.8715`, `R = 0.8737`, `mAP50 = 0.8824`, `mAP50-95 = 0.7512` (`player AP50 = 0.9302`, `foot AP50 = 0.8347`)
  - Post-hoc `70`-image `val` subset (`292` boxes, excluding 26 overlap samples): `mAP50 = 0.8559`, `mAP50-95 = 0.7224`, `foot AP50 = 0.8103`
- **Test — Human-Reviewed Ground Truth (`test`, 120 images / 616 boxes)**:
  - `all`: `P = 0.8847`, `R = 0.7683`, `mAP50 = 0.8463`, `mAP50-95 = 0.6777`
  - `player`: `P = 0.9757`, `R = 0.8837`, `AP50 = 0.9740`, `AP50-95 = 0.8607`
  - `foot`: `P = 0.7938`, `R = 0.6530`, `AP50 = 0.7186`, `AP50-95 = 0.4947`
- **Isolated `China Masters 2025` Subset (`v12_cm25_test`, 90 images / 488 boxes, human-reviewed)**:
  - Full-frame detector (`near + far`): `all` `P = 0.9583`, `R = 0.7286`, `mAP50 = 0.8534`, `mAP50-95 = 0.6556` (`player AP50 = 0.9685`, `foot AP50 = 0.7383`, `foot R = 0.6097`)
  - **Near-court operational diagnostic** (`Y >= 0` via H, `174` near-court foot labels): `SinglesNearCourtSelector` on the 90 static images selects the near player in `90/90` frames and achieves **`98.09%` Precision (`154/157`) / `88.51%` Recall (`154/174`)** on near-court shoes at pipeline Stage-2 threshold (`foot_low_conf=0.15` vs `86.21%` recall at 0.25 for the same 174 near-court labels).
- *(Historical V1-assisted pre-review metrics — 120 test / 473 boxes: `mAP50 = 0.9015`, CM25 90 / 345 boxes: `mAP50 = 0.9073` — retained solely for dataset provenance audit.)*

---

## Intended Use & Limitations
- Designed strictly for fixed `rear-court` **singles** badminton camera angles (`near_single`, `5.18 m x 6.70 m`).
- Requires homography calibration (`scripts/calibrate.py --auto` or `--pick` fallback) whenever switching to a new camera viewpoint or arena.
- Doubles, replays and close-ups are outside the intended scope. The scene filter tests view compatibility and cannot verify player identity or live play. See the V3 snapshot under `report/evidence`.
