"""Package verified 2-class YOLO dataset into a safe archive for Google Colab training."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from src.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Zip verified dataset cleanly for Google Drive / Colab upload.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--dataset-root", default=None, help="Optional dataset root override")
    parser.add_argument("--output", default="datasets/datasets_singles_v3.zip", help="Versioned output ZIP path")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output ZIP")
    parser.add_argument("--allow-unlabeled", action="store_true", help="Allow packing images missing .txt labels")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_root = cfg.resolve(args.dataset_root or cfg.raw["data"]["dataset_root"])
    out_zip = cfg.resolve(args.output)
    if not ds_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {ds_root}")
    if out_zip.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing archive {out_zip}; pass --overwrite or new --output.")

    entries: list[tuple[Path, str]] = []
    img_count = 0
    lbl_count = 0
    box_count = 0
    for sp in ("train", "val", "test"):
        img_dir = ds_root / "images" / sp
        lbl_dir = ds_root / "labels" / sp
        if not img_dir.is_dir():
            continue
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        for img_p in imgs:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                if not args.allow_unlabeled:
                    raise FileNotFoundError(f"Missing label file for {img_p}; aborting pack.")
            else:
                lines = [ln for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                box_count += len(lines)
                entries.append((lbl_p, f"singles/labels/{sp}/{lbl_p.name}"))
                lbl_count += 1
            entries.append((img_p, f"singles/images/{sp}/{img_p.name}"))
            img_count += 1

    if img_count == 0 or (not args.allow_unlabeled and lbl_count == 0):
        raise RuntimeError(f"Refusing to pack empty dataset from {ds_root} (images={img_count}, labels={lbl_count}).")

    manifest_p = cfg.resolve(cfg.raw["data"]["manifest"])
    if manifest_p.is_file():
        entries.append((manifest_p, "singles/manifest.csv"))

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".zip.tmp")
    with ZipFile(tmp_zip, "w", compression=ZIP_DEFLATED) as zf:
        for src_p, arc in entries:
            zf.write(src_p, arcname=arc)
    tmp_zip.replace(out_zip)

    sha256 = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    mb = out_zip.stat().st_size / (1024 * 1024)
    print(
        f"Packed {len(entries)} entries ({img_count} images, {lbl_count} labels, {box_count} boxes) "
        f"-> {out_zip} ({mb:.1f} MB, sha256={sha256[:16]}...)"
    )


if __name__ == "__main__":
    main()
