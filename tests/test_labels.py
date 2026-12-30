"""Tests for 2-class YOLO label validation and split leakage checks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

from src.curation import validate_yolo_dataset


def _make_dummy_dataset(tmp_path: Path) -> tuple[Path, Path]:
    ds = tmp_path / "singles"
    for sp in ("train", "val", "test"):
        (ds / "images" / sp).mkdir(parents=True)
        (ds / "labels" / sp).mkdir(parents=True)

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.imwrite(str(ds / "images/train/a.jpg"), img)
    # Valid nested player + foot
    (ds / "labels/train/a.txt").write_text(
        "0 0.50 0.50 0.20 0.50\n1 0.48 0.72 0.05 0.05\n",
        encoding="utf-8",
    )
    # Valid empty negative frame
    cv2.imwrite(str(ds / "images/val/b.jpg"), img)
    (ds / "labels/val/b.txt").write_text("", encoding="utf-8")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(ds.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "player", 1: "foot"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_id,rally_id,frame_idx,pts_s,t_s,motion_score,split,file\n"
        "m,r1,1,1.0,1.0,0.1,train,images/train/a.jpg\n"
        "m,r2,2,50.0,50.0,0.1,val,images/val/b.jpg\n",
        encoding="utf-8",
    )
    return data_yaml, manifest


def test_valid_nested_and_negative_labels(tmp_path: Path) -> None:
    data_yaml, manifest = _make_dummy_dataset(tmp_path)
    rep = validate_yolo_dataset(data_yaml, manifest_path=manifest)
    assert rep.errors == ()
    assert rep.total_images == 2
    assert rep.empty_label_files == 1
    assert rep.class_counts["train"] == {0: 1, 1: 1}


def test_catch_bad_class_and_out_of_bounds_and_leakage(tmp_path: Path) -> None:
    data_yaml, manifest = _make_dummy_dataset(tmp_path)
    ds = tmp_path / "singles"
    (ds / "labels/train/a.txt").write_text(
        "2 0.50 0.50 0.20 0.20\n0 0.95 0.50 0.20 0.20\n",
        encoding="utf-8",
    )
    manifest.write_text(
        "video_id,rally_id,frame_idx,pts_s,t_s,motion_score,split,file\n"
        "m,r1,1,1.0,1.0,0.1,train,images/train/a.jpg\n"
        "m,r1,2,2.0,2.0,0.1,val,images/val/b.jpg\n",
        encoding="utf-8",
    )
    rep = validate_yolo_dataset(data_yaml, manifest_path=manifest)
    assert any("invalid class id" in e for e in rep.errors)
    assert any("out of [0,1] bounds" in e for e in rep.errors)
    assert any("Split leakage" in e for e in rep.errors)


def test_catch_suffixed_block_leakage_and_overwrite_guard(tmp_path: Path) -> None:
    import pytest
    from src.curation import BadmintonCurator
    from src.types import SplitPlan

    data_yaml, manifest = _make_dummy_dataset(tmp_path)
    # Same block carrying _train and _val suffixes must still be caught as split leakage
    manifest.write_text(
        "video_id,rally_id,frame_idx,pts_s,t_s,motion_score,split,file\n"
        "v8_syq,v8_syq_blk_0010_train,1,10.0,10.0,0.1,train,images/train/a.jpg\n"
        "v8_syq,v8_syq_blk_0010_val,2,30.0,30.0,0.1,val,images/val/b.jpg\n",
        encoding="utf-8",
    )
    rep = validate_yolo_dataset(data_yaml, manifest_path=manifest)
    assert any("Split leakage" in e for e in rep.errors)

    # Close timestamps across splits must also be flagged
    manifest.write_text(
        "video_id,rally_id,frame_idx,pts_s,t_s,motion_score,split,file\n"
        "v8_syq,blk_1,1,10.0,10.0,0.1,train,images/train/a.jpg\n"
        "v8_syq,blk_2,2,10.8,10.8,0.1,val,images/val/b.jpg\n",
        encoding="utf-8",
    )
    rep_near = validate_yolo_dataset(data_yaml, manifest_path=manifest, min_split_gap_s=2.0)
    assert any("Split leakage" in e for e in rep_near.errors)

    # Curator must refuse overwriting existing dataset/manifest unless allow_overwrite=True
    curator = BadmintonCurator(tmp_path / "singles", manifest, data_yaml)
    with pytest.raises(FileExistsError):
        curator.prepare(tmp_path / "missing.mp4", SplitPlan(), allow_overwrite=False)


def test_p0_source_map_cross_id_and_pts_leakage_and_empty_dataset(tmp_path: Path) -> None:
    import sys
    from unittest.mock import patch
    import pytest
    from scripts import check_labels, pack_colab

    data_yaml, manifest = _make_dummy_dataset(tmp_path)
    # 1) Canonical source_id + offset catches match vs v7_axe_chr across different video_id names
    cv2.imwrite(str(tmp_path / "singles/images/train/earlier.jpg"), np.zeros((120, 160, 3), dtype=np.uint8))
    (tmp_path / "singles/labels/train/earlier.txt").write_text("", encoding="utf-8")
    sm = tmp_path / "source_map.yaml"
    sm.write_text(
        yaml.safe_dump(
            {
                "sources": {
                    "clip_a": {"match_id": "m_open", "source_id": "cam_tv", "source_offset_s": 405.0},
                    "clip_b": {"match_id": "m_open", "source_id": "cam_tv", "source_offset_s": 0.0},
                }
            }
        ),
        encoding="utf-8",
    )
    manifest.write_text(
        "video_id,rally_id,frame_idx,pts_s,t_s,motion_score,split,file\n"
        "clip_a,r1,1,490.5,490.5,0.1,val,images/val/b.jpg\n"
        "clip_b,r3,3,894.3,894.3,0.1,train,images/train/earlier.jpg\n"
        "clip_b,r2,2,895.7333,895.7333,0.1,train,images/train/a.jpg\n",
        encoding="utf-8",
    )
    rep = validate_yolo_dataset(data_yaml, manifest_path=manifest, source_map_path=sm)
    assert any("canonical source_pts" in e for e in rep.errors)
    assert any("min gap=0.2333s" in e for e in rep.errors)

    # 2) Identical pts_s even with differing relative t_s must fail
    manifest.write_text(
        "video_id,rally_id,frame_idx,pts_s,t_s,motion_score,split,file\n"
        "fix,a,1,450.0,0.0,0.1,train,images/train/a.jpg\n"
        "fix,b,2,450.0,50.0,0.1,val,images/val/b.jpg\n",
        encoding="utf-8",
    )
    rep_pts = validate_yolo_dataset(data_yaml, manifest_path=manifest)
    assert any("canonical source_pts" in e for e in rep_pts.errors)

    # 3) Missing root / empty dataset must fail check_labels CLI and pack_colab must refuse
    empty_yaml = tmp_path / "empty.yaml"
    empty_yaml.write_text(
        yaml.safe_dump({"path": "nonexistent_ds", "train": "images/train", "val": "images/val", "test": "images/test", "names": {0: "player", 1: "foot"}}),
        encoding="utf-8",
    )
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    cfg["data"]["data_yaml"] = str(empty_yaml)
    cfg["data"]["manifest"] = str(tmp_path / "absent.csv")
    cfg["data"]["dataset_root"] = str(tmp_path / "nonexistent_ds")
    cfg_p = tmp_path / "cfg.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with patch.object(sys, "argv", ["check_labels", "--config", str(cfg_p)]):
        with pytest.raises(SystemExit) as se:
            check_labels.main()
        assert se.value.code != 0

    out_zip = tmp_path / "out.zip"
    with patch.object(sys, "argv", ["pack_colab", "--config", str(cfg_p), "--output", str(out_zip)]):
        with pytest.raises(FileNotFoundError):
            pack_colab.main()

    # Refuses overwriting existing ZIP unless --overwrite
    out_zip.write_bytes(b"keep-existing")
    cfg["data"]["dataset_root"] = str(tmp_path / "singles")
    cfg_p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with patch.object(sys, "argv", ["pack_colab", "--config", str(cfg_p), "--output", str(out_zip)]):
        with pytest.raises(FileExistsError):
            pack_colab.main()
    assert out_zip.read_bytes() == b"keep-existing"
