"""Tests for config schema loading and assignment constraint validation."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from src.config import load_config, validate_config_dict


def test_load_project_config() -> None:
    cfg = load_config(Path("configs/config.yaml"))
    assert cfg.raw["model"]["task"] == "detect"
    assert cfg.raw["model"]["names"] == {0: "player", 1: "foot"}
    assert cfg.raw["court"]["width_m"] == 5.18
    assert cfg.raw["court"]["length_m"] == 6.70


def test_reject_pose_model() -> None:
    cfg = load_config(Path("configs/config.yaml"))
    bad = copy.deepcopy(cfg.raw)
    bad["model"]["init"] = "yolo11n-pose.pt"
    with pytest.raises(ValueError, match="Forbidden pose reference"):
        validate_config_dict(bad)

    bad2 = copy.deepcopy(cfg.raw)
    bad2["model"]["task"] = "pose"
    with pytest.raises(ValueError, match="model.task"):
        validate_config_dict(bad2)


def test_reject_demo_duration_over_limit() -> None:
    cfg = load_config(Path("configs/config.yaml"))
    bad = copy.deepcopy(cfg.raw)
    bad["render"]["speed"] = 5.0  # 600 / 5 = 120.0 >= 120.0 limit
    with pytest.raises(ValueError, match="duration_limit_s"):
        validate_config_dict(bad)


def test_allow_realtime_or_2x_when_duration_limit_disabled() -> None:
    cfg = load_config(Path("configs/config.yaml"))
    unbounded = copy.deepcopy(cfg.raw)
    unbounded["render"]["duration_limit_s"] = None
    unbounded["render"]["speed"] = 1.0  # 600s real-time output
    validate_config_dict(unbounded)

    unbounded["render"]["speed"] = 2.0  # 300s 2x output
    validate_config_dict(unbounded)
