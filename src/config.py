"""YAML configuration loader and strict schema/constraint validator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

FORBIDDEN_POSE_TOKENS = ("pose", "mediapipe", "rtmpose", "rtmo", "openpose", "mmpose")


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Validated root configuration paired with resolved project paths."""

    root_dir: Path
    raw: dict[str, Any]

    def resolve(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.root_dir / p).resolve()


def _require_mapping(parent: dict[str, Any], key: str) -> dict[str, Any]:
    val = parent.get(key)
    if not isinstance(val, dict):
        raise ValueError(f"Config section '{key}' must be a mapping")
    return val


def validate_config_dict(cfg: dict[str, Any]) -> None:
    """Validate critical assignment, geometry, and pipeline invariants."""
    for section in (
        "project",
        "input",
        "data",
        "model",
        "train",
        "detect",
        "court",
        "calibration",
        "scene",
        "tracking",
        "heatmap",
        "render",
    ):
        _require_mapping(cfg, section)

    inp = cfg["input"]
    if float(inp["duration_s"]) <= 0:
        raise ValueError("input.duration_s must be positive")
    if int(inp["sample_hz"]) <= 0:
        raise ValueError("input.sample_hz must be positive")
    if inp.get("target") != "near_single":
        raise ValueError("input.target must be 'near_single'")
    if "allow_side_switch" in inp and not isinstance(inp["allow_side_switch"], bool):
        raise ValueError("input.allow_side_switch must strictly be a boolean (true/false)")

    scene_cfg = cfg["scene"]
    if "same_player_verified" in scene_cfg and not isinstance(scene_cfg["same_player_verified"], bool):
        raise ValueError("scene.same_player_verified must strictly be a boolean (true/false)")

    data = cfg["data"]
    ratio = data["split_ratio"]
    if len(ratio) != 3 or abs(sum(float(x) for x in ratio) - 1.0) > 1e-6:
        raise ValueError("data.split_ratio must contain 3 floats summing to 1.0")

    model = cfg["model"]
    if model.get("task") != "detect":
        raise ValueError("model.task must strictly be 'detect' (pose models are forbidden)")
    for key in ("init", "weights"):
        val = str(model.get(key, "")).lower()
        for token in FORBIDDEN_POSE_TOKENS:
            if token in val:
                raise ValueError(
                    f"Forbidden pose reference '{token}' in model.{key}: {model.get(key)}"
                )

    names = model.get("names")
    if names != {0: "player", 1: "foot"} and names != {"0": "player", "1": "foot"}:
        raise ValueError("model.names must strictly be {0: 'player', 1: 'foot'}")
    if int(model["imgsz"]) < 320 or int(model["imgsz"]) % 32 != 0:
        raise ValueError("model.imgsz must be >= 320 and a multiple of 32")

    detect = cfg["detect"]
    conf = float(detect["conf"])
    p_conf = float(detect["player_conf"])
    f_conf = float(detect["foot_conf"])
    p_low = float(detect.get("player_low_conf", p_conf))
    f_low = float(detect.get("foot_low_conf", f_conf))
    if conf > min(p_conf, f_conf, p_low, f_low):
        raise ValueError(
            "detect.conf must be <= min(detect.player_conf, detect.foot_conf, "
            "detect.player_low_conf, detect.foot_low_conf) "
            "so candidate boxes are not pruned before class-specific filtering"
        )

    court = cfg["court"]
    width_m = float(court["width_m"])
    length_m = float(court["length_m"])
    short_m = float(court["short_service_m"])
    center_x_m = float(court["center_x_m"])
    rear_m = float(court["rear_from_net_m"])
    if abs(width_m - 5.18) > 1e-3 or abs(length_m - 6.70) > 1e-3:
        raise ValueError("BWF singles half-court must be 5.18m x 6.70m")
    if abs(center_x_m - width_m / 2.0) > 1e-6:
        raise ValueError("court.center_x_m must equal court.width_m / 2")
    if not (0.0 < short_m < rear_m < length_m):
        raise ValueError("Court Y thresholds must satisfy 0 < short_service_m < rear_from_net_m < length_m")

    render = cfg["render"]
    speed = float(render["speed"])
    raw_limit = render.get("duration_limit_s")
    limit_s = float(raw_limit) if raw_limit is not None else 0.0
    if speed <= 0:
        raise ValueError("render.speed must be > 0")
    if limit_s > 0.0 and float(inp["duration_s"]) / speed >= limit_s:
        raise ValueError(
            f"Demo video duration ({float(inp['duration_s']) / speed:.1f}s) "
            f"must be strictly less than render.duration_limit_s ({limit_s}s)"
        )


def load_config(config_path: str | Path) -> ProjectConfig:
    """Load YAML configuration using safe_load and resolve root directory."""
    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError("Root of config.yaml must be a mapping")

    validate_config_dict(raw)
    root_dir = path.parent.parent if path.parent.name == "configs" else path.parent
    return ProjectConfig(root_dir=root_dir, raw=raw)
