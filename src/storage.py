"""CSV/JSONL serialization for audited TrackPoints and summary reports."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from .types import TrackPoint

TRACK_COLUMNS = [
    "k",
    "t_s",
    "dt_s",
    "pts_s",
    "frame_idx",
    "shot_id",
    "player_xyxy",
    "feet_xyxy",
    "contacts_uv",
    "source",
    "x_raw_m",
    "y_raw_m",
    "x_m",
    "y_m",
    "status",
    "reason",
    "valid",
]


def _opt_float(val: Optional[float], fmt: str = "{:.4f}") -> str:
    return "" if val is None else fmt.format(val)


def _parse_opt_float(val: str) -> Optional[float]:
    return None if val == "" else float(val)


def save_tracks_csv(tracks: Sequence[TrackPoint], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(TRACK_COLUMNS)
        for tp in tracks:
            writer.writerow(
                [
                    tp.k,
                    f"{tp.t_s:.9f}",
                    f"{tp.dt_s:.9f}",
                    _opt_float(tp.pts_s, "{:.9f}"),
                    "" if tp.frame_idx is None else str(tp.frame_idx),
                    tp.shot_id,
                    "" if tp.player_xyxy is None else json.dumps([round(x, 2) for x in tp.player_xyxy]),
                    json.dumps([[round(x, 2) for x in f] for f in tp.feet_xyxy]),
                    json.dumps([[round(x, 2) for x in c] for c in tp.contacts_uv]),
                    tp.source,
                    _opt_float(tp.x_raw_m, "{:.4f}"),
                    _opt_float(tp.y_raw_m, "{:.4f}"),
                    _opt_float(tp.x_m, "{:.4f}"),
                    _opt_float(tp.y_m, "{:.4f}"),
                    tp.status,
                    tp.reason,
                    "1" if tp.valid else "0",
                ]
            )


def load_tracks_csv(path: Path) -> list[TrackPoint]:
    rows: list[TrackPoint] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            p_raw = raw["player_xyxy"]
            p_xyxy = tuple(float(v) for v in json.loads(p_raw)) if p_raw else None
            f_xyxy = tuple(tuple(float(v) for v in box) for box in json.loads(raw["feet_xyxy"]))
            c_uv = tuple(tuple(float(v) for v in pt) for pt in json.loads(raw["contacts_uv"]))
            rows.append(
                TrackPoint(
                    k=int(raw["k"]),
                    t_s=float(raw["t_s"]),
                    dt_s=float(raw["dt_s"]),
                    pts_s=_parse_opt_float(raw["pts_s"]),
                    frame_idx=None if raw["frame_idx"] == "" else int(raw["frame_idx"]),
                    shot_id=str(raw["shot_id"]),
                    player_xyxy=p_xyxy,  # type: ignore[arg-type]
                    feet_xyxy=f_xyxy,    # type: ignore[arg-type]
                    contacts_uv=c_uv,    # type: ignore[arg-type]
                    source=str(raw["source"]),  # type: ignore[arg-type]
                    x_raw_m=_parse_opt_float(raw["x_raw_m"]),
                    y_raw_m=_parse_opt_float(raw["y_raw_m"]),
                    x_m=_parse_opt_float(raw["x_m"]),
                    y_m=_parse_opt_float(raw["y_m"]),
                    status=str(raw["status"]),  # type: ignore[arg-type]
                    reason=str(raw["reason"]),
                    valid=raw["valid"] in ("1", "true", "True"),
                )
            )
    return rows
