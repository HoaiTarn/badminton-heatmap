"""Recompute coverage and motion from the frozen V3 evidence, without a raw video."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "report" / "evidence"


def require(truth: bool, label: str) -> None:
    if not truth:
        raise ValueError(label)


def check_hash(path: Path, expected: str) -> None:
    with path.open("rb") as fh:
        require(hashlib.file_digest(fh, "sha256").hexdigest() == expected, f"Hash mismatch: {path}")


def measure(rows: list[dict[str, str]], shoes: bool) -> dict[str, float]:
    seconds = mid = right = distance = elapsed = 0.0
    pairs = 0
    prev = None
    for i, r in enumerate(rows):
        require(int(r["k"]) == i, f"Wrong sample order at {i}")
        if r["valid"] != "1" or (shoes and r["source"] not in ("one_foot", "two_feet")):
            prev = None
            continue
        xy = float(r["x_m"]), float(r["y_m"])
        dt = float(r["dt_s"])
        seconds += dt
        if 1.98 <= xy[1] < 4.72:
            mid += dt
        if xy[0] >= 2.59:
            right += dt
        if prev is not None and prev["shot_id"] == r["shot_id"]:
            interval = float(r["t_s"]) - float(prev["t_s"])
            require(interval > 0.0, "Non-increasing track times")
            elapsed += interval
            distance += math.dist(xy, (float(prev["x_m"]), float(prev["y_m"])))
            pairs += 1
        prev = r
    require(seconds > 0.0 and elapsed > 0.0, "Not enough observations")
    return dict(seconds=seconds, middle_pct=100*mid/seconds, right_pct=100*right/seconds,
                pairs=pairs, distance_m=distance, elapsed_s=elapsed, speed_mps=distance/elapsed)


def audit(tag: str, demo: Path | None = None) -> dict[str, Any]:
    folder = EVIDENCE / tag
    hashes = json.loads((folder / "render_receipt.json").read_text())["artifacts_sha256"]
    for key, name in (("h_json","H.json"), ("tracks_csv","tracks.csv"), ("summary_json","summary.json"),
                      ("heatmap_png","heatmap.png"), ("heatmap_active_png","heatmap_active.png")):
        check_hash(folder / name, hashes[key])
    if demo is not None:
        check_hash(demo, hashes["demo_mp4"])
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "tracks.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    require(len(rows) == 9000 and abs(sum(float(r["dt_s"]) for r in rows)-600) < 0.001, tag)
    total, feet = measure(rows, False), measure(rows, True)
    for a, b, tol in [(total["seconds"], summary["valid_seconds"], 0.0001),
                      (feet["seconds"], summary["feet_observed_seconds"], 0.0001),
                      (total["distance_m"], summary["analytics"]["total_distance_m"], 0.0051),
                      (total["speed_mps"], summary["analytics"]["avg_speed_mps"], 0.00051)]:
        require(abs(a-b) < tol, f"{tag}: {a} != {b}")
    return {"all_valid": total, "shoes_only": feet}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo",type=Path,help="Optional CM25 demo to check by SHA-256")
    args = parser.parse_args()
    model = json.loads((EVIDENCE / "evaluation.json").read_text())
    check_hash(ROOT / "models" / "best.pt", model["checkpoint"])
    print(json.dumps({"cm25":audit("cm25",args.demo), "bwf20":audit("bwf20")}, indent=2))


if __name__ == "__main__":
    main()
