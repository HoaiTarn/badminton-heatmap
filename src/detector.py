"""2-class YOLO object detector wrapper (player, foot only; no pose models)."""

from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO

from .types import Detection, Frame


class YoloFootPlayerDetector:
    """Detect-only Ultralytics wrapper enforcing {0: 'player', 1: 'foot'}."""

    def __init__(
        self,
        weights_path: Path,
        imgsz: int = 960,
        conf: float = 0.15,
        iou: float = 0.50,
        max_det: int = 24,
        device: int | str = 0,
    ) -> None:
        if not weights_path.is_file():
            raise FileNotFoundError(f"Trained weights not found: {weights_path}")

        self.model = YOLO(str(weights_path))
        if getattr(self.model, "task", None) != "detect":
            raise ValueError(f"Model task must be 'detect', got {getattr(self.model, 'task', None)}")

        names = getattr(self.model, "names", None)
        if names != {0: "player", 1: "foot"}:
            raise ValueError(f"Model names must be {{0: 'player', 1: 'foot'}}, got {names}")

        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.device = device

    def detect(self, frame: Frame) -> list[Detection]:
        results = self.model.predict(
            source=frame.image_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            agnostic_nms=False,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        conf_arr = boxes.conf.detach().cpu().numpy()
        cls_arr = boxes.cls.detach().cpu().numpy()

        detections: list[Detection] = []
        for i in range(len(cls_arr)):
            x1, y1, x2, y2 = (float(v) for v in xyxy_arr[i])
            detections.append(
                Detection(
                    cls=int(cls_arr[i]),
                    conf=float(conf_arr[i]),
                    xyxy_px=(x1, y1, x2, y2),
                )
            )
        return detections
