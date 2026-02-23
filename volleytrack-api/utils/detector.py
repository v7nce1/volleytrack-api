"""
YOLOv8 volleyball detector.

Uses YOLOv8 pre-trained on COCO (class 32 = sports ball) as the base.
Fine-tuning on volleyball-specific data improves accuracy but the base
model already detects volleyballs reliably in good lighting conditions.

COCO class 32 (sports ball) covers: soccer balls, basketballs,
baseballs, tennis balls, and volleyballs.
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# COCO class index for sports ball
SPORTS_BALL_CLASS = 32

# Volleyball diameter in meters (official: 0.205–0.215m)
VOLLEYBALL_DIAMETER_M = 0.21


class BallDetection:
    def __init__(self, x: float, y: float, radius: float, confidence: float, frame: int):
        self.x = x
        self.y = y
        self.radius = radius
        self.confidence = confidence
        self.frame = frame

    def to_dict(self):
        return {
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "radius": round(self.radius, 2),
            "confidence": round(self.confidence, 4),
            "frame": self.frame,
        }


class VolleyballDetector:
    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.35):
        self.conf_threshold = conf_threshold
        logger.info(f"Loading YOLOv8 model from {model_path}")
        self.model = YOLO(model_path)
        logger.info("Model loaded successfully")

    def detect_frame(self, frame: np.ndarray, frame_idx: int = 0) -> Optional[BallDetection]:
        """
        Run YOLOv8 detection on a single frame.
        Returns the highest-confidence sports ball detection, or None.
        """
        results = self.model(
            frame,
            classes=[SPORTS_BALL_CLASS],
            conf=self.conf_threshold,
            verbose=False,
        )

        best: Optional[BallDetection] = None

        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue

            for box in result.boxes:
                conf = float(box.conf[0])
                if best is not None and conf <= best.confidence:
                    continue

                # xyxy format → center + radius
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                radius = ((x2 - x1) + (y2 - y1)) / 4  # avg of half-width and half-height

                best = BallDetection(
                    x=cx, y=cy,
                    radius=radius,
                    confidence=conf,
                    frame=frame_idx,
                )

        return best

    def detect_batch(self, frames: list[np.ndarray]) -> list[Optional[BallDetection]]:
        """
        Run detection on a batch of frames (faster than one-by-one).
        Processes in batches of 16 for memory efficiency.
        """
        detections: list[Optional[BallDetection]] = []
        batch_size = 16

        for batch_start in range(0, len(frames), batch_size):
            batch = frames[batch_start: batch_start + batch_size]
            results = self.model(
                batch,
                classes=[SPORTS_BALL_CLASS],
                conf=self.conf_threshold,
                verbose=False,
                stream=True,
            )

            for i, result in enumerate(results):
                frame_idx = batch_start + i
                best: Optional[BallDetection] = None

                if result.boxes is not None:
                    for box in result.boxes:
                        conf = float(box.conf[0])
                        if best is not None and conf <= best.confidence:
                            continue
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        cx = (x1 + x2) / 2
                        cy = (y1 + y2) / 2
                        radius = ((x2 - x1) + (y2 - y1)) / 4
                        best = BallDetection(cx, cy, radius, conf, frame_idx)

                detections.append(best)

        return detections

    def calibrate(self, detections: list[Optional[BallDetection]]) -> tuple[float, float]:
        """
        Estimate pixels-per-meter from detected ball size.
        Returns (pixels_per_meter, confidence).
        """
        radii = [d.radius for d in detections if d is not None and d.confidence > 0.5]

        if len(radii) < 3:
            # Fallback: assume ~45px diameter at 640px wide frame
            logger.warning("Not enough detections for calibration, using fallback")
            return (45.0 / VOLLEYBALL_DIAMETER_M, 0.3)

        # Use median to reject outliers
        median_radius = float(np.median(radii))
        diameter_px = median_radius * 2
        pixels_per_meter = diameter_px / VOLLEYBALL_DIAMETER_M

        # Confidence based on detection count and radius consistency
        std = float(np.std(radii))
        cv = std / median_radius if median_radius > 0 else 1.0
        consistency = max(0.0, 1.0 - cv)
        detection_rate = min(len(radii) / 20.0, 1.0)
        confidence = consistency * 0.6 + detection_rate * 0.4

        logger.info(f"Calibration: {pixels_per_meter:.1f} px/m, radius={median_radius:.1f}px, confidence={confidence:.2f}")
        return (round(pixels_per_meter, 2), round(confidence, 3))
