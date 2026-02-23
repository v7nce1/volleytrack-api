"""
Ball tracker using a simple Kalman filter for smooth trajectory estimation.

The Kalman filter handles:
- Missing detections (occlusion, motion blur)
- Noisy bounding boxes from YOLOv8
- Predicting ball position between frames

State vector: [x, y, vx, vy]  (position + velocity)
"""

import numpy as np
from typing import Optional
from utils.detector import BallDetection
import logging

logger = logging.getLogger(__name__)


class KalmanBallTracker:
    def __init__(self):
        # State transition matrix (constant velocity model)
        self.F = np.array([
            [1, 0, 1, 0],  # x  = x  + vx
            [0, 1, 0, 1],  # y  = y  + vy
            [0, 0, 1, 0],  # vx = vx
            [0, 0, 0, 1],  # vy = vy
        ], dtype=float)

        # Measurement matrix (we observe x, y only)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=float)

        # Process noise covariance
        self.Q = np.eye(4) * 2.0

        # Measurement noise covariance
        self.R = np.eye(2) * 5.0

        # Initial state covariance
        self.P = np.eye(4) * 100.0

        self.x: Optional[np.ndarray] = None
        self.initialized = False
        self.lost_frames = 0
        self.max_lost = 10

    def init(self, detection: BallDetection):
        self.x = np.array([detection.x, detection.y, 0.0, 0.0], dtype=float)
        self.P = np.eye(4) * 100.0
        self.initialized = True
        self.lost_frames = 0

    def predict(self) -> tuple[float, float]:
        if not self.initialized:
            raise RuntimeError("Tracker not initialized")
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0]), float(self.x[1])

    def update(self, detection: Optional[BallDetection]) -> tuple[float, float]:
        if not self.initialized:
            if detection:
                self.init(detection)
                return detection.x, detection.y
            return 0.0, 0.0

        # Predict step
        self.predict()

        if detection is not None:
            self.lost_frames = 0
            # Innovation
            z = np.array([detection.x, detection.y])
            y = z - self.H @ self.x
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            # Update state
            self.x = self.x + K @ y
            self.P = (np.eye(4) - K @ self.H) @ self.P
        else:
            self.lost_frames += 1

        return float(self.x[0]), float(self.x[1])

    @property
    def is_tracking(self) -> bool:
        return self.initialized and self.lost_frames < self.max_lost


class TrajectoryAnalyzer:
    """
    Converts tracked positions into displacement + speed measurements.
    """

    def analyze(
        self,
        positions: list[tuple[Optional[float], Optional[float]]],
        pixels_per_meter: float,
        fps: float,
    ) -> dict:
        """
        Returns trajectory data and speed measurements.
        """
        displacements = []
        speeds_kmh = []

        for i in range(len(positions)):
            if i == 0:
                displacements.append(0.0)
                speeds_kmh.append(0.0)
                continue

            prev = positions[i - 1]
            curr = positions[i]

            if prev[0] is None or curr[0] is None:
                displacements.append(0.0)
                speeds_kmh.append(0.0)
                continue

            disp_px = float(np.hypot(curr[0] - prev[0], curr[1] - prev[1]))
            disp_m  = disp_px / pixels_per_meter
            speed_ms = disp_m * fps
            speed_kmh = speed_ms * 3.6

            displacements.append(round(disp_px, 2))
            speeds_kmh.append(round(speed_kmh, 2))

        # Smooth speeds with a 5-frame rolling window
        smoothed = self._smooth(speeds_kmh, window=5)

        # Find peak velocity frame
        peak_idx = int(np.argmax(smoothed)) if smoothed else 0
        peak_speed = smoothed[peak_idx] if smoothed else 0.0

        # Average speed around peak (3-frame window)
        win = smoothed[max(0, peak_idx - 1): peak_idx + 2]
        avg_speed = float(np.mean([s for s in win if s > 0])) if win else 0.0

        # Tracking consistency (fraction of frames with valid position)
        valid = sum(1 for p in positions if p[0] is not None)
        consistency = valid / max(len(positions), 1)

        # Speed confidence
        valid_speeds = [s for s in smoothed if s > 0]
        if len(valid_speeds) > 3:
            cv = float(np.std(valid_speeds) / np.mean(valid_speeds)) if np.mean(valid_speeds) > 0 else 1.0
            smoothness = max(0.0, 1.0 - cv)
        else:
            smoothness = 0.4

        confidence = round(consistency * 0.5 + smoothness * 0.5, 3)

        return {
            "speed_kmh":        round(avg_speed, 2),
            "peak_speed_kmh":   round(peak_speed, 2),
            "confidence":       confidence,
            "peak_frame_index": peak_idx,
            "tracking_consistency": round(consistency, 3),
            "trajectory": [
                {
                    "frame":        i,
                    "x":            positions[i][0],
                    "y":            positions[i][1],
                    "displacement": displacements[i],
                    "speed_kmh":    smoothed[i],
                }
                for i in range(len(positions))
            ],
        }

    @staticmethod
    def _smooth(values: list[float], window: int = 5) -> list[float]:
        result = []
        for i in range(len(values)):
            start = max(0, i - window // 2)
            end   = min(len(values), i + window // 2 + 1)
            chunk = [v for v in values[start:end] if v > 0]
            result.append(round(float(np.mean(chunk)), 2) if chunk else 0.0)
        return result
