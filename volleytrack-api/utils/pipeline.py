"""
Full analysis pipeline — orchestrates detection, tracking, and speed calculation.

Flow:
1. Extract frames from video
2. Run YOLOv8 on every frame (batched)
3. Kalman filter smoothing on detections
4. Calibrate scale from median ball radius
5. Calculate speed from displacement
6. Return complete result
"""

import logging
import numpy as np
from typing import Optional

from utils.detector import VolleyballDetector, BallDetection
from utils.tracker  import KalmanBallTracker, TrajectoryAnalyzer
from utils.video    import extract_frames

logger = logging.getLogger(__name__)


def run_analysis(
    video_bytes: bytes,
    camera_angle: str,
    detector: VolleyballDetector,
    target_fps: int = 60,
) -> dict:
    """
    Run the full CV pipeline on a video.

    Returns analysis result dict compatible with the Next.js frontend.
    """
    # ── Step 1: Extract frames ─────────────────────────────────────────────
    logger.info("Extracting frames...")
    video_data = extract_frames(video_bytes, target_fps=target_fps)
    frames     = video_data["frames"]
    fps        = video_data["fps"]
    duration_ms = video_data["duration_ms"]

    logger.info(f"Got {len(frames)} frames at {fps} fps")

    # ── Step 2: YOLOv8 detection on every frame ────────────────────────────
    logger.info("Running YOLOv8 detection...")
    raw_detections: list[Optional[BallDetection]] = detector.detect_batch(frames)

    detected_count = sum(1 for d in raw_detections if d is not None)
    logger.info(f"Detected ball in {detected_count}/{len(frames)} frames")

    # ── Step 3: Kalman filter tracking ────────────────────────────────────
    logger.info("Running Kalman filter...")
    tracker   = KalmanBallTracker()
    positions: list[tuple[Optional[float], Optional[float]]] = []

    for i, detection in enumerate(raw_detections):
        if not tracker.is_tracking and detection is not None:
            tracker.init(detection)

        if tracker.is_tracking:
            x, y = tracker.update(detection)
            positions.append((round(x, 2), round(y, 2)))
        elif detection is not None:
            positions.append((round(detection.x, 2), round(detection.y, 2)))
        else:
            positions.append((None, None))

    # ── Step 4: Scale calibration ──────────────────────────────────────────
    logger.info("Calibrating scale...")
    px_per_meter, calib_confidence = detector.calibrate(raw_detections)

    # ── Step 5: Speed calculation ──────────────────────────────────────────
    logger.info("Calculating speed...")
    analyzer   = TrajectoryAnalyzer()
    speed_data = analyzer.analyze(positions, px_per_meter, fps)

    # ── Step 6: Build result ───────────────────────────────────────────────
    # Overall confidence = tracking × calibration
    speed_confidence = round(
        speed_data["confidence"] * 0.7 + calib_confidence * 0.3, 3
    )

    # Clamp speed to realistic range (0–200 km/h)
    speed_kmh      = min(max(speed_data["speed_kmh"], 0), 200)
    peak_speed_kmh = min(max(speed_data["peak_speed_kmh"], 0), 200)

    result = {
        # Speed
        "speed_kmh":               round(speed_kmh, 2),
        "peak_speed_kmh":          round(peak_speed_kmh, 2),
        "speed_confidence":        speed_confidence,
        "used_cloud_fallback":     True,

        # Calibration
        "calibration_px_per_meter": px_per_meter,
        "calibration_confidence":   calib_confidence,

        # Trajectory
        "contact_frame_index":     speed_data["peak_frame_index"],
        "frame_count":             len(frames),
        "fps":                     fps,
        "clip_duration_ms":        duration_ms,
        "camera_angle":            camera_angle,

        # Trajectory arrays (for frontend scrubber)
        "trajectory_frame_indices": [t["frame"] for t in speed_data["trajectory"]],
        "trajectory_speeds":        [t["speed_kmh"] for t in speed_data["trajectory"]],
        "trajectory_x":             [t["x"] for t in speed_data["trajectory"]],
        "trajectory_y":             [t["y"] for t in speed_data["trajectory"]],

        # Detection confidence per frame (useful for debugging)
        "detection_confidences": [
            round(d.confidence, 3) if d else 0.0 for d in raw_detections
        ],
    }

    logger.info(
        f"Analysis complete: {speed_kmh:.1f} km/h "
        f"(peak {peak_speed_kmh:.1f}), confidence={speed_confidence:.2f}"
    )

    return result
