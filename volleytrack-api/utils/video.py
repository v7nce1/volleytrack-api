"""
Video processing utilities.
Extracts frames from uploaded video files using OpenCV.
"""

import cv2
import numpy as np
import tempfile
import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

TARGET_WIDTH  = 640
TARGET_HEIGHT = 360
MAX_FRAMES    = 600


def extract_frames(
    video_bytes: bytes,
    target_fps: int = 60,
    max_frames: int = MAX_FRAMES,
) -> dict:
    """
    Extract frames from video bytes.

    Returns:
        {
            frames: list[np.ndarray],  # BGR frames resized to 640×360
            fps: float,
            duration_ms: float,
            original_width: int,
            original_height: int,
            frame_count: int,
        }
    """
    # Write to temp file — OpenCV needs a file path
    suffix = ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Could not open video file — is it a valid MP4/MOV/WebM?")

        video_fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_w         = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h         = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_ms    = (total_frames / video_fps) * 1000

        # How many source frames to skip to hit target_fps
        effective_fps  = min(target_fps, video_fps)
        frame_interval = max(1, round(video_fps / effective_fps))

        frames: list[np.ndarray] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                resized = cv2.resize(frame, (TARGET_WIDTH, TARGET_HEIGHT))
                frames.append(resized)

                if len(frames) >= max_frames:
                    break

            frame_idx += 1

        cap.release()

        if len(frames) < 5:
            raise ValueError(f"Only extracted {len(frames)} frames — video may be too short")

        actual_fps = effective_fps
        logger.info(
            f"Extracted {len(frames)} frames from {orig_w}×{orig_h} "
            f"video at {video_fps:.1f}fps → {actual_fps:.1f}fps"
        )

        return {
            "frames":           frames,
            "fps":              actual_fps,
            "duration_ms":      duration_ms,
            "original_width":   orig_w,
            "original_height":  orig_h,
            "frame_count":      len(frames),
        }

    finally:
        os.unlink(tmp_path)


def frame_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert BGR OpenCV frame to RGB."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
