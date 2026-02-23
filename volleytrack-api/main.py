"""
VolleyTrack API — FastAPI backend for YOLOv8 volleyball analysis.

Endpoints:
  GET  /health              — Health check (Railway uses this)
  POST /analyze             — Analyze a video file, returns speed + trajectory
  POST /analyze/session     — Analyze and auto-save results to Supabase
  GET  /model/info          — Current model info and stats
"""

import os
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

from utils.detector  import VolleyballDetector
from utils.pipeline  import run_analysis

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH         = os.getenv("MODEL_PATH", "yolov8n.pt")
CONF_THRESHOLD     = float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))
API_SECRET_KEY     = os.getenv("API_SECRET_KEY", "")
ALLOWED_ORIGINS    = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
MAX_FILE_SIZE_MB   = 500

# ─── App state ────────────────────────────────────────────────────────────────
detector: Optional[VolleyballDetector] = None
model_load_time: Optional[float] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global detector, model_load_time
    t0 = time.time()
    logger.info(f"Loading YOLOv8 model: {MODEL_PATH}")
    try:
        detector = VolleyballDetector(
            model_path=MODEL_PATH,
            conf_threshold=CONF_THRESHOLD,
        )
        model_load_time = time.time() - t0
        logger.info(f"Model ready in {model_load_time:.1f}s")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    yield

    logger.info("Shutting down")


app = FastAPI(
    title="VolleyTrack API",
    version="1.0.0",
    description="YOLOv8-powered volleyball speed and detection API",
    lifespan=lifespan,
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─── Auth dependency ──────────────────────────────────────────────────────────
def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")):
    """
    Simple API key check. The frontend sends this header on every request.
    Set API_SECRET_KEY in both Railway and Vercel environment variables.
    """
    if API_SECRET_KEY and x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Railway health check endpoint."""
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "model_loaded": detector is not None,
        "model_load_time_s": model_load_time,
    }


@app.get("/model/info")
async def model_info(_: str = Depends(verify_api_key)):
    """Returns info about the currently loaded model."""
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_path":        MODEL_PATH,
        "conf_threshold":    CONF_THRESHOLD,
        "model_load_time_s": model_load_time,
        "is_fine_tuned":     MODEL_PATH != "yolov8n.pt",
    }


@app.post("/analyze")
async def analyze_video(
    video: UploadFile = File(..., description="Video file (MP4, MOV, WebM)"),
    camera_angle: str = Form("sideline", description="sideline or behind_court"),
    target_fps: int   = Form(60, description="Target FPS for frame extraction"),
    _: str = Depends(verify_api_key),
):
    """
    Analyze a volleyball video.

    Returns speed, trajectory, and detection data.
    The Next.js frontend calls this when browser-side CV confidence is low.
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet — try again in a moment")

    # Validate file type
    content_type = video.content_type or ""
    if not content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="File must be a video (MP4, MOV, WebM)")

    # Check file size
    video_bytes = await video.read()
    size_mb = len(video_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {size_mb:.1f}MB (max {MAX_FILE_SIZE_MB}MB)"
        )

    logger.info(f"Analyzing {video.filename} ({size_mb:.1f}MB), angle={camera_angle}")

    t0 = time.time()
    try:
        result = run_analysis(
            video_bytes=video_bytes,
            camera_angle=camera_angle,
            detector=detector,
            target_fps=min(target_fps, 60),
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    elapsed = time.time() - t0
    result["processing_time_s"] = round(elapsed, 2)
    logger.info(f"Done in {elapsed:.1f}s — {result['speed_kmh']} km/h")

    return JSONResponse(content=result)


@app.post("/analyze/session")
async def analyze_and_save(
    video: UploadFile = File(...),
    session_id: str   = Form(..., description="Supabase session ID to update"),
    camera_angle: str = Form("sideline"),
    target_fps: int   = Form(60),
    _: str = Depends(verify_api_key),
):
    """
    Analyze video and save results directly to Supabase.
    Used when the frontend wants to offload the entire pipeline to the cloud.
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    video_bytes = await video.read()
    size_mb = len(video_bytes) / (1024 * 1024)

    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(status_code=413, detail=f"File too large ({size_mb:.1f}MB)")

    try:
        result = run_analysis(
            video_bytes=video_bytes,
            camera_angle=camera_angle,
            detector=detector,
            target_fps=min(target_fps, 60),
        )
    except Exception as e:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=str(e))

    # Save to Supabase if configured
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

    if supabase_url and supabase_key:
        try:
            from supabase import create_client
            sb = create_client(supabase_url, supabase_key)

            sb.table("sessions").update({
                "speed_kmh":               result["speed_kmh"],
                "peak_speed_kmh":          result["peak_speed_kmh"],
                "speed_confidence":        result["speed_confidence"],
                "used_cloud_fallback":     True,
                "calibration_px_per_meter": result["calibration_px_per_meter"],
                "calibration_confidence":  result["calibration_confidence"],
                "clip_duration_ms":        result["clip_duration_ms"],
            }).eq("id", session_id).execute()

            sb.table("trajectory_snapshots").upsert({
                "session_id":         session_id,
                "frame_indices":      result["trajectory_frame_indices"],
                "speeds_kmh":         result["trajectory_speeds"],
                "positions_x":        result["trajectory_x"],
                "positions_y":        result["trajectory_y"],
                "total_frames":       result["frame_count"],
                "fps":                result["fps"],
                "contact_frame_index": result["contact_frame_index"],
            }).execute()

            logger.info(f"Saved results for session {session_id}")
        except Exception as e:
            logger.error(f"Failed to save to Supabase: {e}")
            # Don't fail the request — return results even if save fails
            result["supabase_save_error"] = str(e)

    return JSONResponse(content=result)
