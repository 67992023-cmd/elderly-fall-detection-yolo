"""FastAPI Web Dashboard & REST API for the Elderly Fall Detection System."""

from __future__ import annotations

import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.fall_detector.config import DetectorConfig
from src.fall_detector.engine import FallDetectionEngine
from src.web.camera_manager import StreamManager, list_available_cameras

STATIC_DIR = Path(__file__).resolve().parent / "static"


class StartStreamRequest(BaseModel):
    source: str = "0"
    source_type: Literal["webcam", "rtsp", "video", "demo"] = "webcam"


class ConfigUpdateRequest(BaseModel):
    model_name: Optional[str] = None
    device: Optional[Literal["auto", "cpu", "cuda", "mps"]] = None
    confidence: Optional[float] = None
    torso_angle_threshold: Optional[float] = None
    aspect_ratio_threshold: Optional[float] = None
    hip_drop_velocity_threshold: Optional[float] = None
    confirm_seconds: Optional[float] = None
    cooldown_seconds: Optional[float] = None
    audio_alarm_enabled: Optional[bool] = None
    save_snapshots: Optional[bool] = None
    draw_skeleton: Optional[bool] = None
    draw_metrics: Optional[bool] = None


def create_app(config: Optional[DetectorConfig] = None) -> FastAPI:
    """Application factory so tests and CLI can configure custom data dirs."""
    engine = FallDetectionEngine(config or DetectorConfig())
    stream_manager = StreamManager(engine)

    uploads_dir = engine.config.data_path / "uploads"
    outputs_dir = engine.config.data_path / "outputs"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        stream_manager.stop()

    app = FastAPI(
        title="Elderly Fall Detection System (YOLO-Pose)",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.stream_manager = stream_manager

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>Elderly Fall Detection API</h1>")
        return FileResponse(str(index_file))

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "version": "1.0.0",
            "device": engine.device,
            "model_name": engine.config.model_name,
            "stream_running": stream_manager.get_status()["running"],
        }

    @app.get("/api/status")
    def status():
        st = stream_manager.get_status()
        st["total_events"] = len(engine.events.list_events(limit=200))
        return st

    @app.get("/api/cameras")
    def cameras():
        if stream_manager.get_status()["running"] and stream_manager.get_status()["source_type"] == "webcam":
            # Avoid interrupting an active OpenCV webcam handle during probe
            return {
                "cameras": getattr(app.state, "cached_cameras", [{"index": "0", "label": "Camera 0"}, {"index": "1", "label": "Camera 1"}]),
                "cached": True,
            }
        found = list_available_cameras()
        app.state.cached_cameras = found
        return {"cameras": found, "cached": False}

    @app.post("/api/stream/start")
    def start_stream(req: StartStreamRequest):
        return stream_manager.start(source=req.source, source_type=req.source_type)

    @app.post("/api/stream/stop")
    def stop_stream():
        return stream_manager.stop()

    @app.get("/api/stream")
    def video_stream():
        if not stream_manager.get_status()["running"]:
            raise HTTPException(status_code=409, detail="Stream is not running. Start it first.")
        return StreamingResponse(
            stream_manager.mjpeg_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/config")
    def get_config():
        return engine.config.model_dump()

    @app.post("/api/config")
    def update_config(req: ConfigUpdateRequest):
        updates = {k: v for k, v in req.model_dump().items() if v is not None}
        updated = engine.update_config(updates)
        return updated.model_dump()

    @app.post("/api/config/reset")
    def reset_config():
        defaults = DetectorConfig(data_dir=engine.config.data_dir)
        updated = engine.update_config(defaults.model_dump())
        return updated.model_dump()

    @app.get("/api/events")
    def list_events(limit: int = 50):
        return {"events": engine.events.list_events(limit=max(1, min(limit, 200)))}

    @app.delete("/api/events")
    def clear_events():
        removed = engine.events.clear_events()
        return {"cleared": removed}

    @app.get("/api/events/csv")
    def download_events_csv():
        csv_path = engine.events.csv_path
        if not csv_path.exists():
            raise HTTPException(status_code=404, detail="No fall events recorded yet.")
        return FileResponse(
            str(csv_path),
            media_type="text/csv",
            filename="fall_events.csv",
        )

    @app.get("/api/snapshots/{filename}")
    def get_snapshot(filename: str):
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.endswith(".jpg"):
            raise HTTPException(status_code=400, detail="Invalid snapshot filename.")
        path = engine.events.snapshots_dir / safe_name
        if not path.exists():
            raise HTTPException(status_code=404, detail="Snapshot not found.")
        return FileResponse(str(path), media_type="image/jpeg")

    @app.post("/api/test-alarm")
    def test_alarm():
        played = engine.alarm.play_async()
        return {"triggered": played, "wav_path": str(engine.alarm.wav_path)}

    @app.post("/api/upload")
    async def upload_and_analyze(file: UploadFile = File(...)):
        original_name = Path(file.filename or "upload.mp4").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
            raise HTTPException(
                status_code=400,
                detail="Unsupported video format. Please upload MP4, MOV, AVI, MKV, or WEBM.",
            )

        job_id = uuid.uuid4().hex[:8]
        in_path = uploads_dir / f"{job_id}_{original_name}"
        out_name = f"analyzed_{job_id}_{Path(original_name).stem}.mp4"
        out_path = outputs_dir / out_name

        with in_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        try:
            summary = engine.analyze_video_file(in_path, out_path)
            summary["download_url"] = f"/api/outputs/{out_name}"
            return summary
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Video analysis failed: {exc}") from exc

    @app.get("/api/outputs/{filename}")
    def download_output_video(filename: str):
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.endswith(".mp4"):
            raise HTTPException(status_code=400, detail="Invalid output filename.")
        path = outputs_dir / safe_name
        if not path.exists():
            raise HTTPException(status_code=404, detail="Output video not found.")
        return FileResponse(str(path), media_type="video/mp4", filename=safe_name)

    return app


app = create_app()
