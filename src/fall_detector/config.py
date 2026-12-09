"""Configuration model for the Elderly Fall Detection System."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


class DetectorConfig(BaseModel):
    """Runtime configuration for YOLO-Pose fall detection and alerting."""

    model_name: str = Field(
        default_factory=lambda: os.getenv("FALL_MODEL", "yolo11n-pose.pt"),
        description="Ultralytics YOLO-Pose weights file (auto-downloaded on first run).",
    )
    device: Literal["auto", "cpu", "cuda", "mps"] = Field(
        default_factory=lambda: os.getenv("FALL_DEVICE", "auto"),  # type: ignore[arg-type]
        description="Inference device: auto picks CUDA, then Apple MPS, then CPU.",
    )
    confidence: float = Field(
        default_factory=lambda: _env_float("FALL_CONFIDENCE", 0.35),
        ge=0.1,
        le=0.95,
        description="Minimum YOLO person detection confidence.",
    )
    keypoint_confidence: float = Field(
        default=0.30,
        ge=0.05,
        le=0.95,
        description="Minimum pose keypoint confidence required to trust a joint.",
    )
    torso_angle_threshold: float = Field(
        default_factory=lambda: _env_float("FALL_TORSO_ANGLE_DEG", 52.0),
        ge=25.0,
        le=85.0,
        description="Torso angle from vertical (degrees) above which posture is considered fallen.",
    )
    aspect_ratio_threshold: float = Field(
        default_factory=lambda: _env_float("FALL_ASPECT_RATIO", 1.15),
        ge=0.7,
        le=2.5,
        description="Bounding box width/height ratio indicating a horizontal body.",
    )
    hip_drop_velocity_threshold: float = Field(
        default_factory=lambda: _env_float("FALL_DROP_VELOCITY", 0.55),
        ge=0.1,
        le=3.0,
        description="Downward hip velocity (body-heights/sec) indicating a rapid fall.",
    )
    confirm_seconds: float = Field(
        default_factory=lambda: _env_float("FALL_CONFIRM_SECONDS", 1.5),
        ge=0.0,
        le=15.0,
        description="Seconds a person must stay down before confirming a fall (reduces false alarms).",
    )
    recovery_seconds: float = Field(
        default=1.0,
        ge=0.2,
        le=10.0,
        description="Seconds a person must be upright to clear an active fall state.",
    )
    cooldown_seconds: float = Field(
        default_factory=lambda: _env_float("FALL_COOLDOWN_SECONDS", 10.0),
        ge=1.0,
        le=300.0,
        description="Minimum seconds between repeated alerts for the same person.",
    )
    track_timeout_seconds: float = Field(
        default=5.0,
        ge=1.0,
        le=30.0,
        description="Seconds before an unseen tracked person is removed from memory.",
    )
    audio_alarm_enabled: bool = Field(
        default_factory=lambda: _env_bool("FALL_AUDIO_ALARM", True),
        description="Play a local PC audio alarm when a fall is confirmed.",
    )
    save_snapshots: bool = Field(
        default_factory=lambda: _env_bool("FALL_SAVE_SNAPSHOTS", True),
        description="Save an annotated JPEG snapshot whenever a fall is confirmed.",
    )
    draw_skeleton: bool = Field(
        default=True,
        description="Render YOLO-Pose 17-keypoint skeleton overlay on video frames.",
    )
    draw_metrics: bool = Field(
        default=True,
        description="Render HUD status bar and per-person posture angle labels.",
    )
    data_dir: str = Field(
        default_factory=lambda: os.getenv("FALL_DATA_DIR", "data"),
        description="Directory where logs, snapshots, uploads, and outputs are stored.",
    )

    def resolve_device(self) -> str:
        """Resolve 'auto' into the best available PyTorch accelerator."""
        if self.device != "auto":
            return self.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)
