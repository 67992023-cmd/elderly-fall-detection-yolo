"""Core YOLO-Pose fall detection engine."""

from .alerts import AudioAlarm, EventManager, FallEvent
from .config import DetectorConfig
from .engine import FallDetectionEngine, FrameResult
from .pose_math import COCO_SKELETON, PoseMetrics, compute_pose_metrics
from .state_machine import FallState, FallTracker, PersonAssessment

__all__ = [
    "AudioAlarm",
    "COCO_SKELETON",
    "DetectorConfig",
    "EventManager",
    "FallDetectionEngine",
    "FallEvent",
    "FallState",
    "FallTracker",
    "FrameResult",
    "PersonAssessment",
    "PoseMetrics",
    "compute_pose_metrics",
]
