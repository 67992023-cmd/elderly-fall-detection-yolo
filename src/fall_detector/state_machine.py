"""Temporal per-person fall state machine with confirmation & cooldown logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import DetectorConfig
from .pose_math import PoseMetrics, compute_pose_metrics


class FallState(str, Enum):
    """Lifecycle states for a tracked person."""

    NORMAL = "NORMAL"
    POSSIBLE_FALL = "POSSIBLE_FALL"
    FALL_CONFIRMED = "FALL_CONFIRMED"


@dataclass
class PersonAssessment:
    """Output produced for each tracked person on a single video frame."""

    track_id: int
    state: FallState
    metrics: PoseMetrics
    keypoints: Optional[np.ndarray]
    down_duration_sec: float
    confirm_progress: float  # 0.0 .. 1.0 toward FALL_CONFIRMED
    alert_triggered: bool = False


@dataclass
class _TrackMemory:
    """Internal temporal state for one tracked person."""

    track_id: int
    state: FallState = FallState.NORMAL
    last_seen: float = 0.0
    last_hip_y: Optional[float] = None
    last_bbox_height: float = 100.0
    peak_drop_velocity: float = 0.0
    peak_drop_time: float = 0.0
    fall_candidate_since: Optional[float] = None
    confirmed_since: Optional[float] = None
    recovery_since: Optional[float] = None
    last_alert_time: Optional[float] = None
    last_bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def _bbox_iou(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


class FallTracker:
    """Tracks multiple persons across frames and evaluates fall state transitions.

    State transitions:
      NORMAL ──(horizontal posture)──> POSSIBLE_FALL
      POSSIBLE_FALL ──(stays down >= confirm_seconds)──> FALL_CONFIRMED (fires alert)
      POSSIBLE_FALL ──(stands upright)──> NORMAL (false alarm filtered!)
      FALL_CONFIRMED ──(stays upright >= recovery_seconds)──> NORMAL
    """

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._tracks: Dict[int, _TrackMemory] = {}
        self._next_fallback_id: int = 1

    def reset(self) -> None:
        """Clear all tracked persons."""
        self._tracks.clear()
        self._next_fallback_id = 1

    def _assign_fallback_id(
        self,
        bbox: Tuple[float, float, float, float],
        used_ids: set[int],
    ) -> int:
        """Simple IoU matching when YOLO tracker IDs are unavailable."""
        best_id: Optional[int] = None
        best_iou = 0.25
        for tid, mem in self._tracks.items():
            if tid in used_ids:
                continue
            iou = _bbox_iou(bbox, mem.last_bbox)
            if iou > best_iou:
                best_iou = iou
                best_id = tid
        if best_id is not None:
            return best_id
        new_id = self._next_fallback_id
        self._next_fallback_id += 1
        return new_id

    def update(
        self,
        detections: List[Tuple[Optional[int], Tuple[float, float, float, float], Optional[np.ndarray]]],
        timestamp: float,
    ) -> List[PersonAssessment]:
        """Update tracker with all person detections on the current frame.

        Args:
            detections: List of (track_id_or_None, (x1, y1, x2, y2), keypoints_17x3_or_None).
            timestamp: Monotonic or epoch timestamp in seconds.

        Returns:
            List of PersonAssessment objects for the current frame.
        """
        # Expire stale tracks first
        stale_ids = [
            tid
            for tid, mem in self._tracks.items()
            if (timestamp - mem.last_seen) > self.config.track_timeout_seconds
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        assessments: List[PersonAssessment] = []
        used_ids: set[int] = set()

        for raw_id, bbox, keypoints in detections:
            if raw_id is not None:
                tid = int(raw_id)
            else:
                tid = self._assign_fallback_id(bbox, used_ids)
            used_ids.add(tid)

            mem = self._tracks.get(tid)
            if mem is None:
                mem = _TrackMemory(track_id=tid, last_seen=timestamp, last_bbox=bbox)
                self._tracks[tid] = mem

            # Preliminary posture calculation to obtain hip_y & height
            dt = max(1e-3, timestamp - mem.last_seen)
            bbox_h = max(1.0, float(bbox[3] - bbox[1]))
            pre_metrics = compute_pose_metrics(
                bbox,
                keypoints,
                keypoint_confidence=self.config.keypoint_confidence,
                torso_angle_threshold=self.config.torso_angle_threshold,
                aspect_ratio_threshold=self.config.aspect_ratio_threshold,
                hip_drop_velocity_threshold=self.config.hip_drop_velocity_threshold,
                drop_velocity=0.0,
            )

            # Compute normalized downward hip velocity (positive = moving downward)
            inst_drop_vel = 0.0
            if mem.last_hip_y is not None and pre_metrics.hip_y is not None and dt < 2.0:
                ref_height = max(mem.last_bbox_height, bbox_h, 20.0)
                dy = pre_metrics.hip_y - mem.last_hip_y
                if dy > 0:
                    inst_drop_vel = (dy / ref_height) / dt

            # Keep a short 2.5-second memory of a recent sudden drop
            if inst_drop_vel >= mem.peak_drop_velocity or (timestamp - mem.peak_drop_time) > 2.5:
                mem.peak_drop_velocity = inst_drop_vel
                mem.peak_drop_time = timestamp

            effective_drop_vel = (
                mem.peak_drop_velocity if (timestamp - mem.peak_drop_time) <= 2.5 else inst_drop_vel
            )

            metrics = compute_pose_metrics(
                bbox,
                keypoints,
                keypoint_confidence=self.config.keypoint_confidence,
                torso_angle_threshold=self.config.torso_angle_threshold,
                aspect_ratio_threshold=self.config.aspect_ratio_threshold,
                hip_drop_velocity_threshold=self.config.hip_drop_velocity_threshold,
                drop_velocity=effective_drop_vel,
            )

            # Update kinematic history
            mem.last_seen = timestamp
            mem.last_bbox = bbox
            mem.last_hip_y = metrics.hip_y
            # Smoothly track standing reference height
            if not metrics.is_horizontal_posture:
                mem.last_bbox_height = 0.7 * mem.last_bbox_height + 0.3 * bbox_h

            # Evaluate Finite State Machine
            alert_triggered = False
            down_duration = 0.0
            confirm_progress = 0.0

            if metrics.is_horizontal_posture:
                mem.recovery_since = None
                if mem.state == FallState.NORMAL:
                    mem.state = FallState.POSSIBLE_FALL
                    mem.fall_candidate_since = timestamp

                if mem.fall_candidate_since is None:
                    mem.fall_candidate_since = timestamp

                down_duration = max(0.0, timestamp - mem.fall_candidate_since)
                if self.config.confirm_seconds <= 0.0:
                    confirm_progress = 1.0
                else:
                    confirm_progress = min(1.0, down_duration / self.config.confirm_seconds)

                if mem.state == FallState.POSSIBLE_FALL and down_duration >= self.config.confirm_seconds:
                    mem.state = FallState.FALL_CONFIRMED
                    mem.confirmed_since = timestamp
                    if (
                        mem.last_alert_time is None
                        or (timestamp - mem.last_alert_time) >= self.config.cooldown_seconds
                    ):
                        alert_triggered = True
                        mem.last_alert_time = timestamp
                elif mem.state == FallState.FALL_CONFIRMED:
                    confirm_progress = 1.0
                    # Re-alert only after cooldown expires if person is still on floor
                    if (
                        mem.last_alert_time is not None
                        and (timestamp - mem.last_alert_time) >= self.config.cooldown_seconds
                    ):
                        alert_triggered = True
                        mem.last_alert_time = timestamp
            else:
                # Person is upright / not horizontal
                if mem.state == FallState.POSSIBLE_FALL:
                    # Brief crouch/bend cleared before confirmation
                    mem.state = FallState.NORMAL
                    mem.fall_candidate_since = None
                    mem.recovery_since = None
                elif mem.state == FallState.FALL_CONFIRMED:
                    if mem.recovery_since is None:
                        mem.recovery_since = timestamp
                    recovered_for = timestamp - mem.recovery_since
                    down_duration = (
                        max(0.0, timestamp - mem.fall_candidate_since)
                        if mem.fall_candidate_since is not None
                        else 0.0
                    )
                    confirm_progress = 1.0
                    if recovered_for >= self.config.recovery_seconds:
                        mem.state = FallState.NORMAL
                        mem.fall_candidate_since = None
                        mem.confirmed_since = None
                        mem.recovery_since = None
                        down_duration = 0.0
                        confirm_progress = 0.0

            assessments.append(
                PersonAssessment(
                    track_id=tid,
                    state=mem.state,
                    metrics=metrics,
                    keypoints=keypoints,
                    down_duration_sec=round(down_duration, 2),
                    confirm_progress=round(confirm_progress, 3),
                    alert_triggered=alert_triggered,
                )
            )

        return assessments
