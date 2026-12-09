"""High-level YOLO-Pose Fall Detection Engine with frame annotation & video analysis."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .alerts import AudioAlarm, EventManager, FallEvent
from .config import DetectorConfig
from .pose_math import COCO_SKELETON
from .state_machine import FallState, FallTracker, PersonAssessment

# BGR palette for OpenCV visualization
COLOR_NORMAL = (129, 185, 16)     # Emerald
COLOR_WARNING = (11, 158, 245)    # Amber
COLOR_FALL = (68, 68, 239)        # Crimson Red
COLOR_SKELETON = (248, 204, 56)   # Sky Cyan
COLOR_KEYPOINT = (255, 255, 255)  # White


@dataclass
class FrameResult:
    """Result of running fall detection on a single frame."""

    annotated_frame: np.ndarray
    persons: List[PersonAssessment]
    overall_state: FallState
    new_events: List[FallEvent] = field(default_factory=list)
    inference_ms: float = 0.0
    fps: float = 0.0


class FallDetectionEngine:
    """Combines Ultralytics YOLO-Pose, kinematic state tracking, rendering, and alerts."""

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.config = config or DetectorConfig()
        self._lock = threading.RLock()
        self._model = None
        self._loaded_model_name: Optional[str] = None
        self._resolved_device: str = self.config.resolve_device()
        self._tracker_available: bool = True

        self.tracker = FallTracker(self.config)
        self.events = EventManager(self.config.data_path)
        self.alarm = AudioAlarm(self.config.data_path / "sounds")

        self._last_frame_time: Optional[float] = None
        self._ema_fps: float = 0.0

    @property
    def device(self) -> str:
        return self._resolved_device

    def ensure_model_loaded(self) -> None:
        """Lazy-load YOLO-Pose weights (downloads automatically on first run)."""
        with self._lock:
            if self._model is not None and self._loaded_model_name == self.config.model_name:
                return
            from ultralytics import YOLO

            self._resolved_device = self.config.resolve_device()
            self._model = YOLO(self.config.model_name)
            self._loaded_model_name = self.config.model_name

    def update_config(self, updates: dict) -> DetectorConfig:
        """Apply live configuration updates safely."""
        with self._lock:
            merged = self.config.model_dump()
            merged.update(updates)
            new_cfg = DetectorConfig(**merged)
            model_changed = (
                new_cfg.model_name != self.config.model_name
                or new_cfg.device != self.config.device
            )
            self.config = new_cfg
            self.tracker.config = new_cfg
            self._resolved_device = new_cfg.resolve_device()
            if model_changed:
                self._model = None
                self._loaded_model_name = None
            return self.config

    def reset_tracking(self) -> None:
        """Reset person tracker state (e.g., when switching camera/video source)."""
        with self._lock:
            self.tracker.reset()
            self._last_frame_time = None
            self._ema_fps = 0.0

    def _run_yolo_pose(
        self, frame: np.ndarray, use_tracker: bool = True
    ) -> List[Tuple[Optional[int], Tuple[float, float, float, float], Optional[np.ndarray]]]:
        """Run YOLO-Pose inference and extract (track_id, bbox, keypoints) per person."""
        self.ensure_model_loaded()
        assert self._model is not None

        try:
            if use_tracker and self._tracker_available:
                results = self._model.track(
                    frame,
                    persist=True,
                    conf=self.config.confidence,
                    device=self._resolved_device,
                    verbose=False,
                    classes=[0],  # person class
                )
            else:
                results = self._model.predict(
                    frame,
                    conf=self.config.confidence,
                    device=self._resolved_device,
                    verbose=False,
                    classes=[0],
                )
        except Exception:
            # Disable ByteTrack if dependency is unavailable and fall back to IoU tracker
            self._tracker_available = False
            results = self._model.predict(
                frame,
                conf=self.config.confidence,
                device=self._resolved_device,
                verbose=False,
                classes=[0],
            )

        detections: List[
            Tuple[Optional[int], Tuple[float, float, float, float], Optional[np.ndarray]]
        ] = []
        if not results:
            return detections

        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return detections

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        track_ids = (
            res.boxes.id.int().cpu().numpy().tolist()
            if getattr(res.boxes, "id", None) is not None
            else [None] * len(boxes_xyxy)
        )

        kpts_data = None
        if res.keypoints is not None and res.keypoints.data is not None:
            kpts_data = res.keypoints.data.cpu().numpy()

        for i, box in enumerate(boxes_xyxy):
            tid = track_ids[i] if i < len(track_ids) else None
            kpts = kpts_data[i] if (kpts_data is not None and i < len(kpts_data)) else None
            detections.append(
                (
                    tid,
                    (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    kpts,
                )
            )
        return detections

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        timestamp: Optional[float] = None,
        source_label: str = "webcam",
        use_tracker: bool = True,
        trigger_alerts: bool = True,
    ) -> FrameResult:
        """Process one BGR OpenCV frame and return annotated output + telemetry."""
        now = time.monotonic() if timestamp is None else timestamp
        t0 = time.perf_counter()

        with self._lock:
            detections = self._run_yolo_pose(frame, use_tracker=use_tracker)
            persons = self.tracker.update(detections, now)

            inference_ms = (time.perf_counter() - t0) * 1000.0
            if self._last_frame_time is not None:
                dt = max(1e-3, time.perf_counter() - self._last_frame_time)
                inst_fps = 1.0 / dt
                self._ema_fps = inst_fps if self._ema_fps == 0.0 else (0.8 * self._ema_fps + 0.2 * inst_fps)
            self._last_frame_time = time.perf_counter()

            overall_state = FallState.NORMAL
            for p in persons:
                if p.state == FallState.FALL_CONFIRMED:
                    overall_state = FallState.FALL_CONFIRMED
                    break
                if p.state == FallState.POSSIBLE_FALL:
                    overall_state = FallState.POSSIBLE_FALL

            annotated = self._draw_overlay(
                frame.copy(),
                persons=persons,
                overall_state=overall_state,
                fps=self._ema_fps,
                inference_ms=inference_ms,
            )

            new_events: List[FallEvent] = []
            if trigger_alerts:
                for p in persons:
                    if p.alert_triggered:
                        event = self.events.record_fall(
                            frame=annotated,
                            source=source_label,
                            track_id=p.track_id,
                            torso_angle_deg=p.metrics.torso_angle_deg,
                            aspect_ratio=p.metrics.aspect_ratio,
                            fall_score=p.metrics.fall_score,
                            down_duration_sec=p.down_duration_sec,
                            reasons=p.metrics.reasons,
                            save_snapshot=self.config.save_snapshots,
                        )
                        new_events.append(event)
                        if self.config.audio_alarm_enabled:
                            self.alarm.play_async()

            return FrameResult(
                annotated_frame=annotated,
                persons=persons,
                overall_state=overall_state,
                new_events=new_events,
                inference_ms=round(inference_ms, 1),
                fps=round(self._ema_fps, 1),
            )

    def _draw_overlay(
        self,
        frame: np.ndarray,
        *,
        persons: List[PersonAssessment],
        overall_state: FallState,
        fps: float,
        inference_ms: float,
    ) -> np.ndarray:
        """Render skeleton, bounding boxes, fall status banners, and HUD."""
        h, w = frame.shape[:2]

        for p in persons:
            x1, y1, x2, y2 = [int(v) for v in p.metrics.bbox]
            if p.state == FallState.FALL_CONFIRMED:
                box_color = COLOR_FALL
                state_text = f"FALL DETECTED ({p.down_duration_sec:.1f}s)"
            elif p.state == FallState.POSSIBLE_FALL:
                box_color = COLOR_WARNING
                state_text = f"CHECKING FALL {int(p.confirm_progress * 100)}%"
            else:
                box_color = COLOR_NORMAL
                state_text = "SAFE"

            # Draw skeleton first so bounding box & labels remain readable
            if self.config.draw_skeleton and p.keypoints is not None:
                self._draw_skeleton(frame, p.keypoints, box_color)

            # Bounding box
            thickness = 3 if p.state == FallState.FALL_CONFIRMED else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

            # Label tag above bounding box
            angle_str = (
                f"{p.metrics.torso_angle_deg:.0f}deg"
                if p.metrics.torso_angle_deg is not None
                else "n/a"
            )
            label = f"ID #{p.track_id} | {state_text} | {angle_str}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y = max(th + 10, y1 - 8)
            cv2.rectangle(
                frame,
                (x1, label_y - th - 8),
                (min(w - 2, x1 + tw + 12), label_y + 4),
                box_color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1 + 6, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Top HUD status bar
        if self.config.draw_metrics:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 42), (18, 22, 30), -1)
            cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

            status_color = (
                COLOR_FALL
                if overall_state == FallState.FALL_CONFIRMED
                else COLOR_WARNING
                if overall_state == FallState.POSSIBLE_FALL
                else COLOR_NORMAL
            )
            cv2.circle(frame, (18, 21), 7, status_color, -1)
            hud_left = f"STATUS: {overall_state.value}  |  PERSONS: {len(persons)}"
            cv2.putText(
                frame,
                hud_left,
                (34, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (245, 248, 252),
                2,
                cv2.LINE_AA,
            )

            hud_right = f"{self.config.model_name} ({self._resolved_device.upper()}) | {fps:.1f} FPS | {inference_ms:.0f}ms"
            (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.putText(
                frame,
                hud_right,
                (max(10, w - rw - 14), 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (195, 206, 222),
                1,
                cv2.LINE_AA,
            )

        # High-visibility bottom emergency banner on confirmed fall
        if overall_state == FallState.FALL_CONFIRMED:
            banner = frame.copy()
            cv2.rectangle(banner, (0, h - 54), (w, h), COLOR_FALL, -1)
            cv2.addWeighted(banner, 0.85, frame, 0.15, 0, frame)
            alert_msg = "ALERT: ELDERLY FALL DETECTED - PLEASE CHECK IMMEDIATELY"
            (aw, ah), _ = cv2.getTextSize(alert_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            cv2.putText(
                frame,
                alert_msg,
                (max(12, (w - aw) // 2), h - (54 - ah) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return frame

    def _draw_skeleton(
        self, frame: np.ndarray, keypoints: np.ndarray, accent_color: Tuple[int, int, int]
    ) -> None:
        min_conf = self.config.keypoint_confidence
        for i, j in COCO_SKELETON:
            if i >= len(keypoints) or j >= len(keypoints):
                continue
            x1, y1, c1 = float(keypoints[i][0]), float(keypoints[i][1]), float(keypoints[i][2])
            x2, y2, c2 = float(keypoints[j][0]), float(keypoints[j][1]), float(keypoints[j][2])
            if c1 >= min_conf and c2 >= min_conf and (x1 > 0 or y1 > 0) and (x2 > 0 or y2 > 0):
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), COLOR_SKELETON, 2, cv2.LINE_AA)

        for kp in keypoints:
            x, y, c = float(kp[0]), float(kp[1]), float(kp[2])
            if c >= min_conf and (x > 0 or y > 0):
                cv2.circle(frame, (int(x), int(y)), 4, accent_color, -1, cv2.LINE_AA)
                cv2.circle(frame, (int(x), int(y)), 4, COLOR_KEYPOINT, 1, cv2.LINE_AA)

    def analyze_video_file(
        self,
        input_path: Path,
        output_path: Path,
        *,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> dict:
        """Run full offline fall detection on a video file and save annotated MP4."""
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 1.0 or fps > 120.0:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Prefer avc1/H.264 if available for browser playback, else mp4v
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        # Use an isolated tracker instance so offline uploads don't disrupt live camera
        saved_tracker = self.tracker
        self.tracker = FallTracker(self.config)
        detected_events: List[dict] = []
        frame_idx = 0
        max_fall_frames = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                video_ts = frame_idx / fps
                res = self.process_frame(
                    frame,
                    timestamp=video_ts,
                    source_label=f"upload:{input_path.name}",
                    use_tracker=False,
                    trigger_alerts=True,
                )
                if res.overall_state == FallState.FALL_CONFIRMED:
                    max_fall_frames += 1
                for ev in res.new_events:
                    ev_dict = ev.to_dict()
                    ev_dict["video_time_sec"] = round(video_ts, 2)
                    detected_events.append(ev_dict)
                writer.write(res.annotated_frame)
                frame_idx += 1
                if progress_callback and total_frames > 0 and frame_idx % 10 == 0:
                    progress_callback(frame_idx, total_frames)
        finally:
            cap.release()
            writer.release()
            self.tracker = saved_tracker

        return {
            "input_filename": input_path.name,
            "output_filename": output_path.name,
            "frames_processed": frame_idx,
            "fps": round(fps, 2),
            "duration_sec": round(frame_idx / fps, 2),
            "fall_frames": max_fall_frames,
            "falls_detected": len(detected_events),
            "events": detected_events,
        }
