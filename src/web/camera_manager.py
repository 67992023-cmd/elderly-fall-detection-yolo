"""Background video stream & synthetic demo manager for the Web Dashboard."""

from __future__ import annotations

import json
import math
import platform
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.fall_detector.engine import FallDetectionEngine, FrameResult
from src.fall_detector.state_machine import FallState


def _build_demo_pose(phase_sec: float, width: int = 960, height: int = 540) -> Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]:
    """Generate a clean synthetic room frame and articulated COCO-17 keypoints.

    Timeline (16-second loop):
      0.0 - 4.0s : Walking upright across the room (SAFE)
      4.0 - 5.2s : Brief bend to pick something up (POSSIBLE_FALL -> filtered!)
      5.2 - 7.0s : Standing upright again (SAFE)
      7.0 - 8.0s : Rapid collapse / fall transition
      8.0 - 13.5s: Lying flat on floor -> triggers FALL_CONFIRMED + snapshot + alarm
      13.5 - 16.0s: Getting back up -> recovers to SAFE
    """
    t = phase_sec % 16.0
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Subtle room background (wall + floor perspective)
    floor_y = int(height * 0.72)
    frame[:floor_y, :] = (36, 41, 52)
    frame[floor_y:, :] = (52, 58, 70)
    cv2.line(frame, (0, floor_y), (width, floor_y), (82, 92, 110), 2)

    # Subtle grid lines on floor for depth perception
    for gx in range(0, width + 1, 120):
        cv2.line(frame, (gx, floor_y), (int(width / 2 + (gx - width / 2) * 1.45), height), (62, 70, 84), 1)

    # Determine posture parameters
    cx = width * 0.45
    stage_label = "Walking Normally"
    lean_deg = 4.0
    hip_y = floor_y - 95.0
    drop_offset_x = 0.0

    if t < 4.0:
        cx = width * (0.28 + 0.08 * t)
        lean_deg = 4.0 * math.sin(t * 3.0)
        hip_y = floor_y - 98.0
        stage_label = "Demo Phase: Walking Upright (SAFE)"
    elif t < 5.2:
        # Brief 1.2s crouch/bend (< 1.5s default confirm -> demonstrates false-alarm filter!)
        cx = width * 0.60
        bend = math.sin(((t - 4.0) / 1.2) * math.pi)
        lean_deg = 48.0 * bend
        hip_y = floor_y - 95.0 + 20.0 * bend
        stage_label = "Demo Phase: Brief Bend (False-Alarm Filter Test)"
    elif t < 7.0:
        cx = width * 0.60
        lean_deg = 2.0
        hip_y = floor_y - 98.0
        stage_label = "Demo Phase: Standing Upright (SAFE)"
    elif t < 8.0:
        # Rapid collapse
        p = (t - 7.0) / 1.0
        ease = p * p
        cx = width * 0.60 - 30.0 * ease
        lean_deg = 86.0 * ease
        hip_y = (floor_y - 98.0) + 125.0 * ease
        drop_offset_x = -25.0 * ease
        stage_label = "Demo Phase: Rapid Fall Detected!"
    elif t < 13.5:
        cx = width * 0.57
        lean_deg = 87.0
        hip_y = floor_y + 28.0
        drop_offset_x = -25.0
        stage_label = "Demo Phase: Person Down on Floor (FALL CONFIRMED)"
    else:
        # Recovery back upright
        p = (t - 13.5) / 2.5
        ease = 1.0 - p
        cx = width * 0.57
        lean_deg = 87.0 * ease
        hip_y = (floor_y - 98.0) + 125.0 * ease
        drop_offset_x = -25.0 * ease
        stage_label = "Demo Phase: Recovering / Standing Up"

    # Build 17 COCO keypoints from hip center + torso angle
    rad = math.radians(lean_deg)
    torso_len = 86.0
    head_len = 34.0
    leg_len = 96.0

    hip_cx = cx + drop_offset_x
    hip_cy = hip_y

    # Upward unit vector from hip toward shoulder
    ux = -math.sin(rad)
    uy = -math.cos(rad)
    # Perpendicular vector for left/right shoulder & hip width
    px = math.cos(rad)
    py = -math.sin(rad)

    shoulder_cx = hip_cx + ux * torso_len
    shoulder_cy = hip_cy + uy * torso_len
    nose_x = shoulder_cx + ux * head_len
    nose_y = shoulder_cy + uy * head_len

    # Legs extend opposite to torso when fallen, or straight down when upright
    leg_rad = math.radians(max(0.0, lean_deg - 8.0))
    lx = math.sin(leg_rad)
    ly = math.cos(leg_rad)
    knee_cx = hip_cx + lx * (leg_len * 0.52)
    knee_cy = hip_cy + ly * (leg_len * 0.52)
    ankle_cx = hip_cx + lx * leg_len
    ankle_cy = hip_cy + ly * leg_len

    kpts = np.zeros((17, 3), dtype=np.float32)

    def _set(idx: int, x: float, y: float) -> None:
        kpts[idx] = [
            float(np.clip(x, 20, width - 20)),
            float(np.clip(y, 50, height - 20)),
            0.95,
        ]

    _set(0, nose_x, nose_y)
    _set(1, nose_x - 6 * px, nose_y - 6 * py)
    _set(2, nose_x + 6 * px, nose_y + 6 * py)
    _set(3, nose_x - 11 * px, nose_y - 11 * py)
    _set(4, nose_x + 11 * px, nose_y + 11 * py)

    _set(5, shoulder_cx - 20 * px, shoulder_cy - 20 * py)
    _set(6, shoulder_cx + 20 * px, shoulder_cy + 20 * py)
    _set(7, shoulder_cx - 30 * px - 12 * ux, shoulder_cy - 30 * py - 12 * uy)
    _set(8, shoulder_cx + 30 * px - 12 * ux, shoulder_cy + 30 * py - 12 * uy)
    _set(9, shoulder_cx - 34 * px - 36 * ux, shoulder_cy - 34 * py - 36 * uy)
    _set(10, shoulder_cx + 34 * px - 36 * ux, shoulder_cy + 34 * py - 36 * uy)

    _set(11, hip_cx - 14 * px, hip_cy - 14 * py)
    _set(12, hip_cx + 14 * px, hip_cy + 14 * py)
    _set(13, knee_cx - 12 * px, knee_cy - 12 * py)
    _set(14, knee_cx + 12 * px, knee_cy + 12 * py)
    _set(15, ankle_cx - 12 * px, ankle_cy - 12 * py)
    _set(16, ankle_cx + 12 * px, ankle_cy + 12 * py)

    # Render stylized silhouette so the demo visually looks like a human figure
    body_col = (145, 165, 190)
    cv2.circle(frame, (int(nose_x), int(nose_y)), 18, body_col, -1, cv2.LINE_AA)
    torso_poly = np.array(
        [
            [kpts[5][0], kpts[5][1]],
            [kpts[6][0], kpts[6][1]],
            [kpts[12][0], kpts[12][1]],
            [kpts[11][0], kpts[11][1]],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(frame, torso_poly, (115, 136, 164), cv2.LINE_AA)
    for a, b in ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)):
        cv2.line(
            frame,
            (int(kpts[a][0]), int(kpts[a][1])),
            (int(kpts[b][0]), int(kpts[b][1])),
            (130, 150, 178),
            12,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        stage_label,
        (20, height - 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (195, 210, 228),
        1,
        cv2.LINE_AA,
    )

    xs = kpts[:, 0]
    ys = kpts[:, 1]
    bbox = (
        float(max(10.0, xs.min() - 26.0)),
        float(max(45.0, ys.min() - 26.0)),
        float(min(width - 10.0, xs.max() + 26.0)),
        float(min(height - 10.0, ys.max() + 26.0)),
    )
    return frame, bbox, kpts


def list_available_cameras(max_indices: int = 4) -> List[Dict[str, Any]]:
    """Probe available local webcam indices and attach friendly macOS names when possible."""
    macos_names: List[str] = []
    if platform.system().lower() == "darwin":
        try:
            out = subprocess.check_output(
                ["system_profiler", "SPCameraDataType", "-json"],
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            data = json.loads(out.decode("utf-8"))
            for item in data.get("SPCameraDataType", []):
                name = item.get("_name")
                if name:
                    macos_names.append(str(name))
        except Exception:
            pass

    cameras: List[Dict[str, Any]] = []
    for idx in range(max_indices):
        cap = cv2.VideoCapture(idx)
        opened = cap.isOpened()
        if opened:
            cap.release()
            hint = ""
            if macos_names:
                # Note: OpenCV on macOS may place Continuity Camera at 0 and Built-in at 1
                hint = f" ({', '.join(macos_names)})" if idx == 0 and len(macos_names) > 1 else ""
            if len(macos_names) == 2:
                # Provide clear labels so users can tell index 0 vs 1 apart easily
                has_iphone = any("iphone" in n.lower() for n in macos_names)
                if has_iphone:
                    label = (
                        f"Camera {idx} — Primary / iPhone Continuity"
                        if idx == 0
                        else f"Camera {idx} — MacBook Built-in / Secondary"
                    )
                else:
                    label = f"Camera {idx} — {macos_names[idx]}"
            elif idx < len(macos_names):
                label = f"Camera {idx} — {macos_names[idx]}"
            else:
                label = f"Camera {idx}{hint}"
            cameras.append({"index": str(idx), "label": label})
        else:
            cap.release()

    if not cameras:
        cameras.append({"index": "0", "label": "Camera 0 (Default)"})
    return cameras


class StreamManager:
    """Manages a single active live monitoring stream (webcam, RTSP, video, or demo)."""

    def __init__(self, engine: FallDetectionEngine) -> None:
        self.engine = engine
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._running = False
        self._source: str = "0"
        self._source_type: str = "webcam"
        self._error: Optional[str] = None
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._frame_cond = threading.Condition()

        self._telemetry: Dict[str, Any] = {
            "running": False,
            "source": "0",
            "source_type": "webcam",
            "overall_state": FallState.NORMAL.value,
            "fps": 0.0,
            "inference_ms": 0.0,
            "device": self.engine.device,
            "model_name": self.engine.config.model_name,
            "person_count": 0,
            "persons": [],
            "error": None,
        }

    def start(self, source: str = "0", source_type: str = "webcam") -> Dict[str, Any]:
        """Start (or restart) live monitoring on the requested source."""
        self.stop()
        with self._lock:
            self._source = str(source).strip() or "0"
            self._source_type = source_type
            self._error = None
            self._stop_event.clear()
            self._running = True
            self.engine.reset_tracking()
            self._telemetry.update(
                {
                    "running": True,
                    "source": self._source,
                    "source_type": self._source_type,
                    "overall_state": FallState.NORMAL.value,
                    "error": None,
                }
            )
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        """Stop the active stream cleanly."""
        self._stop_event.set()
        thread = None
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            self._running = False
            self._thread = None
            self._telemetry["running"] = False
            self._telemetry["overall_state"] = FallState.NORMAL.value
            self._telemetry["fps"] = 0.0
            self._telemetry["person_count"] = 0
            self._telemetry["persons"] = []
        with self._frame_cond:
            self._frame_cond.notify_all()
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            data = dict(self._telemetry)
            data["device"] = self.engine.device
            data["model_name"] = self.engine.config.model_name
            return data

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def mjpeg_generator(self):
        """Yield MJPEG frames to connected HTTP clients."""
        last_seq = -1
        while True:
            with self._frame_cond:
                self._frame_cond.wait_for(
                    lambda: self._frame_seq != last_seq or not self._running,
                    timeout=1.0,
                )
                if not self._running and self._latest_jpeg is None:
                    break
                seq = self._frame_seq
                jpg = self._latest_jpeg

            if jpg is not None and seq != last_seq:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            elif not self._running:
                break

    def _publish_result(self, result: FrameResult) -> None:
        ok, buf = cv2.imencode(
            ".jpg", result.annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        )
        if not ok:
            return
        jpg_bytes = buf.tobytes()
        persons_summary: List[dict] = [
            {
                "track_id": p.track_id,
                "state": p.state.value,
                "torso_angle_deg": p.metrics.torso_angle_deg,
                "aspect_ratio": p.metrics.aspect_ratio,
                "fall_score": p.metrics.fall_score,
                "down_duration_sec": p.down_duration_sec,
                "confirm_progress": p.confirm_progress,
                "reasons": p.metrics.reasons,
            }
            for p in result.persons
        ]

        with self._lock:
            self._latest_jpeg = jpg_bytes
            self._frame_seq += 1
            self._telemetry.update(
                {
                    "running": self._running,
                    "overall_state": result.overall_state.value,
                    "fps": result.fps,
                    "inference_ms": result.inference_ms,
                    "device": self.engine.device,
                    "model_name": self.engine.config.model_name,
                    "person_count": len(result.persons),
                    "persons": persons_summary,
                    "error": None,
                }
            )
        with self._frame_cond:
            self._frame_cond.notify_all()

    def _publish_status_frame(self, title: str, subtitle: str) -> None:
        """Publish an informative placeholder frame while camera/model initializes."""
        frame = np.full((540, 960, 3), (18, 22, 30), dtype=np.uint8)
        cv2.putText(
            frame,
            title,
            (60, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (240, 246, 252),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            subtitle,
            (60, 295),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with self._lock:
                self._latest_jpeg = buf.tobytes()
                self._frame_seq += 1
            with self._frame_cond:
                self._frame_cond.notify_all()

    def _run_loop(self) -> None:
        if self._source_type == "demo":
            self._run_demo_loop()
            return

        self._publish_status_frame(
            f"Connecting to {self._source_type.upper()} ({self._source})...",
            f"Initializing camera and {self.engine.config.model_name} on {self.engine.device.upper()}...",
        )

        # Parse numeric webcam index vs URL/path
        is_webcam = self._source.isdigit()
        cap_source: Any = int(self._source) if is_webcam else self._source
        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            with self._lock:
                self._error = (
                    f"Unable to open video source '{self._source}'. "
                    "Try camera index 0 or 1, verify macOS/Windows camera permissions, or check your RTSP URL."
                )
                self._running = False
                self._telemetry["running"] = False
                self._telemetry["error"] = self._error
            with self._frame_cond:
                self._frame_cond.notify_all()
            return

        if is_webcam:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        try:
            self.engine.ensure_model_loaded()
            failed_reads = 0
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    failed_reads += 1
                    if self._source_type == "video":
                        # Loop local video files for continuous testing
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.engine.reset_tracking()
                        failed_reads = 0
                        continue
                    if failed_reads >= 30:
                        with self._lock:
                            self._error = (
                                f"Camera '{self._source}' opened but stopped delivering frames. "
                                "Try switching between camera index 0 and 1."
                            )
                            self._telemetry["error"] = self._error
                        break
                    time.sleep(0.05)
                    continue

                failed_reads = 0
                # Downscale ultra-high-res camera frames for smooth low-latency streaming
                h, w = frame.shape[:2]
                if w > 1280:
                    scale = 1280.0 / w
                    frame = cv2.resize(frame, (1280, int(h * scale)), interpolation=cv2.INTER_AREA)

                result = self.engine.process_frame(
                    frame,
                    source_label=f"{self._source_type}:{self._source}",
                    use_tracker=True,
                    trigger_alerts=True,
                )
                self._publish_result(result)
        except Exception as exc:
            with self._lock:
                self._error = f"Stream error: {exc}"
                self._running = False
                self._telemetry["running"] = False
                self._telemetry["error"] = self._error
        finally:
            cap.release()
            with self._lock:
                self._running = False
                self._telemetry["running"] = False
            with self._frame_cond:
                self._frame_cond.notify_all()

    def _run_demo_loop(self) -> None:
        """Run a deterministic live simulation feeding real pose geometry into the fall tracker."""
        start_time = time.monotonic()
        target_dt = 1.0 / 20.0
        while not self._stop_event.is_set():
            loop_start = time.monotonic()
            elapsed = loop_start - start_time
            frame, bbox, kpts = _build_demo_pose(elapsed)

            with self.engine._lock:
                persons = self.engine.tracker.update([(1, bbox, kpts)], loop_start)
                overall = FallState.NORMAL
                for p in persons:
                    if p.state == FallState.FALL_CONFIRMED:
                        overall = FallState.FALL_CONFIRMED
                        break
                    if p.state == FallState.POSSIBLE_FALL:
                        overall = FallState.POSSIBLE_FALL

                annotated = self.engine._draw_overlay(
                    frame,
                    persons=persons,
                    overall_state=overall,
                    fps=20.0,
                    inference_ms=4.2,
                )
                new_events = []
                for p in persons:
                    if p.alert_triggered:
                        ev = self.engine.events.record_fall(
                            frame=annotated,
                            source="demo:simulation",
                            track_id=p.track_id,
                            torso_angle_deg=p.metrics.torso_angle_deg,
                            aspect_ratio=p.metrics.aspect_ratio,
                            fall_score=p.metrics.fall_score,
                            down_duration_sec=p.down_duration_sec,
                            reasons=p.metrics.reasons,
                            save_snapshot=self.engine.config.save_snapshots,
                        )
                        new_events.append(ev)
                        if self.engine.config.audio_alarm_enabled:
                            self.engine.alarm.play_async()

            result = FrameResult(
                annotated_frame=annotated,
                persons=persons,
                overall_state=overall,
                new_events=new_events,
                inference_ms=4.2,
                fps=20.0,
            )
            self._publish_result(result)

            sleep_for = target_dt - (time.monotonic() - loop_start)
            if sleep_for > 0:
                time.sleep(sleep_for)
