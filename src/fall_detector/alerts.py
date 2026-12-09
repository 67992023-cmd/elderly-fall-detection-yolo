"""Local PC audio alarm, timestamped snapshot saving, and event logging."""

from __future__ import annotations

import csv
import json
import math
import platform
import shutil
import struct
import subprocess
import threading
import uuid
import wave
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class FallEvent:
    """Persistent record of a confirmed fall incident."""

    event_id: str
    timestamp: str
    source: str
    track_id: int
    torso_angle_deg: Optional[float]
    aspect_ratio: float
    fall_score: float
    down_duration_sec: float
    reasons: List[str]
    snapshot_filename: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class AudioAlarm:
    """Cross-platform non-blocking PC audio alarm with zero external audio deps."""

    def __init__(self, sound_dir: Path) -> None:
        self.sound_dir = sound_dir
        self.sound_dir.mkdir(parents=True, exist_ok=True)
        self.wav_path = self.sound_dir / "fall_alarm.wav"
        self._lock = threading.Lock()
        self._playing = False
        self._ensure_alarm_wav()

    def _ensure_alarm_wav(self) -> None:
        """Synthesize a clear two-tone urgent safety alarm WAV file if missing."""
        if self.wav_path.exists() and self.wav_path.stat().st_size > 0:
            return

        sample_rate = 22050
        pattern = [
            (880.0, 0.18),
            (0.0, 0.06),
            (1174.66, 0.18),
            (0.0, 0.06),
            (880.0, 0.18),
            (0.0, 0.06),
            (1174.66, 0.24),
        ]
        frames = bytearray()
        amplitude = 18000

        for freq, duration in pattern:
            n_samples = int(sample_rate * duration)
            for i in range(n_samples):
                if freq <= 0.0:
                    sample = 0
                else:
                    # Short linear fade-in/out to avoid audio clicks
                    fade = 1.0
                    edge = min(220, n_samples // 4)
                    if i < edge:
                        fade = i / max(1, edge)
                    elif i > n_samples - edge:
                        fade = (n_samples - i) / max(1, edge)
                    val = math.sin(2.0 * math.pi * freq * (i / sample_rate))
                    sample = int(amplitude * fade * val)
                frames.extend(struct.pack("<h", sample))

        with wave.open(str(self.wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(bytes(frames))

    def play_async(self) -> bool:
        """Trigger the alarm sound in a background thread. Returns False if already playing."""
        with self._lock:
            if self._playing:
                return False
            self._playing = True

        thread = threading.Thread(target=self._play_blocking, daemon=True)
        thread.start()
        return True

    def _play_blocking(self) -> None:
        try:
            self._ensure_alarm_wav()
            system = platform.system().lower()
            if system == "darwin" and shutil.which("afplay"):
                subprocess.run(
                    ["afplay", str(self.wav_path)],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            elif system == "windows":
                import winsound  # type: ignore[import-not-found]

                winsound.PlaySound(str(self.wav_path), winsound.SND_FILENAME)
            else:
                for cmd in (
                    ["paplay", str(self.wav_path)],
                    ["aplay", "-q", str(self.wav_path)],
                    ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(self.wav_path)],
                ):
                    if shutil.which(cmd[0]):
                        subprocess.run(
                            cmd,
                            check=False,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                        )
                        break
                else:
                    print("\a", end="", flush=True)
        except Exception:
            # Never crash video inference due to audio device unavailability
            pass
        finally:
            with self._lock:
                self._playing = False


class EventManager:
    """Manages fall snapshots, JSONL + CSV incident logs, and recent event cache."""

    CSV_HEADERS = [
        "event_id",
        "timestamp",
        "source",
        "track_id",
        "torso_angle_deg",
        "aspect_ratio",
        "fall_score",
        "down_duration_sec",
        "reasons",
        "snapshot_filename",
    ]

    def __init__(self, data_dir: Path, max_memory_events: int = 200) -> None:
        self.data_dir = data_dir
        self.snapshots_dir = data_dir / "snapshots"
        self.logs_dir = data_dir / "logs"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.jsonl_path = self.logs_dir / "events.jsonl"
        self.csv_path = self.logs_dir / "events.csv"
        self.max_memory_events = max_memory_events
        self._lock = threading.Lock()
        self._events: List[FallEvent] = []
        self._load_existing_events()

    def _load_existing_events(self) -> None:
        if not self.jsonl_path.exists():
            return
        loaded: List[FallEvent] = []
        try:
            with self.jsonl_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    loaded.append(FallEvent(**data))
        except Exception:
            return
        self._events = loaded[-self.max_memory_events :]

    def record_fall(
        self,
        *,
        frame: Optional[np.ndarray],
        source: str,
        track_id: int,
        torso_angle_deg: Optional[float],
        aspect_ratio: float,
        fall_score: float,
        down_duration_sec: float,
        reasons: List[str],
        save_snapshot: bool = True,
    ) -> FallEvent:
        """Persist a confirmed fall event (snapshot + JSONL + CSV)."""
        now = datetime.now(timezone.utc).astimezone()
        ts_iso = now.isoformat(timespec="seconds")
        event_id = f"fall_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        snapshot_filename: Optional[str] = None

        if save_snapshot and frame is not None and frame.size > 0:
            snapshot_filename = f"{event_id}_id{track_id}.jpg"
            snapshot_path = self.snapshots_dir / snapshot_filename
            cv2.imwrite(str(snapshot_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        event = FallEvent(
            event_id=event_id,
            timestamp=ts_iso,
            source=source,
            track_id=track_id,
            torso_angle_deg=torso_angle_deg,
            aspect_ratio=aspect_ratio,
            fall_score=fall_score,
            down_duration_sec=down_duration_sec,
            reasons=list(reasons),
            snapshot_filename=snapshot_filename,
        )

        with self._lock:
            self._events.append(event)
            if len(self._events) > self.max_memory_events:
                self._events = self._events[-self.max_memory_events :]

            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event.to_dict()) + "\n")

            write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
            with self.csv_path.open("a", encoding="utf-8", newline="") as cfh:
                writer = csv.DictWriter(cfh, fieldnames=self.CSV_HEADERS)
                if write_header:
                    writer.writeheader()
                row = event.to_dict()
                row["reasons"] = "; ".join(event.reasons)
                writer.writerow(row)

        return event

    def list_events(self, limit: int = 50) -> List[dict]:
        """Return most recent fall events (newest first)."""
        with self._lock:
            recent = list(reversed(self._events[-limit:]))
        return [e.to_dict() for e in recent]

    def clear_events(self) -> int:
        """Clear in-memory events, log files, and snapshots. Returns count removed."""
        with self._lock:
            count = len(self._events)
            self._events.clear()
            if self.jsonl_path.exists():
                self.jsonl_path.unlink()
            if self.csv_path.exists():
                self.csv_path.unlink()
            for img in self.snapshots_dir.glob("*.jpg"):
                img.unlink(missing_ok=True)
        return count
