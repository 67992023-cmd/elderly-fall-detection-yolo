"""Tests for AudioAlarm WAV generation and EventManager snapshot/logging."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.fall_detector.alerts import AudioAlarm, EventManager


def test_audio_alarm_creates_valid_wav(tmp_path: Path):
    alarm = AudioAlarm(tmp_path / "sounds")
    assert alarm.wav_path.exists()
    assert alarm.wav_path.stat().st_size > 1000


def test_event_manager_records_reloads_and_clears(tmp_path: Path):
    mgr = EventManager(tmp_path)
    dummy_frame = np.full((240, 320, 3), 80, dtype=np.uint8)

    ev = mgr.record_fall(
        frame=dummy_frame,
        source="test:cam0",
        track_id=7,
        torso_angle_deg=81.5,
        aspect_ratio=1.92,
        fall_score=0.94,
        down_duration_sec=1.7,
        reasons=["torso_angle=82deg", "wide_bbox=1.92"],
        save_snapshot=True,
    )
    assert ev.snapshot_filename is not None
    assert (mgr.snapshots_dir / ev.snapshot_filename).exists()
    assert mgr.jsonl_path.exists()
    assert mgr.csv_path.exists()

    # Reload from disk into a fresh EventManager
    mgr2 = EventManager(tmp_path)
    listed = mgr2.list_events()
    assert len(listed) == 1
    assert listed[0]["track_id"] == 7
    assert listed[0]["torso_angle_deg"] == 81.5

    # Clear everything
    removed = mgr2.clear_events()
    assert removed == 1
    assert mgr2.list_events() == []
    assert not mgr2.jsonl_path.exists()
    assert not mgr2.csv_path.exists()
