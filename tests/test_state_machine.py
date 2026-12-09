"""Unit tests for the temporal FallTracker finite state machine."""

from __future__ import annotations

import numpy as np

from src.fall_detector.config import DetectorConfig
from src.fall_detector.state_machine import FallState, FallTracker


def _standing_detection(tid: int = 1):
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = [200, 100, 0.9]
    kpts[5] = [180, 140, 0.9]
    kpts[6] = [220, 140, 0.9]
    kpts[11] = [185, 240, 0.9]
    kpts[12] = [215, 240, 0.9]
    return (tid, (165.0, 80.0, 235.0, 375.0), kpts)


def _fallen_detection(tid: int = 1):
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = [120, 340, 0.9]
    kpts[5] = [165, 338, 0.9]
    kpts[6] = [165, 354, 0.9]
    kpts[11] = [270, 344, 0.9]
    kpts[12] = [270, 358, 0.9]
    return (tid, (100.0, 315.0, 400.0, 385.0), kpts)


def test_brief_bend_filtered_as_false_alarm():
    cfg = DetectorConfig(confirm_seconds=1.5, cooldown_seconds=10.0)
    tracker = FallTracker(cfg)

    # Standing at t=0.0
    res = tracker.update([_standing_detection(1)], timestamp=0.0)
    assert res[0].state == FallState.NORMAL

    # Horizontal at t=1.0 -> POSSIBLE_FALL
    res = tracker.update([_fallen_detection(1)], timestamp=1.0)
    assert res[0].state == FallState.POSSIBLE_FALL
    assert res[0].alert_triggered is False

    # Still horizontal at t=2.0 (only 1.0s < 1.5s confirm)
    res = tracker.update([_fallen_detection(1)], timestamp=2.0)
    assert res[0].state == FallState.POSSIBLE_FALL
    assert res[0].alert_triggered is False

    # Stands back up at t=2.2 -> cleared back to NORMAL without alerting
    res = tracker.update([_standing_detection(1)], timestamp=2.2)
    assert res[0].state == FallState.NORMAL
    assert res[0].alert_triggered is False


def test_confirmed_fall_cooldown_and_recovery():
    cfg = DetectorConfig(confirm_seconds=1.5, recovery_seconds=1.0, cooldown_seconds=5.0)
    tracker = FallTracker(cfg)

    tracker.update([_standing_detection(1)], timestamp=0.0)
    tracker.update([_fallen_detection(1)], timestamp=1.0)

    # At t=2.6 (1.6s down >= 1.5s) -> FALL_CONFIRMED + alert fires once
    res = tracker.update([_fallen_detection(1)], timestamp=2.6)
    assert res[0].state == FallState.FALL_CONFIRMED
    assert res[0].alert_triggered is True

    # At t=4.0 (within 5s cooldown) -> still confirmed, no duplicate alert
    res = tracker.update([_fallen_detection(1)], timestamp=4.0)
    assert res[0].state == FallState.FALL_CONFIRMED
    assert res[0].alert_triggered is False

    # At t=8.0 (5.4s since last alert >= 5s cooldown) -> re-alerts if still down
    res = tracker.update([_fallen_detection(1)], timestamp=8.0)
    assert res[0].state == FallState.FALL_CONFIRMED
    assert res[0].alert_triggered is True

    # Person stands back up for >= 1.0s -> recovers to NORMAL
    res = tracker.update([_standing_detection(1)], timestamp=9.0)
    assert res[0].state == FallState.FALL_CONFIRMED  # hysteresis waiting
    res = tracker.update([_standing_detection(1)], timestamp=10.2)
    assert res[0].state == FallState.NORMAL
