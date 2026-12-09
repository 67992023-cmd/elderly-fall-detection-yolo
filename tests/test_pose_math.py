"""Unit tests for COCO-17 pose geometry & fall posture scoring."""

from __future__ import annotations

import numpy as np

from src.fall_detector.pose_math import compute_pose_metrics


def _make_upright_keypoints() -> np.ndarray:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = [200, 100, 0.95]   # nose
    kpts[5] = [180, 140, 0.95]   # left shoulder
    kpts[6] = [220, 140, 0.95]   # right shoulder
    kpts[11] = [185, 240, 0.95]  # left hip
    kpts[12] = [215, 240, 0.95]  # right hip
    kpts[15] = [185, 360, 0.95]  # left ankle
    kpts[16] = [215, 360, 0.95]  # right ankle
    return kpts


def _make_fallen_keypoints() -> np.ndarray:
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[0] = [120, 340, 0.95]   # nose near floor
    kpts[5] = [165, 335, 0.95]   # left shoulder
    kpts[6] = [165, 355, 0.95]   # right shoulder
    kpts[11] = [270, 342, 0.95]  # left hip
    kpts[12] = [270, 358, 0.95]  # right hip
    kpts[15] = [380, 345, 0.95]  # left ankle
    kpts[16] = [380, 360, 0.95]  # right ankle
    return kpts


def test_upright_person_is_not_fallen():
    bbox = (165.0, 80.0, 235.0, 375.0)  # tall narrow bbox (w/h ~ 0.24)
    metrics = compute_pose_metrics(bbox, _make_upright_keypoints())
    assert metrics.torso_angle_deg is not None
    assert metrics.torso_angle_deg < 10.0
    assert metrics.aspect_ratio < 0.5
    assert metrics.is_horizontal_posture is False
    assert metrics.fall_score < 0.25


def test_fallen_person_triggers_horizontal_posture():
    bbox = (100.0, 315.0, 400.0, 385.0)  # wide flat bbox (w/h ~ 4.28)
    metrics = compute_pose_metrics(bbox, _make_fallen_keypoints(), drop_velocity=0.9)
    assert metrics.torso_angle_deg is not None
    assert metrics.torso_angle_deg > 80.0
    assert metrics.aspect_ratio > 2.0
    assert metrics.head_near_or_below_hip is True
    assert metrics.is_horizontal_posture is True
    assert metrics.fall_score >= 0.85
    assert any("torso_angle=" in r for r in metrics.reasons)
    assert any("rapid_drop=" in r for r in metrics.reasons)


def test_occluded_keypoints_fallback_uses_aspect_ratio():
    # No keypoints detected, but person bbox is clearly wide and flat
    bbox = (50.0, 320.0, 320.0, 420.0)  # w=270, h=100 -> ratio=2.7
    metrics = compute_pose_metrics(bbox, None)
    assert metrics.torso_angle_deg is None
    assert metrics.is_horizontal_posture is True
