"""Geometric and kinematic pose analysis for COCO-17 YOLO-Pose keypoints."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

# COCO 17-keypoint indices
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

# Bone connections for skeleton visualization
COCO_SKELETON: tuple[tuple[int, int], ...] = (
    (NOSE, LEFT_EYE),
    (NOSE, RIGHT_EYE),
    (LEFT_EYE, LEFT_EAR),
    (RIGHT_EYE, RIGHT_EAR),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),
)


@dataclass
class PoseMetrics:
    """Computed posture features for a single detected person."""

    bbox: Tuple[float, float, float, float]
    aspect_ratio: float
    bbox_height: float
    body_center: Tuple[float, float]
    torso_angle_deg: Optional[float]
    hip_y: Optional[float]
    head_y: Optional[float]
    head_near_or_below_hip: bool
    drop_velocity: float
    is_horizontal_posture: bool
    fall_score: float
    reasons: list[str] = field(default_factory=list)


def _valid_point(
    keypoints: np.ndarray, idx: int, min_conf: float
) -> Optional[Tuple[float, float]]:
    """Return (x, y) if keypoint exists and meets confidence threshold."""
    if keypoints is None or len(keypoints) <= idx:
        return None
    kp = keypoints[idx]
    x, y = float(kp[0]), float(kp[1])
    conf = float(kp[2]) if len(kp) > 2 else 1.0
    if conf < min_conf or (x <= 0.0 and y <= 0.0):
        return None
    return (x, y)


def _midpoint(
    pts: Sequence[Optional[Tuple[float, float]]],
) -> Optional[Tuple[float, float]]:
    """Average of all non-None 2D points."""
    valid = [p for p in pts if p is not None]
    if not valid:
        return None
    avg_x = sum(p[0] for p in valid) / len(valid)
    avg_y = sum(p[1] for p in valid) / len(valid)
    return (avg_x, avg_y)


def _angle_from_vertical(
    upper: Tuple[float, float], lower: Tuple[float, float]
) -> float:
    """Compute angle in degrees (0 = upright vertical, 90 = perfectly horizontal).

    In image coordinates, y increases downward, so an upright person has
    lower.y > upper.y and dx ~ 0.
    """
    dx = abs(upper[0] - lower[0])
    dy = lower[1] - upper[1]
    if dx < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    # If head/shoulders are lower than hips (inverted fall), clamp angle >= 90
    if dy <= 0:
        return 90.0
    return math.degrees(math.atan2(dx, dy))


def compute_pose_metrics(
    bbox: Tuple[float, float, float, float],
    keypoints: Optional[np.ndarray],
    *,
    keypoint_confidence: float = 0.30,
    torso_angle_threshold: float = 52.0,
    aspect_ratio_threshold: float = 1.15,
    hip_drop_velocity_threshold: float = 0.55,
    drop_velocity: float = 0.0,
) -> PoseMetrics:
    """Analyze a person's bounding box and COCO-17 keypoints for fall posture.

    Combines multiple complementary signals:
    1. Torso inclination angle from vertical (shoulder-mid -> hip-mid, with
       head -> ankle fallback when torso joints are partially occluded).
    2. Bounding box aspect ratio (width / height).
    3. Head-to-hip vertical alignment (head near or below hip level).
    4. Downward hip velocity (passed from temporal tracker).
    """
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    aspect_ratio = width / height
    body_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    shoulder_mid: Optional[Tuple[float, float]] = None
    hip_mid: Optional[Tuple[float, float]] = None
    head_pt: Optional[Tuple[float, float]] = None
    ankle_mid: Optional[Tuple[float, float]] = None

    if keypoints is not None and len(keypoints) >= 17:
        shoulder_mid = _midpoint(
            [
                _valid_point(keypoints, LEFT_SHOULDER, keypoint_confidence),
                _valid_point(keypoints, RIGHT_SHOULDER, keypoint_confidence),
            ]
        )
        hip_mid = _midpoint(
            [
                _valid_point(keypoints, LEFT_HIP, keypoint_confidence),
                _valid_point(keypoints, RIGHT_HIP, keypoint_confidence),
            ]
        )
        head_pt = _midpoint(
            [
                _valid_point(keypoints, NOSE, keypoint_confidence),
                _valid_point(keypoints, LEFT_EYE, keypoint_confidence),
                _valid_point(keypoints, RIGHT_EYE, keypoint_confidence),
                _valid_point(keypoints, LEFT_EAR, keypoint_confidence),
                _valid_point(keypoints, RIGHT_EAR, keypoint_confidence),
            ]
        )
        ankle_mid = _midpoint(
            [
                _valid_point(keypoints, LEFT_ANKLE, keypoint_confidence),
                _valid_point(keypoints, RIGHT_ANKLE, keypoint_confidence),
            ]
        )

    torso_angle: Optional[float] = None
    if shoulder_mid is not None and hip_mid is not None:
        torso_angle = _angle_from_vertical(shoulder_mid, hip_mid)
    elif head_pt is not None and hip_mid is not None:
        torso_angle = _angle_from_vertical(head_pt, hip_mid)
    elif shoulder_mid is not None and ankle_mid is not None:
        torso_angle = _angle_from_vertical(shoulder_mid, ankle_mid)
    elif head_pt is not None and ankle_mid is not None:
        torso_angle = _angle_from_vertical(head_pt, ankle_mid)

    hip_y = hip_mid[1] if hip_mid is not None else body_center[1]
    head_y = head_pt[1] if head_pt is not None else None

    # Head is considered near/below hip if vertical gap is <= 15% of body span
    body_span = max(width, height)
    head_near_or_below_hip = False
    if head_y is not None and hip_mid is not None:
        head_near_or_below_hip = (hip_mid[1] - head_y) <= (0.15 * body_span)

    reasons: list[str] = []
    score = 0.0

    # Signal 1: Torso angle (up to 0.45 weight)
    angle_triggered = False
    if torso_angle is not None:
        angle_norm = min(1.0, max(0.0, (torso_angle - 25.0) / max(1.0, torso_angle_threshold - 25.0)))
        score += 0.45 * angle_norm
        if torso_angle >= torso_angle_threshold:
            angle_triggered = True
            reasons.append(f"torso_angle={torso_angle:.0f}deg")

    # Signal 2: Bounding box aspect ratio (up to 0.35 weight)
    ratio_triggered = False
    ratio_norm = min(1.0, max(0.0, (aspect_ratio - 0.70) / max(0.1, aspect_ratio_threshold - 0.70)))
    score += 0.35 * ratio_norm
    if aspect_ratio >= aspect_ratio_threshold:
        ratio_triggered = True
        reasons.append(f"wide_bbox={aspect_ratio:.2f}")

    # Signal 3: Head level with or below hip (0.10 bonus)
    if head_near_or_below_hip:
        score += 0.10
        reasons.append("head_low")

    # Signal 4: Rapid downward velocity (up to 0.15 bonus)
    rapid_drop = drop_velocity >= hip_drop_velocity_threshold
    if drop_velocity > 0:
        vel_norm = min(1.0, drop_velocity / max(0.1, hip_drop_velocity_threshold))
        score += 0.15 * vel_norm
    if rapid_drop:
        reasons.append(f"rapid_drop={drop_velocity:.2f}/s")

    fall_score = min(1.0, round(score, 3))

    # Determine whether the person is currently in a fallen / horizontal posture.
    # Require either:
    # - Both torso angle AND aspect ratio clearly indicate horizontal/fallen, OR
    # - Very steep torso angle (>= threshold + 12 deg) or very wide bbox (>= threshold + 0.25), OR
    # - Angle or ratio triggered together with head_low or rapid_drop.
    if torso_angle is not None:
        is_horizontal = (
            (angle_triggered and ratio_triggered)
            or torso_angle >= (torso_angle_threshold + 12.0)
            or aspect_ratio >= (aspect_ratio_threshold + 0.25)
            or (angle_triggered and (head_near_or_below_hip or rapid_drop))
            or (ratio_triggered and (head_near_or_below_hip or rapid_drop))
        )
    else:
        # Fallback when keypoints are occluded: rely on bbox ratio + drop velocity
        is_horizontal = aspect_ratio >= (aspect_ratio_threshold + 0.15) or (
            ratio_triggered and rapid_drop
        )

    return PoseMetrics(
        bbox=(x1, y1, x2, y2),
        aspect_ratio=round(aspect_ratio, 3),
        bbox_height=round(height, 2),
        body_center=(round(body_center[0], 1), round(body_center[1], 1)),
        torso_angle_deg=round(torso_angle, 1) if torso_angle is not None else None,
        hip_y=round(hip_y, 2) if hip_y is not None else None,
        head_y=round(head_y, 2) if head_y is not None else None,
        head_near_or_below_hip=head_near_or_below_hip,
        drop_velocity=round(drop_velocity, 3),
        is_horizontal_posture=is_horizontal,
        fall_score=fall_score,
        reasons=reasons,
    )
