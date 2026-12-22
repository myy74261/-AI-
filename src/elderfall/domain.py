"""Shared data models for radar data, detection and graded alerts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class RadarFrame:
    """One radar point-cloud frame in metres."""

    timestamp: float
    points: NDArray[np.float32]

    def __post_init__(self) -> None:
        array = np.asarray(self.points, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError("points must have shape (N, 3) in x, y, z order")
        object.__setattr__(self, "points", array)


@dataclass(frozen=True, slots=True)
class FrameFeatures:
    """Robust posture features extracted from a radar point cloud."""

    timestamp: float
    center_z: float
    span_z: float
    point_count: int


class DetectorStatus(str, Enum):
    NORMAL = "normal"
    SUSPECTED = "suspected"
    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"
    LATCHED = "latched"


@dataclass(frozen=True, slots=True)
class DetectionUpdate:
    timestamp: float
    status: DetectorStatus
    features: FrameFeatures | None
    message: str = ""


class AlertLevel(IntEnum):
    NONE = 0
    LOCAL_PROMPT = 1
    FAMILY_NOTIFIED = 2
    COMMUNITY_ESCALATED = 3


class AlertState(str, Enum):
    NORMAL = "normal"
    LOCAL_PROMPT = "local_prompt"
    FAMILY_NOTIFIED = "family_notified"
    COMMUNITY_ESCALATED = "community_escalated"
    CANCELLED = "cancelled"


class AlertAction(str, Enum):
    LOCAL_PROMPT = "local_prompt"
    CANCEL_BY_USER = "cancel_by_user"
    NOTIFY_FAMILY = "notify_family"
    ESCALATE_COMMUNITY = "escalate_community"


@dataclass(frozen=True, slots=True)
class AlertEvent:
    timestamp: float
    state: AlertState
    level: AlertLevel
    action: AlertAction
    message: str
