"""Privacy-preserving non-contact fall monitoring prototype."""

from .alerts import AlertConfig, AlertStateMachine
from .detector import DetectorConfig, FallDetector
from .domain import (
    AlertAction,
    AlertEvent,
    AlertLevel,
    AlertState,
    DetectionUpdate,
    DetectorStatus,
    FrameFeatures,
    RadarFrame,
)
from .sources import CsvRadarSource, SyntheticRadarSource

__all__ = [
    "AlertAction",
    "AlertConfig",
    "AlertEvent",
    "AlertLevel",
    "AlertState",
    "AlertStateMachine",
    "CsvRadarSource",
    "DetectionUpdate",
    "DetectorConfig",
    "DetectorStatus",
    "FallDetector",
    "FrameFeatures",
    "RadarFrame",
    "SyntheticRadarSource",
]

__version__ = "0.1.0"
