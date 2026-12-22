"""Lightweight rule-based fall detector used as the interpretable baseline."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .domain import (
    DetectionUpdate,
    DetectorStatus,
    FrameFeatures,
    RadarFrame,
)


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    """Thresholds for the first-stage baseline.

    The baseline is intentionally simple. A later temporal model must be
    compared against these rules using event-level metrics.
    """

    history_window_s: float = 2.0
    fall_drop_m: float = 0.45
    upright_span_m: float = 0.90
    low_center_m: float = 0.34
    low_span_m: float = 0.52
    immobility_s: float = 1.2
    movement_tolerance_m: float = 0.08
    span_movement_tolerance_m: float = 0.12
    recovered_center_m: float = 0.75
    recovered_span_m: float = 0.90


class FallDetector:
    """Detect a fall candidate, confirm immobility, and latch the event."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self._history: deque[FrameFeatures] = deque()
        self._candidate_started_at: float | None = None
        self._candidate_features: list[FrameFeatures] = []
        self._latched = False

    def reset(self) -> None:
        self._history.clear()
        self._candidate_started_at = None
        self._candidate_features.clear()
        self._latched = False

    @staticmethod
    def extract_features(frame: RadarFrame) -> FrameFeatures | None:
        if frame.points.shape[0] == 0:
            return None
        z = frame.points[:, 2]
        low, high = np.percentile(z, [5.0, 95.0])
        return FrameFeatures(
            timestamp=frame.timestamp,
            center_z=float(np.median(z)),
            span_z=float(high - low),
            point_count=int(frame.points.shape[0]),
        )

    def update(self, frame: RadarFrame) -> DetectionUpdate:
        features = self.extract_features(frame)
        if features is None:
            return DetectionUpdate(
                timestamp=frame.timestamp,
                status=DetectorStatus.NORMAL,
                features=None,
                message="无有效雷达点云",
            )

        cfg = self.config

        if self._latched:
            if (
                features.center_z >= cfg.recovered_center_m
                and features.span_z >= cfg.recovered_span_m
            ):
                self._latched = False
                self._history.clear()
                return DetectionUpdate(
                    timestamp=features.timestamp,
                    status=DetectorStatus.NORMAL,
                    features=features,
                    message="已恢复站立，重新开始监测",
                )
            return DetectionUpdate(
                timestamp=features.timestamp,
                status=DetectorStatus.LATCHED,
                features=features,
                message="跌倒已确认，保持告警状态",
            )

        if self._candidate_started_at is not None:
            self._candidate_features.append(features)
            recovered_posture = (
                features.center_z > cfg.low_center_m + 0.12
                or features.span_z > cfg.low_span_m + 0.20
            )
            if recovered_posture:
                elapsed = features.timestamp - self._candidate_started_at
                self._clear_candidate()
                return DetectionUpdate(
                    timestamp=features.timestamp,
                    status=DetectorStatus.CANCELLED,
                    features=features,
                    message=f"疑似跌倒后恢复活动，用时 {elapsed:.1f}s，取消本次告警",
                )

            elapsed = features.timestamp - self._candidate_started_at
            # Only judge immobility on the trailing window. The first low
            # frame can still be part of the descent and must not create a
            # false movement spike that blocks confirmation forever.
            recent_window = [
                item
                for item in self._candidate_features
                if item.timestamp >= features.timestamp - cfg.immobility_s - 1e-9
            ]
            has_full_window = (
                len(recent_window) >= 2
                and features.timestamp - recent_window[0].timestamp
                >= cfg.immobility_s - 1e-9
            )
            if has_full_window:
                centers = [item.center_z for item in recent_window]
                spans = [item.span_z for item in recent_window]
                is_immobile = (
                    max(centers) - min(centers) <= cfg.movement_tolerance_m
                    and max(spans) - min(spans) <= cfg.span_movement_tolerance_m
                )
                if is_immobile:
                    self._clear_candidate()
                    self._latched = True
                    return DetectionUpdate(
                        timestamp=features.timestamp,
                        status=DetectorStatus.CONFIRMED,
                        features=features,
                        message=f"检测到低姿态并静止 {elapsed:.1f}s，确认跌倒事件",
                    )

            return DetectionUpdate(
                timestamp=features.timestamp,
                status=DetectorStatus.SUSPECTED,
                features=features,
                message="检测到疑似跌倒，等待静止确认",
            )

        self._history.append(features)
        while (
            self._history
            and features.timestamp - self._history[0].timestamp
            > cfg.history_window_s
        ):
            self._history.popleft()

        is_low_posture = (
            features.center_z <= cfg.low_center_m
            and features.span_z <= cfg.low_span_m
        )
        if is_low_posture:
            peak_center = max(item.center_z for item in self._history)
            peak_span = max(item.span_z for item in self._history)
            significant_drop = (
                peak_center - features.center_z >= cfg.fall_drop_m
                and peak_span >= cfg.upright_span_m
            )
            if significant_drop:
                self._candidate_started_at = features.timestamp
                self._candidate_features = [features]
                return DetectionUpdate(
                    timestamp=features.timestamp,
                    status=DetectorStatus.SUSPECTED,
                    features=features,
                    message="高度快速下降并进入低姿态，开始确认",
                )

        return DetectionUpdate(
            timestamp=features.timestamp,
            status=DetectorStatus.NORMAL,
            features=features,
            message="正常活动",
        )

    def _clear_candidate(self) -> None:
        self._candidate_started_at = None
        self._candidate_features = []
