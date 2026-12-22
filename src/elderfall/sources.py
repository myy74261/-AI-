"""Radar data sources: synthetic point-cloud replay and CSV replay."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .domain import RadarFrame


class RadarSource(Protocol):
    """Any source that yields timestamped radar point clouds."""

    def frames(self) -> Iterator[RadarFrame]:
        ...


class CsvRadarSource:
    """Replay point-cloud rows grouped by timestamp.

    Expected columns: timestamp,x,y,z. Rows must be sorted by timestamp.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        timestamp_column: str = "timestamp",
        x_column: str = "x",
        y_column: str = "y",
        z_column: str = "z",
    ) -> None:
        self.path = Path(path)
        self.timestamp_column = timestamp_column
        self.x_column = x_column
        self.y_column = y_column
        self.z_column = z_column

    def frames(self) -> Iterator[RadarFrame]:
        with self.path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {
                self.timestamp_column,
                self.x_column,
                self.y_column,
                self.z_column,
            }
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError(
                    f"CSV must contain columns: {sorted(required)}; "
                    f"got {reader.fieldnames}"
                )

            current_timestamp: float | None = None
            bucket: list[list[float]] = []

            for row in reader:
                timestamp = float(row[self.timestamp_column])
                if current_timestamp is not None and timestamp < current_timestamp:
                    raise ValueError("CSV rows must be sorted by timestamp")
                if current_timestamp is not None and timestamp != current_timestamp:
                    yield RadarFrame(
                        timestamp=current_timestamp,
                        points=np.asarray(bucket, dtype=np.float32),
                    )
                    bucket = []
                current_timestamp = timestamp
                bucket.append(
                    [
                        float(row[self.x_column]),
                        float(row[self.y_column]),
                        float(row[self.z_column]),
                    ]
                )

            if current_timestamp is not None and bucket:
                yield RadarFrame(
                    timestamp=current_timestamp,
                    points=np.asarray(bucket, dtype=np.float32),
                )


@dataclass(frozen=True, slots=True)
class PostureKey:
    timestamp: float
    center_z: float
    span_z: float
    spread_xy: float


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    duration_s: float
    keys: tuple[PostureKey, ...]


_STANDING = (1.0, 1.40, 0.16)
_SITTING = (0.56, 0.78, 0.24)
_BENDING = (0.52, 0.74, 0.26)
_LYING = (0.18, 0.28, 0.50)
_FLOOR = (0.20, 0.30, 0.48)

_SCENARIOS: dict[str, ScenarioSpec] = {
    "normal_activity": ScenarioSpec(
        duration_s=8.0,
        keys=(
            PostureKey(0.0, *_STANDING),
            PostureKey(2.0, *_STANDING),
            PostureKey(2.8, *_SITTING),
            PostureKey(4.0, *_SITTING),
            PostureKey(4.8, *_BENDING),
            PostureKey(5.5, *_BENDING),
            PostureKey(6.2, *_STANDING),
            PostureKey(8.0, *_STANDING),
        ),
    ),
    "sit_on_floor_recover": ScenarioSpec(
        duration_s=5.2,
        keys=(
            PostureKey(0.0, *_STANDING),
            PostureKey(1.4, *_STANDING),
            PostureKey(1.75, *_FLOOR),
            PostureKey(2.15, *_FLOOR),
            PostureKey(2.65, *_STANDING),
            PostureKey(5.2, *_STANDING),
        ),
    ),
    "fall_with_response": ScenarioSpec(
        duration_s=7.0,
        keys=(
            PostureKey(0.0, *_STANDING),
            PostureKey(1.8, *_STANDING),
            PostureKey(2.25, *_LYING),
            PostureKey(7.0, *_LYING),
        ),
    ),
    "fall_no_response": ScenarioSpec(
        duration_s=7.0,
        keys=(
            PostureKey(0.0, *_STANDING),
            PostureKey(1.8, *_STANDING),
            PostureKey(2.25, *_LYING),
            PostureKey(7.0, *_LYING),
        ),
    ),
}

SCENARIO_NAMES = tuple(_SCENARIOS)


class SyntheticRadarSource:
    """Generate repeatable radar point-cloud replay without hardware."""

    def __init__(
        self,
        scenario: str,
        *,
        duration_s: float | None = None,
        fps: float = 10.0,
        seed: int = 7,
        point_count: int = 64,
        z_noise: float = 0.018,
        xy_noise: float = 0.025,
    ) -> None:
        if scenario not in _SCENARIOS:
            raise ValueError(
                f"Unknown scenario {scenario!r}; choose from {SCENARIO_NAMES}"
            )
        if duration_s is not None and duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.scenario = scenario
        self.spec = _SCENARIOS[scenario]
        self.duration_s = duration_s or self.spec.duration_s
        self.fps = fps
        self.seed = seed
        self.point_count = point_count
        self.z_noise = z_noise
        self.xy_noise = xy_noise

    def frames(self) -> Iterator[RadarFrame]:
        rng = np.random.default_rng(self.seed)
        frame_total = int(round(self.duration_s * self.fps)) + 1
        for index in range(frame_total):
            timestamp = index / self.fps
            center_z, span_z, spread_xy = self._posture_at(timestamp)
            base_z = np.linspace(
                center_z - span_z / 2.0,
                center_z + span_z / 2.0,
                self.point_count,
            )
            z = np.clip(
                base_z + rng.normal(0.0, self.z_noise, self.point_count),
                0.02,
                None,
            )
            x = rng.normal(0.0, spread_xy, self.point_count)
            y = rng.normal(0.0, spread_xy * 0.7, self.point_count)
            x += rng.normal(0.0, self.xy_noise, self.point_count)
            y += rng.normal(0.0, self.xy_noise, self.point_count)
            points = np.column_stack((x, y, z))
            yield RadarFrame(timestamp=timestamp, points=points.astype(np.float32))

    def _posture_at(self, timestamp: float) -> tuple[float, float, float]:
        keys = self.spec.keys
        if timestamp <= keys[0].timestamp:
            first = keys[0]
            return first.center_z, first.span_z, first.spread_xy

        for previous, current in zip(keys, keys[1:]):
            if previous.timestamp <= timestamp <= current.timestamp:
                if current.timestamp == previous.timestamp:
                    return current.center_z, current.span_z, current.spread_xy
                ratio = (timestamp - previous.timestamp) / (
                    current.timestamp - previous.timestamp
                )
                return (
                    previous.center_z
                    + ratio * (current.center_z - previous.center_z),
                    previous.span_z
                    + ratio * (current.span_z - previous.span_z),
                    previous.spread_xy
                    + ratio * (current.spread_xy - previous.spread_xy),
                )

        last = keys[-1]
        return last.center_z, last.span_z, last.spread_xy
