"""Run repeatable no-hardware scenarios and collect timeline events."""

from __future__ import annotations

from dataclasses import dataclass

from .alerts import AlertStateMachine
from .detector import FallDetector
from .domain import (
    AlertEvent,
    AlertState,
    DetectionUpdate,
    DetectorStatus,
)
from .sources import SCENARIO_NAMES, SyntheticRadarSource


@dataclass(slots=True)
class ScenarioResult:
    scenario: str
    frames_processed: int
    detection_events: list[DetectionUpdate]
    alert_events: list[AlertEvent]
    final_alert_state: AlertState
    confirmed_at: float | None


def run_scenario(scenario: str, *, seed: int = 7) -> ScenarioResult:
    source = SyntheticRadarSource(scenario, seed=seed)
    detector = FallDetector()
    alerts = AlertStateMachine()
    detection_events: list[DetectionUpdate] = []
    alert_events: list[AlertEvent] = []
    confirmed_at: float | None = None
    last_status: DetectorStatus | None = None
    frames_processed = 0

    for frame in source.frames():
        frames_processed += 1
        update = detector.update(frame)

        if update.status != DetectorStatus.LATCHED and update.status != last_status:
            detection_events.append(update)
            last_status = update.status

        if update.status == DetectorStatus.CONFIRMED:
            confirmed_at = frame.timestamp
            event = alerts.on_fall_confirmed(frame.timestamp)
            if event is not None:
                alert_events.append(event)

    if confirmed_at is not None and scenario == "fall_with_response":
        event = alerts.on_user_response(confirmed_at + 3.0)
        if event is not None:
            alert_events.append(event)

    if confirmed_at is not None and scenario == "fall_no_response":
        cfg = alerts.config
        alert_events.extend(
            alerts.advance(confirmed_at + cfg.local_prompt_grace_s)
        )
        alert_events.extend(
            alerts.advance(
                confirmed_at
                + cfg.local_prompt_grace_s
                + cfg.family_to_community_s
            )
        )

    return ScenarioResult(
        scenario=scenario,
        frames_processed=frames_processed,
        detection_events=detection_events,
        alert_events=alert_events,
        final_alert_state=alerts.state,
        confirmed_at=confirmed_at,
    )


def run_all_scenarios() -> list[ScenarioResult]:
    return [run_scenario(name) for name in SCENARIO_NAMES]
