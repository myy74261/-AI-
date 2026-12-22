"""Graded alert state machine with local cancellation and escalation."""

from __future__ import annotations

from dataclasses import dataclass

from .domain import (
    AlertAction,
    AlertEvent,
    AlertLevel,
    AlertState,
)


@dataclass(frozen=True, slots=True)
class AlertConfig:
    local_prompt_grace_s: float = 10.0
    family_to_community_s: float = 20.0


class AlertStateMachine:
    """Escalate only when earlier response windows expire."""

    def __init__(self, config: AlertConfig | None = None) -> None:
        self.config = config or AlertConfig()
        self._state = AlertState.NORMAL
        self._confirmed_at: float | None = None
        self._local_deadline: float | None = None
        self._family_deadline: float | None = None

    @property
    def state(self) -> AlertState:
        return self._state

    def on_fall_confirmed(self, timestamp: float) -> AlertEvent | None:
        if self._state != AlertState.NORMAL:
            return None
        self._state = AlertState.LOCAL_PROMPT
        self._confirmed_at = timestamp
        self._local_deadline = timestamp + self.config.local_prompt_grace_s
        self._family_deadline = None
        return AlertEvent(
            timestamp=timestamp,
            state=self._state,
            level=AlertLevel.LOCAL_PROMPT,
            action=AlertAction.LOCAL_PROMPT,
            message="本地语音或灯光询问老人是否需要帮助",
        )

    def on_user_response(self, timestamp: float) -> AlertEvent | None:
        if self._state not in (
            AlertState.LOCAL_PROMPT,
            AlertState.FAMILY_NOTIFIED,
        ):
            return None
        self._state = AlertState.CANCELLED
        self._local_deadline = None
        self._family_deadline = None
        return AlertEvent(
            timestamp=timestamp,
            state=self._state,
            level=AlertLevel.NONE,
            action=AlertAction.CANCEL_BY_USER,
            message="老人已响应，取消本次升级并记录误报",
        )

    def advance(self, timestamp: float) -> list[AlertEvent]:
        events: list[AlertEvent] = []

        if (
            self._state == AlertState.LOCAL_PROMPT
            and self._local_deadline is not None
            and timestamp >= self._local_deadline
        ):
            triggered_at = self._local_deadline
            self._state = AlertState.FAMILY_NOTIFIED
            self._family_deadline = (
                triggered_at + self.config.family_to_community_s
            )
            events.append(
                AlertEvent(
                    timestamp=max(timestamp, triggered_at),
                    state=self._state,
                    level=AlertLevel.FAMILY_NOTIFIED,
                    action=AlertAction.NOTIFY_FAMILY,
                    message="本地询问超时，通知家属或护理人员",
                )
            )

        if (
            self._state == AlertState.FAMILY_NOTIFIED
            and self._family_deadline is not None
            and timestamp >= self._family_deadline
        ):
            triggered_at = self._family_deadline
            self._state = AlertState.COMMUNITY_ESCALATED
            events.append(
                AlertEvent(
                    timestamp=max(timestamp, triggered_at),
                    state=self._state,
                    level=AlertLevel.COMMUNITY_ESCALATED,
                    action=AlertAction.ESCALATE_COMMUNITY,
                    message="家属未确认，升级通知社区或紧急联系人",
                )
            )

        return events
