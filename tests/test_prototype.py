from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from elderfall.alerts import AlertStateMachine
from elderfall.demo import run_scenario
from elderfall.detector import FallDetector
from elderfall.domain import AlertLevel, AlertState, DetectorStatus
from elderfall.sources import CsvRadarSource, SyntheticRadarSource


class DetectorTests(unittest.TestCase):
    def test_normal_activity_does_not_trigger_candidate(self) -> None:
        source = SyntheticRadarSource("normal_activity", seed=7)
        detector = FallDetector()
        statuses = [detector.update(frame).status for frame in source.frames()]
        self.assertNotIn(DetectorStatus.SUSPECTED, statuses)
        self.assertNotIn(DetectorStatus.CONFIRMED, statuses)

    def test_fall_is_confirmed_once_and_then_latched(self) -> None:
        source = SyntheticRadarSource("fall_no_response", seed=7)
        detector = FallDetector()
        updates = [detector.update(frame) for frame in source.frames()]
        confirmed = [
            update
            for update in updates
            if update.status == DetectorStatus.CONFIRMED
        ]
        self.assertEqual(len(confirmed), 1)
        self.assertGreater(confirmed[0].timestamp, 2.0)
        self.assertLess(confirmed[0].timestamp, 4.5)
        self.assertIn(DetectorStatus.LATCHED, [update.status for update in updates])

    def test_recovery_before_immobility_cancels_candidate(self) -> None:
        source = SyntheticRadarSource("sit_on_floor_recover", seed=7)
        detector = FallDetector()
        statuses = [detector.update(frame).status for frame in source.frames()]
        self.assertIn(DetectorStatus.CANCELLED, statuses)
        self.assertNotIn(DetectorStatus.CONFIRMED, statuses)


class AlertTests(unittest.TestCase):
    def test_no_response_escalates_through_all_levels(self) -> None:
        alerts = AlertStateMachine()
        first = alerts.on_fall_confirmed(100.0)
        self.assertIsNotNone(first)
        self.assertEqual(first.level, AlertLevel.LOCAL_PROMPT)
        self.assertEqual(alerts.advance(109.9), [])

        second = alerts.advance(110.0)
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0].level, AlertLevel.FAMILY_NOTIFIED)
        self.assertEqual(alerts.advance(129.9), [])

        third = alerts.advance(130.0)
        self.assertEqual(len(third), 1)
        self.assertEqual(third[0].level, AlertLevel.COMMUNITY_ESCALATED)
        self.assertEqual(alerts.state, AlertState.COMMUNITY_ESCALATED)

    def test_user_response_cancels_before_family_notification(self) -> None:
        alerts = AlertStateMachine()
        alerts.on_fall_confirmed(50.0)
        cancelled = alerts.on_user_response(53.0)
        self.assertIsNotNone(cancelled)
        self.assertEqual(cancelled.state, AlertState.CANCELLED)
        self.assertEqual(alerts.advance(200.0), [])
        self.assertEqual(alerts.state, AlertState.CANCELLED)

    def test_demo_fall_with_response_cancels_alert(self) -> None:
        result = run_scenario("fall_with_response")
        self.assertIsNotNone(result.confirmed_at)
        self.assertEqual(
            [event.level for event in result.alert_events],
            [AlertLevel.LOCAL_PROMPT, AlertLevel.NONE],
        )
        self.assertEqual(result.final_alert_state, AlertState.CANCELLED)

    def test_demo_fall_without_response_reaches_community(self) -> None:
        result = run_scenario("fall_no_response")
        self.assertEqual(
            [event.level for event in result.alert_events],
            [
                AlertLevel.LOCAL_PROMPT,
                AlertLevel.FAMILY_NOTIFIED,
                AlertLevel.COMMUNITY_ESCALATED,
            ],
        )
        self.assertEqual(
            result.final_alert_state,
            AlertState.COMMUNITY_ESCALATED,
        )


class SourceTests(unittest.TestCase):
    def test_csv_source_groups_rows_by_timestamp(self) -> None:
        content = (
            "timestamp,x,y,z\n"
            "0.0,0.0,0.0,1.7\n"
            "0.0,0.1,0.0,0.4\n"
            "0.1,0.0,0.0,1.6\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "radar.csv"
            path.write_text(content, encoding="utf-8")
            frames = list(CsvRadarSource(path).frames())
        self.assertEqual([frame.timestamp for frame in frames], [0.0, 0.1])
        self.assertEqual(frames[0].points.shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
