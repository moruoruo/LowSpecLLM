"""Offline release-controller checks, including negative paths. Never use network credentials."""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
import os
import unittest
import apple_release as controller


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)
        self.tick = dict(id=100, head_sha="controller", head_branch="main",
                         path=".github/workflows/apple-release.yml", event="schedule",
                         status="completed", conclusion="failure",
                         updated_at=(self.now-timedelta(hours=2)).isoformat())
        self.job = dict(id=42, name="Test macos-15", conclusion="cancelled", steps=[],
                        runner_id=0, runner_name="", html_url="test")
        self.notes = [dict(message="The job was not acquired by Runner of type hosted even after multiple attempts"),
                      dict(message="Due to capacity constraints, jobs targeting macOS arm64 runners may wait")]
        self.calls = {
            "actions/workflows/apple-release.yml/runs?branch=main&per_page=50": {"workflow_runs": [self.tick]},
            "actions/runs/100/jobs": {"jobs": [self.job]},
            "actions/runs/100": self.tick,
            "check-runs/42/annotations": self.notes,
            "actions/artifacts?name=v060-native-macos-15": {"artifacts": [
                dict(name="v060-native-macos-15", expired=False, workflow_run={"id": 100})]},
            "actions/artifacts?name=v060-native-macos-26": {"artifacts": []},
        }
        for mock in (patch.dict(os.environ, {"GITHUB_SHA": "controller"}),
                     patch.object(controller, "api", side_effect=lambda p: self.calls[p])):
            mock.start()
            self.addCleanup(mock.stop)

    def test_capacity_and_cooldown(self):
        self.assertTrue(controller.retry_due(controller.TARGETS, self.now))
        self.assertFalse(controller.retry_due(controller.TARGETS, self.now-timedelta(hours=1, minutes=30)))

    def test_real_failure_and_manual_cancellation_stop(self):
        self.job.update(steps=[{"name": "Native inference"}], conclusion="failure", runner_id=15)
        with self.assertRaises(controller.Stop):
            controller.retry_due(controller.TARGETS, self.now)
        self.job.update(steps=[], conclusion="cancelled", runner_id=0)
        self.notes.clear()
        with self.assertRaises(controller.Stop):
            controller.retry_due(controller.TARGETS, self.now)

    def test_only_trusted_native_success_preserved(self):
        self.assertFalse(controller.evidence())
        self.job.update(steps=[dict(name="Native inference", conclusion="success")],
                        conclusion="success", runner_id=14)
        self.assertEqual(controller.evidence(), {"macos-15": 100})
        self.tick.update(head_branch="other")
        self.assertFalse(controller.evidence())
        self.tick.update(head_branch="main", head_sha="changed")
        self.assertFalse(controller.evidence())

    def test_previous_pass_avoids_repeat(self):
        with patch.object(controller, "validate_source"), patch.object(controller, "output") as output, \
                patch.object(controller, "evidence", return_value={"macos-15": 100}):
            controller.plan()
            output.assert_called_once_with("targets", '["macos-26"]')

    def test_missing_evidence_blocks_publication(self):
        with patch.object(controller, "validate_source"), patch.object(controller, "gh") as gh:
            with self.assertRaises(controller.Stop):
                controller.publish()
            gh.assert_not_called()


if __name__ == "__main__":
    unittest.main()
