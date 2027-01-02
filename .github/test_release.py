import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import circle
import publish
import version


class ReleaseGate(unittest.TestCase):
    def test_pipeline_identity(self):
        vcs = dict(origin_repository_url=circle.SOURCE, target_repository_url=circle.SOURCE,
                   revision="abc", branch="main")
        row = dict(vcs=vcs, project_slug=circle.PROJECT)
        self.assertEqual(circle.matching_pipeline([row], "abc", "main"), row)
        for key in vcs:
            wrong = dict(row, vcs={**vcs, key: "different"})
            self.assertIsNone(circle.matching_pipeline([wrong], "abc", "main"))
        with self.assertRaises(ValueError):
            circle.matching_pipeline([dict(row, errors=["config"])], "abc", "main")

    def test_both_macs_required(self):
        jobs = [dict(name=name, project_slug=circle.PROJECT, status="success",
                     type="build", started_at="start", stopped_at="stop") for name in circle.TARGETS]
        circle.verify_jobs(jobs)
        for invalid in [jobs[:1], [jobs[0], jobs[0]], [jobs[0], dict(jobs[1], status="canceled")],
                        [jobs[0], dict(jobs[1], started_at=None)]]:
            with self.assertRaises(ValueError):
                circle.verify_jobs(invalid)

    def test_proof_binds_sha_platform_and_zip(self):
        raw = b"zip"
        result = ("candidate=abc\nmacOS=15.3.2 arch=arm64 acceleration_test=metal\n"
                  + hashlib.sha256(raw).hexdigest() + "  " + circle.ARCHIVE)
        circle.verify_result(result, "abc", "15", raw)
        for changes in [("abc", "def"), ("15.3.2", "26.1"), ("arm64", "x86_64"), ("metal", "unknown")]:
            with self.assertRaises(ValueError):
                circle.verify_result(result.replace(*changes), "abc", "15", raw)
        with self.assertRaises(ValueError):
            circle.verify_result(result, "abc", "15", raw + b"!")

    def test_version_order_and_superseded_runs(self):
        self.assertTrue(publish.eligible("v0.6.10", "v0.6.9", "a", "a"))
        self.assertFalse(publish.eligible("v0.6.1", "v0.6.0", "a", "b"))
        for previous in ["v0.6.1", "v0.6.2", "v0.7.0"]:
            self.assertFalse(publish.eligible("v0.6.1", previous, "a", "a"))
        with self.assertRaises(ValueError):
            publish.semver("v0.6.2-rc")

    def test_checksums_and_partial_uploads(self):
        assets = [dict(name="a", state="uploaded", digest="hash")]
        expected = {"a": "hash", "b": "other"}
        self.assertEqual(publish.check_assets(dict(assets=assets), expected, False), {"b"})
        with self.assertRaises(ValueError):
            publish.check_assets(dict(assets=assets), expected, True)
        for extra in [dict(name="b", state="uploaded", digest="wrong"), assets[0],
                      dict(name="b", state="starter", digest="other")]:
            with self.assertRaises(ValueError):
                publish.check_assets(dict(assets=assets+[extra]), expected, False)

    def test_stamp_changes_version_in_all_launchers(self):
        with tempfile.TemporaryDirectory() as tmp, patch("version.git", return_value="abc"), \
                patch("version.version", return_value="0.6.123"):
            originals = [Path(".github").resolve().parent / file for file in
                         ("lowspecllm/__init__.py", "pyproject.toml", "desktop/LowSpecDesktop.cs")]
            before = Path.cwd()
            try:
                os.chdir(tmp)
                for src in originals:
                    dst = src.relative_to(before)
                    dst.parent.mkdir(exist_ok=True)
                    dst.write_bytes(src.read_bytes())
                version.stamp("abc")
                for src in originals:
                    self.assertIn(b"0.6.123", src.relative_to(before).read_bytes())
            finally:
                os.chdir(before)

    def test_no_publication_from_wrong_ref_or_event(self):
        for event, ref in [("push", "refs/heads/topic"), ("workflow_dispatch", "refs/heads/main")]:
            with patch.dict(os.environ, GITHUB_REPOSITORY=publish.REPO, GITHUB_REF=ref,
                            GITHUB_EVENT_NAME=event, TAG="v0.6.1", GITHUB_SHA="abc"), \
                    patch("publish.gh") as gh, self.assertRaises(ValueError):
                publish.main()
            gh.assert_not_called()
