"""Exercise package restore with immutable artifact metadata and ZIP fixtures."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from ci_scripts.execute.prepare import restore_package as cache


KEY = "pkg-" + "a" * 64
SHA = "b" * 40
HEAD_SHA = "c" * 40
RUN = {"head_repository": {"full_name": cache.REPO}, "repository": {"full_name": cache.REPO},
       "head_branch": "main", "head_sha": HEAD_SHA, "event": "workflow_dispatch", "path": cache.WORKFLOW}
REFERENCE = {"path": f"{cache.REPO}/{cache.WORKFLOW}@{HEAD_SHA}", "sha": HEAD_SHA, "ref": "refs/heads/main"}
CALLER = RUN | {"path": ".github/workflows/another-page.yml", "referenced_workflows": [REFERENCE]}


def artifact(body=b"", **overrides):
    return {"name": KEY, "id": 23, "workflow_run": {"id": 31}, "expired": False,
            "digest": "sha256:" + hashlib.sha256(body).hexdigest(), **overrides}


class CacheTests(unittest.TestCase):
    def assert_run_trust(self, run, expected):
        cache.trusted_run.cache_clear()
        self.addCleanup(cache.trusted_run.cache_clear)
        with patch.object(cache, "api", return_value=run):
            self.assertIs(cache.trusted_run(31), expected)

    def test_requires_trusted_dispatch_for_direct_and_reusable_workflows(self):
        for run in (RUN, CALLER):
            for override, expected in [
                ({}, True),
                ({"event": "pull_request"}, False),
                ({"head_branch": "other"}, False),
                ({"head_repository": {"full_name": "someone/fork"}}, False),
                ({"head_repository": None}, False),
                ({"repository": {"full_name": "someone/fork"}}, False),
            ]:
                with self.subTest(path=run["path"], override=override):
                    self.assert_run_trust(run | override, expected)

    def test_caller_needs_exact_local_benchmark_reference(self):
        unrelated = REFERENCE | {"path": f"{cache.REPO}/.github/workflows/other.yml@{HEAD_SHA}"}
        for refs, expected in [
            ([unrelated, REFERENCE], True),
            ([], False),
            ([unrelated], False),
            ([REFERENCE | {"path": f"someone/fork/{cache.WORKFLOW}@{HEAD_SHA}"}], False),
            ([REFERENCE | {"path": f"{cache.REPO}/{cache.WORKFLOW}@main"}], False),
            ([REFERENCE | {"sha": "d" * 40}], False),
            ([REFERENCE | {"ref": "refs/tags/main"}], False),
            ([{"path": REFERENCE["path"], "sha": HEAD_SHA}], False),
        ]:
            with self.subTest(refs=refs):
                self.assert_run_trust(CALLER | {"referenced_workflows": refs}, expected)
        self.assert_run_trust(RUN | {"path": CALLER["path"]}, False)

    def test_restore_checks_identity_before_download(self):
        ignored = [artifact(expired=True), artifact(name="pkg-other"), artifact(id=99),
                   artifact(workflow_run={"id": 32})]
        with tempfile.TemporaryDirectory() as temporary, patch.object(cache.subprocess, "run") as run:
            target = Path(temporary) / "artifact"
            for item in ignored:
                with self.subTest(item=item), patch.object(cache, "api", return_value=item), self.assertRaises(ValueError):
                    cache.restore(23, 31, KEY, "hrx", SHA, target)
            with (patch.object(cache, "api", return_value=artifact()), patch.object(cache, "trusted_run", return_value=False),
                  self.assertRaises(ValueError)):
                cache.restore(23, 31, KEY, "hrx", SHA, target)
            run.assert_not_called()
            self.assertFalse(target.exists())

    def test_stages_only_verified_pair_and_leaves_no_partial_output(self):
        archive = b"compressed model tools"
        source = {"source_sha": SHA, "backend": "hrx", "repository": cache.UPSTREAM,
                  "sha256": hashlib.sha256(archive).hexdigest()}
        for invalid in ("outside", "source", "package_digest", "zip_digest", None):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as temporary:
                parent = Path(temporary)
                out = parent / "output"
                stream = io.BytesIO()
                with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as zipped:
                    metadata = source.copy()
                    if invalid == "source":
                        metadata["source_sha"] = "f" * 40
                    if invalid == "package_digest":
                        metadata["sha256"] = "0" * 64
                    zipped.writestr("source.json", json.dumps(metadata))
                    zipped.writestr("package.tar.gz", archive)
                    if invalid == "outside":
                        zipped.writestr("../elsewhere", b"unexpected")
                body = stream.getvalue()
                item = artifact(b"wrong digest" if invalid == "zip_digest" else body)

                def download(command, *, stdout, check):
                    self.assertEqual(command[-1], f"repos/{cache.REPO}/actions/artifacts/23/zip")
                    stdout.write(body)

                with (patch.object(cache, "api", return_value=item),
                      patch.object(cache, "trusted_run", return_value=True),
                      patch.object(cache.subprocess, "run", side_effect=download)):
                    if invalid:
                        with self.assertRaises(ValueError):
                            cache.restore(23, 31, KEY, "hrx", SHA, out)
                        self.assertEqual(list(parent.iterdir()), [])
                    else:
                        out.mkdir()
                        cache.restore(23, 31, KEY, "hrx", SHA, out)
                        self.assertEqual((out / "package.tar.gz").read_bytes(), archive)
                        self.assertEqual(json.loads((out / "source.json").read_bytes()), source)


if __name__ == "__main__":
    unittest.main()
