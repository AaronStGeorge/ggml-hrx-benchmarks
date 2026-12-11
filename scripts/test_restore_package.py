"""Use immutable artifact metadata and ZIP fixtures to exercise package selection and restore."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import restore_package as cache


KEY = "pkg-" + "a" * 64
SHA = "b" * 40
RUN = {"head_repository": {"full_name": cache.REPO}, "repository": {"full_name": cache.REPO},
       "head_branch": "main", "event": "workflow_dispatch", "path": cache.WORKFLOW}


def artifact(body=b"", **overrides):
    return {"name": KEY, "id": 23, "workflow_run": {"id": 31}, "expired": False,
            "digest": "sha256:" + hashlib.sha256(body).hexdigest(), **overrides}


class CacheTests(unittest.TestCase):
    def test_required_producer(self):
        for override, expected in [({}, True), ({"path": ".github/workflows/compare.yml"}, False),
                                   ({"event": "pull_request"}, False), ({"head_branch": "other"}, False),
                                   ({"head_repository": {"full_name": "someone/fork"}}, False),
                                   ({"head_repository": None}, False),
                                   ({"repository": {"full_name": "someone/fork"}}, False)]:
            with self.subTest(override=override), patch.object(cache, "api", return_value=RUN | override):
                cache.trusted_run.cache_clear()
                self.assertIs(cache.trusted_run(31), expected)
        self.addCleanup(cache.trusted_run.cache_clear)

    def test_only_exact_unexpired_trusted_upload_on_later_page(self):
        ignored = [artifact(expired=True), artifact(name="run-0001"), artifact(digest=None),
                   artifact(workflow_run=None), artifact(workflow_run={"id": 51})]
        with (patch.object(cache, "api", side_effect=[{"artifacts": ignored * 20},
                                                    {"artifacts": [artifact()]}]) as api,
              patch.object(cache, "trusted_run", side_effect=lambda run_id: run_id == 31)):
            self.assertEqual(cache.lookup_package(KEY), {"id": 23, "run_id": 31})
            self.assertTrue(api.call_args.args[0].endswith("page=2"))
        with patch.object(cache, "api", return_value={"artifacts": [artifact(expired=True)]}):
            self.assertIsNone(cache.lookup_package(KEY))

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
