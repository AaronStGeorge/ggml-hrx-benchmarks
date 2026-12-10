"""Check package provenance and the offline launcher without running a GPU job."""

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import fetch_fork_package as fetch
import run_dogwood_hrx_smoke as smoke


class ForkPackageTests(unittest.TestCase):
    def test_selects_only_successful_matching_run_and_artifact(self):
        sha = "a" * 40
        run = {"status": "completed", "conclusion": "success", "head_sha": sha,
               "path": fetch.WORKFLOW, "repository": {"full_name": fetch.REPOSITORY}, "run_attempt": 2}
        artifact = {"id": 1, "name": f"hrx-linux-x64-{sha}-2", "expired": False}
        self.assertEqual(fetch.select_artifact(run, [artifact], sha), artifact)
        for field, value in (("conclusion", "failure"), ("head_sha", "b" * 40), ("path", "other.yml")):
            with self.assertRaises(ValueError):
                fetch.select_artifact(dict(run, **{field: value}), [artifact], sha)
        with self.assertRaises(ValueError):
            fetch.select_artifact(run, [dict(artifact, expired=True)], sha)

    def test_archive_checksum_manifest_and_root_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "hrx-ci.tar.gz"
            sha = "a" * 40
            manifest = json.dumps({"source_sha": sha}).encode()
            with tarfile.open(archive, "w:gz") as tar:
                entry = tarfile.TarInfo("hrx-package.json")
                entry.size = len(manifest)
                tar.addfile(entry, io.BytesIO(manifest))
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            self.assertEqual(fetch.verify_archive(archive, digest, sha), digest)
            with self.assertRaisesRegex(ValueError, "checksum"):
                fetch.verify_archive(archive, "0" * 64, sha)
            with self.assertRaisesRegex(ValueError, "manifest"):
                fetch.verify_archive(archive, digest, "b" * 40)
            subprocess.run(["python3", str(smoke.EXTRACTOR), "--archive", str(archive),
                            "--package-root-name", ".", "--output-dir", str(root / "package")], check=True)
            self.assertEqual(json.loads((root / "package/hrx-package.json").read_text())["source_sha"], sha)

    def test_fork_launcher_uses_release_binary_and_shared_tinystories(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory) / "dogwood-hrx-smoke-1-1"
            results = attempt / "results"
            results.mkdir(parents=True)
            (attempt / "source.json").write_text('{"source_sha": "example"}')
            model = Path("/shared/stories15M-q4_0.gguf")
            with (patch.dict(os.environ, RUNNER_NAME=smoke.RUNNER_NAME, HRX_PACKAGE_SOURCE="llama.cpp"),
                  patch.object(smoke.os, "getuid", return_value=1004),
                  patch.object(smoke, "gpu_options", return_value=[]),
                  patch.object(smoke, "verified_model", return_value=model),
                  patch.object(smoke, "list_container_names", return_value=[]),
                  patch.object(smoke, "validate_measurement"),
                  patch.object(smoke.subprocess, "run") as run):
                smoke.run_smoke(attempt, results)
            command = next(call.args[0] for call in run.call_args_list if call.args[0][:2] == ["docker", "run"])
            self.assertIn("/package/build-ci-release/bin/llama-bench", command)
            self.assertIn("LD_LIBRARY_PATH=/package/build-ci-release/bin:/package/hrx-runtime/lib", command)
            self.assertIn("ROCR_VISIBLE_DEVICES=0", command)
            self.assertIn("none", command)
            self.assertIn("/model/stories15M-q4_0.gguf", command)
            self.assertTrue((results / "source.json").exists())


if __name__ == "__main__":
    unittest.main()
