"""Check source selection and the offline launcher without running a GPU job."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import package_hrx as package
import run_dogwood_hrx_smoke as smoke


class PackageTests(unittest.TestCase):
    def test_revision_rejects_refs_and_mismatched_checkout(self):
        with self.assertRaises(ValueError):
            package.check_revision(Path("unused"), "master")
        with patch.object(package, "run", return_value=subprocess.CompletedProcess([], 0, "a" * 40)):
            package.check_revision(Path("unused"), "a" * 40)
            with self.assertRaises(ValueError):
                package.check_revision(Path("unused"), "b" * 40)

    def test_corrupt_package_is_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            (attempt / "llama-hrx.tar.gz").write_bytes(b"corrupt")
            (attempt / "source.json").write_text(json.dumps({"sha256": "0" * 64}))
            with (patch.dict(os.environ, RUNNER_NAME=smoke.RUNNER_NAME),
                  patch.object(smoke.os, "getuid", return_value=1004),
                  patch.object(smoke, "gpu_options", return_value=[]),
                  patch.object(smoke, "verified_model"),
                  patch.object(smoke.subprocess, "run") as run):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    smoke.run_smoke(attempt, attempt / "results")
                run.assert_not_called()

    def test_launcher_uses_package_and_shared_tinystories(self):
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory) / "dogwood-hrx-smoke-1-1"
            results = attempt / "results"
            results.mkdir(parents=True)
            archive = attempt / "llama-hrx.tar.gz"
            archive.write_bytes(b"package")
            (attempt / "source.json").write_text(json.dumps({"source_sha": "a" * 40,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}))
            model = Path("/shared/stories15M-q4_0.gguf")
            with (patch.dict(os.environ, RUNNER_NAME=smoke.RUNNER_NAME),
                  patch.object(smoke.os, "getuid", return_value=1004),
                  patch.object(smoke, "gpu_options", return_value=[]),
                  patch.object(smoke, "verified_model", return_value=model),
                  patch.object(smoke, "list_container_names", return_value=[]),
                  patch.object(smoke, "validate_measurement"),
                  patch.object(smoke.subprocess, "run") as run):
                smoke.run_smoke(attempt, results)
            command = next(call.args[0] for call in run.call_args_list if call.args[0][:2] == ["docker", "run"])
            self.assertIn("/package/bin/llama-bench", command)
            self.assertIn("ROCR_VISIBLE_DEVICES=0", command)
            self.assertIn("none", command)
            self.assertIn("/model/stories15M-q4_0.gguf", command)
            self.assertTrue((results / "source.json").exists())


if __name__ == "__main__":
    unittest.main()
