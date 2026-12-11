"""Check the host/executor protocol across a successful step followed by failure."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import execute


class ExecutorTests(unittest.TestCase):
    def test_partial_result_is_available_and_script_stdout_is_separate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bench = root / "benchmarks"
            bench.mkdir()
            (bench / "example.py").write_text(
                "import sys\nfrom pathlib import Path\n"
                "print('tool progress')\n"
                "if len(sys.argv) > 2: sys.exit(2)\n"
                "Path(sys.argv[1]).write_text('{\"schema_version\":1,\"value\":7}')\n")
            steps = [{"id": "pkg", "runner": "github"}]
            for index in range(2):
                dest = str(root / f"{index}.json")
                steps.append({"id": f"run-{index}", "runner": "dogwood",
                              "script": "benchmarks/example.py", "output": dest,
                              "args": [dest] if index == 0 else [dest, "fail"]})
            sent = io.StringIO()
            with ((root / "log").open("w") as log, patch.object(execute, "ROOT", root),
                  contextlib.redirect_stdout(sent), contextlib.redirect_stderr(log),
                  self.assertRaises(subprocess.CalledProcessError)):
                execute.execute({"schema_version": 1, "steps": steps}, "dogwood")
            self.assertEqual(json.loads(sent.getvalue()), {"step": "run-0", "result": {"schema_version": 1, "value": 7}})
            self.assertIn("tool progress", (root / "log").read_text())
