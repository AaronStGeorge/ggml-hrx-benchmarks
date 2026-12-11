"""Check runner-specific script selection and the host/executor result protocol."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ci_scripts.execute import execute


class ExecutorTests(unittest.TestCase):
    def test_script_directories_are_runner_specific(self):
        root = Path(__file__).resolve().parents[1]
        prepare = "ci_scripts/execute/prepare/prepare_hrx.py"
        benchmark = "benchmarks/decode.py"
        self.assertEqual(execute.script_path(prepare, "github"), root / prepare)
        self.assertEqual(execute.script_path(benchmark, "dogwood"), root / benchmark)
        for runner, name in [
            ("github", benchmark),
            ("dogwood", prepare),
            ("github", "scripts/prepare_hrx.py"),
            ("github", "ci_scripts/execute/prepare/build_llama_hrx.sh"),
            ("github", "ci_scripts/execute/prepare/../execute.py"),
            ("dogwood", "benchmarks/subdir/decode.py"),
            ("dogwood", str(root / benchmark)),
        ]:
            with self.subTest(runner=runner, name=name), self.assertRaises(ValueError):
                execute.script_path(name, runner)

    def test_script_must_resolve_to_a_direct_python_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bench = root / "benchmarks"
            bench.mkdir()
            outside = root / "outside.py"
            outside.touch()
            (bench / "link.py").symlink_to(outside)
            (bench / "directory.py").mkdir()
            with patch.object(execute, "ROOT", root):
                for name in ("benchmarks/link.py", "benchmarks/directory.py"):
                    with self.subTest(name=name), self.assertRaises(ValueError):
                        execute.script_path(name, "dogwood")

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
