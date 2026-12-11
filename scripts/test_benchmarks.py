"""Exercise the standalone CLIs from a job directory using CPU-only fixture tools."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
SOURCE_SHA = "abcd" * 10
FAKE_TOOL = """#!/usr/bin/env python3
import json
from pathlib import Path
import sys

Path("argv.json").write_text(json.dumps(sys.argv[1:]))
sys.stdout.write(Path("tool.stdout").read_text())
sys.stderr.write(Path("tool.stderr").read_text())
sys.exit(int(Path("tool.status").read_text()))
"""


def gpu_log(device):
    return (
        f"llama_prepare_model_devices: using device {device} (AMD Radeon 8060S Graphics)\n"
        "load_tensors: offloaded 7/7 layers to GPU\n"
        "load_tensors:   CPU_Mapped model buffer size = 14.28 MiB\n"
        f"load_tensors:   {device} model buffer size =  3.21 MiB\n"
        f"sched_reserve:  {device} compute buffer size = 0.87 MiB\n"
    )


def decode_row(device):
    return {
        "devices": device, "n_prompt": 0, "n_gen": 8, "n_depth": 0,
        "avg_ts": 80.0, "samples_ts": [76.0, 84.0], "samples_ns": [105263158, 95238095],
    }


def ppl_log(device):
    return (
        gpu_log(device)
        + "0.00.863.583 I perplexity: calculating perplexity over 2 chunks, n_ctx=32, batch_size=32, n_seq=1\n"
        + "0.00.885.964 I Final estimate: PPL = 12.0000 +/- 1.00100\n"
    )


class BenchmarkCLIs(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(directory.cleanup)
        self.job = Path(directory.name)
        (self.job / "data").mkdir()
        (self.job / "data/tinystories").write_bytes(b"model")
        (self.job / "data/wiki-test").write_bytes(b"corpus")
        self.output = self.job / "results/run-0001.json"
        self.bin_dir = self.job / "packages/pkg-123/bin"
        self.bin_dir.mkdir(parents=True)
        for script, tool in (("decode", "llama-bench"), ("perplexity", "llama-perplexity")):
            shutil.copyfile(BENCHMARKS / f"{script}.py", self.job / f"{script}.py")
            binary = self.bin_dir / tool
            binary.write_text(FAKE_TOOL)
            binary.chmod(0o755)

    def invoke(self, benchmark, device, stdout, stderr, status=0, extra=()):
        (self.job / "tool.stdout").write_text(stdout)
        (self.job / "tool.stderr").write_text(stderr)
        (self.job / "tool.status").write_text(str(status))
        if benchmark == "decode":
            tool = "llama-bench"
            params = ["--tokens", "8", "--repetitions", "2"]
        else:
            tool = "llama-perplexity"
            params = ["--context", "32", "--chunks", "3", "--corpus", "data/wiki-test"]
        return subprocess.run(
            [sys.executable, "-I", f"{benchmark}.py", "--binary", f"packages/pkg-123/bin/{tool}",
             "--model", "data/tinystories", "--device", device, "--output", "results/run-0001.json",
             *params, *extra],
            cwd=self.job, capture_output=True, text=True,
        )

    def check_record(self, run, benchmark, binary, device, sha):
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, "")
        record = json.loads(self.output.read_text())
        self.assertEqual(record["schema_version"], 1)
        self.assertEqual(record["benchmark"], benchmark)
        self.assertEqual(record["source_sha"], sha)
        self.assertEqual(record["device"], device)
        self.assertEqual(record["backend"], device[:-1].lower())
        self.assertIn(f"{device} compute buffer size", "\n".join(record["backend_evidence"]))
        self.assertEqual(record["binary"]["path"], f"packages/pkg-123/bin/{binary}")
        self.assertEqual(record["binary"]["sha256"], hashlib.sha256(FAKE_TOOL.encode()).hexdigest())
        self.assertEqual(record["model"], {
            "path": "data/tinystories", "sha256": hashlib.sha256(b"model").hexdigest(),
        })
        return record

    def test_decode_devices_and_repetitions(self):
        for device in ("HRX0", "Vulkan0"):
            with self.subTest(device=device):
                row = decode_row(device)
                run = self.invoke("decode", device, json.dumps([row]), gpu_log(device),
                                  extra=["--source-sha", SOURCE_SHA])
                record = self.check_record(run, "decode", "llama-bench", device, SOURCE_SHA)
                self.assertEqual(record["unit"], "tokens/s")
                self.assertEqual(record["llama_bench"], row)
                self.assertEqual(record["parameters"], {"tokens": 8, "repetitions": 2})
                cmd = json.loads((self.job / "argv.json").read_text())
                for flag, value in {"-p": "0", "-n": "8", "-r": "2", "-o": "json", "-dev": device}.items():
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)
                self.assertIn("-v", cmd)

    def test_perplexity_chunk_limit_and_uncertainty(self):
        for device in ("Vulkan0", "HRX0"):
            with self.subTest(device=device):
                run = self.invoke("perplexity", device, "0.00 minutes\n[1]14.3000,[2]12.0000,\n", ppl_log(device))
                record = self.check_record(run, "perplexity", "llama-perplexity", device, None)
                self.assertEqual(record["corpus"], {
                    "path": "data/wiki-test", "sha256": hashlib.sha256(b"corpus").hexdigest(),
                })
                self.assertEqual(record["ppl"], 12)
                self.assertEqual(record["ppl_uncertainty"], 1.001)
                self.assertEqual(record["cumulative_ppl"], [14.3, 12])
                self.assertEqual(record["chunks_evaluated"], 2)
                self.assertEqual(record["parameters"], {
                    "context": 32, "chunks": 3, "batch_size": 32, "sequences": 1,
                })
                cmd = json.loads((self.job / "argv.json").read_text())
                options = {"-dev": device, "-f": "data/wiki-test", "-c": "32", "--chunks": "3", "-b": "32"}
                for flag, value in options.items():
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)

    def test_rejects_unmeasured_or_invalid_decode_samples(self):
        for change in (
            {"n_prompt": 8, "n_gen": 0}, {"devices": "none"}, {"samples_ts": [80.0]},
            {"samples_ts": [0, 80]}, {"samples_ts": [True, 80]}, {"avg_ts": float("inf")},
        ):
            with self.subTest(change=change):
                row = decode_row("HRX0") | change
                run = self.invoke("decode", "HRX0", json.dumps([row]), gpu_log("HRX0"))
                self.assertNotEqual(run.returncode, 0)
                self.assertFalse(self.output.exists())

    def test_rejects_cpu_fallback_and_wrong_device(self):
        for benchmark in ("decode", "perplexity"):
            for bad_log in (
                gpu_log("Vulkan0").replace("7/7", "0/7"),
                gpu_log("Vulkan0").replace("3.21 MiB", "0.00 MiB"),
                gpu_log("Vulkan0").replace("Vulkan0 compute", "CPU compute"),
                gpu_log("Vulkan0").replace("AMD Radeon 8060S Graphics", "llvmpipe (LLVM)"),
                gpu_log("HRX0"),
            ):
                with self.subTest(benchmark=benchmark, log=bad_log):
                    if benchmark == "decode":
                        stdout, stderr = json.dumps([decode_row("Vulkan0")]), bad_log
                    else:
                        stdout = "[1]14.3,[2]12.0,"
                        stderr = ppl_log("Vulkan0").replace(gpu_log("Vulkan0"), bad_log)
                    run = self.invoke(benchmark, "Vulkan0", stdout, stderr)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertFalse(self.output.exists())

    def test_rejects_missing_ppl_and_incomplete_chunks(self):
        for stdout, stderr, message in (
            ("", gpu_log("HRX0") + "perplexity: you need at least 64 tokens\n", "missing final PPL"),
            ("[1]12.0,", ppl_log("HRX0"), "expected 2 cumulative PPL samples"),
            ("[1]14.3,[3]12.0,", ppl_log("HRX0"), "invalid cumulative PPL sample"),
            ("[1]14.3,[2]12.0,", ppl_log("HRX0").replace("12.0000", "nan"), "finite positive final PPL"),
            ("[1]14.3,[2]12.0,", ppl_log("HRX0").replace("n_ctx=32", "n_ctx=64"), "unexpected perplexity settings"),
        ):
            with self.subTest(message=message):
                run = self.invoke("perplexity", "HRX0", stdout, stderr)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(message, run.stderr)
                self.assertFalse(self.output.exists())

    def test_nonzero_tool_status_with_measurements(self):
        for benchmark, stdout, stderr in (
            ("decode", json.dumps([decode_row("HRX0")]), gpu_log("HRX0")),
            ("perplexity", "[1]14.3,[2]12.0,", ppl_log("HRX0")),
        ):
            with self.subTest(benchmark=benchmark):
                run = self.invoke(benchmark, "HRX0", stdout, stderr + "tool failed\n", status=4)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("tool failed", run.stderr)
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
