"""Exercise the report against a planned run without building packages or measuring a GPU."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ci_scripts.plan import plan
from ci_scripts.render import report


HRX = "ab" * 20
VULKAN = "cd" * 20
CATALOG = {
    "first": {"kind": "model", "sha256": "1" * 64},
    "archived<model>": {"kind": "model", "sha256": "2" * 64},
    "wiki-test": {"kind": "corpus", "sha256": "3" * 64},
}


class ReportTests(unittest.TestCase):
    def test_request_covers_both_workloads_and_targets_for_every_model(self):
        requests = report.report_requests(CATALOG, HRX.upper())
        self.assertEqual(plan.requests_from(requests, CATALOG), requests)
        self.assertEqual(requests, [
            request
            for model in ("first", "archived<model>")
            for target in (HRX, "vulkan")
            for request in (
                {"model": model, "target": target, "benchmark": "decode", "tokens": 32, "repetitions": 2},
                {"model": model, "target": target, "benchmark": "perplexity", "corpus": "wiki-test",
                 "context": 128, "chunks": 2},
            )
        ])
        for target in ("vulkan", "main", HRX[:12]):
            with self.subTest(target=target), self.assertRaises(ValueError):
                report.report_requests(CATALOG, target)

    def make_run(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.records = root / "records"
        self.records.mkdir()
        self.plan_path = root / "plan.json"
        (root / "catalog.json").write_text(json.dumps(CATALOG))
        requests = report.report_requests(CATALOG, HRX)
        requests.reverse()
        release = {"tag": 'b1"<', "stable_tag": "v1", "url": "", "digest": ""}
        with (patch.object(plan, "ROOT", root), patch.object(plan, "recipe", return_value={}),
              patch.object(plan, "lookup_package", return_value=None),
              patch.object(plan, "resolve_vulkan", return_value=(VULKAN, release))):
            self.plan = plan.plan(requests)
        self.plan_path.write_text(json.dumps(self.plan))
        for index, req in enumerate(requests, 1):
            backend = "vulkan" if req["target"] == "vulkan" else "hrx"
            record = {
                "schema_version": 1, "benchmark": req["benchmark"], "backend": backend,
                "source_sha": VULKAN if backend == "vulkan" else HRX, "model": {"path": "data/" + req["model"]},
            }
            if req["benchmark"] == "decode":
                record.update(unit="tokens/s", llama_bench={"avg_ts": 11.125 + index},
                              parameters={"tokens": 32, "repetitions": 2})
            else:
                record.update(unit="dimensionless", corpus={"path": "data/wiki-test"}, ppl=20.1234 + index,
                              parameters={"context": 128, "chunks": 2}, chunks_evaluated=2)
            (self.records / f"run-{index:04d}.json").write_text(json.dumps(record))

    def render(self):
        return report.render(self.plan_path, self.records, 91)

    def test_renders_archived_models_revisions_metrics_and_release_links(self):
        self.make_run()
        page = self.render()
        self.assertEqual(page.count("<article>"), 2)
        self.assertNotIn("<script", page)
        self.assertIn("/actions/runs/91", page)
        archived = next(card for card in page.split("<article>") if "<h2>archived&lt;model&gt;</h2>" in card)
        for text in ('class="hrx">15.12', 'class="vulkan">13.12', "23.1234", "21.1234",
                     f"/commit/{HRX}", f"/commit/{VULKAN}", "/tag/v1", '/tag/b1%22%3C">b1&quot;&lt;'):
            self.assertIn(text, archived)
        release = next(pkg["release"] for pkg in self.plan["packages"].values() if pkg["backend"] == "vulkan")
        release["tag"] = release["stable_tag"]
        self.plan_path.write_text(json.dumps(self.plan))
        self.assertEqual(self.render().count("/releases/tag/v1"), 2)

    def test_missing_extra_duplicate_or_unpaired_measurements_fail(self):
        self.make_run()
        first = self.records / "run-0001.json"
        extra = self.records / "run-0009.json"
        extra.write_bytes(first.read_bytes())
        with self.assertRaisesRegex(ValueError, "Unplanned"):
            self.render()
        step = next(s for s in self.plan["steps"] if s["id"] == first.stem)
        self.plan["steps"].append(dict(step, id=extra.stem))
        self.plan_path.write_text(json.dumps(self.plan))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.render()
        self.plan["steps"].pop()
        extra.unlink()
        first.unlink()
        self.plan_path.write_text(json.dumps(self.plan))
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.render()
        self.plan["steps"].remove(step)
        self.plan_path.write_text(json.dumps(self.plan))
        with self.assertRaisesRegex(ValueError, "each planned model"):
            self.render()

    def test_rejects_incompatible_identity_workload_version_or_value(self):
        self.make_run()
        first = self.records / "run-0001.json"
        original = json.loads(first.read_text())
        for change in ({"schema_version": 2}, {"source_sha": HRX}, {"backend": "hrx"},
                       {"model": {"path": "data/first"}}, {"benchmark": "decode"}, {"unit": "tokens/s"},
                       {"parameters": {"context": 256, "chunks": 2}}, {"corpus": {"path": "data/other"}},
                       {"chunks_evaluated": 1}, {"ppl": float("inf")}, {"ppl": False}, {"ppl": -0.1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                first.write_text(json.dumps(dict(original, **change)))
                self.render()
        self.plan["schema_version"] = 2
        self.plan_path.write_text(json.dumps(self.plan))
        with self.assertRaisesRegex(ValueError, "plan.json: expected schema_version"):
            self.render()

    def test_cli_leaves_prior_report_intact_on_malformed_input(self):
        self.make_run()
        output = self.plan_path.with_suffix(".html")
        cmd = [sys.executable, report.HERE / "report.py", "render", "--plan", self.plan_path,
               "--records", self.records, "--run-id", "91", "--output", output]
        subprocess.run(cmd, check=True)
        published = output.read_bytes()
        (self.records / "run-0002.json").write_text("{")
        failure = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(failure.returncode, 0)
        self.assertIn("run-0002.json", failure.stderr)
        self.assertEqual(output.read_bytes(), published)


if __name__ == "__main__":
    unittest.main()
