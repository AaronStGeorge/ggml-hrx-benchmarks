"""Exercise planning against release and Actions snapshots without any runner or credentials."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ci_scripts.plan import plan


HRX = "1" * 40
STABLE = "2" * 40
BINARY = "3" * 40
ASSET_DIGEST = "sha256:" + "4" * 64
CATALOG = json.loads((plan.ROOT / "catalog.json").read_text())
DECODE = {"benchmark": "decode", "target": HRX, "model": "tinystories", "tokens": 16, "repetitions": 3}
PPL = {"benchmark": "perplexity", "target": "vulkan", "model": "tinystories", "corpus": "wiki-test",
       "context": 256}


def release_asset(tag):
    name = f"llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz"
    return {"name": name, "state": "uploaded", "digest": ASSET_DIGEST,
            "browser_download_url": f"https://github.com/{plan.UPSTREAM}/releases/download/{tag}/{name}"}


def published(tag, assets):
    return {"tag_name": tag, "assets": assets, "published_at": "2026-12-04T08:21:49Z", "draft": False}


class PlanTests(unittest.TestCase):
    def test_mixed_requests_emit_each_output_once_in_first_request_order(self):
        release = {"tag": "b123", "stable_tag": "v1", "stable_sha": STABLE,
                   "url": release_asset("b123")["browser_download_url"], "digest": ASSET_DIGEST}
        distinct = [DECODE, PPL, dict(DECODE, target="vulkan"), dict(PPL, target=HRX, chunks=4)]
        requests = [DECODE, PPL, DECODE, *distinct[2:], PPL]
        hit = {"id": 56, "run_id": 19}
        with (patch.object(plan, "recipe", return_value={"producer": "hash"}),
              patch.object(plan, "resolve_vulkan", return_value=(BINARY, release)) as resolve,
              patch.object(plan, "lookup_package", side_effect=[hit, None]) as lookup):
            result = plan.plan(requests)
        resolve.assert_called_once_with()
        hrx, vulkan = result["packages"]
        self.assertEqual([call.args[0] for call in lookup.call_args_list], [hrx, vulkan])
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["assets"], CATALOG)
        self.assertEqual(result["packages"][vulkan],
                         {"backend": "vulkan", "source_sha": BINARY, "artifact": None, "release": release})
        steps = result["steps"]
        self.assertEqual([s["runner"] for s in steps], ["github"] * 2 + ["dogwood"] * len(distinct))
        self.assertEqual([s["script"] for s in steps[:2]], [
            "ci_scripts/execute/prepare/restore_package.py", "ci_scripts/execute/prepare/fetch_vulkan.py",
        ])
        self.assertEqual([s["id"] for s in steps[:2]], [hrx, vulkan])
        self.assertIn("56", steps[0]["args"])
        self.assertIn("19", steps[0]["args"])
        self.assertIn(ASSET_DIGEST, steps[1]["args"])
        for index, (request, step) in enumerate(zip(distinct, steps[2:], strict=True), 1):
            output = f"results/run-{index:04}.json"
            self.assertEqual((step["id"], step["output"]), (f"run-{index:04}", output))
            self.assertEqual(step["script"], f"benchmarks/{request['benchmark']}.py")
            args = dict(zip(step["args"][::2], step["args"][1::2], strict=True))
            is_hrx = request["target"] == HRX
            binary = "llama-bench" if request["benchmark"] == "decode" else "llama-perplexity"
            self.assertEqual(args["--binary"], f"packages/{hrx if is_hrx else vulkan}/bin/{binary}")
            self.assertEqual(args["--output"], output)
            self.assertEqual(args["--source-sha"], HRX if is_hrx else BINARY)
            self.assertEqual(args["--device"], "HRX0" if is_hrx else "Vulkan0")
            self.assertEqual(args["--model"], "data/tinystories")
            if request["benchmark"] == "perplexity":
                self.assertEqual((args["--context"], args["--corpus"], args["--chunks"]),
                                 ("256", "data/wiki-test", str(request.get("chunks", 1))))

    def test_normalized_settings_define_outputs_within_each_dispatch(self):
        request = dict(PPL, target="ab" * 20)
        equivalent = dict(reversed(dict(request, chunks=1, target=request["target"].upper()).items()))
        requests = [request, equivalent, dict(request, chunks=2)]
        # The second dispatch can restore the package and still schedules both measurements.
        with patch.object(plan, "lookup_package", side_effect=[None, {"id": 56, "run_id": 19}]):
            cold = plan.plan(requests)
            warm = plan.plan(requests)
        for result in (cold, warm):
            package, first, second = result["steps"]
            self.assertEqual(package["runner"], "github")
            for step, run_id, chunks in ((first, "run-0001", "1"), (second, "run-0002", "2")):
                self.assertEqual((step["runner"], step["output"]), ("dogwood", f"results/{run_id}.json"))
                self.assertEqual(step["args"][step["args"].index("--chunks") + 1], chunks)

    def test_third_benchmark_needs_only_a_registry_entry_to_plan(self):
        prefill = plan.Benchmark(
            binary="llama-bench", assets=("model",), integers=(plan.Integer("prompt_tokens", default=128),),
            flags=("binary", "model", "prompt_tokens"),
        )
        request = {"benchmark": "prefill", "target": HRX, "model": "tinystories"}
        with patch.dict(plan.BENCHMARKS, prefill=prefill), patch.object(plan, "lookup_package", return_value=None):
            result = plan.plan([DECODE, request])
        package, decode, measurement = result["steps"]
        self.assertEqual(decode["script"], "benchmarks/decode.py")
        self.assertEqual(measurement, {
            "id": "run-0002", "runner": "dogwood", "script": "benchmarks/prefill.py",
            "args": ["--binary", f"packages/{package['id']}/bin/llama-bench", "--model", "data/tinystories",
                     "--prompt_tokens", "128", "--output", "results/run-0002.json"],
            "output": "results/run-0002.json",
        })

    def test_requests_reject_invalid_data_before_any_github_query(self):
        invalid = ([], {}, [DECODE] * 257, [None], [dict(DECODE, target="master")],
                   [dict(DECODE, benchmark="unknown")], [dict(DECODE, model="wiki-test")],
                   [dict(DECODE, mount="/")], [dict(DECODE, tokens=True)], [dict(DECODE, repetitions=2.5)],
                   [dict(PPL, corpus="../wiki-test")], [dict(PPL, chunks=0)], [dict(PPL, context=2)],
                   [{k: v for k, v in DECODE.items() if k != "tokens"}])
        with patch.object(plan, "lookup_package") as lookup, patch.object(plan, "resolve_vulkan") as resolve:
            for data in invalid:
                with self.subTest(request=str(data)[:150]), self.assertRaises(ValueError):
                    plan.plan(data)
            lookup.assert_not_called()
            resolve.assert_not_called()
        self.assertEqual(len(plan.requests_from([DECODE] * 256, CATALOG)), 256)

    def test_recipe_changes_key_and_cold_hrx_needs_only_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepare = root / "ci_scripts/execute/prepare"
            prepare.mkdir(parents=True)
            (root / "catalog.json").write_text(json.dumps(CATALOG))
            for name in plan.RECIPE_FILES["hrx"]:
                (prepare / name).write_text(name)
            with patch.object(plan, "ROOT", root), patch.object(plan, "lookup_package", return_value=None):
                first = plan.plan([DECODE])
                (prepare / "build_llama_hrx.sh").write_text("new build")
                second = plan.plan([DECODE])
        key, = first["packages"]
        self.assertNotIn(key, second["packages"])
        self.assertEqual(first["assets"], {"tinystories": CATALOG["tinystories"]})
        step = first["steps"][0]
        self.assertEqual((step["script"], step["args"]),
                         ("ci_scripts/execute/prepare/prepare_hrx.py", ["--sha", HRX, "--output", f"artifacts/{key}"]))

    def test_only_exact_unexpired_trusted_upload_on_later_page(self):
        key = "pkg-" + "a" * 64
        item = {"name": key, "id": 23, "workflow_run": {"id": 31}, "expired": False, "digest": ASSET_DIGEST}
        ignored = [dict(item, expired=True), dict(item, name="run-0001"), dict(item, digest=None),
                   dict(item, workflow_run=None), dict(item, workflow_run={"id": 51})]
        endpoint = f"repos/{plan.REPO}/actions/artifacts?name={key}&per_page=100&page="
        pages = {endpoint + "1": {"artifacts": ignored * 20}, endpoint + "2": {"artifacts": [item]}}
        with (patch.object(plan, "api", side_effect=pages.__getitem__),
              patch.object(plan, "trusted_run", side_effect=lambda run_id: run_id == 31)):
            self.assertEqual(plan.lookup_package(key), {"id": 23, "run_id": 31})
            pages[endpoint + "2"] = {"artifacts": []}
            self.assertIsNone(plan.lookup_package(key))

    def test_release_pointer_and_annotated_tag_resolve_to_actual_binary_commit(self):
        pointer = b"b123\n"
        marker = {"id": 59, "name": "nightly-tag.txt", "digest": "sha256:" + hashlib.sha256(pointer).hexdigest()}
        annotated = "5" * 40
        prefix = plan.UPSTREAM_API
        api = {
            f"{prefix}/releases/latest": published("v1", [marker]),
            f"{prefix}/git/ref/tags/v1": {"object": {"type": "tag", "sha": annotated}},
            f"{prefix}/git/tags/{annotated}": {"object": {"type": "commit", "sha": STABLE}},
            f"{prefix}/releases/tags/b123": published("b123", [release_asset("b123")]),
            f"{prefix}/git/ref/tags/b123": {"object": {"type": "commit", "sha": BINARY}},
        }
        with (patch.object(plan, "api", side_effect=api.__getitem__),
              patch.object(plan.subprocess, "check_output", return_value=pointer) as download):
            sha, release = plan.resolve_vulkan()
            self.assertEqual((sha, release["tag"], release["stable_tag"], release["stable_sha"]),
                             (BINARY, "b123", "v1", STABLE))
            self.assertEqual(release["digest"], ASSET_DIGEST)
            self.assertTrue(download.call_args.args[0][-1].endswith("/releases/assets/59"))
            download.return_value = b"b456\n"
            with self.assertRaisesRegex(ValueError, "checksum"):
                plan.resolve_vulkan()

    def test_direct_stable_asset_requires_exact_platform_url_and_digest(self):
        asset = release_asset("v1")
        response = published("v1", [asset])
        with patch.object(plan, "api", return_value=response), patch.object(plan, "tag_commit", return_value=STABLE):
            self.assertEqual(plan.resolve_vulkan()[1]["tag"], "v1")
            for field, value in (("name", "llama-v1-bin-ubuntu-vulkan-arm64.tar.gz"),
                                 ("digest", None), ("browser_download_url", "https://example.org/binary")):
                with self.subTest(field=field), patch.dict(asset, {field: value}), self.assertRaises(ValueError):
                    plan.resolve_vulkan()


if __name__ == "__main__":
    unittest.main()
