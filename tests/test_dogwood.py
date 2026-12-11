"""Exercise the Dogwood host boundary without devices or a Docker daemon."""

from collections import deque
import hashlib
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import call, patch

from ci_scripts.execute.dogwood_runner import dogwood


SHA = "a" * 40
CID = "b" * 64
KEY = "pkg-abcd"


class GpuPolicyTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        nodes, devices, drm = root / "nodes", root / "dri", root / "drm"
        for index in ("0", "1"):
            node = nodes / index
            node.mkdir(parents=True)
            (node / "gpu_id").write_text(index)
        self.properties = nodes / "1/properties"
        self.properties.write_text("gfx_target_version 110501\ndrm_render_minor 128\n")
        devices.mkdir()
        self.render = devices / "renderD128"
        self.render.symlink_to("/dev/null")
        self.kfd = root / "kfd"
        self.kfd.symlink_to("/dev/null")
        self.uevent = drm / "renderD128/device/uevent"
        self.uevent.parent.mkdir(parents=True)
        self.uevent.write_text("DRIVER=amdgpu\n")
        self.enterContext(patch.multiple(dogwood, KFD_NODES=nodes, KFD_DEVICE=self.kfd,
                                         DRM_DEVICES=devices, DRM_SYSFS=drm))

    def test_matching_gfx1151_exposes_only_its_devices_and_groups(self):
        options = dogwood.gpu_options()
        self.assertEqual(options, ["--device", str(self.kfd), "--device", str(self.render),
                                   "--group-add", str(self.render.stat().st_gid)])

    def test_ambiguous_topology_is_refused(self):
        extra = self.render.with_name("renderD129")
        extra.touch()
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            dogwood.gpu_options()
        extra.unlink()
        (dogwood.KFD_NODES / "0/gpu_id").write_text("2")
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            dogwood.gpu_options()

    def test_driver_architecture_and_render_minor_must_match(self):
        for driver, gfx, minor in [("i915", "110501", "128"), ("amdgpu", "120001", "128"),
                                   ("amdgpu", "110501", "129")]:
            with self.subTest(driver=driver, gfx=gfx, minor=minor):
                self.uevent.write_text(f"DRIVER={driver}\n")
                self.properties.write_text(f"gfx_target_version {gfx}\ndrm_render_minor {minor}\n")
                with self.assertRaisesRegex(RuntimeError, "gfx1151"):
                    dogwood.gpu_options()

    def test_devices_must_be_accessible_character_devices(self):
        with patch.object(dogwood.os, "access", return_value=False), self.assertRaises(PermissionError):
            dogwood.gpu_options()
        self.render.unlink()
        self.render.touch()
        with self.assertRaises(PermissionError):
            dogwood.gpu_options()


class DogwoodTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.attempt = self.root / "dogwood-benchmark-11-2"
        self.attempt.mkdir()
        self.result = {"schema_version": 1, "samples": [3.5]}
        self.step = {"id": "run-0001", "runner": "dogwood", "output": "results/run-0001.json"}
        self.spec = {"backend": "hrx", "source_sha": SHA}
        self.plan = {"schema_version": 1, "steps": [self.step], "assets": {}, "packages": {}}

    def stage(self):
        (self.attempt / "plan.json").write_text(json.dumps(self.plan))
        job = self.attempt / "job"
        job.mkdir()
        return dogwood.stage_job(self.attempt, job)

    def package(self, entries):
        directory = self.attempt / "artifacts" / KEY
        directory.mkdir(parents=True)
        archive = directory / "package.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, target in entries:
                member = tarfile.TarInfo(name)
                if target is None:
                    member.size = 4
                    member.mode = 0o755
                else:
                    member.type = tarfile.SYMTYPE
                    member.linkname = target
                tar.addfile(member, io.BytesIO(b"test"))
        self.plan["packages"][KEY] = self.spec
        meta = {"repository": "ggml-org/llama.cpp", **self.spec,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}
        (directory / "source.json").write_text(json.dumps(meta))
        return directory

    def test_stage_verified_package_and_soname(self):
        self.package([("package/bin/llama-bench", None), ("package/bin/lib.so", "lib.so.1"),
                      ("package/bin/lib.so.1", None)])
        self.assertEqual(self.stage(), deque(["run-0001"]))
        binaries = self.attempt / "job/packages" / KEY / "bin"
        self.assertEqual((binaries / "lib.so").read_bytes(), b"test")
        self.assertTrue((binaries / "llama-bench").stat().st_mode & 0o100)

    def test_package_checksum(self):
        directory = self.package([])
        (directory / "package.tar.gz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.stage()

    def test_package_provenance(self):
        self.package([])
        self.spec["source_sha"] = "c" * 40
        with self.assertRaisesRegex(ValueError, "source or backend"):
            self.stage()

    def test_release_digest(self):
        directory = self.package([])
        release = {"tag": "b42", "url": "https://example.test/asset", "digest": "sha256:" + "3" * 64}
        self.spec.update(backend="vulkan", release=release)
        manifest = directory / "source.json"
        metadata = json.loads(manifest.read_text())
        metadata.update(backend="vulkan", release={**release, "digest": "sha256:" + "4" * 64})
        manifest.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "Vulkan release mismatch"):
            self.stage()

    def test_redirected_artifact_directory(self):
        directory = self.package([])
        outside = self.root / "elsewhere"
        directory.rename(outside)
        directory.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "without symlinks"):
            self.stage()

    def test_archive_paths_and_links_are_confined_to_single_package(self):
        for name, link in [("package/../other", None), ("package/bin/lib.so", "../../other")]:
            with self.subTest(name=name):
                archive = io.BytesIO()
                with tarfile.open(fileobj=archive, mode="w:gz") as tar:
                    item = tarfile.TarInfo(name)
                    if link:
                        item.type = tarfile.SYMTYPE
                        item.linkname = link
                    tar.addfile(item)
                archive.seek(0)
                with tempfile.TemporaryDirectory(dir=self.root) as directory:
                    with self.assertRaises((ValueError, tarfile.FilterError)):
                        dogwood.unpack(archive, Path(directory) / "pkg")
                    self.assertFalse((Path(directory) / "other").exists())

    def test_catalog_controls_access_to_cache(self):
        trusted = json.loads((dogwood.ROOT / "catalog.json").read_text())
        for alias, asset in [
            ("other", trusted["tinystories"]),
            ("tinystories", {**trusted["tinystories"], "sha256": "1" * 64}),
            ("tinystories", {**trusted["tinystories"], "kind": "corpus"}),
        ]:
            with self.subTest(alias=alias, asset=asset):
                with self.assertRaisesRegex(ValueError, "trusted catalog"):
                    dogwood.stage_asset(self.attempt, self.root, alias, asset, trusted)

    def test_copy_and_verify_cached_model_and_staged_corpus(self):
        sha = hashlib.sha256(b"fixture").hexdigest()
        catalog = {"model-a": {"kind": "model", "sha256": sha}, "text": {"kind": "corpus", "sha256": sha}}
        cache = self.root / "loom-assets/blob/sha256"
        cache.mkdir(parents=True)
        (cache / sha).write_bytes(b"fixture")
        staged = self.attempt / "data"
        staged.mkdir()
        (staged / "model-a").write_bytes(b"not the cache")
        corpus = staged / "text"
        corpus.write_bytes(b"bad corpus")
        with patch.object(dogwood, "CACHE_ROOT", self.root):
            dogwood.stage_asset(self.attempt, self.root, "model-a", catalog["model-a"], catalog)
            with self.assertRaisesRegex(ValueError, "checksum"):
                dogwood.stage_asset(self.attempt, self.root, "text", catalog["text"], catalog)
            corpus.write_bytes(b"fixture")
            dogwood.stage_asset(self.attempt, self.root, "text", catalog["text"], catalog)
            corpus.unlink()
            corpus.symlink_to(cache / sha)
            with self.assertRaisesRegex(ValueError, "without symlinks"):
                dogwood.stage_asset(self.attempt, self.root, "text", catalog["text"], catalog)
        self.assertEqual((self.root / "model-a").read_bytes(), b"fixture")
        self.assertEqual((self.root / "text").read_bytes(), b"fixture")

    def test_only_declared_result_basename(self):
        self.step["output"] = "../unexpected.json"
        with self.assertRaisesRegex(ValueError, "result declaration"):
            self.stage()

    def test_existing_results_symlink_refused(self):
        (self.attempt / "results").symlink_to(self.root)
        with patch.object(dogwood, "gpu_options", return_value=[]):
            with self.assertRaises(FileExistsError):
                dogwood.execute(self.attempt)
        self.assertFalse((self.attempt / "job").exists())

    def test_unexpected_record_is_never_published(self):
        line = json.dumps({"step": "../outside", "result": self.result})
        with self.assertRaisesRegex(ValueError, "Unexpected result"):
            dogwood.snapshot(line, deque(["run-0001"]), self.attempt)
        self.assertEqual(list(self.attempt.iterdir()), [])

    def test_capture_keeps_earlier_record_on_failure_timeout_or_truncated_stream(self):
        message = json.dumps({"step": "run-0001", "result": self.result})
        for action, error in [("raise SystemExit(9)", subprocess.CalledProcessError),
                              ("time.sleep(5)", TimeoutError),
                              ("print('partial', end='')", ValueError)]:
            with self.subTest(action=action), tempfile.TemporaryDirectory(dir=self.root) as tmp:
                code = f"import time; print({message!r}, flush=True); {action}"
                proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
                try:
                    with self.assertRaises(error):
                        dogwood.capture(proc, deque(["run-0001", "run-0002"]), Path(tmp), time.monotonic() + 0.5)
                finally:
                    proc.kill()
                    proc.wait()
                    proc.stdout.close()
                self.assertEqual(json.loads((Path(tmp) / "run-0001.json").read_text()), self.result)
                self.assertFalse((Path(tmp) / "run-0002.json").exists())

    def test_container_policy_and_single_executor_invocation(self):
        job = self.attempt / "job"
        command = dogwood.create_command(self.attempt, job, ["--device", "/dev/dri/renderD128"])
        executor = "ci_scripts/execute/execute.py"
        self.assertEqual(command[command.index(dogwood.IMAGE) + 1:], [
            "-I", f"/app/{executor}", "--runner", "dogwood", "--plan", "/job/plan.json",
        ])
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertEqual(command[command.index("--cap-drop") + 1], "ALL")
        self.assertIn("--read-only", command)
        self.assertIn("--pull=never", command)
        self.assertIn("no-new-privileges", command)
        self.assertIn("ROCR_VISIBLE_DEVICES=0", command)
        mounts = [command[i + 1] for i, arg in enumerate(command) if arg == "--mount"]
        root = Path(__file__).resolve().parents[1]
        self.assertCountEqual(mounts, [
            f"type=bind,src={job},dst=/job,readonly",
            f"type=bind,src={root / 'benchmarks'},dst=/app/benchmarks,readonly",
            f"type=bind,src={root / executor},dst=/app/{executor},readonly",
        ])
        self.assertFalse(any("docker.sock" in arg for arg in command))

    def test_late_creation_removed_by_owned_immutable_id(self):
        (self.attempt / "container-requested").touch()
        with (patch.object(dogwood, "list_container_names", side_effect=[[], [self.attempt.name], []]),
              patch.object(dogwood.time, "sleep"),
              patch.object(subprocess, "check_output", return_value=f"{CID} {self.attempt.name}"),
              patch.object(subprocess, "run") as remove):
            dogwood.teardown(self.attempt)
        remove.assert_called_once_with(["docker", "container", "rm", "--force", CID], check=True, timeout=15,
                                       stdout=sys.stderr)
        self.assertFalse((self.attempt / "container-requested").exists())

    def test_existing_benchmark_or_loom_container_blocks_create(self):
        queries = [
            call(["docker", "container", "ls", "--all", "--filter", f"label={label}", "--format", "{{.Names}}"],
                 text=True, timeout=10)
            for label in ("ggml-staging.dogwood-attempt", "hrx-systems-test.output")
        ]
        for occupied in [("other-job\n", ""), ("", "other-job\n")]:
            with self.subTest(occupied=occupied), patch.object(subprocess, "check_output", side_effect=occupied) as cli:
                with self.assertRaisesRegex(RuntimeError, "already occupied: other-job"):
                    dogwood.launch(self.attempt, [], deque(), self.attempt)
                self.assertEqual(cli.call_args_list, queries)
                self.assertFalse((self.attempt / "container-requested").exists())

    def test_unowned_container_never_removed(self):
        (self.attempt / "container-requested").write_text(CID)
        with (patch.object(dogwood, "list_container_names", return_value=[self.attempt.name]),
              patch.object(subprocess, "check_output", return_value=f"{CID} someone-else"),
              patch.object(subprocess, "run") as remove):
            with self.assertRaisesRegex(RuntimeError, "ownership"):
                dogwood.teardown(self.attempt)
            remove.assert_not_called()

    def test_replaced_container_never_removed(self):
        (self.attempt / "container-requested").write_text(CID)
        with (patch.object(dogwood, "list_container_names", return_value=[self.attempt.name]),
              patch.object(subprocess, "check_output", return_value=f"{'0' * 64} {self.attempt.name}"),
              patch.object(subprocess, "run") as remove):
            with self.assertRaisesRegex(RuntimeError, "ID changed"):
                dogwood.teardown(self.attempt)
            remove.assert_not_called()

    def test_sigterm_reports_interruption(self):
        with patch.object(signal, "signal"):
            with self.assertRaisesRegex(KeyboardInterrupt, "SIGTERM"):
                dogwood.interrupt(signal.SIGTERM, None)


if __name__ == "__main__":
    unittest.main()
