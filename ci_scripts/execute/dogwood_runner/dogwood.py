#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Stage an offline job and snapshot the executor's completed records on Dogwood.

The job sees a read-only copy of its inputs. Scratch and intermediate results
live on container tmpfs mounts. Only stdout records cross back to the host.
"""

import argparse
from collections import deque
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import selectors
import shutil
import signal
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[3]
RUNNER_NAME = "dogwood-hrx-benchmarks"
CACHE_ROOT = Path("/srv/loom-models/cache")
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
KFD_DEVICE = Path("/dev/kfd")
DRM_DEVICES = Path("/dev/dri")
DRM_SYSFS = Path("/sys/class/drm")
CONTAINER_LABEL = "ggml-staging.dogwood-attempt"
LOOM_CONTAINER_LABEL = "hrx-systems-test.output"
IMAGE = "sha256:525aac78c27f981f315e36f4c81954b129a7df5af959cbcbd897c8f45608a92b"
EXECUTION_SECONDS = 600
CREATE_SECONDS = 30
LATE_CREATE_SECONDS = 20
MAX_RECORD_BYTES = 8 * 1024**2


def gpu_options() -> list[str]:
    render_nodes = list(DRM_DEVICES.glob("renderD*"))
    gpu_nodes = [
        node for node in KFD_NODES.glob("[0-9]*")
        if int((node / "gpu_id").read_text()) > 0
    ]
    if len(render_nodes) != 1 or len(gpu_nodes) != 1:
        raise RuntimeError("Expected exactly one render node and one KFD GPU on Dogwood")

    # Match the KFD GPU to the sole render device before exposing it as HRX0.
    render = render_nodes[0]
    uevent = (DRM_SYSFS / render.name / "device/uevent").read_text()
    properties = dict(
        line.split(maxsplit=1) for line in (gpu_nodes[0] / "properties").read_text().splitlines()
    )
    if (
        "DRIVER=amdgpu" not in uevent.splitlines()
        or properties.get("gfx_target_version") != "110501"
        or render.name != f"renderD{properties.get('drm_render_minor')}"
    ):
        raise RuntimeError(f"Expected {render} to match the gfx1151 AMD KFD GPU")

    devices = (KFD_DEVICE, render)
    options = []
    for device in devices:
        if not device.is_char_device() or not os.access(device, os.R_OK | os.W_OK):
            raise PermissionError(f"Runner needs read/write access to {device}")
        options.extend(["--device", str(device)])
    for gid in sorted({device.stat().st_gid for device in devices}):
        options.extend(["--group-add", str(gid)])
    logging.info("Selected gfx1151 GPU at %s", render)
    return options


def list_container_names(filter_expression: str) -> list[str]:
    return subprocess.check_output([
        "docker", "container", "ls", "--all", "--filter", filter_expression, "--format", "{{.Names}}",
    ], text=True, timeout=10).splitlines()


def attempt_path():
    ids = [os.environ[key] for key in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")]
    if any(not re.fullmatch(r"[0-9]+", value) for value in ids):
        raise ValueError("Expected numeric GitHub run and attempt IDs")
    attempt = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True) / ("dogwood-benchmark-" + "-".join(ids))
    if attempt.is_symlink():
        raise ValueError(f"Symlink at attempt directory: {attempt}")
    return attempt


def input_file(path):
    # Both the artifact download and the mutable asset cache are external
    # inputs. A redirect at any path component must never select a host file.
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected a regular file without symlinks: {path}")
    return path


def package_member(name):
    path = Path(name)
    if path.parts[:1] != ("package",) or ".." in path.parts:
        raise ValueError(f"Archive member outside package: {name}")
    return str(path.relative_to("package"))


def unpack(archive, output):
    size = count = 0

    def in_package(member, destination):
        nonlocal size, count
        size += member.size
        count += 1
        if size > 1024**3 or count > 16384:
            raise ValueError("Package exceeds extraction budget")
        name = package_member(member.name)
        if name == "." and not member.isdir():
            raise ValueError("Package root must be a directory")
        link = package_member(member.linkname) if member.islnk() else member.linkname
        # Strip the archive prefix *before* applying the data filter. A link
        # must stay within this package, including after staging it under its key.
        return tarfile.data_filter(member.replace(name=name, linkname=link), destination)

    output.mkdir()
    with tarfile.open(fileobj=archive, mode="r:gz") as tar:
        tar.extractall(output, filter=in_package)


def stage_package(attempt, packages, key, spec):
    if not re.fullmatch(r"pkg-[0-9a-f]+", key):
        raise ValueError(f"Invalid package key: {key}")
    backend, sha = spec["backend"], spec["source_sha"]
    if backend not in ("hrx", "vulkan") or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Invalid package source for {key}")
    artifact = attempt / "artifacts" / key
    metadata = json.loads(input_file(artifact / "source.json").read_bytes())
    if (metadata["repository"], metadata["source_sha"], metadata["backend"]) != ("ggml-org/llama.cpp", sha, backend):
        raise ValueError(f"Package source or backend mismatch: {key}")
    if backend == "vulkan":
        release = spec["release"]
        if any(metadata["release"][field] != release[field] for field in ("tag", "url", "digest")):
            raise ValueError(f"Vulkan release mismatch: {key}")
    with input_file(artifact / "package.tar.gz").open("rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError(f"Package checksum mismatch: {key}")
        archive.seek(0)
        unpack(archive, packages / key)


def stage_asset(attempt, data, alias, asset, catalog):
    if alias not in catalog or asset != catalog[alias]:
        raise ValueError(f"Asset differs from the trusted catalog: {alias}")
    kind, sha = catalog[alias]["kind"], catalog[alias]["sha256"]
    source = CACHE_ROOT / "loom-assets/blob/sha256" / sha
    staged = attempt / "data" / alias
    if kind == "corpus" and os.path.lexists(staged):
        source = staged
    dest = data / alias
    shutil.copyfile(input_file(source), dest)
    with dest.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Asset checksum mismatch: {alias}")


def stage_job(attempt, job):
    (job / "results").mkdir()
    packages, data = job / "packages", job / "data"
    packages.mkdir()
    data.mkdir()
    shutil.copyfile(input_file(attempt / "plan.json"), job / "plan.json")
    plan = json.loads((job / "plan.json").read_bytes())
    if plan["schema_version"] != 1:
        raise ValueError("Expected benchmark plan v1")
    expected = []
    for step in plan["steps"]:
        if step["runner"] == "dogwood":
            name = step["id"]
            if not re.fullmatch(r"run-[0-9]{4,}", name) or step["output"] != f"results/{name}.json":
                raise ValueError(f"Invalid Dogwood result declaration: {name}")
            expected.append(name)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("Expected distinct Dogwood result IDs")
    for key, spec in plan["packages"].items():
        stage_package(attempt, packages, key, spec)
    catalog = json.loads((ROOT / "catalog.json").read_bytes())
    for alias, asset in plan["assets"].items():
        stage_asset(attempt, data, alias, asset, catalog)
    return deque(expected)


def create_command(attempt, job, devices):
    uid, gid = os.getuid(), os.getgid()
    tmpfs = f"rw,nosuid,nodev,uid={uid},gid={gid},mode=0700"
    executor = "ci_scripts/execute/execute.py"
    return [
        "docker", "container", "create", "--pull=never", "--name", attempt.name,
        "--label", f"{CONTAINER_LABEL}={attempt.name}", "--platform", "linux/amd64",
        "--network", "none", "--read-only", "--user", f"{uid}:{gid}", "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges", "--pids-limit", "1024",
        "--env", "ROCR_VISIBLE_DEVICES=0", "--env", "HOME=/tmp", "--env", "XDG_CACHE_HOME=/tmp/cache",
        "--env", "LOOM_SERVE_DIR=/tmp/loom", "--env", "TMPDIR=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "PYTHONNOUSERSITE=1",
        *devices, "--tmpfs", f"/tmp:{tmpfs},size=1g", "--tmpfs", f"/job/results:{tmpfs},noexec,size=256m",
        "--mount", f"type=bind,src={job},dst=/job,readonly",
        "--mount", f"type=bind,src={ROOT / 'benchmarks'},dst=/app/benchmarks,readonly",
        "--mount", f"type=bind,src={ROOT / executor},dst=/app/{executor},readonly",
        "--workdir", "/job", "--entrypoint", "/usr/local/bin/python3", IMAGE,
        "-I", f"/app/{executor}", "--runner", "dogwood", "--plan", "/job/plan.json",
    ]


def snapshot(line, expected, results):
    message = json.loads(line)
    if not expected or message["step"] != expected[0]:
        raise ValueError("Unexpected result ID or order")
    name = expected[0]
    result = message["result"]
    if not isinstance(result, dict) or "schema_version" not in result:
        raise ValueError(f"Expected a versioned result object for {name}")
    payload = json.dumps(result, allow_nan=False) + "\n"
    # The host created results exclusively, and no container can write here.
    # Publish a complete file even when a later step or the launcher is killed.
    temporary = results / ".incoming"
    with temporary.open("x", encoding="utf-8") as out:
        out.write(payload)
    temporary.replace(results / f"{name}.json")
    expected.popleft()
    logging.info("Captured %s", name)


def capture(process, expected, results, deadline):
    pending = bytearray()
    with selectors.DefaultSelector() as ready:
        ready.register(process.stdout, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not ready.select(remaining):
                raise TimeoutError("Dogwood executor deadline exceeded")
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                break
            parts = chunk.split(b"\n")
            for i, part in enumerate(parts):
                pending.extend(part)
                if len(pending) > MAX_RECORD_BYTES:
                    raise ValueError("Executor record exceeds size limit")
                if i < len(parts) - 1:
                    snapshot(pending, expected, results)
                    pending.clear()
    status = process.wait(timeout=max(0, deadline - time.monotonic()))
    if status:
        raise subprocess.CalledProcessError(status, process.args)
    if pending or expected:
        raise ValueError("Executor exited without completing all declared records")


def teardown(attempt):
    # Cancellation can arrive after a successful measurement, during removal.
    # Defer it until the daemon has confirmed the container is gone.
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    try:
        remove_requested_container(attempt)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def remove_requested_container(attempt):
    marker = attempt / "container-requested"
    if not marker.exists():
        return
    # The daemon can finish an interrupted create after the CLI exits. Only
    # start an acknowledged ID, and allow a pending create to become visible.
    acknowledged_id = input_file(marker).read_text().strip()
    deadline = time.monotonic() + LATE_CREATE_SECONDS
    while attempt.name not in list_container_names(f"name={attempt.name}"):
        if acknowledged_id:
            marker.unlink()
            return
        if time.monotonic() >= deadline:
            # Keep the marker for the workflow's independent --cleanup pass.
            return
        time.sleep(0.25)
    details = subprocess.check_output([
        "docker", "container", "inspect", attempt.name, "--format",
        '{{.Id}} {{index .Config.Labels "' + CONTAINER_LABEL + '"}}',
    ], text=True, timeout=10).split()
    if len(details) != 2 or not re.fullmatch(r"[0-9a-f]{64}", details[0]) or details[1] != attempt.name:
        raise RuntimeError(f"Container lacks ownership label for {attempt.name}")
    if acknowledged_id and details[0] != acknowledged_id:
        raise RuntimeError(f"Container ID changed for {attempt.name}")
    subprocess.run(["docker", "container", "rm", "--force", details[0]], check=True, timeout=15,
                   stdout=sys.stderr)
    if attempt.name in list_container_names(f"name={attempt.name}"):
        raise RuntimeError(f"Dogwood container still present: {attempt.name}")
    marker.unlink()


def launch(attempt, command, expected, results):
    occupied = [name for label in (CONTAINER_LABEL, LOOM_CONTAINER_LABEL)
                for name in list_container_names(f"label={label}")]
    if occupied:
        raise RuntimeError(f"Dogwood already occupied: {', '.join(occupied)}")
    marker = attempt / "container-requested"
    marker.touch(exist_ok=False)
    try:
        cid = subprocess.check_output(command, text=True, timeout=CREATE_SECONDS).strip()
        if not re.fullmatch(r"[0-9a-f]{64}", cid):
            raise RuntimeError("Docker did not confirm container creation")
        marker.write_text(cid)
        logging.info("Starting Dogwood executor in %s", cid)
        process = subprocess.Popen(["docker", "container", "start", "--attach", cid],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
        try:
            capture(process, expected, results, time.monotonic() + EXECUTION_SECONDS)
        finally:
            process.kill()
            process.wait(timeout=5)
            process.stdout.close()
    finally:
        teardown(attempt)


def execute(attempt):
    devices = gpu_options()
    results = attempt / "results"
    results.mkdir(mode=0o700)
    job = attempt / "job"
    job.mkdir(mode=0o700)
    try:
        expected = stage_job(attempt, job)
        launch(attempt, create_command(attempt, job, devices), expected, results)
    finally:
        shutil.rmtree(job)


def interrupt(signum, _frame):
    # Finish bounded teardown even if the runner follows SIGINT with SIGTERM.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt(signal.Signals(signum).name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleanup", action="store_true", help="Confirm teardown and remove uploaded attempt files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Actions interprets workflow commands in stderr, including logs emitted
    # by upstream binaries. Only the launcher knows the token to resume them.
    token = secrets.token_hex(32) if os.environ.get("GITHUB_ACTIONS") == "true" else None
    if token:
        print(f"::stop-commands::{token}", file=sys.stderr, flush=True)
    try:
        if os.environ.get("RUNNER_NAME") != RUNNER_NAME or os.getuid() == 0:
            raise RuntimeError(f"Expected the non-root {RUNNER_NAME} runner")
        attempt = attempt_path()
        if args.cleanup:
            if attempt.exists():
                teardown(attempt)
                shutil.rmtree(attempt)
        else:
            signal.signal(signal.SIGTERM, interrupt)
            signal.signal(signal.SIGINT, interrupt)
            execute(attempt)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, tarfile.TarError,
            subprocess.SubprocessError, KeyboardInterrupt) as exc:
        logging.error("Dogwood benchmark failed: %s", exc)
        return 1
    finally:
        if token:
            print(f"\n::{token}::", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
