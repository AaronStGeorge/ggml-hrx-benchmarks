"""Verify and restore the exact upload selected for a benchmark package.

An artifact name identifies a recipe. Its immutable GitHub ID identifies the
particular upload selected by the plan, even if another run builds the same recipe.
"""

import argparse
import functools
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile


REPO = "AaronStGeorge/ggml-hrx-benchmarks"
UPSTREAM = "ggml-org/llama.cpp"
WORKFLOW = ".github/workflows/benchmarks.yml"
GH_API = ["gh", "api", "--hostname", "github.com"]


def api(path):
    return json.loads(subprocess.check_output([*GH_API, path]))


@functools.lru_cache(maxsize=256)
def trusted_run(run_id):
    run = api(f"repos/{REPO}/actions/runs/{run_id}")
    if (run["event"] != "workflow_dispatch" or run["head_branch"] != "main"
            or (run["head_repository"] or {}).get("full_name") != REPO
            or run["repository"]["full_name"] != REPO):
        return False
    if run["path"] == WORKFLOW:
        return True

    # GitHub records a local workflow call under the caller's run, pinned to its commit.
    head_sha = run["head_sha"]
    return any(
        workflow["path"] == f"{REPO}/{WORKFLOW}@{head_sha}"
        and workflow["sha"] == head_sha
        and workflow.get("ref") == "refs/heads/main"
        for workflow in run.get("referenced_workflows", [])
    )


def usable_artifact(item, key):
    return (item["name"] == key and not item["expired"]
            and re.fullmatch(r"sha256:[0-9a-f]{64}", item.get("digest") or "") is not None)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_package(archive, stage, backend, sha):
    # Only copy the two named streams. Archive member paths and modes never
    # control where or how files are created on the hosted runner.
    members = ["package.tar.gz", "source.json"]
    with zipfile.ZipFile(archive) as zipped:
        if sorted(zipped.namelist()) != members:
            raise ValueError("Expected package.tar.gz and source.json at the artifact root")
        for member in members:
            with zipped.open(member) as src, (stage / member).open("xb") as dest:
                shutil.copyfileobj(src, dest)
    manifest = json.loads((stage / "source.json").read_bytes())
    if (manifest["repository"], manifest["backend"], manifest["source_sha"]) != (UPSTREAM, backend, sha):
        raise ValueError("Package source or backend differs from the plan")
    if manifest["sha256"] != sha256(stage / "package.tar.gz"):
        raise ValueError("Package checksum differs from source.json")


def restore(artifact_id, run_id, key, backend, sha, output):
    path = f"repos/{REPO}/actions/artifacts/{artifact_id}"
    item = api(path)
    if (item["id"] != artifact_id or item["workflow_run"]["id"] != run_id
            or not usable_artifact(item, key) or not trusted_run(run_id)):
        raise ValueError(f"Artifact {artifact_id} is not a trusted live upload of {key} from run {run_id}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        archive = Path(temporary) / "artifact.zip"
        with archive.open("xb") as stream:
            subprocess.run([*GH_API, path + "/zip"], stdout=stream, check=True)
        if item["digest"] != "sha256:" + sha256(archive):
            raise ValueError(f"GitHub artifact {artifact_id} checksum mismatch")
        stage = Path(temporary) / "package"
        stage.mkdir()
        stage_package(archive, stage, backend, sha)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-id", type=int, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--backend", choices=("hrx", "vulkan"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    restore(args.artifact_id, args.run_id, args.key, args.backend, args.sha, args.output)
