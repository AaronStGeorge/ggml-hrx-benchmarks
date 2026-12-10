#!/usr/bin/env python3
"""Select an exact successful fork run and stage its HRX package for Dogwood.

Only GitHub-hosted preparation uses GitHub credentials. Dogwood receives the
verified archive and provenance as artifacts of its own workflow run.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
from zipfile import ZipFile


REPOSITORY = "AaronStGeorge/llama.cpp"
WORKFLOW = ".github/workflows/ci-self-hosted-hrx.yml"


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path], text=True))


def select_artifact(run, artifacts, expected_sha):
    if (run["status"] != "completed" or run["conclusion"] != "success"
            or run["head_sha"] != expected_sha or run["path"] != WORKFLOW
            or run["repository"]["full_name"] != REPOSITORY):
        raise ValueError("Expected a successful HRX workflow run at the requested fork SHA")
    name = f"hrx-linux-x64-{expected_sha}-{run['run_attempt']}"
    matches = [artifact for artifact in artifacts if artifact["name"] == name and not artifact["expired"]]
    if len(matches) != 1:
        raise ValueError(f"Expected one unexpired artifact named {name}")
    return matches[0]


def verify_archive(archive, expected_digest, expected_sha):
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_digest:
        raise ValueError("Fork package checksum mismatch")
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.getmember("hrx-package.json")
        if not member.isfile() or member.size > 4096:
            raise ValueError("Invalid fork package manifest")
        with tar.extractfile(member) as stream:
            metadata = json.load(stream)
    if metadata["source_sha"] != expected_sha:
        raise ValueError("Fork package manifest does not match the requested SHA")
    return digest


def fetch(run_id, expected_sha, output):
    run = api(f"repos/{REPOSITORY}/actions/runs/{run_id}")
    artifacts = api(f"repos/{REPOSITORY}/actions/runs/{run_id}/artifacts?per_page=100")["artifacts"]
    artifact = select_artifact(run, artifacts, expected_sha)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "hrx-ci.tar.gz"
    with tempfile.TemporaryDirectory() as temporary:
        download = Path(temporary) / "artifact.zip"
        with download.open("wb") as stream:
            subprocess.run(["gh", "api", f"repos/{REPOSITORY}/actions/artifacts/{artifact['id']}/zip"],
                           stdout=stream, check=True)
        with ZipFile(download) as zip_file:
            # Read only the two named files; ZIP paths never become filesystem paths.
            checksum = zip_file.read("hrx-ci.tar.gz.sha256").decode().split()
            if len(checksum) != 2 or checksum[1] != archive.name or not re.fullmatch(r"[0-9a-f]{64}", checksum[0]):
                raise ValueError("Invalid fork package checksum file")
            with zip_file.open(archive.name) as source, archive.open("wb") as destination:
                while chunk := source.read(1024 * 1024):
                    destination.write(chunk)
    digest = verify_archive(archive, checksum[0], expected_sha)
    provenance = {"repository": REPOSITORY, "run_url": run["html_url"], "run_id": run_id,
                  "source_sha": expected_sha, "artifact_id": artifact["id"], "sha256": digest}
    (output / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.run_id <= 0 or not re.fullmatch(r"[0-9a-f]{40}", args.sha):
        parser.error("Specify a positive workflow run ID and full 40-character source SHA")
    fetch(args.run_id, args.sha, args.output)


if __name__ == "__main__":
    main()
