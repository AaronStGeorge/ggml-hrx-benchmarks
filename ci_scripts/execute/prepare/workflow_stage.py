"""Assemble an attempt's offline inputs on a hosted runner before Dogwood starts."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from restore_package import REPO, api, restore, sha256


WIKI_URL = ("https://huggingface.co/datasets/ggml-org/ci/resolve/"
            "927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip")
WIKI_MEMBER = "wikitext-2-raw/wiki.test.raw"


def this_run_artifact(key):
    run_id = os.environ["GITHUB_RUN_ID"]
    endpoint = f"repos/{REPO}/actions/runs/{run_id}/artifacts?name={key}"
    response = api(endpoint)
    items = [item for item in response["artifacts"] if not item["expired"] and item["name"] == key]
    if not items:
        return None
    artifact, = items
    return artifact["id"]


def stage_wiki(output, expected):
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "wikitext.zip"
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3",
                        "--output", str(archive), WIKI_URL], check=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as source, source.open(WIKI_MEMBER) as member, output.open("xb") as target:
            shutil.copyfileobj(member, target)
    if sha256(output) != expected:
        raise ValueError("wiki-test checksum differs from plan")


def stage(plan_path):
    plan = json.loads(plan_path.read_text())
    bundle = plan_path.parent
    packages = bundle / "artifacts"
    packages.mkdir()
    for key, pkg in plan["packages"].items():
        if pkg["artifact"] is not None:
            subprocess.run([sys.executable, "ci_scripts/execute/execute.py", "--plan", plan_path,
                            "--runner", "github", "--step", key], check=True)
            shutil.move(Path("artifacts") / key, packages / key)
        else:
            artifact_id = this_run_artifact(key)
            if artifact_id is None:
                raise ValueError(f"Missing prepared package {key} in this run")
            restore(artifact_id, int(os.environ["GITHUB_RUN_ID"]), key, pkg["backend"],
                    pkg["source_sha"], packages / key)
    if "wiki-test" in plan["assets"]:
        stage_wiki(bundle / "data/wiki-test", plan["assets"]["wiki-test"]["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stage").add_argument("plan", type=Path)
    commands.add_parser("check-upload").add_argument("key")
    args = parser.parse_args()
    if args.command == "stage":
        stage(args.plan)
    else:
        # Rerunning a job with its original plan can find its previous immutable upload.
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            print(f"exists={str(this_run_artifact(args.key) is not None).lower()}", file=out)


if __name__ == "__main__":
    main()
