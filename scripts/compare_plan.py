"""Snapshot trusted GitHub artifacts before Snakemake resolves the comparison graph."""

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from run_dogwood_hrx_smoke import IMAGE, MODEL_SHA256

REPO = "AaronStGeorge/ggml-hrx-benchmarks"
WORKFLOW = ".github/workflows/compare.yml"
ROOT = Path(__file__).resolve().parents[1]


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}"]))


@functools.cache
def trusted(run_id):
    run = api(f"actions/runs/{run_id}")
    return (run["path"] == WORKFLOW and run["head_branch"] == "main"
            and run["event"] == "workflow_dispatch" and run["head_repository"]["full_name"] == REPO)


def lookup(name, only_run=None):
    page = 1
    while True:
        items = api(f"actions/artifacts?name={name}&per_page=100&page={page}")["artifacts"]
        for item in items:
            run_id = item["workflow_run"]["id"]
            if (not item["expired"] and (only_run is None or only_run == run_id)
                    and trusted(run_id)):
                return {"name": name, "run_id": run_id, "id": item["id"]}
        if len(items) < 100:
            return None
        page += 1


def fingerprint(*values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()[:24]


def recipe(*files):
    return [hashlib.sha256((ROOT / file).read_bytes()).hexdigest() for file in files]


def inventory():
    shas = []
    for value in (os.environ["BASE_SHA"], os.environ["CANDIDATE_SHA"]):
        if value != "master" and not re.fullmatch("[0-9a-f]{40}", value):
            raise ValueError("Use master or a full lowercase ggml-org/llama.cpp SHA")
        shas.append(value)
    if "master" in shas:
        head = json.loads(subprocess.check_output(["gh", "api", "repos/ggml-org/llama.cpp/commits/master"]))["sha"]
        shas = [head if value == "master" else value for value in shas]
    model = os.environ["MODEL"]
    if model != "tinystories":
        raise ValueError("Supported model: tinystories")
    run_id = int(os.environ["GITHUB_RUN_ID"])
    only_run = run_id if os.environ["FRESH"].lower() == "true" else None
    build = recipe("scripts/build_llama_hrx.sh", "scripts/package_hrx.py")
    measure = recipe("scripts/pp128.py", "scripts/run_dogwood_hrx_smoke.py", "scripts/execute_compare.py")
    entries = {}
    for sha in dict.fromkeys(shas):
        pkg = "package-" + fingerprint(sha, build, "ubuntu-24.04-x64", IMAGE)
        sample = "pp128-" + fingerprint(pkg, MODEL_SHA256, measure, "dogwood-gfx1151-v1", IMAGE)
        entries[sha] = {"package_name": pkg, "sample_name": sample}
    report = "compare-" + fingerprint([entries[s]["sample_name"] for s in shas], recipe("scripts/compare_runs.py"))
    hit = lookup(report, only_run)
    if not hit:
        for entry in entries.values():
            entry["sample"] = lookup(entry["sample_name"], only_run)
            if not entry["sample"]:
                entry["package"] = lookup(entry["package_name"])
    return {"shas": shas, "model": model, "model_sha256": MODEL_SHA256, "run_id": run_id,
            "entries": entries, "report_name": report, "hit": hit}


def publish(plan):
    builds = plan["builds"]
    steps = plan["steps"]
    downloads = [step for step in steps if step["op"] in ("measure", "reuse")]
    values = {"builds": builds, "downloads": downloads, "report_name": plan["report_name"],
              "hit": bool(plan["hit"]), "gpu": any(s["op"] == "measure" for s in steps)}
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        for key, value in values.items():
            print(f"{key}={value if isinstance(value, str) else json.dumps(value)}", file=out)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
        if plan["hit"]:
            hit = plan["hit"]
            print(f"Cached comparison: https://github.com/{REPO}/actions/runs/{hit['run_id']}/artifacts/{hit['id']}", file=out)
        print("\n```json\n" + json.dumps(plan, indent=2) + "\n```", file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "publish"))
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.command == "inventory":
        args.file.write_text(json.dumps(inventory(), indent=2))
    else:
        publish(json.loads(args.file.read_text()))
