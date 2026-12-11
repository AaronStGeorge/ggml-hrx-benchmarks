"""Plan package preparation on GitHub and one Dogwood measurement per distinct request."""

import argparse
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from graphlib import TopologicalSorter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlencode

from ci_scripts.execute.prepare.restore_package import (
    GH_API, REPO, UPSTREAM, api, sha256, trusted_run, usable_artifact,
)


ROOT = Path(__file__).resolve().parents[2]
PREPARE_DIR = "ci_scripts/execute/prepare"
UPSTREAM_API = f"repos/{UPSTREAM}"
SHA = re.compile(r"[0-9a-f]{40}")
RECIPE_FILES = {
    "hrx": ("prepare_hrx.py", "build_llama_hrx.sh", "package_hrx.py"),
    "vulkan": ("fetch_vulkan.py", "package_hrx.py"),
}


Goal = tuple[str, str]


@dataclass
class Rule:
    output: Goal
    inputs: tuple[Goal, ...]
    emit: Callable


@dataclass
class Integer:
    name: str
    minimum: int = 1
    default: int | None = None


@dataclass
class Benchmark:
    binary: str
    assets: tuple[str, ...]
    integers: tuple[Integer, ...]
    flags: tuple[str, ...]

    def validate(self, request, catalog, index):
        expected = {"benchmark", "target", *self.assets}
        for param in self.integers:
            expected.add(param.name)
            if param.default is not None:
                request.setdefault(param.name, param.default)
        if expected != request.keys():
            missing = sorted(expected - request.keys())
            extra = sorted(request.keys() - expected)
            raise ValueError(f"Request {index}: missing fields {missing}, unexpected fields {extra}")
        for kind in self.assets:
            alias = request[kind]
            if not isinstance(alias, str) or catalog.get(alias, {}).get("kind") != kind:
                raise ValueError(f"Request {index}: unknown {kind} {alias!r}")
        for param in self.integers:
            value = request[param.name]
            if type(value) is not int or value < param.minimum:
                raise ValueError(f"Request {index}: {param.name} must be an integer >= {param.minimum}")

    def rule(self, run_id, request):
        assets = [("asset", request[kind]) for kind in self.assets]

        def emit(prepared, *asset_paths):
            package, step = prepared
            values = {
                **request,
                "binary": f"packages/{step['id']}/bin/{self.binary}",
                "device": "HRX0" if package["backend"] == "hrx" else "Vulkan0",
                "source-sha": package["source_sha"],
            }
            values.update(zip(self.assets, asset_paths, strict=True))
            args = []
            for flag in self.flags:
                args.extend([f"--{flag}", str(values[flag])])
            output = f"results/{run_id}.json"
            return {"id": run_id, "runner": "dogwood", "script": f"benchmarks/{request['benchmark']}.py",
                    "args": [*args, "--output", output], "output": output}

        output = ("result", json.dumps(request, sort_keys=True))
        return Rule(output, (("package", request["target"]), *assets), emit)


BENCHMARKS = {
    "decode": Benchmark(
        binary="llama-bench", assets=("model",),
        integers=(Integer("tokens"), Integer("repetitions")),
        flags=("binary", "model", "device", "source-sha", "tokens", "repetitions"),
    ),
    "perplexity": Benchmark(
        binary="llama-perplexity", assets=("model", "corpus"),
        integers=(Integer("context", minimum=3), Integer("chunks", default=1)),
        flags=("binary", "model", "device", "source-sha", "corpus", "context", "chunks"),
    ),
}


def requests_from(data, catalog):
    if not isinstance(data, list) or not 1 <= len(data) <= 256:
        raise ValueError("Provide a JSON array of 1 to 256 benchmark requests")
    normalized = []
    for index, item in enumerate(data, 1):
        name = item.get("benchmark") if isinstance(item, dict) else None
        if not isinstance(name, str) or name not in BENCHMARKS:
            raise ValueError(f"Request {index}: benchmark must be {' or '.join(BENCHMARKS)}")
        request = item.copy()
        BENCHMARKS[name].validate(request, catalog, index)
        target = request["target"]
        if target != "vulkan":
            if not isinstance(target, str) or not SHA.fullmatch(target.lower()):
                raise ValueError(f"Request {index}: target must be vulkan or a full llama.cpp commit SHA")
            request["target"] = target.lower()
        normalized.append(request)
    return normalized


def tag_name(release):
    tag = release["tag_name"]
    if (release["draft"] or not release["published_at"]
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", tag)):
        raise ValueError(f"Invalid published release tag {tag!r}")
    return tag


def tag_commit(tag):
    obj = api(f"{UPSTREAM_API}/git/ref/tags/{tag}")["object"]
    while obj["type"] == "tag" and SHA.fullmatch(obj["sha"]):
        obj = api(f"{UPSTREAM_API}/git/tags/{obj['sha']}")["object"]
    if obj["type"] != "commit" or not SHA.fullmatch(obj["sha"]):
        raise ValueError(f"Tag {tag!r} does not resolve to a commit")
    return obj["sha"]


def resolve_vulkan():
    stable = api(f"{UPSTREAM_API}/releases/latest")
    stable_tag = tag_name(stable)
    stable_sha = tag_commit(stable_tag)
    binary = stable
    binary_sha = stable_sha

    # Upstream stable releases can delegate their binaries to a nightly tag.
    # Follow that published mapping, including when newer nightlies exist.
    pointer = next((asset for asset in stable["assets"] if asset["name"] == "nightly-tag.txt"), None)
    if pointer is not None:
        body = subprocess.check_output([
            *GH_API, "-H", "Accept: application/octet-stream",
            f"{UPSTREAM_API}/releases/assets/{pointer['id']}",
        ])
        if pointer["digest"] != "sha256:" + hashlib.sha256(body).hexdigest():
            raise ValueError("Stable release pointer checksum mismatch")
        tag = body.decode("ascii").strip()
        if not re.fullmatch(r"b[0-9]+", tag):
            raise ValueError("Invalid binary tag in nightly-tag.txt")
        binary = api(f"{UPSTREAM_API}/releases/tags/{tag}")
        if tag_name(binary) != tag:
            raise ValueError("Resolved binary release differs from nightly-tag.txt")
        binary_sha = tag_commit(tag)

    tag = binary["tag_name"]
    name = f"llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz"
    asset = next((a for a in binary["assets"] if a["name"] == name and a["state"] == "uploaded"), None)
    if asset is None:
        raise ValueError(f"Release {tag} has no published {name}")
    url = f"https://github.com/{UPSTREAM}/releases/download/{tag}/{name}"
    if asset["browser_download_url"] != url or not re.fullmatch(r"sha256:[0-9a-f]{64}", asset["digest"] or ""):
        raise ValueError(f"Missing or invalid download URL or SHA-256 for {name}")
    return binary_sha, {"tag": tag, "stable_tag": stable_tag, "stable_sha": stable_sha,
                        "url": url, "digest": asset["digest"]}


def recipe(backend):
    return {name: sha256(ROOT / PREPARE_DIR / name) for name in RECIPE_FILES[backend]}


def package_key(backend, sha, release, recipe_hashes):
    # The epoch covers hosted build inputs outside the checkout, such as the
    # toolchain supplied by the runner image.
    inputs = [1, "ubuntu-24.04-x64", backend, sha, release, recipe_hashes]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return f"pkg-{digest}"


def lookup_package(key):
    page = 1
    while True:
        query = urlencode({"name": key, "per_page": 100, "page": page})
        items = api(f"repos/{REPO}/actions/artifacts?{query}")["artifacts"]
        for item in items:
            run_id = (item.get("workflow_run") or {}).get("id")
            if run_id and usable_artifact(item, key) and trusted_run(run_id):
                return {"id": item["id"], "run_id": run_id}
        if len(items) < 100:
            return None
        page += 1


def package_step(backend, sha, release, hashes, script, args):
    key = package_key(backend, sha, release, hashes)
    artifact = lookup_package(key)
    package = {"backend": backend, "source_sha": sha, "artifact": artifact, "release": release}
    if artifact is not None:
        script = "restore_package"
        args = ["--artifact-id", str(artifact["id"]), "--run-id", str(artifact["run_id"]),
                "--key", key, "--backend", backend]
    output = f"artifacts/{key}"
    step = {"id": key, "runner": "github", "script": f"{PREPARE_DIR}/{script}.py",
            "args": ["--sha", sha, *args, "--output", output], "output": output}
    return package, step


def hrx_rule(target, hashes):
    return Rule(("package", target), (),
                lambda: package_step("hrx", target, None, hashes, "prepare_hrx", []))


def vulkan_rule(target, hashes):
    def emit():
        sha, release = resolve_vulkan()
        args = ["--stable-tag", release["stable_tag"], "--tag", release["tag"],
                "--url", release["url"], "--digest", release["digest"]]
        return package_step("vulkan", sha, release, hashes, "fetch_vulkan", args)

    return Rule(("package", target), (), emit)


PACKAGE_RULES = {"hrx": hrx_rule, "vulkan": vulkan_rule}


def plan(data):
    catalog = json.loads((ROOT / "catalog.json").read_text())
    requests = requests_from(data, catalog)
    rules = {}
    for request in requests:
        run_id = f"run-{len(rules) + 1:04d}"
        rule = BENCHMARKS[request["benchmark"]].rule(run_id, request)
        rules.setdefault(rule.output, rule)

    results = list(rules)
    pending = deque(results)
    seen = set(results)
    recipe_for = cache(recipe)
    assets = {}
    resolved = {}
    while pending:
        goal = pending.popleft()
        kind, name = goal
        if kind == "asset":
            assets[name] = catalog[name]
            resolved[goal] = f"data/{name}"
            continue
        if kind == "package":
            backend = "vulkan" if name == "vulkan" else "hrx"
            rules[goal] = PACKAGE_RULES[backend](name, recipe_for(backend))
        for dependency in rules[goal].inputs:
            if dependency not in seen:
                seen.add(dependency)
                pending.append(dependency)

    packages = {}
    steps = []
    graph = {goal: rule.inputs for goal, rule in rules.items()}
    for goal in TopologicalSorter(graph).static_order():
        if goal in resolved:
            continue
        rule = rules[goal]
        resolved[goal] = rule.emit(*(resolved[dep] for dep in rule.inputs))
        if goal[0] == "package":
            package, step = resolved[goal]
            packages[step["id"]] = package
            steps.append(step)
    # Independent results may become ready in a different order from the requests.
    steps.extend(resolved[goal] for goal in results)
    return {"schema_version": 1, "assets": assets, "packages": packages, "steps": steps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = plan(json.loads(args.requests_file.read_text()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"plan: {error}")
