"""Plan package preparation on GitHub and one fresh Dogwood measurement per request."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from restore_package import GH_API, UPSTREAM, api, lookup_package, sha256
from run_dogwood_hrx_smoke import IMAGE as HRX_VERIFY_IMAGE


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_API = f"repos/{UPSTREAM}"
SHA = re.compile(r"[0-9a-f]{40}")
RECIPE_FILES = {
    "hrx": ("prepare_hrx.py", "build_llama_hrx.sh", "package_hrx.py"),
    "vulkan": ("fetch_vulkan.py", "package_hrx.py"),
}


def requests_from(data, catalog):
    if not isinstance(data, list) or not 1 <= len(data) <= 256:
        raise ValueError("Provide a JSON array of 1 to 256 benchmark requests")
    normalized = []
    for index, item in enumerate(data, 1):
        if not isinstance(item, dict) or item.get("benchmark") not in ("decode", "perplexity"):
            raise ValueError(f"Request {index}: benchmark must be decode or perplexity")
        request = item.copy()
        parameters = ["tokens", "repetitions"]
        inputs = ["model"]
        if request["benchmark"] == "perplexity":
            parameters = ["context", "chunks"]
            inputs.append("corpus")
            request.setdefault("chunks", 1)
        expected = {"benchmark", "target", *inputs, *parameters}
        if expected != request.keys():
            missing = sorted(expected - request.keys())
            extra = sorted(request.keys() - expected)
            raise ValueError(f"Request {index}: missing fields {missing}, unexpected fields {extra}")

        target = request["target"]
        if target != "vulkan":
            if not isinstance(target, str) or not SHA.fullmatch(target.lower()):
                raise ValueError(f"Request {index}: target must be vulkan or a full llama.cpp commit SHA")
            request["target"] = target.lower()
        for kind in inputs:
            alias = request[kind]
            if not isinstance(alias, str) or catalog.get(alias, {}).get("kind") != kind:
                raise ValueError(f"Request {index}: unknown {kind} {alias!r}")
        for name in parameters:
            minimum = 3 if name == "context" else 1
            if type(request[name]) is not int or request[name] < minimum:
                raise ValueError(f"Request {index}: {name} must be an integer >= {minimum}")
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
    inputs = {name: sha256(ROOT / "scripts" / name) for name in RECIPE_FILES[backend]}
    if backend == "hrx":
        inputs["verification_image"] = HRX_VERIFY_IMAGE
    return inputs


def package_key(backend, sha, release, recipe_hashes):
    # The epoch covers hosted build inputs outside the checkout, such as the
    # toolchain supplied by the runner image.
    inputs = [1, "ubuntu-24.04-x64", backend, sha, release, recipe_hashes]
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return f"pkg-{digest}"


def package_step(key, package):
    backend = package["backend"]
    args = ["--sha", package["source_sha"]]
    if package["artifact"] is not None:
        script = "restore_package"
        artifact = package["artifact"]
        args.extend(["--artifact-id", str(artifact["id"]), "--run-id", str(artifact["run_id"]),
                     "--key", key, "--backend", backend])
    elif backend == "hrx":
        script = "prepare_hrx"
    else:
        script = "fetch_vulkan"
        release = package["release"]
        args.extend(["--stable-tag", release["stable_tag"], "--tag", release["tag"],
                     "--url", release["url"], "--digest", release["digest"]])
    output = f"artifacts/{key}"
    return {"id": key, "runner": "github", "script": f"scripts/{script}.py",
            "args": [*args, "--output", output], "output": output}


def measurement(index, request, key, package):
    benchmark = request["benchmark"]
    binary = "llama-bench" if benchmark == "decode" else "llama-perplexity"
    device = "HRX0" if package["backend"] == "hrx" else "Vulkan0"
    args = ["--binary", f"packages/{key}/bin/{binary}", "--model", f"data/{request['model']}",
            "--device", device, "--source-sha", package["source_sha"]]
    if benchmark == "decode":
        args.extend(["--tokens", str(request["tokens"]), "--repetitions", str(request["repetitions"])])
    else:
        args.extend(["--corpus", f"data/{request['corpus']}", "--context", str(request["context"]),
                     "--chunks", str(request["chunks"])])
    step_id = f"run-{index:04d}"
    output = f"results/{step_id}.json"
    return {"id": step_id, "runner": "dogwood", "script": f"benchmarks/{benchmark}.py",
            "args": [*args, "--output", output], "output": output}


def plan(data):
    catalog = json.loads((ROOT / "catalog.json").read_text())
    requests = requests_from(data, catalog)
    targets = {}
    packages = {}
    recipes = {}
    for target in dict.fromkeys(request["target"] for request in requests):
        backend = "vulkan" if target == "vulkan" else "hrx"
        sha, release = resolve_vulkan() if backend == "vulkan" else (target, None)
        if backend not in recipes:
            recipes[backend] = recipe(backend)
        key = package_key(backend, sha, release, recipes[backend])
        targets[target] = key
        packages[key] = {"backend": backend, "source_sha": sha, "artifact": lookup_package(key),
                         "release": release}

    steps = [package_step(key, package) for key, package in packages.items()]
    assets = {}
    for index, request in enumerate(requests, 1):
        for field in ("model", "corpus"):
            if field in request:
                alias = request[field]
                assets[alias] = catalog[alias]
        key = targets[request["target"]]
        steps.append(measurement(index, request, key, packages[key]))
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
