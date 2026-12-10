#!/usr/bin/env python3
"""Build a pinned upstream revision and check its package in Dogwood's CPU-only container.

The package contains one Release benchmark and its runtime libraries. The manifest
connects the source revision and build recipe to the archive consumed by Dogwood.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

from run_dogwood_hrx_smoke import IMAGE


def run(*command, **kwargs):
    return subprocess.run([str(arg) for arg in command], check=True, **kwargs)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_revision(source, expected):
    if not re.fullmatch(r"[0-9a-f]{40}", expected):
        raise ValueError("Specify a full lowercase 40-character llama.cpp commit SHA")
    actual = run("git", "-C", source, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
    if actual != expected:
        raise ValueError(f"Expected source {expected}, got {actual}")


def pack(source, sdk, work, output, revision):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        root = Path(temporary) / "package"
        binaries = root / "bin"
        binaries.mkdir(parents=True)
        shutil.copy2(work / "llama-build/bin/llama-bench", binaries)
        for directory in (work / "llama-build/bin", sdk / "lib"):
            for path in directory.glob("*.so*"):
                # Preserve SONAME symlinks so a versioned library is stored only once.
                shutil.copy2(path, binaries / path.name, follow_symlinks=False)
        openmp = Path(run("cc", "-print-file-name=libgomp.so.1", capture_output=True, text=True).stdout.strip())
        shutil.copy2(openmp, binaries / "libgomp.so.1")
        licenses = root / "licenses"
        licenses.mkdir()
        shutil.copy2(source / "LICENSE", licenses / "llama.cpp.txt")
        shutil.copy2(sdk / "LICENSE", licenses / "hrx.txt")
        shutil.copy2("/usr/share/doc/libgomp1/copyright", licenses / "libgomp.txt")
        for binary in binaries.iterdir():
            if binary.is_symlink():
                continue
            run("strip", "--strip-unneeded", binary)
            dynamic = run("readelf", "-d", binary, capture_output=True, text=True).stdout
            for paths in re.findall(r"\((?:RUNPATH|RPATH)\).*?\[(.*?)\]", dynamic):
                if any(path not in ("$ORIGIN", "$ORIGIN/../lib") for path in paths.split(":")):
                    raise ValueError(f"Nonrelocatable library path in {binary}: {paths}")
        metadata = {
            "repository": "ggml-org/llama.cpp", "source_sha": revision,
            "hrx_version": "v0.2.0", "build_type": "Release", "ggml_native": False,
            "workflow_sha": os.environ.get("GITHUB_SHA"),
            "run_url": f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
                       f"{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}",
        }
        (root / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
        shutil.copy2(work / "llama-build/CMakeCache.txt", root / "CMakeCache.txt")
        archive = output / "llama-hrx.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(root, arcname="package")
    metadata["sha256"] = sha256(archive)
    (output / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return archive


def verify(archive, work):
    # Only the extracted package is visible in the container: a build-tree RPATH
    # or a missing library cannot accidentally be satisfied by the build host.
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        root = Path(temporary)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter="data")
        run("docker", "run", "--rm", "--network", "none", "--read-only",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--mount", f"type=bind,src={root / 'package'},dst=/package,readonly",
            "--entrypoint", "python3", IMAGE, "-c", """
from pathlib import Path
import subprocess
for binary in Path('/package/bin').iterdir():
    result = subprocess.run(['ldd', str(binary)], capture_output=True, text=True, check=True)
    print(result.stdout)
    if 'not found' in result.stdout:
        raise SystemExit(f'Missing dependency for {binary}')
subprocess.run(['/package/bin/llama-bench', '--version'], check=True)
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, sdk, work, output = (path.resolve() for path in (args.source, args.sdk, args.work, args.output))
    check_revision(source, args.sha)
    run("bash", Path(__file__).with_name("build_llama_hrx.sh"), source, sdk, work)
    archive = pack(source, sdk, work, output, args.sha)
    verify(archive, work)


if __name__ == "__main__":
    main()
