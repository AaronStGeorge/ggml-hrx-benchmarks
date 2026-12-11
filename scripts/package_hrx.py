#!/usr/bin/env python3
"""Package CPU-built HRX tools and verify their extracted runtime in the smoke image.

The legacy smoke workflow takes an existing checkout and expects llama-hrx.tar.gz.
prepare_hrx fetches its own checkout and publishes the same payload as package.tar.gz.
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


REPOSITORY = "ggml-org/llama.cpp"
TOOLS = ("llama-bench", "llama-perplexity")
SMOKE_ARCHIVE = "llama-hrx.tar.gz"


def run(*command, **kwargs):
    return subprocess.run([str(arg) for arg in command], check=True, **kwargs)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def full_sha(value):
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("Specify a full lowercase 40-character llama.cpp commit SHA")
    return value


def check_revision(source, expected):
    full_sha(expected)
    actual = run("git", "-C", source, "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
    if actual != expected:
        raise ValueError(f"Expected source {expected}, got {actual}")


def stage_binaries(root, tool_dir, *library_dirs):
    binaries = root / "bin"
    binaries.mkdir(parents=True)
    for name in TOOLS:
        shutil.copy2(tool_dir / name, binaries / name)
    for directory in (tool_dir, *library_dirs):
        for path in directory.glob("*.so*"):
            # Keep all SONAME links and loadable ggml backends next to the tools.
            shutil.copy2(path, binaries / path.name, follow_symlinks=False)
    return binaries


def check_layout(binaries, backend):
    for name in TOOLS:
        path = binaries / name
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"Missing executable {path}")
    if not (binaries / f"libggml-{backend}.so").is_file():
        raise ValueError(f"Missing {backend} backend in {binaries}")
    for path in binaries.iterdir():
        if path.is_symlink():
            if path.readlink().is_absolute() or not path.resolve(strict=True).is_relative_to(binaries):
                raise ValueError(f"Nonrelocatable symlink {path} -> {path.readlink()}")
            continue
        dynamic = run("readelf", "-d", path, capture_output=True, text=True).stdout
        for paths in re.findall(r"\((?:RUNPATH|RPATH)\).*?\[(.*?)\]", dynamic):
            if any(entry not in ("$ORIGIN", "$ORIGIN/../lib") for entry in paths.split(":")):
                raise ValueError(f"Nonrelocatable library path in {path}: {paths}")


def write_manifest(path, metadata):
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def publish(root, output, metadata, verify, archive_name="package.tar.gz"):
    """Only publish after checking the same bytes a downstream job will extract."""
    output.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(root / "source.json", metadata)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)
        artifact = stage / "artifact"
        artifact.mkdir()
        archive = artifact / archive_name
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(root, arcname="package")
        with tarfile.open(archive) as tar:
            tar.extractall(stage, filter="data")
        binaries = stage / "package/bin"
        check_layout(binaries, metadata["backend"])
        verify(binaries)
        write_manifest(artifact / "source.json", {**metadata, "sha256": sha256(archive)})
        if archive_name == SMOKE_ARCHIVE and output.is_dir():
            # The smoke CLI also supports writing into an existing output directory.
            archive.replace(output / archive_name)
            (artifact / "source.json").replace(output / "source.json")
        else:
            artifact.rename(output)


def verify_hrx(binaries):
    # Only the relocated package is visible. No build-tree libraries or GPU
    # devices from the CPU host can satisfy its dependencies.
    run("docker", "run", "--rm", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--mount", f"type=bind,src={binaries},dst=/package/bin,readonly",
        "--entrypoint", "python3", IMAGE, "-c", """
from pathlib import Path
import subprocess
import sys
for binary in Path('/package/bin').iterdir():
    if not binary.is_symlink():
        deps = subprocess.check_output(['ldd', str(binary)], text=True)
        if 'not found' in deps:
            raise SystemExit(f'Missing dependency for {binary}: {deps}')
for name in sys.argv[1:]:
    subprocess.run(['/package/bin/' + name, '--version'], check=True)
""", *TOOLS)


def build_package(source, sdk, work, output, revision, archive_name="package.tar.gz"):
    check_revision(source, revision)
    run("bash", Path(__file__).with_name("build_llama_hrx.sh"), source, sdk, work)
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        root = Path(temporary) / "package"
        binaries = stage_binaries(root, work / "llama-build/bin", sdk / "lib")
        openmp = run("cc", "-print-file-name=libgomp.so.1", capture_output=True, text=True).stdout.strip()
        shutil.copy2(openmp, binaries / "libgomp.so.1")
        for binary in binaries.iterdir():
            if not binary.is_symlink():
                run("strip", "--strip-unneeded", binary)
        licenses = root / "licenses"
        licenses.mkdir()
        shutil.copy2(source / "LICENSE", licenses / "llama.cpp.txt")
        shutil.copy2(sdk / "LICENSE", licenses / "hrx.txt")
        shutil.copy2("/usr/share/doc/libgomp1/copyright", licenses / "libgomp.txt")
        shutil.copy2("/usr/share/common-licenses/GPL-3", licenses)
        for notice in (source / "licenses").glob("LICENSE*"):
            shutil.copy2(notice, licenses)
        for notice in (source / "vendor").glob("*/LICENSE*"):
            shutil.copy2(notice, licenses / f"{notice.parent.name}-{notice.name}")
        shutil.copy2(work / "llama-build/CMakeCache.txt", root / "CMakeCache.txt")
        metadata = {
            "repository": REPOSITORY, "source_sha": revision, "backend": "hrx",
            "hrx_version": "v0.2.0", "build_type": "Release", "ggml_native": False,
            "workflow_sha": os.environ.get("GITHUB_SHA"),
            "run_url": f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
                       f"{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}",
        }
        publish(root, output, metadata, verify_hrx, archive_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, sdk, work, output = (path.resolve() for path in (args.source, args.sdk, args.work, args.output))
    build_package(source, sdk, work, output, args.sha, SMOKE_ARCHIVE)


if __name__ == "__main__":
    main()
