#!/usr/bin/env python3
"""Normalize the pinned upstream Ubuntu x64 Vulkan release for Dogwood."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

from package_hrx import REPOSITORY, TOOLS, full_sha, publish, run, sha256, stage_binaries


def verify_vulkan(binaries, revision):
    # CPU runners provide libvulkan1, libgomp1 and OpenSSL 3. Disable Vulkan
    # driver discovery while checking the release's embedded source identity.
    env = {**os.environ, "VK_DRIVER_FILES": "/dev/null"}
    env.pop("LD_LIBRARY_PATH", None)
    for binary in binaries.iterdir():
        if not binary.is_symlink():
            deps = run("ldd", binary, capture_output=True, text=True, env=env).stdout
            if "not found" in deps:
                raise ValueError(f"Missing dependency for {binary}: {deps}")
    for name in TOOLS:
        version = run(binaries / name, "--version", stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True, env=env).stdout
        # Published tools report an abbreviated commit in the version line.
        version_line = next((line for line in version.splitlines() if line.startswith("version:")), "")
        commits = re.findall(r"\b[0-9a-f]{7,40}\b", version_line)
        if not any(revision.startswith(commit) for commit in commits):
            raise ValueError(f"{name} does not report commit {revision}: {version}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, type=full_sha)
    parser.add_argument("--stable-tag", help="Stable release selecting the binary tag")
    parser.add_argument("--tag", required=True, help="Release tag hosting the binary asset")
    parser.add_argument("--url", required=True)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    asset = f"llama-{args.tag}-bin-ubuntu-vulkan-x64.tar.gz"
    release_url = f"https://github.com/{REPOSITORY}/releases/download/{args.tag}/{asset}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.tag) or args.url != release_url:
        parser.error(f"Expected the Ubuntu Vulkan x64 asset URL for release {args.tag}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.digest):
        parser.error("Expected the published sha256:<hex> release asset digest")

    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        download = work / asset
        run("curl", "--fail", "--location", "--retry", "3", "--output", download, args.url)
        actual = "sha256:" + sha256(download)
        if actual != args.digest:
            raise ValueError(f"Checksum mismatch for {asset}: expected {args.digest}, got {actual}")
        with tarfile.open(download, "r:gz") as tar:
            tar.extractall(work / "upstream", filter="data")
        release = work / "upstream" / f"llama-{args.tag}"
        root = work / "package"
        stage_binaries(root, release)
        licenses = root / "licenses"
        licenses.mkdir()
        shutil.copy2(release / "LICENSE", licenses / "llama.cpp.txt")
        # Recent releases embed the third-party notices in the multi-tool CLI.
        if (release / "llama").is_file():
            with (licenses / "upstream-notices.txt").open("wb") as notices:
                run(release / "llama", "licenses", stdout=notices,
                    env={**os.environ, "VK_DRIVER_FILES": "/dev/null"})
        metadata = {
            "repository": REPOSITORY,
            "source_sha": args.sha,
            "backend": "vulkan",
            "release": {"stable_tag": args.stable_tag or args.tag, "tag": args.tag,
                        "url": args.url, "digest": args.digest},
        }
        publish(root, args.output.resolve(), metadata, lambda binaries: verify_vulkan(binaries, args.sha))


if __name__ == "__main__":
    main()
