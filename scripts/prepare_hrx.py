#!/usr/bin/env python3
"""Fetch an exact upstream llama.cpp commit and package both HRX benchmark tools."""

import argparse
import os
from pathlib import Path
import tempfile

from package_hrx import REPOSITORY, build_package, full_sha, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, type=full_sha)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    runner_temp = os.environ.get("RUNNER_TEMP")
    with tempfile.TemporaryDirectory(dir=runner_temp) as temporary:
        work = Path(temporary).resolve()
        sdk = Path(runner_temp).resolve() / "hrx-sdk" if runner_temp else work / "hrx-sdk"
        source = work / "llama.cpp"
        run("git", "init", "--quiet", source)
        run("git", "-C", source, "fetch", "--depth=1", "--no-tags",
            f"https://github.com/{REPOSITORY}.git", args.sha)
        run("git", "-C", source, "checkout", "--quiet", "--detach", "FETCH_HEAD")
        build_package(source, sdk, work, args.output.resolve(), args.sha)


if __name__ == "__main__":
    main()
