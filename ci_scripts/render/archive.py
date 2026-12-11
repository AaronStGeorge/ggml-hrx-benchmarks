"""Publish one rendered page using the checkout's origin and a private Git index."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile


BRANCH = "refs/heads/gh-pages"


def git(*args, env=None):
    return subprocess.check_output(["git", *args], text=True, env=env).rstrip("\n")


def remote_tip():
    refs = git("ls-remote", "--refs", "origin", BRANCH).split()
    return refs[0] if refs else None


def archive(report, run_id):
    checkout = git("rev-parse", "--show-toplevel")
    blob = git("hash-object", "-w", "--no-filters", "--", report)
    page = f"{run_id}/index.html"
    parent = remote_tip()

    with tempfile.TemporaryDirectory() as tmp:
        index_env = os.environ | {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        while True:
            if parent:
                git("fetch", "--no-tags", "--no-write-fetch-head", "origin", BRANCH)
            git("read-tree", parent or "--empty", env=index_env)
            git("-C", checkout, "update-index", "--add", "--cacheinfo", "100644", blob, page,
                env=index_env)
            tree = git("write-tree", env=index_env)
            if parent and tree == git("rev-parse", f"{parent}^{{tree}}"):
                return

            parents = ["-p", parent] if parent else []
            commit = git("-c", "user.name=github-actions[bot]",
                         "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                         "commit-tree", tree, *parents, "-m", f"Archive benchmark run {run_id}")
            try:
                git("push", "origin", f"{commit}:{BRANCH}")
                return
            except subprocess.CalledProcessError:
                # A competing push can win even during branch creation. Reapply
                # just this page to its tree, preserving every other report.
                latest = remote_tip()
                if latest == parent:
                    raise
                parent = latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+", args.run_id):
        parser.error("--run-id must contain only decimal digits")
    archive(args.report, args.run_id)


if __name__ == "__main__":
    main()
