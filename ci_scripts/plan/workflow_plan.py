"""Expose the package matrix and request order from the plan to GitHub Actions."""

import json
import os
from pathlib import Path
import sys


def publish(plan):
    prepare = [
        {"key": key, "backend": pkg["backend"]}
        for key, pkg in plan["packages"].items() if pkg["artifact"] is None
    ]
    results = [step["id"] for step in plan["steps"] if step["runner"] == "dogwood"]
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print("prepare=" + json.dumps(prepare), file=out)
        print("results=" + json.dumps(results), file=out)

    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
        print(f"## Benchmark plan\n\n{len(prepare)} packages to prepare, "
              f"{len(plan['packages']) - len(prepare)} to restore, "
              f"{len(results)} ordered measurements.\n", file=out)
        for step in plan["steps"]:
            print(f"- `{step['id']}` on {step['runner']} runs `{step['script']}`", file=out)


if __name__ == "__main__":
    publish(json.loads(Path(sys.argv[1]).read_text()))
