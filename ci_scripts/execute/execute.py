#!/usr/bin/env python3
"""Run the selected part of a benchmark plan, in order, in the current environment.

On Dogwood this process lives inside the benchmark container. Its stdout carries
one JSON record per completed step to the trusted host wrapper. Child process
output goes to stderr so a tool's progress messages cannot become result records.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIRS = {"github": Path("ci_scripts/execute/prepare"), "dogwood": Path("benchmarks")}


def script_path(name, runner):
    directory = SCRIPT_DIRS[runner]
    path = Path(name)
    if path.parent != directory or path.suffix != ".py":
        raise ValueError(f"Expected a checked-in Python script under {directory}/: {name}")
    script = (ROOT / path).resolve(strict=True)
    if script.parent != ROOT / directory:
        raise ValueError(f"Script resolves outside {directory}/: {name}")
    if not script.is_file() or script.suffix != ".py":
        raise ValueError(f"Expected a Python file: {name}")
    return script


def execute(plan, runner, step_id=None):
    if plan["schema_version"] != 1:
        raise ValueError(f"Unsupported plan schema {plan['schema_version']}")
    steps = [step for step in plan["steps"] if step["runner"] == runner]
    if step_id is not None:
        steps = [step for step in steps if step["id"] == step_id]
        if len(steps) != 1:
            raise ValueError(f"Expected one {runner} step with id {step_id}")
    for step in steps:
        script = script_path(step["script"], runner)
        output = Path(step["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        print(f"Running {step['id']} ({script.name})", file=sys.stderr, flush=True)
        command = [sys.executable, str(script), *step["args"]]
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=sys.stderr)
        if runner == "dogwood":
            record = json.loads(output.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or "schema_version" not in record:
                raise ValueError(f"{script.name} did not return a versioned JSON object")
            print(json.dumps({"step": step["id"], "result": record}, allow_nan=False), flush=True)
        elif not output.is_dir():
            raise ValueError(f"{script.name} did not produce package directory {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--runner", required=True, choices=SCRIPT_DIRS)
    parser.add_argument("--step", help="Execute one selected step, e.g. one package in the hosted matrix")
    args = parser.parse_args()
    execute(json.loads(args.plan.read_text()), args.runner, args.step)


if __name__ == "__main__":
    main()
