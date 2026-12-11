"""Execute the ordered, data-only plan after Actions has staged its inputs."""

import argparse
import json
import logging
import os
from pathlib import Path
import shutil
import signal

from compare_runs import compare
from pp128 import write_record
from run_dogwood_hrx_smoke import MODEL_SHA256, confirm_teardown, interrupt, run_smoke


def execute(root):
    plan = json.loads((root / "plan.json").read_text())
    records = {}
    for index, step in enumerate(plan["steps"]):
        if step["op"] == "compare":
            a, b = step["shas"]
            compare(records[a], records[b], root / step["output"])
            continue

        sha = step["sha"]
        stage = root / f"slot-{index}"
        if step["op"] == "reuse":
            record = stage / "record.json"
        elif step["op"] == "measure":
            source = json.loads((stage / "source.json").read_text())
            if source["source_sha"] != sha or source["repository"] != "ggml-org/llama.cpp":
                raise ValueError("Package provenance differs from plan")
            attempt = root / f"{root.name}-{index}"
            stage.rename(attempt)
            results = root / f"result-{index}"
            results.mkdir()
            try:
                run_smoke(attempt, results)
                record = results / "record.json"
                write_record(results, record, MODEL_SHA256, source,
                             f"{os.environ['GITHUB_RUN_ID']}/{os.environ['GITHUB_RUN_ATTEMPT']}/{index}")
            finally:
                confirm_teardown(attempt)
        else:
            raise ValueError(f"Unknown operation {step['op']}")
        data = json.loads(record.read_text())
        if data["source"]["source_sha"] != sha or data["model_sha256"] != plan["model_sha256"]:
            raise ValueError("Measurement provenance differs from plan")
        records[sha] = record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ["RUNNER_TEMP"]) / f"dogwood-compare-{int(os.environ['GITHUB_RUN_ID'])}-{int(os.environ['GITHUB_RUN_ATTEMPT'])}"
    if args.cleanup:
        if root.exists():
            for attempt in root.glob(f"{root.name}-*"):
                confirm_teardown(attempt)
            shutil.rmtree(root)
    else:
        signal.signal(signal.SIGTERM, interrupt)
        logging.basicConfig(level=logging.INFO)
        execute(root)
