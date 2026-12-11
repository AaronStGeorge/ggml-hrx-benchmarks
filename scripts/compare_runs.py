"""Combine two pp128 run records in the requested order."""

import argparse
import json
from pathlib import Path


def compare(baseline, candidate, output):
    a, b = (json.loads(path.read_text()) for path in (baseline, candidate))
    for field in ("schema_version", "model_sha256", "benchmark"):
        if a[field] != b[field]:
            raise ValueError(f"Incompatible {field}")
    output.write_text(json.dumps({"schema_version": 1, "baseline": a, "candidate": b}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "candidate", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.candidate, args.output)
