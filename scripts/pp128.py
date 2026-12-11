"""Measure a local HRX llama-bench and model and write a versioned run record."""

import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import tempfile

from run_dogwood_hrx_smoke import pp128_command, validate_measurement


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_record(results, output, model_digest, source, sample_id):
    rows = json.loads((results / "llama-bench.json").read_text())
    record = {"schema_version": 1, "benchmark": "pp128", "sample_id": sample_id,
              "machine": socket.gethostname(), "model_sha256": model_digest,
              "source": source, "llama_bench": rows}
    output.write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        results = Path(temp)
        with (results/"llama-bench.json").open("w") as out, (results/"llama-bench.log").open("w") as log:
            subprocess.run(pp128_command(args.binary.resolve(), args.model), stdout=out, stderr=log, check=True)
        validate_measurement(results)
        write_record(results, args.output, digest(args.model), {"binary_sha256": digest(args.binary)},
                     digest(results/"llama-bench.json"))


if __name__ == "__main__":
    main()
