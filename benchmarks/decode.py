#!/usr/bin/env python3
"""Measure generated tokens per second with a local llama-bench and GGUF model."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def identify(path):
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def gpu_evidence(log, device):
    selected = re.search(rf"\busing device {device} \([^\n]+", log)
    if selected and re.search(r"llvmpipe|lavapipe|swiftshader", selected[0], re.I):
        raise ValueError(f"software Vulkan device selected: {selected[0]}")
    offload = re.search(r"\boffloaded [1-9]\d*/[1-9]\d* layers to GPU", log)
    if not selected or not offload:
        raise ValueError(f"missing device selection or layer offload evidence for {device}")
    evidence = [selected[0], offload[0]]
    for kind in ("model", "compute"):
        buffers = re.finditer(rf"\b{device} +{kind} buffer size *= *(\d+(?:\.\d+)?) MiB", log)
        allocation = next((match[0] for match in buffers if float(match[1]) > 0), None)
        if allocation is None:
            raise ValueError(f"missing positive {device} {kind} buffer allocation")
        evidence.append(allocation)
    return evidence


def decode_row(output, device, tokens, repetitions):
    rows = json.loads(output)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("expected one llama-bench JSON row")
    row = rows[0]
    if (row.get("n_prompt"), row.get("n_gen"), row.get("n_depth"), row.get("devices")) != (
        0, tokens, 0, device
    ):
        raise ValueError(f"expected a decode-only row for {tokens} generated tokens on {device}")
    samples = row.get("samples_ts")
    if not isinstance(samples, list) or len(samples) != repetitions:
        raise ValueError(f"expected {repetitions} llama-bench throughput samples")
    for value in [row.get("avg_ts"), *samples]:
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("llama-bench throughput must be finite and positive")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("HRX0", "Vulkan0"))
    parser.add_argument("--tokens", required=True, type=int)
    parser.add_argument("--repetitions", required=True, type=int)
    parser.add_argument("--source-sha", type=str.lower)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.tokens < 1 or args.repetitions < 1:
        parser.error("--tokens and --repetitions must be positive")
    if args.source_sha is not None and not re.fullmatch(r"[0-9a-f]{40}", args.source_sha):
        parser.error("--source-sha must be a full 40-digit hexadecimal commit SHA")

    command = [
        args.binary.absolute(), "--offline", "-m", args.model, "-dev", args.device, "-ngl", "99",
        "-p", "0", "-n", str(args.tokens), "-d", "0", "-r", str(args.repetitions), "-o", "json", "-v",
    ]
    run = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    sys.stderr.write(run.stderr)
    if run.returncode:
        sys.stderr.write(run.stdout)
        run.check_returncode()
    row = decode_row(run.stdout, args.device, args.tokens, args.repetitions)
    record = {
        "schema_version": 1,
        "benchmark": "decode",
        "backend": args.device[:-1].lower(),
        "device": row["devices"],
        "backend_evidence": gpu_evidence(run.stderr, args.device),
        "source_sha": args.source_sha,
        "binary": identify(args.binary),
        "model": identify(args.model),
        "parameters": {"tokens": args.tokens, "repetitions": args.repetitions},
        "unit": "tokens/s",
        "llama_bench": row,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "result.json"
        staged.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(args.output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"decode: {error}")
