#!/usr/bin/env python3
"""Measure perplexity on a local corpus with llama-perplexity and a GGUF model."""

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


def measurement(log, context, chunks):
    final = re.search(r"\bFinal estimate: PPL = (\S+) \+/- (\S+)", log)
    if final is None:
        raise ValueError(f"missing final PPL estimate (the corpus needs at least {2 * context} tokens)")
    ppl, uncertainty = map(float, final.groups())
    if not math.isfinite(ppl) or ppl <= 0 or not math.isfinite(uncertainty) or uncertainty < 0:
        raise ValueError("expected a finite positive final PPL and finite nonnegative uncertainty")

    settings = re.search(
        r"\bcalculating perplexity over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+), n_seq=(\d+)", log
    )
    if settings is None:
        raise ValueError("missing effective perplexity settings")
    evaluated, actual_context, batch, sequences = map(int, settings.groups())
    if not 1 <= evaluated <= chunks or actual_context != context or sequences != 1:
        raise ValueError(f"unexpected perplexity settings: {settings[0]}")

    # The upstream [i] values accumulate all chunks through i.
    samples = re.findall(r"\[(\d+)\]([^,\s]+),", log)
    if len(samples) != evaluated:
        raise ValueError(f"expected {evaluated} cumulative PPL samples, observed {len(samples)}")
    cumulative = []
    for expected, (index, value) in enumerate(samples, 1):
        value = float(value)
        if int(index) != expected or not math.isfinite(value) or value <= 0:
            raise ValueError(f"invalid cumulative PPL sample for chunk {expected}")
        cumulative.append(value)
    return {
        "parameters": {"context": actual_context, "chunks": chunks, "batch_size": batch, "sequences": sequences},
        "chunks_evaluated": evaluated,
        "ppl": ppl,
        "ppl_uncertainty": uncertainty,
        "cumulative_ppl": cumulative,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=("HRX0", "Vulkan0"))
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--context", required=True, type=int, help="context length in tokens")
    parser.add_argument("--chunks", required=True, type=int, help="maximum number of contexts to evaluate")
    parser.add_argument("--source-sha", type=str.lower)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.context < 3 or args.chunks < 1:
        parser.error("--context must allow at least one scored token (>= 3) and --chunks must be positive")
    if args.source_sha is not None and not re.fullmatch(r"[0-9a-f]{40}", args.source_sha):
        parser.error("--source-sha must be a full 40-digit hexadecimal commit SHA")

    # llama-perplexity derives parallel sequence count from batch / context.
    # Keep one context in flight even for a tiny corpus and a one-chunk run.
    batch = str(min(args.context, 512))
    command = [
        args.binary.absolute(), "--offline", "-m", args.model, "-dev", args.device, "-ngl", "99",
        "-f", args.corpus, "-c", str(args.context), "--chunks", str(args.chunks), "-b", batch,
        "-ub", batch, "--no-warmup", "-lv", "4",
    ]
    run = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    sys.stderr.write(run.stderr)
    sys.stderr.write(run.stdout)
    run.check_returncode()
    log = run.stdout + "\n" + run.stderr
    result = measurement(log, args.context, args.chunks)
    record = {
        "schema_version": 1,
        "benchmark": "perplexity",
        "backend": args.device[:-1].lower(),
        "device": args.device,
        "backend_evidence": gpu_evidence(log, args.device),
        "source_sha": args.source_sha,
        "binary": identify(args.binary),
        "model": identify(args.model),
        "corpus": identify(args.corpus),
        "unit": "dimensionless",
        **result,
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
        sys.exit(f"perplexity: {error}")
