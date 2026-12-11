"""Request the backend comparison and render its completed Dogwood measurements offline."""

import argparse
from html import escape
import json
import math
from pathlib import Path
import re
from string import Template
import sys
import tempfile
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = "AaronStGeorge/ggml-hrx-benchmarks"
UPSTREAM = "ggml-org/llama.cpp"
SHA = re.compile(r"[0-9a-f]{40}")
SETTINGS = {
    "decode": {"tokens": 32, "repetitions": 2},
    "perplexity": {"corpus": "wiki-test", "context": 128, "chunks": 2},
}


def report_requests(catalog, hrx_sha):
    if not SHA.fullmatch(hrx_sha.lower()):
        raise ValueError("HRX target must be a full llama.cpp commit SHA")
    return [
        {"model": model, "target": target, "benchmark": benchmark, **settings}
        for model, asset in catalog.items() if asset["kind"] == "model"
        for target in (hrx_sha.lower(), "vulkan")
        for benchmark, settings in SETTINGS.items()
    ]


def read_versioned(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or data["schema_version"] != 1):
        raise ValueError(f"{path}: expected schema_version 1")
    return data


def metric(record, benchmark):
    settings = SETTINGS[benchmark]
    if benchmark == "decode":
        if record["unit"] != "tokens/s" or record["parameters"] != settings:
            raise ValueError("Decode settings or unit differ from the report")
        value = record["llama_bench"]["avg_ts"]
    else:
        if (record["unit"] != "dimensionless" or record["corpus"]["path"] != f"data/{settings['corpus']}"
                or record["parameters"]["context"] != settings["context"]
                or record["parameters"]["chunks"] != settings["chunks"]
                or record["chunks_evaluated"] != settings["chunks"]):
            raise ValueError("Perplexity workload or unit differs from the report")
        value = record["ppl"]
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected a finite positive {benchmark} measurement")
    return value


def measurements(plan, directory, packages):
    models = {name: {} for name, asset in plan["assets"].items() if asset["kind"] == "model"}
    files = {path.stem: path for path in directory.glob("*.json")}
    for step in plan["steps"]:
        if step["runner"] != "dogwood":
            continue
        run = step["id"]
        if not re.fullmatch(r"run-[0-9]{4}", run) or run not in files:
            raise ValueError(f"Missing record or invalid measurement ID: {run}")
        record = read_versioned(files.pop(run))
        try:
            args = dict(zip(step["args"][::2], step["args"][1::2], strict=True))
            model = args["--model"].removeprefix("data/")
            backend = {"HRX0": "hrx", "Vulkan0": "vulkan"}[args["--device"]]
            name = {"benchmarks/decode.py": "decode", "benchmarks/perplexity.py": "perplexity"}[step["script"]]
            if (record["model"]["path"] != args["--model"] or record["backend"] != backend
                    or record["benchmark"] != name or record["source_sha"] != args["--source-sha"]
                    or record["source_sha"] != packages[backend]["source_sha"]):
                raise ValueError("Record identity differs from the planned measurement")
            cells = models[model]
            if (backend, name) in cells:
                raise ValueError(f"Duplicate {backend} {name} measurement for {model}")
            cells[backend, name] = metric(record, name)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{run}: {error}") from error
    if files:
        raise ValueError(f"Unplanned record files: {sorted(files)}")
    if not models or any(len(cells) != 4 for cells in models.values()):
        raise ValueError("Expected HRX and Vulkan decode and perplexity for each planned model")
    return models


def release_link(tag):
    return f'<a href="https://github.com/{UPSTREAM}/releases/tag/{quote(tag, safe="")}">{escape(tag)}</a>'


def render(plan_path, records, run_id):
    if run_id < 1:
        raise ValueError("Run ID must be positive")
    plan = read_versioned(plan_path)
    packages = {pkg["backend"]: pkg for pkg in plan["packages"].values()}
    if len(plan["packages"]) != 2 or packages.keys() != {"hrx", "vulkan"}:
        raise ValueError("Expected one HRX package and one Vulkan package")
    models = measurements(plan, records, packages)
    template = Template((HERE / "model.html").read_text(encoding="utf-8"))
    hrx = packages["hrx"]["source_sha"]
    vulkan = packages["vulkan"]["source_sha"]
    if not SHA.fullmatch(hrx) or not SHA.fullmatch(vulkan):
        raise ValueError("Expected full source commit SHAs")
    release = packages["vulkan"]["release"]
    tags = release_link(release["stable_tag"])
    if release["tag"] != release["stable_tag"]:
        tags += " · binary " + release_link(release["tag"])

    cards = []
    for model, cells in models.items():
        hrx_rate, vulkan_rate = cells["hrx", "decode"], cells["vulkan", "decode"]
        maximum = max(hrx_rate, vulkan_rate)
        cards.append(template.substitute(
            model=escape(model), hrx=hrx, vulkan=vulkan, upstream=UPSTREAM, tags=tags,
            **SETTINGS["decode"], **SETTINGS["perplexity"],
            hrx_rate=f"{hrx_rate:,.2f}", vulkan_rate=f"{vulkan_rate:,.2f}",
            hrx_width=f"{hrx_rate / maximum:.2%}", vulkan_width=f"{vulkan_rate / maximum:.2%}",
            hrx_ppl=f"{cells['hrx', 'perplexity']:,.4f}",
            vulkan_ppl=f"{cells['vulkan', 'perplexity']:,.4f}",
        ))
    page = Template((HERE / "report.html").read_text(encoding="utf-8"))
    return page.substitute(cards="\n".join(cards), repository=REPO, run_id=run_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    request = commands.add_parser("request", help="Generate a report request for all catalog models")
    request.add_argument("--hrx-sha", required=True)
    report = commands.add_parser("render", help="Render a complete plan and its flat measurement files")
    report.add_argument("--plan", required=True, type=Path)
    report.add_argument("--records", required=True, type=Path)
    report.add_argument("--run-id", required=True, type=int)
    for command in (request, report):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "request":
        catalog = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))
        output = json.dumps(report_requests(catalog, args.hrx_sha), indent=2) + "\n"
    else:
        output = render(args.plan, args.records, args.run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "output"
        staged.write_text(output, encoding="utf-8")
        staged.replace(args.output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        sys.exit(f"report: {error}")
