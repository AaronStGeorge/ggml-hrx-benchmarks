# Rules materialize a plan on the hosted runner. A cached observation cuts off
# its package dependency, including when the package has already expired.
import json
from pathlib import Path

entries = config["entries"]
shas = config["shas"]

def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")

def read(path):
    return json.loads(Path(path).read_text())

rule comparison:
    input:
        [] if config["hit"] else expand("samples/{sha}.json", sha=list(dict.fromkeys(shas)))
    output:
        "plan.json"
    run:
        fragments = [read(path) for path in input]
        steps = [f["step"] for f in fragments]
        if not config["hit"]:
            steps.append({"op": "compare", "shas": shas,
                          "output": f"compare_{shas[0]}_{shas[1]}_{config['model']}.json"})
        write(output[0], {"version": 1, "model": config["model"], "model_sha256": config["model_sha256"],
                          "report_name": config["report_name"], "hit": config["hit"],
                          "builds": [f["build"] for f in fragments if f.get("build")], "steps": steps})

rule sample:
    input:
        lambda w: [] if entries[w.sha]["sample"] else [f"packages/{w.sha}.json"]
    output:
        "samples/{sha}.json"
    run:
        entry = entries[wildcards.sha]
        package = read(input[0]) if input else {}
        step = {"op": "measure" if input else "reuse", "sha": wildcards.sha,
                "sample_name": entry["sample_name"], "artifact": package.get("artifact") or entry["sample"]}
        write(output[0], {"step": step, "build": package.get("build")})

rule package:
    output:
        "packages/{sha}.json"
    run:
        entry = entries[wildcards.sha]
        artifact = entry["package"]
        build = None
        if not artifact:
            build = {"sha": wildcards.sha, "name": entry["package_name"]}
            artifact = {"name": build["name"], "run_id": config["run_id"]}
        write(output[0], {"artifact": artifact, "build": build})
