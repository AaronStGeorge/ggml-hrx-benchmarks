# llama.cpp benchmarks on Dogwood

```text
requests.json → plan.json → prepared packages + data → one Dogwood GPU job → one JSON artifact per request
                GitHub CPU   GitHub CPU                 HRX or Vulkan
```

| Component | Input | Output |
| --- | --- | --- |
| [Planner](ci_scripts/plan/plan.py) | Ordered requests, the [model and corpus catalog](catalog.json), upstream release metadata, and available package artifacts | `plan.json`. Rules declare their inputs. A worklist resolves shared packages once and keeps one measurement step per request, in request order. |
| [Plan summary](ci_scripts/plan/workflow_plan.py) | `plan.json` | The Actions job summary, a matrix of missing packages, and the list of result IDs. |
| [Package producers](ci_scripts/execute/prepare/) | HRX commit SHA or pinned upstream Vulkan release | A package archive containing `llama-bench`, `llama-perplexity`, and their libraries, plus a manifest with the source SHA and archive checksum. |
| [Hosted staging](ci_scripts/execute/prepare/workflow_stage.py) | The plan, newly built or cached packages, and any requested corpus | One verified input bundle for Dogwood. The model comes from Dogwood’s shared cache. |
| [Dogwood runner](ci_scripts/execute/dogwood_runner/dogwood.py) | The input bundle, cached model, GPU, and [preloaded runtime image](ci_scripts/execute/dogwood_runner/Dockerfile) | One offline container for the whole plan. The host captures each completed record and tears down the container. |
| [Shared executor](ci_scripts/execute/execute.py) | A plan and runner name | On GitHub it invokes package producers. Inside the Dogwood container it runs benchmark scripts in order and streams their JSON records to the host. |
| [Decode](benchmarks/decode.py) and [perplexity](benchmarks/perplexity.py) | A binary, model file, device, and benchmark arguments. Perplexity also takes a corpus. | Versioned JSON with the inputs, GPU evidence, and either per-repetition tokens/s or perplexity. Both scripts run directly with `--help`. |

## Run it

Save a request list as `requests.json`. A full upstream commit SHA selects HRX.
`vulkan` selects the newest published stable llama.cpp release.

```json
[
  {"benchmark":"decode","target":"vulkan","model":"tinystories","tokens":32,"repetitions":2},
  {"benchmark":"perplexity","target":"d3178706c44cca43ac5f4c37b60715f9aa254938","model":"tinystories","corpus":"wiki-test","context":128,"chunks":2}
]
```

```bash
gh workflow run benchmarks.yml --repo AaronStGeorge/ggml-hrx-benchmarks --ref main -F requests=@requests.json
```

Add `-f plan_only=true` to preview without a GPU. For execution, start Dogwood’s
30-minute runner window when the GPU is available using
`sudo systemctl restart actions.runner.AaronStGeorge-ggml-hrx-benchmarks.dogwood-hrx-benchmarks.service`.

The [workflow](.github/workflows/benchmarks.yml) publishes each completed measurement as
`benchmark-<attempt>-run-NNNN`, numbered from 0001 in request order. Packages can
be reused for seven days. Repeating a measurement always produces a fresh result.
To add a benchmark using existing inputs and binaries, add its script under
`benchmarks/` and register its rule in the planner.
