# llama.cpp benchmarks on Dogwood

The [benchmark workflow](.github/workflows/benchmarks.yml) takes a JSON request list
and produces a plan and measurement artifacts. It can run directly or be called by
another workflow. The [page workflow](.github/workflows/create-visualization.yml)
generates that request list, calls the benchmark workflow, and renders the returned
artifacts into HTML.

| Phase | Reads | Produces |
| --- | --- | --- |
| **Planning** · GitHub CPU | An ordered request list, the [model and corpus catalog](catalog.json), and available packages | [The planner](ci_scripts/plan/plan.py) writes `plan.json`. Requests with the same benchmark, target, data, and settings share one measurement step. Each package is prepared once. |
| **Preparation** · GitHub CPU | Plan steps to build an HRX commit, download a Vulkan release, or restore a cached package | [Package producers](ci_scripts/execute/prepare/) supply the binaries, libraries, and source manifest. [Staging](ci_scripts/execute/prepare/workflow_stage.py) bundles the packages, requested corpus, and plan for Dogwood. The model is already in Dogwood’s shared cache. |
| **Benchmarking** · Dogwood GPU | The same plan, prepared packages, and verified data files | The [Dogwood runner](ci_scripts/execute/dogwood_runner/dogwood.py) starts one offline container for the run. The [executor](ci_scripts/execute/execute.py) runs each measurement in order of first request and writes one versioned JSON result for it. |
| **HRX backend report** · GitHub CPU | A full HRX commit SHA selects the page's measurements. After Dogwood finishes, the renderer reads that run's plan and result files. | The [renderer](ci_scripts/render/report.py) first writes `requests.json`, then renders a model card with decode speed and perplexity for HRX and the published Vulkan baseline. Pages serves the HTML at `/<run_id>/`. |

The benchmark workflow returns `plan_artifact_id` for `plan.json` and
`records_artifact_id` for the bundle of `run-NNNN.json` measurements. Both belong
to the caller's run. Each measurement is also published separately as
`benchmark-<attempt>-run-NNNN`, starting at `0001`. A new dispatch runs fresh
measurements and can reuse matching packages for seven days.

## Run it

To publish an HRX backend report for every model in the catalog, dispatch the
page workflow with a full upstream llama.cpp commit SHA.

```bash
gh workflow run create-visualization.yml --repo AaronStGeorge/ggml-hrx-benchmarks --ref main \
  -f hrx_sha=d3178706c44cca43ac5f4c37b60715f9aa254938
```

The deployment summary links to the report. A new dispatch creates a new URL.
A retry updates the same run directory. The `gh-pages` branch retains completed
reports, and GitHub Actions deploys the complete archive. Add `-f plan_only=true`
to preview the page's requests and plan on a hosted CPU.

### Custom benchmark requests

Save the requests as `requests.json`. The example uses the newest published stable
llama.cpp release for Vulkan. To use HRX, set `target` to a full upstream commit SHA.

```json
[
  {"benchmark":"decode","target":"vulkan","model":"tinystories","tokens":32,"repetitions":2},
  {"benchmark":"perplexity","target":"vulkan","model":"tinystories","corpus":"wiki-test","context":128,"chunks":2}
]
```

```bash
gh workflow run benchmarks.yml --repo AaronStGeorge/ggml-hrx-benchmarks --ref main -F requests=@requests.json
```

Add `-f plan_only=true` to stop after planning and inspect `plan.json`. For a
full run, dispatch when Dogwood’s runner is online and its GPU is available.

The [decode](benchmarks/decode.py) and [perplexity](benchmarks/perplexity.py)
scripts also run locally with a binary and data file paths. Use `--help` for
their arguments. To add a benchmark using existing inputs and binaries, add
its script under `benchmarks/` and register its rule in the planner.
