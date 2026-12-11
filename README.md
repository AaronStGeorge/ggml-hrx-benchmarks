# HRX benchmark comparisons

Compare two commits from `ggml-org/llama.cpp` with one manual GitHub Actions
dispatch. The resulting `compare_<baseline-sha>_<candidate-sha>_tinystories.json`
contains both complete run records. The order of the arguments defines their roles.

```bash
gh workflow run compare.yml --repo AaronStGeorge/ggml-hrx-benchmarks --ref main \
  -f base_sha=62e9a6c5690a52758c4c0e0ae2512b3f5ddb6d1c \
  -f candidate_sha=master -f model=tinystories
```

Use full upstream commit SHAs for a repeatable request. The planner also accepts
`master` and resolves it once per plan. Add `-f plan_only=true` to publish the
plan and stop before building or measuring. Add `-f fresh=true` to request a
new observation for each distinct revision while reusing available packages.
Both options can be used together to preview a fresh run.

## How a comparison runs

1. **Plan on a GitHub-hosted CPU runner.** The planner looks for a completed
   comparison in the repository's Actions artifacts, then for each individual
   observation and its package as needed. It takes a snapshot of available
   inputs. The [Snakefile](Snakefile) uses that snapshot to produce
   `plan.json`. Its three rules describe a comparison's dependency on observations
   and an observation's dependency on a package. Each cache hit cuts off the
   dependencies below it. Inspect the plan job summary or download its
   `plan-<attempt>` artifact, even if Dogwood is offline.
2. **Build missing packages on hosted CPU runners.** Each distinct missing
   revision gets a Release build using the pinned shared HRX SDK. Two builds
   can run in parallel. Each build verifies its package in the pinned benchmark
   container image before uploading it. The plan identifies existing artifacts
   by run and artifact ID, and future build outputs by this run and artifact name.
3. **Execute the ordered steps.** Actions stages exactly those inputs.
   [execute_compare.py](scripts/execute_compare.py) reads the plan, loads previous
   observations, and measures each missing one in order. It combines the two
   records and Actions uploads the individual measurements and the comparison.
   One Dogwood job handles all GPU work in the request. When both observations
   already exist, a hosted CPU runner can combine them. When the comparison
   itself exists, the plan summary links directly to its artifact.
4. **Read the comparison.** The outer object has `schema_version: 1`,
   `baseline`, and `candidate`. Each side is the full contents of that sample's
   `record.json`, including its sample ID, SHA and package provenance, model
   digest, machine, and the original `llama_bench` JSON rows. For example,
   `candidate.llama_bench[0].avg_ts` is candidate prompt throughput in tokens/s.
   A visualization can compute changes from the two values.

For a cached baseline and an unmeasured candidate, the plan selects one
measurement. If only the candidate package is also missing, its build runs
before Dogwood starts. The same SHA in both roles refers to one observation.

## Cache and operating constraints

- The prototype measures TinyStories Q4_0, prompt length 128, zero generated
  tokens, one repetition on Dogwood HRX0 (gfx1151). Treat an individual result
  as a smoke measurement. For a fresh comparison, use a coordinated GPU window.
- The artifact name identifies the recipe and inputs. Package keys include the
  source SHA, build and packaging scripts, runner OS label and verification image.
  Sample keys add the model digest, measurement code, and a version label for the
  Dogwood configuration. Comparison keys include both sample keys in order and
  the comparison code. Updating the runner label after a driver or machine
  configuration change invalidates old measurements. Hosted compiler updates
  under the same OS label require a package key change when they should start a
  new baseline.
- Packages have seven-day retention. Measurement and comparison artifacts use
  repository retention. A surviving sample remains usable after its package
  expires. New observations from separate dispatches carry different sample
  IDs. A fresh dispatch can reuse completed observations from the same run ID
  when replanned. To retry with a new cache snapshot, rerun **all jobs**.
- The planner selects unexpired artifacts produced by this repository's manual
  comparison workflow on `main`. The operator chooses the upstream revisions
  trusted to run. The executor accepts the plan's fixed operations. GitHub
  credentials stay with the Actions steps that need them. The benchmark process
  runs in an offline, non-root container with read-only package and model mounts.
- Each plan records a snapshot. Expiration between planning and download can
  require replanning. Concurrent dispatches can independently build the same
  missing artifact. Dogwood serializes GPU execution with the single-SHA smoke.
- Dogwood needs its existing read-only TinyStories cache blob and pinned container
  image. Start a new 30-minute service window close to the end of CPU preparation.

```bash
sudo systemctl restart actions.runner.AaronStGeorge-ggml-hrx-benchmarks.dogwood-hrx-benchmarks.service
```

## Run the benchmark scripts locally

Use Python 3.11 or newer, an HRX-enabled executable with its runtime libraries,
and a supported GPU. Set `ROCR_VISIBLE_DEVICES` to the appropriate ordinal for
that machine. These scripts need only the Python standard library.

```bash
ROCR_VISIBLE_DEVICES=0 python3 scripts/pp128.py \
  --binary ./package/bin/llama-bench --model ./stories15M-q4_0.gguf --output a.json
ROCR_VISIBLE_DEVICES=0 python3 scripts/pp128.py \
  --binary ./candidate/bin/llama-bench --model ./stories15M-q4_0.gguf --output b.json
python3 scripts/compare_runs.py a.json b.json comparison.json
```

Local observations identify the executable by checksum. CI observations carry the
package's full source manifest. Both preserve the raw measurement and can be
consumed by the same comparison script.

# Single-revision smoke

Dispatch a full commit SHA from `ggml-org/llama.cpp`. A GitHub-hosted CPU runner
builds Release `llama-bench` with the pinned HRX v0.2.0 SDK, packages its runtime
libraries, and checks the relocated package in the benchmark container without a GPU.
Dogwood then downloads that run's package and measures TinyStories `pp128` on HRX0.

```bash
gh workflow run dogwood-hrx-smoke.yml --repo AaronStGeorge/ggml-hrx-benchmarks \
    --ref main -f llama_sha=FULL_UPSTREAM_COMMIT_SHA
```

Select a source revision you trust to execute on Dogwood. The workflow is manual;
Dogwood execution is restricted to this repository's `main` branch. The source
revision must support the shared HRX v0.2.0 SDK used by upstream HRX CI.

The build recipe lives in `scripts/build_llama_hrx.sh`; `scripts/package_hrx.py`
handles source validation, packaging, and the CPU container check. The workflow
caches the pinned SDK so subsequent runs only build llama.cpp.

The intermediate package expires after one day. Results include the measurement,
GPU-offload logs, and `source.json` identifying the llama.cpp commit, HRX version,
workflow commit, build run, and archive checksum. The package also includes its
CMake settings and runtime licenses. Debug builds and the upstream CI test suite
are not part of this benchmark.

The runner must be online during a coordinated GPU window. Its service is disabled
at boot and stops after 30 minutes; restart it when the CPU build is nearly done:

```bash
sudo systemctl start actions.runner.AaronStGeorge-ggml-hrx-benchmarks.dogwood-hrx-benchmarks.service
```

The benchmark uses the preloaded pinned Python container image, read-only package
and model mounts, no network, and the existing cached `stories15M-q4_0.gguf`:

```text
/srv/loom-models/cache/loom-assets/blob/sha256/66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739
```

Every attempt removes its container and temporary files, including on failure.
