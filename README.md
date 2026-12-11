# llama.cpp benchmarks on Dogwood

Run an ordered list of decode and perplexity benchmarks on Dogwood's AMD gfx1151
GPU. Each request selects a published Vulkan package or an HRX build of a
specific upstream llama.cpp commit. GitHub prepares each distinct package once.
Dogwood measures every request, including duplicates, and publishes one JSON
record per completed measurement.

## Dispatch a benchmark list

Save this as `requests.json` to measure both backends with TinyStories. Decode
generates 32 tokens twice. Perplexity evaluates up to two 128-token contexts
from the WikiText-2 raw test split.

```json
[
  {"benchmark":"decode","target":"d3178706c44cca43ac5f4c37b60715f9aa254938","model":"tinystories","tokens":32,"repetitions":2},
  {"benchmark":"perplexity","target":"d3178706c44cca43ac5f4c37b60715f9aa254938","model":"tinystories","corpus":"wiki-test","context":128,"chunks":2},
  {"benchmark":"decode","target":"vulkan","model":"tinystories","tokens":32,"repetitions":2},
  {"benchmark":"perplexity","target":"vulkan","model":"tinystories","corpus":"wiki-test","context":128,"chunks":2}
]
```

Preview the resolved packages, commands and outputs on a hosted runner. The
summary shows the run order. The `benchmark-plan-<attempt>` artifact contains
the full `plan.json`. Dogwood can be offline for a preview.

```bash
gh workflow run benchmarks.yml --repo AaronStGeorge/ggml-hrx-benchmarks --ref main \
  -F requests=@requests.json -f plan_only=true
```

Dispatch the list during a coordinated GPU window to collect measurements.

```bash
gh workflow run benchmarks.yml --repo AaronStGeorge/ggml-hrx-benchmarks --ref main \
  -F requests=@requests.json
```

The manual workflow runs from this repository's `main` branch. Supply 1–256
requests and select upstream commits you trust to build and execute. A full
40-digit commit SHA selects HRX. `vulkan` resolves once per dispatch to the
latest published stable llama.cpp release and its Ubuntu Vulkan x64 binary. If
the stable release identifies a nightly binary via `nightly-tag.txt`, the plan
records both tags, their source SHAs, the binary asset URL and its digest.

Every request needs `benchmark`, `target` and a catalog `model`. Decode also needs
positive integer `tokens` and `repetitions`. Perplexity needs a catalog `corpus`
and integer `context` of at least 3 tokens. Its optional positive integer
`chunks` defaults to 1.

## From plan to result

1. **Plan.** On hosted CPU, `scripts/plan.py` resolves the request list into a
   version 1 plan. Its `assets` map names to file digests. Its `packages` pin
   source and release identities and any cached artifact IDs. Ordered `steps`
   name a runner, checked-in script, argument vector and output. Hosted steps
   precede one Dogwood step per request.
2. **Prepare packages.** A hosted matrix runs
   `scripts/execute.py --plan PATH --runner github --step KEY` from the repo
   root for each missing package. HRX builds the requested SHA with the shared
   HRX SDK. Vulkan downloads the published binary and verifies its release
   digest. A `pkg-<hash>` artifact holds `source.json` and `package.tar.gz`,
   with the two executables under `package/bin/`.
3. **Stage inputs.** Hosted CPU executes planned restores for cache hits and
   selects newly uploaded packages by key within this run. It verifies the
   exact artifact ID, producer run, archive digest and package manifest.
   It bundles those archives with `plan.json` and any requested corpus into a
   one-day input artifact. Dogwood downloads that artifact by ID into its
   run-attempt directory.
4. **Measure.** The trusted host entry point `scripts/dogwood.py` verifies the
   runner, GPU, package checksums and data digests. It starts one offline,
   non-root container for the whole list. The plan, executable packages, data
   and benchmark code are mounted read-only. Inside `/job`, the host invokes
   `scripts/execute.py --plan /job/plan.json --runner dogwood` once. Each
   benchmark writes a versioned result to scratch. The executor sends completed
   JSON objects to the host one line at a time and sends subprocess logs to stderr.
5. **Publish.** The host snapshots each completed object to
   `results/run-NNNN.json` outside the container's writable mounts. On a later
   failure it tears down the container and removes scratch. Actions saves the
   completed files in a one-day relay artifact before the host's final cleanup.
   A hosted matrix publishes each available record as its own
   `benchmark-<attempt>-run-NNNN` artifact. The original measurement failure
   remains visible in the Dogwood job.

Package cache keys include the backend, source SHA, pinned release metadata,
producer recipe hashes, hosted platform and recipe version. Packages expire
after seven days. The planner selects live artifacts from trusted main-branch
dispatches of this workflow. If a selected artifact expires before staging,
rerun all jobs to take a new snapshot. Repeating a request list can reuse both
packages. Every dispatch still takes fresh measurements.

The index in the artifact name corresponds to the request's position, starting
at 1. Each version 1 record includes binary and model identities, source SHA,
effective settings, units, device and GPU offload evidence. For decode, read
`llama_bench.samples_ts` for individual tokens/s values and `llama_bench.avg_ts`
for mean throughput. For perplexity, read `ppl`, `ppl_uncertainty`,
`chunks_evaluated` and the corpus digest. To download the first record for a
run's first attempt, set `RUN_ID` to the Actions run ID.

```bash
gh run download "$RUN_ID" --repo AaronStGeorge/ggml-hrx-benchmarks \
  --name benchmark-1-run-0001 --dir results
```

## Data and Dogwood provisioning

The repository's [catalog](catalog.json) defines each CI alias by kind and
SHA-256 of the bytes read by the benchmark. `tinystories` uses the existing
TinyStories Q4_0 model in Dogwood's
`/srv/loom-models/cache/loom-assets/blob/sha256/<digest>`. For `wiki-test`,
hosted staging reads only `wikitext-2-raw/wiki.test.raw` from the pinned
WikiText-2 archive, checks the digest and transports it as `data/wiki-test`.
For a new data input, add its kind and digest to the catalog and provision
the model blob or corpus bytes. The pinned corpus source and member live
in [workflow_stage.py](scripts/workflow_stage.py).

Dogwood shares the existing `dogwood-hrx-smoke` concurrency group. Its service
is disabled at boot and stops after 30 minutes. Near the end of hosted CPU
preparation, restart the service on Dogwood during the reserved window.

```bash
sudo systemctl restart actions.runner.AaronStGeorge-ggml-hrx-benchmarks.dogwood-hrx-benchmarks.service
```

The host pins the single supported GPU for HRX and restricts Vulkan to the
AMD RADV driver in the preloaded runtime. The workflow runs the image by
immutable local image ID. The build recipe pins its base image and Debian
package snapshot. To provision another host, build the runtime on an amd64
Docker host, inspect the image ID and transfer the exact image archive.

```bash
docker buildx build --platform linux/amd64 --provenance=false --load \
  -t dogwood-benchmark-runtime:trixie - < scripts/Dockerfile.dogwood
docker image inspect --format '{{.Id}}' dogwood-benchmark-runtime:trixie
docker save -o dogwood-runtime.tar dogwood-benchmark-runtime:trixie
# On Dogwood after transferring dogwood-runtime.tar
docker load -i dogwood-runtime.tar
docker image inspect --format '{{.Id}}' dogwood-benchmark-runtime:trixie
```

Use the exact image pinned by `IMAGE` in [dogwood.py](scripts/dogwood.py).
When provisioning a newly built runtime, update that pin to the verified
loaded image ID. The host policy owns the image, devices, mounts, non-root
identity and cleanup. Adding another benchmark with the same runtime requires a
standalone benchmark script and planner support for its requests.

## Run a measurement directly

Use Python 3.11 or newer, a local GGUF, and the matching executable with its
runtime libraries. The examples assume a single supported HRX GPU at ROCr
ordinal 0 and a hardware Vulkan device named `Vulkan0`. On a multi-GPU host
set `ROCR_VISIBLE_DEVICES` to the supported GPU. Use a corpus long enough to
supply the requested contexts.

```bash
ROCR_VISIBLE_DEVICES=0 python3 benchmarks/decode.py \
  --binary ./hrx/bin/llama-bench --model ./stories15M-q4_0.gguf \
  --device HRX0 --tokens 32 --repetitions 2 --output decode.json

python3 benchmarks/perplexity.py \
  --binary ./vulkan/bin/llama-perplexity --model ./stories15M-q4_0.gguf \
  --device Vulkan0 --corpus ./wiki.test.raw --context 128 --chunks 2 \
  --output perplexity.json
```

Both scripts accept an optional full `--source-sha` and compute SHA-256
identities for the actual files they use. They can run independently of GitHub
and the planner.

## HRX benchmark comparisons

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

### How a comparison runs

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

### Cache and operating constraints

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

### Run the comparison scripts locally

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

## Single-revision smoke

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
