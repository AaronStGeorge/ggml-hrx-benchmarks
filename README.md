# llama.cpp benchmarks on Dogwood

Run an ordered list of decode and perplexity benchmarks on Dogwood's AMD gfx1151
GPU. Each request selects a published Vulkan package or an HRX build of a
specific upstream llama.cpp commit. GitHub prepares each distinct package once.
Dogwood measures every request, including duplicates, and publishes one JSON
record per completed measurement.

The standalone measurement scripts are [decode.py](benchmarks/decode.py) and
[perplexity.py](benchmarks/perplexity.py). The [planner](scripts/plan.py) emits an
ordered JSON plan, and the [executor](scripts/execute.py) runs its selected steps.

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

Dogwood runs one benchmark job at a time. Its service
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
