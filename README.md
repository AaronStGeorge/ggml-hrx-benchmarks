# Dogwood HRX smoke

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
