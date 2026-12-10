# Dogwood HRX smoke

The manual workflow downloads a verified package on a GitHub-hosted runner, then
runs one offline `pp128` measurement on `dogwood-hrx-benchmarks`. It uploads the
measurement and GPU-offload logs and removes the attempt container and files.

With no inputs it uses the pinned `hrx-b148` staging release and cached Qwen3 model.
To test an HRX package from `AaronStGeorge/llama.cpp`, select a successful package
run and its full source SHA:

```bash
gh workflow run dogwood-hrx-smoke.yml --repo AaronStGeorge/ggml-hrx-benchmarks \
    --ref main -f fork_run_id=RUN_ID -f fork_sha=FULL_SOURCE_SHA
```

The preparation job checks the run, artifact name, expiry, archive checksum, and
embedded source SHA. It transfers the package through this benchmark run's own
artifact. Results include `source.json` with the source run URL, SHA, artifact ID,
and archive checksum. Select only a source revision you trust to execute on Dogwood.

The default GitHub token is used for artifact access. If GitHub denies cross-repository
access, configure `HRX_ARTIFACT_READ_TOKEN` with Actions read permission for the source
repository. Credentials are used only by the GitHub-hosted preparation job.

Fork packages use the Release binary and shared TinyStories fixture from upstream CI:

- Model: `stories15M-q4_0.gguf`
- SHA-256: `66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739`
- Cache path: `/srv/loom-models/cache/loom-assets/blob/sha256/66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739`

The runner must be online during a coordinated GPU window. The benchmark container
uses the preloaded pinned Python image, read-only model/package mounts, and no network.
