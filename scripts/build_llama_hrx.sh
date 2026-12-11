#!/usr/bin/env bash
# Build the shared HRX SDK and the Release measurement tools on a CPU host.
set -euo pipefail

source_dir=$(realpath "${1:?source checkout required}")
sdk=$(realpath -m "${2:?SDK directory required}")
work=$(realpath -m "${3:?build directory required}")
mkdir -p "$work" "$(dirname "$sdk")"
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-2}

(
    # Multiple local package builds can share RUNNER_TEMP and its SDK.
    flock 9
    if [[ -f "$sdk/LICENSE" && -f "$sdk/lib/cmake/hrx/hrx-config.cmake" && -x "$sdk/bin/loom-link" ]]; then
        exit 0
    fi
    curl --fail --location --retry 3 \
        https://github.com/ROCm/hrx-system/archive/refs/tags/v0.2.0.tar.gz \
        --output "$work/hrx.tar.gz"
    echo "6b1111ddc1eb992a5458a4f68f64ab39c1d21d894f1afc0f7bfdcad4522e9e94  $work/hrx.tar.gz" | sha256sum --check
    tar xzf "$work/hrx.tar.gz" -C "$work"
    (
        cd "$work/hrx-system-0.2.0"
        python3 dev.py cmake setup
        export PATH="$PWD/.venv/bin:$PATH"
        cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
            -DBUILD_SHARED_LIBS=OFF -DIREE_ENABLE_WERROR_FLAG=OFF \
            -DLIBHRX_BUILD=ON -DLIBHRX_BUILD_HIP_BINDING=OFF \
            -DLIBHRX_BUILD_PASSTHROUGH=OFF -DLIBHRX_BUILD_CTS=OFF \
            -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN;$ORIGIN/../lib'
        cmake --build build --target hrx hrx-info loomc_shared loom-link
        cmake --install build --prefix "$sdk" --component HrxPublicDist
        cmake --install build --prefix "$sdk" --component IREETool-loom-link
        cp LICENSE "$sdk/LICENSE"
    )
) 9>"$sdk.lock"

cmake -S "$source_dir" -B "$work/llama-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$sdk" \
    -DGGML_HRX=ON -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN'
cmake --build "$work/llama-build" --target llama-bench llama-perplexity
