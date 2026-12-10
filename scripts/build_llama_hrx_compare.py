"""Python alternative used to compare the build recipe with build_llama_hrx.sh."""

import os
from pathlib import Path
import subprocess
import sys


def run(*command, **kwargs):
    subprocess.run([str(arg) for arg in command], check=True, **kwargs)


source, sdk, work = (Path(arg).resolve() for arg in sys.argv[1:])
work.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "2")
if not (sdk / "lib/cmake/hrx/hrx-config.cmake").is_file():
    archive = work / "hrx.tar.gz"
    run("curl", "--fail", "--location", "--retry", "3",
        "https://github.com/ROCm/hrx-system/archive/refs/tags/v0.2.0.tar.gz", "--output", archive)
    run("sha256sum", "--check", input=(
        f"6b1111ddc1eb992a5458a4f68f64ab39c1d21d894f1afc0f7bfdcad4522e9e94  {archive}\n"
    ), text=True)
    run("tar", "xzf", archive, "-C", work)
    hrx = work / "hrx-system-0.2.0"
    run("python3", "dev.py", "cmake", "setup", cwd=hrx)
    env = dict(os.environ, PATH=f"{hrx}/.venv/bin:{os.environ['PATH']}")
    run("cmake", "-S", ".", "-B", "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF", "-DIREE_ENABLE_WERROR_FLAG=OFF", "-DLIBHRX_BUILD=ON",
        "-DLIBHRX_BUILD_HIP_BINDING=OFF", "-DLIBHRX_BUILD_PASSTHROUGH=OFF", "-DLIBHRX_BUILD_CTS=OFF",
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN;$ORIGIN/../lib", cwd=hrx, env=env)
    run("cmake", "--build", "build", "--target", "hrx", "hrx-info", "loomc_shared", "loom-link", cwd=hrx, env=env)
    for component in ("HrxPublicDist", "IREETool-loom-link"):
        run("cmake", "--install", "build", "--prefix", sdk, "--component", component, cwd=hrx, env=env)

    run("cp", hrx / "LICENSE", sdk / "LICENSE")

run("cmake", "-S", source, "-B", work / "llama-build", "-G", "Ninja",
    "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_PREFIX_PATH={sdk}",
    "-DGGML_HRX=ON", "-DGGML_NATIVE=OFF", "-DBUILD_SHARED_LIBS=ON",
    "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_OPENSSL=OFF",
    "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN")
run("cmake", "--build", work / "llama-build", "--target", "llama-bench")
