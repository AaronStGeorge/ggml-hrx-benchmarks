# Build on an amd64 Docker host from the repository root. No GPU is needed.
# docker buildx build --platform linux/amd64 --provenance=false --load -t dogwood-benchmark-runtime:trixie - < ci_scripts/execute/dogwood_runner/Dockerfile
# Inspect the image ID and update IMAGE in dogwood.py when provisioning a new
# runtime. To preload that exact build elsewhere, use docker save / docker load.
FROM docker.io/library/python@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

# Pin the signed Debian package index, including transitive dependencies.
RUN rm /etc/apt/sources.list.d/debian.sources \
    && echo 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261105T000000Z/ trixie main' > /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/* \
    && set -- /usr/share/vulkan/icd.d/radeon_icd*.json \
    && test "$#" = 1 && test -f "$1" && ln -s "$1" /opt/radv.json

# Only the AMD hardware driver participates in Vulkan device enumeration.
ENV VK_DRIVER_FILES=/opt/radv.json
