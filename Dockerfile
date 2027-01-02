# SPDX-License-Identifier: AGPL-3.0-only
# Multi-stage build.
#   docker build --target cpu-ci .   -> CPU-only build + full ctest + source-only privacy audit (no ROCm, no devices)
#   docker build --target rocm .     -> build inside a ROCm development image for gfx906 hosts
# UNQUALIFIED GPU build candidate, not a compiler match or a supported image.
# Require full gfx906 HSACO/ISA and device qualification before publishing a digest.
ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:6.4.1

FROM ubuntu:24.04 AS cpu-ci
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git python3 python3-numpy ca-certificates && \
    rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --shell /bin/bash builder
WORKDIR /src
COPY --chown=builder:builder . .
USER builder
# Build context has no .git; full history must be audited separately in a checkout.
RUN bash tools/privacy_audit.sh --source-only
RUN cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build-cpu -j"$(nproc)" && \
    ctest --test-dir build-cpu --output-on-failure && \
    python3 -m unittest discover -s tests -p 'test_tools*.py'

FROM ${ROCM_IMAGE} AS rocm
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build python3 linux-libc-dev && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
# Host tools and planners; GPU code objects are built by the hsaco_* targets (see README "GPU handoff").
# linux-libc-dev is explicit: core/kfd_runtime.cpp includes <linux/kfd_ioctl.h>, and build-essential only
# *recommends* it, which --no-install-recommends drops.
RUN cmake -S . -B build-rocm -G Ninja -DVEGAJET_CPU_ONLY=OFF && cmake --build build-rocm -j && \
    python3 tools/hsaco_manifest.py --root build-rocm/hsaco
ENTRYPOINT ["/src/build-rocm/vegajet"]

# Publishable image: binary + gated code objects + user unit, no ROCm, no toolchain.
# Recipe only (not built by CI, no qualification record yet); see packaging/oci/README.md.
FROM ubuntu:24.04 AS runtime
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        libstdc++6 libgomp1 libdrm2 ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=rocm /src/build-rocm/vegajet /usr/bin/vegajet
COPY --from=rocm /src/build-rocm/hsaco/ /usr/share/vegajet/hsaco/
COPY packaging/systemd/vegajet.service /usr/lib/systemd/user/vegajet.service
COPY LICENSE THIRD_PARTY_NOTICES.md /usr/share/doc/vegajet/
COPY docs/ERRORS.md release/docs/ /usr/share/doc/vegajet/
EXPOSE 8080
ENTRYPOINT ["/usr/bin/vegajet"]
