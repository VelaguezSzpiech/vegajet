# VegaJet OCI image (VJ-217)

The image is built from the repo `Dockerfile`, so there is one source of truth for
compiler flags. Two stages matter:

| Stage | What it is |
|---|---|
| `rocm` | build image: `VEGAJET_CPU_ONLY=OFF` under a ROCm dev image, produces `vegajet` + gated `.hsaco` |
| `runtime` | publishable image: `vegajet`, the `.hsaco` bundle with its `SHA256SUMS` and the systemd unit, no ROCm, no compiler |

The `runtime` stage is a recipe; it is not built by CI (no GPU, no registry
credentials). Build and smoke-test it on a host with a gfx906 card:

```sh
# 1. build (the hsaco gate and ISA scan run inside the build stage)
podman build --target runtime -t vegajet:0.2.0 -f Dockerfile .

# 2. the code objects travel with their manifest; verify before the first launch
podman run --rm --entrypoint sha256sum vegajet:0.2.0 \
    -c /usr/share/vegajet/hsaco/SHA256SUMS

# 3. hardware pass-through: KFD for compute, DRI render nodes for the driver,
#    and the two groups the device nodes are owned by
podman run --rm \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video --group-add render \
    -p 127.0.0.1:8080:8080 \
    vegajet:0.2.0 vegajet doctor

# 4. serve. Inside the container it must bind 0.0.0.0, or the published port cannot reach it;
#    the -p line publishes it on the host loopback only.
podman run --rm \
    --device=/dev/kfd --device=/dev/dri \
    --group-add video --group-add render \
    -p 127.0.0.1:8080:8080 \
    -e VEGAJET_API_KEY \
    -v vegajet-models:/var/lib/vegajet/models:ro \
    vegajet:0.2.0 vegajet serve /var/lib/vegajet/models/<model-file> --host 0.0.0.0 --port 8080
```

`docker` is command-compatible for all of the above (`--device`, `--group-add`).

Notes

- Do not publish the port on `0.0.0.0` without `VEGAJET_API_KEY`: `core/config.cpp`
  refuses a non-loopback bind unless `--host 0.0.0.0` is explicit, and the server
  requires the key once it is reachable off-host.
- The image is unqualified: no gfx906 acceptance run has been recorded for it. Do not
  publish a digest as "supported" before `vegajet doctor --os` passes on the rig.
- Only libc, libstdc++, libgomp and libdrm are installed at runtime. HIP/ROCm in the
  runtime image is a bug.
