<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# VegaJet error catalogue

Every user-facing failure gets a stable `VJ-Exxxx` code. The code is what scripts and the
troubleshooting pages key on; the message may gain detail between releases. The
machine-readable source of truth is `docs/errors.json` and is validated by
`tests/python/test_vegajet_fit.py`.

Run `vegajet doctor` first: it turns most of these into a check name, a verdict and a
safe `--fix` action. `doctor --fix` never touches VBIOS, power tables, `pp_table`,
kernel module parameters or the kernel command line.

## Code index

| Code | Title | Source |
|---|---|---|
| `VJ-E0001` | No permission to open the KFD device | `core/kfd_runtime.cpp + core/host_preflight.cpp` |
| `VJ-E0002` | KFD device node is missing | `core/kfd_runtime.cpp + core/host_preflight.cpp` |
| `VJ-E0003` | No supported gfx906 GPU in the KFD topology | `core/kfd_runtime.cpp` |
| `VJ-E0004` | KFD VM acquisition failed | `core/kfd_runtime.cpp` |
| `VJ-E0005` | KFD aperture query failed | `core/kfd_runtime.cpp` |
| `VJ-E0006` | VRAM buffer allocation failed | `core/kfd_runtime.cpp` |
| `VJ-E0007` | Mapping a buffer to the GPU failed | `core/kfd_runtime.cpp` |
| `VJ-E0008` | AQL queue creation failed | `core/kfd_runtime.cpp` |
| `VJ-E0009` | Pinned staging arena allocation failed | `core/kfd_runtime.cpp` |
| `VJ-E0010` | GPU virtual address space exhausted | `core/kfd_runtime.cpp` |
| `VJ-E0011` | Code-object GTT mapping failed | `core/kfd_runtime.cpp` |
| `VJ-E0012` | Code-object gate rejected a kernel | `core/kfd_runtime.cpp + core/hsaco_gate.cpp` |
| `VJ-E0013` | No kernel descriptors in the code object | `core/kfd_runtime.cpp` |
| `VJ-E0014` | Code object cannot be opened | `core/kfd_runtime.cpp` |
| `VJ-E0015` | Code object is not a valid ELF | `core/kfd_runtime.cpp` |
| `VJ-E0016` | Code object has no loadable segments | `core/kfd_runtime.cpp` |
| `VJ-E0017` | Runtime API used before init | `core/kfd_runtime.cpp` |
| `VJ-E0018` | GPU path in a CPU-only build | `core/kfd_runtime.cpp` |
| `VJ-E0019` | Execution requested in a CPU-only build | `core/kfd_runtime.cpp` |
| `VJ-E0020` | Code-object load in a CPU-only build | `core/kfd_runtime.cpp` |
| `VJ-E0021` | Arena does not fit the detected cards | `core/hw_preflight.cpp + core/doctor.cpp` |
| `VJ-E0022` | Unsupported GGUF version | `core/gguf_reader.cpp` |
| `VJ-E0023` | Truncated GGUF header or table | `core/gguf_reader.cpp` |
| `VJ-E0024` | GGUF alignment is not a power of two | `core/gguf_reader.cpp` |
| `VJ-E0025` | Implausible GGUF tensor or KV count | `core/gguf_reader.cpp` |
| `VJ-E0026` | GGUF family detection failed | `core/gguf_arch_detect.cpp` |
| `VJ-E0027` | Hardware profile is not valid JSON | `core/hw_profile.cpp` |
| `VJ-E0028` | Unsupported hardware-profile schema | `core/hw_profile.cpp` |
| `VJ-E0029` | Hardware profile field missing or invalid | `core/hw_profile.cpp` |
| `VJ-E0030` | amdgpu driver is not loaded | `core/host_preflight.cpp + core/doctor.cpp` |
| `VJ-E0031` | KFD is not exposed by the kernel | `core/host_preflight.cpp` |
| `VJ-E0032` | Kernel is too old for the KFD ioctls | `core/host_preflight.cpp` |
| `VJ-E0033` | Unsafe amdgpu VM flags on the kernel command line | `core/doctor.cpp` |
| `VJ-E0034` | Host PCIe link stays at Gen1 under load | `core/doctor.cpp` |
| `VJ-E0035` | Unknown CLI command | `cli/main.cpp` |
| `VJ-E0036` | Unknown or unsupported card | `tools/vegajet_plan.py + tools/vegajet_fit.py` |
| `VJ-E0037` | Catalog or hardware profile input is invalid | `tools/vegajet_fit.py` |
| `VJ-E0038` | Catalog SHA-256 mismatch | `tools/vegajet_fit.py` |
| `VJ-E0039` | Catalog signature required but absent | `tools/vegajet_fit.py` |
| `VJ-E0040` | Catalog model is missing planner dimensions | `tools/vegajet_fit.py` |
| `VJ-E0041` | Catalog Ed25519 signature verification failed | `tools/vegajet_fit.py + tools/catalog_sign.py` |
| `VJ-E0042` | Not enough disk space for the model download | `tools/vegajet_models.py` |
| `VJ-E0043` | Downloaded model failed SHA-256 verification | `tools/vegajet_models.py` |
| `VJ-E0044` | Model download failed | `tools/vegajet_models.py` |
| `VJ-E0045` | Model is not in the signed catalog | `tools/vegajet_models.py` |
| `VJ-E0046` | User-level VegaJet files are missing | `core/doctor_fix.cpp` |
| `VJ-E0047` | Bench report file cannot be read or written | `cli/bench.cpp + core/bench_json.cpp` |
| `VJ-E0048` | Model file cannot be opened | `cli/bench.cpp + core/gguf_reader.cpp` |
| `VJ-E0049` | RoCE verbs library is unavailable | `core/transport/verbs.cpp` |
| `VJ-E0050` | No RDMA device for the RoCE transport | `core/transport/roce_transport.cpp + core/transport/verbs.cpp` |
| `VJ-E0051` | No RoCEv2 GID on the RDMA port | `core/transport/roce_transport.cpp` |
| `VJ-E0052` | RoCE path MTU mismatch | `core/transport/roce_transport.cpp` |

## Details

### `VJ-E0001` — No permission to open the KFD device

- **Message:** `open(/dev/kfd) failed: Permission denied`
- **Cause:** The user is not in the render and video groups, or the device ACL does not grant access.
- **Fix:** sudo usermod -aG render,video "$USER", then log out and back in (or reboot); verify with `vegajet doctor`.
- **Source:** `core/kfd_runtime.cpp + core/host_preflight.cpp`

### `VJ-E0002` — KFD device node is missing

- **Message:** `open(/dev/kfd) failed: No such file or directory (device node missing: is the amdgpu driver loaded with KFD?)`
- **Cause:** amdgpu is not loaded, KFD is disabled in the kernel, or the card is bound to vfio-pci.
- **Fix:** Load amdgpu (`sudo modprobe amdgpu`); confirm the kernel has CONFIG_HSA_AMD; unbind vfio-pci from the GPU; run `vegajet doctor`.
- **Source:** `core/kfd_runtime.cpp + core/host_preflight.cpp`

### `VJ-E0003` — No supported gfx906 GPU in the KFD topology

- **Message:** `No gfx906 (90006) GPUs found in /sys/class/kfd/kfd/topology/nodes`
- **Cause:** KFD sees no supported card: the card is unsupported, hidden by vfio, or the topology is not readable.
- **Fix:** Check `lspci` and `vegajet doctor`; unbind vfio-pci; confirm the card is MI50/MI60/Radeon VII class gfx906.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0004` — KFD VM acquisition failed

- **Message:** `AMDKFD_IOC_ACQUIRE_VM failed: <strerror>`
- **Cause:** Another process owns the GPU context, or a stale KFD context still holds the VM.
- **Fix:** Stop other GPU processes (the rig queue is single-owner); retry; reboot if the context is stuck.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0005` — KFD aperture query failed

- **Message:** `AMDKFD_IOC_GET_PROCESS_APERTURES_NEW (count|fill) failed`
- **Cause:** The kernel is too old for the ioctl or the KFD file descriptor is not usable.
- **Fix:** Use Linux 4.19 or newer; confirm the render/video groups; run `vegajet doctor`.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0006` — VRAM buffer allocation failed

- **Message:** `VRAM 512 MiB BO alloc failed: <strerror>`
- **Cause:** VRAM is exhausted or fragmented, usually by another process or an oversized context.
- **Fix:** Free VRAM, stop other GPU jobs, lower --ctx or the arena size, and retry.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0007` — Mapping a buffer to the GPU failed

- **Message:** `VRAM chunk MAP_MEMORY_TO_GPU failed`
- **Cause:** KFD rejected the mapping, often from a mixed-ISA group or an invalid VM range.
- **Fix:** Keep one ISA per tensor-parallel group; run `vegajet doctor`; rebuild the step plan.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0008` — AQL queue creation failed

- **Message:** `Failed to create AQL queue on GPU <n>`
- **Cause:** The GPU has no free queue slots or the firmware/driver rejected the queue.
- **Fix:** Close other GPU processes, reduce the queue count, and retry; reboot if the ring is stuck.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0009` — Pinned staging arena allocation failed

- **Message:** `Failed to allocate pinned USERPTR staging arena`
- **Cause:** The process memlock limit is too low for the pinned host arena.
- **Fix:** Raise LimitMEMLOCK (systemd unit or ulimit -l) to at least the staging size and restart.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0010` — GPU virtual address space exhausted

- **Message:** `GPUVM VA space exhausted for VRAM arena`
- **Cause:** Too many allocations or long-lived VA fragmentation in one process.
- **Fix:** Restart the process, use a smaller arena or fewer contexts, and avoid repeated reloads.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0011` — Code-object GTT mapping failed

- **Message:** `mmap(code GTT) failed`
- **Cause:** The GTT mapping was refused, typically under host memory pressure or after a driver error.
- **Fix:** Check `dmesg` for amdgpu errors, free host memory, restart, and retry.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0012` — Code-object gate rejected a kernel

- **Message:** `FATAL: code-object gate: <why> in <hsaco>`
- **Cause:** A kernel uses a private segment or scratch, or is not listed in ops/kernels/hsaco_gates.txt.
- **Fix:** Rebuild the kernels with the gated LLVM and regenerate the .hsaco bundle; never ship a kernel that spills.
- **Source:** `core/kfd_runtime.cpp + core/hsaco_gate.cpp`

### `VJ-E0013` — No kernel descriptors in the code object

- **Message:** `No .kd kernel descriptors found in <hsaco>`
- **Cause:** The .hsaco is not a VegaJet code object or was built for another target.
- **Fix:** Use the bundled .hsaco set that matches the release; verify its SHA-256 manifest.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0014` — Code object cannot be opened

- **Message:** `Cannot open .hsaco: <path>`
- **Cause:** The file is missing or not readable by the service user.
- **Fix:** Set the .hsaco directory correctly and make the bundle readable; verify the SHA-256 manifest.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0015` — Code object is not a valid ELF

- **Message:** `<path> is not a valid unbundled ELF .hsaco`
- **Cause:** The .hsaco is truncated, corrupt, or a bundled/foreign object.
- **Fix:** Re-download or rebuild the bundle and verify its SHA-256 manifest before loading.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0016` — Code object has no loadable segments

- **Message:** `<path> has no PT_LOAD segments`
- **Cause:** The object was linked for the wrong target or stripped incorrectly.
- **Fix:** Rebuild for gfx906 with the release toolchain and regenerate the bundle.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0017` — Runtime API used before init

- **Message:** `Runtime is not open`
- **Cause:** A load/execute/reload call ran before the KFD runtime opened the device.
- **Fix:** Open the runtime first; in CPU-only builds use the planning paths only.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0018` — GPU path in a CPU-only build

- **Message:** `VegaJet was built with VEGAJET_CPU_ONLY=ON; the KFD runtime is disabled`
- **Cause:** The binary was configured CPU-only, so it cannot open the GPU.
- **Fix:** Reconfigure with -DVEGAJET_CPU_ONLY=OFF and rebuild on a host with the ROCm build toolchain.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0019` — Execution requested in a CPU-only build

- **Message:** `step plans cannot execute in a CPU-only build`
- **Cause:** A GPU execution path was invoked in a CPU-only build.
- **Fix:** Use `vegajet plan`/`vegajet fit` for CPU planning, or rebuild with -DVEGAJET_CPU_ONLY=OFF.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0020` — Code-object load in a CPU-only build

- **Message:** `code objects cannot be loaded in a CPU-only build`
- **Cause:** The runtime is disabled, so code objects cannot be mapped.
- **Fix:** Rebuild with -DVEGAJET_CPU_ONLY=OFF for GPU execution.
- **Source:** `core/kfd_runtime.cpp`

### `VJ-E0021` — Arena does not fit the detected cards

- **Message:** `<size> allocation exceeds usable VRAM (<budget>)`
- **Cause:** The requested arena, KV cache and workspace are larger than the cards can hold.
- **Fix:** Add cards, lower --ctx, choose a smaller quant, or prune; `vegajet fit` shows the largest model that fits.
- **Source:** `core/hw_preflight.cpp + core/doctor.cpp`

### `VJ-E0022` — Unsupported GGUF version

- **Message:** `unsupported GGUF version`
- **Cause:** The model file uses a GGUF version this build does not parse.
- **Fix:** Re-export the model with a supported GGUF writer, or upgrade VegaJet.
- **Source:** `core/gguf_reader.cpp`

### `VJ-E0023` — Truncated GGUF header or table

- **Message:** `truncated header`
- **Cause:** The file is incomplete (interrupted download or disk error).
- **Fix:** Re-download the model and verify its SHA-256 before loading.
- **Source:** `core/gguf_reader.cpp`

### `VJ-E0024` — GGUF alignment is not a power of two

- **Message:** `general.alignment must be a power of two`
- **Cause:** The GGUF metadata is malformed or was produced by a non-conforming writer.
- **Fix:** Re-export the model; reject the file if it was downloaded from an untrusted mirror.
- **Source:** `core/gguf_reader.cpp`

### `VJ-E0025` — Implausible GGUF tensor or KV count

- **Message:** `implausible tensor/kv count`
- **Cause:** The header is corrupt or hostile and would allocate unbounded memory.
- **Fix:** Reject the file, verify its SHA-256, and re-download from a trusted source.
- **Source:** `core/gguf_reader.cpp`

### `VJ-E0026` — GGUF family detection failed

- **Message:** `gguf family detection failed: <detail>`
- **Cause:** The architecture is not supported by the IR, or required metadata is missing.
- **Fix:** Check `vegajet fit`/the catalog for IR support, or convert the model to a supported family.
- **Source:** `core/gguf_arch_detect.cpp`

### `VJ-E0027` — Hardware profile is not valid JSON

- **Message:** `invalid JSON text`
- **Cause:** The hw_profile.json cache was truncated or edited by hand.
- **Fix:** Remove the cached hw_profile.json and rerun calibration (`vegajet doctor` or the first boot path).
- **Source:** `core/hw_profile.cpp`

### `VJ-E0028` — Unsupported hardware-profile schema

- **Message:** `unsupported schema <n> (expected 1)`
- **Cause:** The cache was written by a different VegaJet version.
- **Fix:** Delete the cached hw_profile.json and recalibrate with this binary.
- **Source:** `core/hw_profile.cpp`

### `VJ-E0029` — Hardware profile field missing or invalid

- **Message:** `missing or invalid "<field>"`
- **Cause:** The JSON is incomplete: a required GPU field is absent or has the wrong type.
- **Fix:** Recalibrate to rewrite the profile; do not hand-edit the cache.
- **Source:** `core/hw_profile.cpp`

### `VJ-E0030` — amdgpu driver is not loaded

- **Message:** `amdgpu driver not loaded (no /sys/module/amdgpu): GPU runs need it, CPU tools do not.`
- **Cause:** The amdgpu module is not loaded or the GPU is not bound to it.
- **Fix:** `sudo modprobe amdgpu`; check the initramfs/blacklist; run `vegajet doctor --fix` for safe fixes.
- **Source:** `core/host_preflight.cpp + core/doctor.cpp`

### `VJ-E0031` — KFD is not exposed by the kernel

- **Message:** `amdgpu is loaded but KFD is not exposed (no /sys/class/kfd/kfd/topology): GPU runs need a kernel built with CONFIG_HSA_AMD.`
- **Cause:** The kernel was built without HSA/KFD support.
- **Fix:** Boot a kernel with CONFIG_HSA_AMD (the distro generic kernel has it); then rerun `vegajet doctor`.
- **Source:** `core/host_preflight.cpp`

### `VJ-E0032` — Kernel is too old for the KFD ioctls

- **Message:** `older than 4.19, the KFD GPU-memory ioctls the runtime uses are missing`
- **Cause:** The kernel predates the GPU-memory ioctls VegaJet needs.
- **Fix:** Upgrade to Linux 4.19 or newer (the reference rig runs a current 7.x kernel).
- **Source:** `core/host_preflight.cpp`

### `VJ-E0033` — Unsafe amdgpu VM flags on the kernel command line

- **Message:** `Unsafe Linux 7.0 VM flag(s) active (<flags>)`
- **Cause:** amdgpu.vm_block_size or amdgpu.vm_size overrides break the 2 MiB PTE fragment layout.
- **Fix:** Remove those flags and keep only amdgpu.vm_fragment_size=9; reboot. `doctor --fix` never edits the cmdline.
- **Source:** `core/doctor.cpp`

### `VJ-E0034` — Host PCIe link stays at Gen1 under load

- **Message:** `Host link stays below 8 GT/s under load`
- **Cause:** The firmware trained the slot at Gen1, ASPM is forcing a low power state, or the card is in a weak slot.
- **Fix:** Check the BIOS link width/speed, set pcie_aspm=off, reseat the card or move it to a Gen3 x16 slot, then reboot.
- **Source:** `core/doctor.cpp`

### `VJ-E0035` — Unknown CLI command

- **Message:** `unknown command <name>`
- **Cause:** The subcommand is misspelled or not present in this build.
- **Fix:** Run `vegajet --help`; available commands include doctor, plan, fit, bench, serve, models, service.
- **Source:** `cli/main.cpp`

### `VJ-E0036` — Unknown or unsupported card

- **Message:** `unknown gpu '<key>' / unsupported card in hw profile`
- **Cause:** The --cards shorthand is misspelled, or the detected card is outside the supported gfx906/gfx908 table.
- **Fix:** Use a key from `vegajet fit --help` (mi50-32, mi50-16, mi60, pro-vii, radeon-vii, mi100, mi25) or pass the hw_profile.json.
- **Source:** `tools/vegajet_plan.py + tools/vegajet_fit.py`

### `VJ-E0037` — Catalog or hardware profile input is invalid

- **Message:** `catalog <path> is not valid JSON / has no "models" array`
- **Cause:** The catalog download was truncated, the path is wrong, or the schema is newer than this build.
- **Fix:** Re-download the catalog from the trusted mirror, verify its SHA-256 manifest, and pass it with --catalog.
- **Source:** `tools/vegajet_fit.py`

### `VJ-E0038` — Catalog SHA-256 mismatch

- **Message:** `catalog SHA-256 mismatch: manifest says <expected>, file is <actual>`
- **Cause:** The catalog was modified in transit or the manifest belongs to another revision.
- **Fix:** Do not use the file. Re-download both the catalog and its manifest from the trusted mirror and retry.
- **Source:** `tools/vegajet_fit.py`

### `VJ-E0039` — Catalog signature required but absent

- **Message:** `catalog signature required but no SHA-256 manifest or Ed25519 signature was supplied`
- **Cause:** Strict verification was requested without a manifest, an expected digest, or a detached signature.
- **Fix:** Pass --manifest <catalog>.sha256, --sha256 <hex> or --sig <catalog>.sig; use --offline with a bundled snapshot if the network is unavailable.
- **Source:** `tools/vegajet_fit.py`

### `VJ-E0040` — Catalog model is missing planner dimensions

- **Message:** `catalog model '<id>' is not in the planner and lacks <fields>`
- **Cause:** A new catalog entry omitted layers, experts, active parameters, or KV bytes per token.
- **Fix:** Fix the catalog entry (see docs/specs/catalog.example.json) or wait for a planner release that knows the model.
- **Source:** `tools/vegajet_fit.py`

### `VJ-E0041` — Catalog Ed25519 signature verification failed

- **Message:** `catalog Ed25519 signature does not verify (<detail>)`
- **Cause:** The catalog or its detached signature was modified, the signature names a key id that is not pinned in this build, the key is still the shipped placeholder, or the signature file is malformed.
- **Fix:** Do not use the file. Re-download catalog.json and catalog.json.sig from the trusted mirror, and check `vegajet fit --keys <keyring>` names the pinned key id; a new key id needs a client release that pins it (see catalog/README.md).
- **Source:** `tools/vegajet_fit.py + tools/catalog_sign.py`

### `VJ-E0042` — Not enough disk space for the model download

- **Message:** `not enough disk space in <dir>: need <n> GiB + margin, free <m> GiB`
- **Cause:** The destination filesystem cannot hold the remaining artifact bytes plus the fixed safety margin.
- **Fix:** Free space or pass --dest / --models-dir on a larger filesystem; the download starts only after this check.
- **Source:** `tools/vegajet_models.py`

### `VJ-E0043` — Downloaded model failed SHA-256 verification

- **Message:** `SHA-256 mismatch for <file>: catalog says <sha>, file is <sha>`
- **Cause:** The transfer was corrupted, a mirror served a different revision, or the catalog entry and the file disagree.
- **Fix:** The partial file is deleted so a bad transfer is never resumed. Re-run `python3 tools/vegajet_models.py pull <key>` and do not use the file.
- **Source:** `tools/vegajet_models.py`

### `VJ-E0044` — Model download failed

- **Message:** `GET <url> failed: <detail>`
- **Cause:** Network, proxy or HTTP error, an unexpected status, or a short read from the mirror.
- **Fix:** Re-run the pull: it resumes from the .part file with an HTTP Range request. Check the URL and proxy settings if the error repeats.
- **Source:** `tools/vegajet_models.py`

### `VJ-E0045` — Model is not in the signed catalog

- **Message:** `model '<key>' is not in the signed catalog`
- **Cause:** The model id is misspelled, the local catalog is older than the model, or --catalog points at the wrong file.
- **Fix:** Run `python3 tools/vegajet_models.py list` for the catalog ids and update the signed catalog if the model is missing.
- **Source:** `tools/vegajet_models.py`

### `VJ-E0046` — User-level VegaJet files are missing

- **Message:** `no user config at <path> / cache directory missing / systemd user unit not installed`
- **Cause:** First run on this account: the config file, cache directory or systemd user unit has not been created yet.
- **Fix:** `vegajet doctor --fix --yes` creates the missing user-level files; existing files are never overwritten.
- **Source:** `core/doctor_fix.cpp`

### `VJ-E0047` — Bench report file cannot be read or written

- **Message:** `--report/--compare: cannot read|write <path>: <strerror>`
- **Cause:** The path does not exist, its directory is not writable, or `--compare` was given a file that is not a
  `vegajet.bench.v1` JSON scorecard.
- **Fix:** Check the path and permissions; `--report` writes one JSON scorecard and `--compare` reads two. Run again
  from a writable directory.
- **Source:** `cli/bench.cpp + core/bench_json.cpp`

### `VJ-E0048` — Model file cannot be opened

- **Message:** `cannot open model file <name>: <strerror>`
- **Cause:** The model path is wrong, the file is not readable by this user, or the download did not finish.
- **Fix:** Check the path and file permissions, re-download the model and verify its SHA-256;
  `vegajet inspect <file>` shows the GGUF header when it opens.
- **Source:** `cli/bench.cpp + core/gguf_reader.cpp`

### `VJ-E0049` — RoCE verbs library is unavailable

- **Message:** `dlopen(libibverbs.so.1) failed: <dlerror>`
- **Cause:** rdma-core is not installed on this host, the library is not on the loader path, or the process is 32-bit on a 64-bit-only install.
- **Fix:** Install rdma-core (package `libibverbs1`, headers optional: VegaJet dlopens the library), or run that stage link on TCP instead.
- **Source:** `core/transport/verbs.cpp`

### `VJ-E0050` — No RDMA device for the RoCE transport

- **Message:** `no RDMA device for the RoCE link: <detail>`
- **Cause:** The host has no RoCE-capable NIC, its driver module is not loaded, the configured device name does not exist, or soft-RoCE was never created.
- **Fix:** `rdma link show` lists the ports; load the NIC driver (for example `modprobe mlx5_core`), or as root add a soft-RoCE port (`rdma link add rxe0 type rxe netdev <if>`), or name the device the transport should use.
- **Source:** `core/transport/roce_transport.cpp + core/transport/verbs.cpp`

### `VJ-E0051` — No RoCEv2 GID on the RDMA port

- **Message:** `no RoCEv2 GID on <device> port <n>`
- **Cause:** The port is an InfiniBand port (not RoCE), its GID table only holds RoCEv1 link-local entries, or the configured GID index is not the RoCEv2 (IPv4-mapped) entry.
- **Fix:** `show_gids` prints the table per device/port: use an Ethernet/RoCE port and its IPv4-mapped RoCEv2 index (the transport auto-selects it when the index is left unset).
- **Source:** `core/transport/roce_transport.cpp`

### `VJ-E0052` — RoCE path MTU mismatch

- **Message:** `path MTU mismatch: local <n> B, peer <m> B`
- **Cause:** The two ends configured different path MTUs, or the port negotiated an MTU smaller than the transport asked for (switch or NIC link MTU below 4096 B for a 4 KiB path).
- **Fix:** Run both ranks with the same `--mtu` (256/512/1024/2048/4096) and make sure the link MTU supports it; the transport refuses instead of fragmenting.
- **Source:** `core/transport/roce_transport.cpp`
