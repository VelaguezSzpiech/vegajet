<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# VegaJet troubleshooting

One entry per stable error code. The code in the message (`VJ-Exxxx`) is what to search for here; the wording around
it may gain detail between releases. The machine-readable source of truth is
[`docs/errors.json`](errors.json) — this page is checked against it by
`tests/python/test_docs_commands.py`, so a code cannot appear here without existing there, or exist there without an
entry here.

**Always start with `vegajet doctor`.** It turns most of these into a named check with a verdict. `vegajet doctor
--fix` prints the exact fix for every failed rule that has one (dry run by default); `--yes` applies only user-level
files (config, cache directory, systemd user unit) and prints root-level fixes as `run as root: ...`. Nothing in
VegaJet touches VBIOS, power tables, `pp_table`, kernel module parameters or the kernel command line for you.
`vegajet doctor --json` gives the same verdicts to a script, and `vegajet doctor --report` writes the anonymized
inventory.

| Group | Codes |
| :--- | :--- |
| Host, kernel and driver | `VJ-E0001`, `VJ-E0002`, `VJ-E0003`, `VJ-E0030`, `VJ-E0031`, `VJ-E0032`, `VJ-E0033`, `VJ-E0034` |
| Runtime open and memory | `VJ-E0004`, `VJ-E0005`, `VJ-E0006`, `VJ-E0007`, `VJ-E0008`, `VJ-E0009`, `VJ-E0010`, `VJ-E0011` |
| Code objects | `VJ-E0012`, `VJ-E0013`, `VJ-E0014`, `VJ-E0015`, `VJ-E0016` |
| Build flavour | `VJ-E0017`, `VJ-E0018`, `VJ-E0019`, `VJ-E0020` |
| Planning and budgets | `VJ-E0021`, `VJ-E0035`, `VJ-E0036` |
| Model file (GGUF) | `VJ-E0022`, `VJ-E0023`, `VJ-E0024`, `VJ-E0025`, `VJ-E0026` |
| Hardware profile cache | `VJ-E0027`, `VJ-E0028`, `VJ-E0029` |
| Catalog and advisor | `VJ-E0037`, `VJ-E0038`, `VJ-E0039`, `VJ-E0040`, `VJ-E0041` |
| Model download and doctor fix | `VJ-E0042`, `VJ-E0043`, `VJ-E0044`, `VJ-E0045`, `VJ-E0046` |
| Bench and reports | `VJ-E0047`, `VJ-E0048` |
| Stage transport (RoCE) | `VJ-E0049`, `VJ-E0050`, `VJ-E0051`, `VJ-E0052` |

## Host, kernel and driver

### `VJ-E0001` — No permission to open the KFD device

- **Message:** `open(/dev/kfd) failed: Permission denied`
- **Cause:** The user is not in the `render` and `video` groups, or the device ACL does not grant access.
- **Check:** `id -nG` (both groups must appear) and `ls -l /dev/kfd` (group owner and mode `0660`); `vegajet doctor`
  names the owning group and the exact `usermod` line.
- **Fix:** `sudo usermod -aG render,video "$USER"`, then log out and back in — a new terminal inside the same session
  keeps the old groups.

### `VJ-E0002` — KFD device node is missing

- **Message:** `open(/dev/kfd) failed: No such file or directory (device node missing: is the amdgpu driver loaded with KFD?)`
- **Cause:** `amdgpu` is not loaded, the kernel has no KFD, or the card is bound to `vfio-pci`.
- **Check:** `ls -l /dev/kfd`; `lsmod | grep amdgpu`; `dmesg | grep -i kfd`; `lspci -nnk | grep -A3 -i vga`.
- **Fix:** `sudo modprobe amdgpu`; boot a kernel with `CONFIG_HSA_AMD`; unbind `vfio-pci` from the card; rerun
  `vegajet doctor`.

### `VJ-E0003` — No supported gfx906 GPU in the KFD topology

- **Message:** `No gfx906 (90006) GPUs found in /sys/class/kfd/kfd/topology/nodes`
- **Cause:** KFD sees no supported card: it is unsupported, hidden by `vfio`, or the topology is unreadable.
- **Check:** `lspci -nnk | grep -A3 -i vga` for the device ID and the driver in use; `ls
  /sys/class/kfd/kfd/topology/nodes`; `vegajet --gpu list`.
- **Fix:** Unbind `vfio-pci`; confirm the card is MI50 / MI60 / Radeon VII class `gfx906`; one card is enough for the
  CPU tools and `vegajet doctor`, but the qualified engine path wants two 32 GB cards.

### `VJ-E0030` — amdgpu driver is not loaded

- **Message:** `amdgpu driver not loaded (no /sys/module/amdgpu): GPU runs need it, CPU tools do not.`
- **Cause:** The module is not loaded, or the card is bound to another driver.
- **Check:** `lsmod | grep amdgpu`; `ls /sys/module/amdgpu`; `vegajet doctor`.
- **Fix:** `sudo modprobe amdgpu`; check the initramfs and any blacklist in `/etc/modprobe.d/`. The
  `vegajet doctor --fix` module hint is planned; today `doctor` prints the line to run. CPU tools keep working without
  the module.

### `VJ-E0031` — KFD is not exposed by the kernel

- **Message:** `amdgpu is loaded but KFD is not exposed (no /sys/class/kfd/kfd/topology): GPU runs need a kernel built with CONFIG_HSA_AMD.`
- **Cause:** The kernel was built without HSA/KFD support.
- **Check:** `ls /sys/class/kfd/kfd`; `zgrep CONFIG_HSA_AMD /proc/config.gz` (or the matching `/boot/config-*`).
- **Fix:** Boot a kernel built with `CONFIG_HSA_AMD` — the distro generic kernel has it — then rerun `vegajet doctor`.

### `VJ-E0032` — Kernel is too old for the KFD ioctls

- **Message:** `older than 4.19, the KFD GPU-memory ioctls the runtime uses are missing`
- **Cause:** The kernel predates the GPU-memory ioctls VegaJet needs.
- **Check:** `uname -r`; `vegajet doctor --os`.
- **Fix:** Upgrade to Linux 4.19 or newer. The reference rig runs 7.0 and `vegajet doctor --os` checks the 7.0 rule
  set explicitly.

### `VJ-E0033` — Unsafe amdgpu VM flags on the kernel command line

- **Message:** `Unsafe Linux 7.0 VM flag(s) active (<flags>)`
- **Cause:** `amdgpu.vm_block_size` or `amdgpu.vm_size` overrides break the 2 MiB PTE fragment layout.
- **Check:** `cat /proc/cmdline`; `vegajet doctor --os` reports the offending flag by name.
- **Fix:** Remove those flags and keep only `amdgpu.vm_fragment_size=9`; reboot. The `vegajet doctor --fix` command
  never edits the kernel command line, even once it ships — that edit is yours.

### `VJ-E0034` — Host PCIe link stays at Gen1 under load

- **Message:** `Host link stays below 8 GT/s under load`
- **Cause:** The firmware trained the slot at Gen1, ASPM forces a low power state, or the card sits in a weak slot.
- **Check:** `lspci -vv | grep -A2 LnkSta` while a run is active, and `vegajet doctor --live-link --seconds 20` for
  the idle-to-load comparison.
- **Fix:** Set the slot to the highest supported link speed in the BIOS, reseat the card or move it to a Gen3 x16
  slot, and try `pcie_aspm=off`; reboot.

## Runtime open and memory

### `VJ-E0004` — KFD VM acquisition failed

- **Message:** `AMDKFD_IOC_ACQUIRE_VM failed: <strerror>`
- **Cause:** Another process owns the GPU context, or a stale KFD context still holds the VM.
- **Check:** `lsof /dev/kfd`; `pgrep -a vegajet`.
- **Fix:** Stop the other GPU process (the rig queue is single-owner) and retry; reboot if the context is stuck.

### `VJ-E0005` — KFD aperture query failed

- **Message:** `AMDKFD_IOC_GET_PROCESS_APERTURES_NEW (count|fill) failed`
- **Cause:** The kernel is too old for the ioctl, or the KFD file descriptor is not usable.
- **Check:** `uname -r`; `id -nG`; `vegajet doctor`.
- **Fix:** Use Linux 4.19 or newer and confirm the `render`/`video` groups; the planned
  `vegajet doctor --fix` action only prints the group hint.

### `VJ-E0006` — VRAM buffer allocation failed

- **Message:** `VRAM 512 MiB BO alloc failed: <strerror>`
- **Cause:** VRAM is exhausted or fragmented, usually by another process or an oversized context.
- **Check:** `vegajet plan "$MODEL" --gpus 2 --vram 32 --ctx 8192`; `vegajet top --sysfs` for per-card memory.
- **Fix:** Stop other GPU jobs, lower `--ctx` or the arena size, or choose a smaller quant; retry.

### `VJ-E0007` — Mapping a buffer to the GPU failed

- **Message:** `VRAM chunk MAP_MEMORY_TO_GPU failed`
- **Cause:** KFD rejected the mapping, often from a mixed-ISA group or an invalid VM range.
- **Check:** `vegajet doctor`; `dmesg -T | grep -i -E 'amdgpu|kfd' | tail -20`.
- **Fix:** Keep one ISA per tensor-parallel group, then rebuild the step plan (`vegajet plan "$MODEL" --matrix`).

### `VJ-E0008` — AQL queue creation failed

- **Message:** `Failed to create AQL queue on GPU <n>`
- **Cause:** The GPU has no free queue slots, or the firmware/driver rejected the queue.
- **Check:** `pgrep -a vegajet`; `ls /sys/class/kfd/kfd/processes`.
- **Fix:** Close other GPU processes and retry; reboot if the ring is stuck.

### `VJ-E0009` — Pinned staging arena allocation failed

- **Message:** `Failed to allocate pinned USERPTR staging arena`
- **Cause:** The process memlock limit is too low for the pinned host arena.
- **Check:** `ulimit -l`; `systemctl --user show vegajet.service -p LimitMEMLOCK`.
- **Fix:** Raise `LimitMEMLOCK` in the unit (see `packaging/systemd/vegajet.service`) or `ulimit -l` to at least the
  staging size, then restart the process.

### `VJ-E0010` — GPU virtual address space exhausted

- **Message:** `GPUVM VA space exhausted for VRAM arena`
- **Cause:** Too many allocations or long-lived VA fragmentation in one process.
- **Check:** `vegajet doctor`; the process uptime and its reload history in the server log.
- **Fix:** Restart the process, use a smaller arena or fewer contexts, and avoid repeated reloads in one process.

### `VJ-E0011` — Code-object GTT mapping failed

- **Message:** `mmap(code GTT) failed`
- **Cause:** The mapping was refused, typically under host memory pressure or after a driver error.
- **Check:** `free -g`; `dmesg -T | grep -i -E 'gtt|amdgpu' | tail -20`.
- **Fix:** Free host memory, restart the process and retry; a GTT error in `dmesg` usually needs a reboot.

## Code objects

### `VJ-E0012` — Code-object gate rejected a kernel

- **Message:** `FATAL: code-object gate: <why> in <hsaco>`
- **Cause:** A kernel uses a private segment or scratch, or is not listed in `ops/kernels/hsaco_gates.txt`.
- **Check:** `cat ops/kernels/hsaco_gates.txt`; `python3 tools/hsaco_audit.py build/gpu-gfx906`.
- **Fix:** Rebuild the kernels with the gated LLVM and regenerate the bundle; never ship a kernel that spills.

### `VJ-E0013` — No kernel descriptors in the code object

- **Message:** `No .kd kernel descriptors found in <hsaco>`
- **Cause:** The file is not a VegaJet code object, or was built for another target.
- **Check:** `llvm-objdump -h <bundle>.hsaco`; the `SHA256SUMS` next to the bundle.
- **Fix:** Use the `.hsaco` set that matches the release and verify its manifest before loading.

### `VJ-E0014` — Code object cannot be opened

- **Message:** `Cannot open .hsaco: <path>`
- **Cause:** The file is missing or not readable by the service user.
- **Check:** `ls -l "$VEGAJET_HSACO_DIR"`.
- **Fix:** Point `VEGAJET_HSACO_DIR` at the bundle directory and make it readable; verify `SHA256SUMS`.

### `VJ-E0015` — Code object is not a valid ELF

- **Message:** `<path> is not a valid unbundled ELF .hsaco`
- **Cause:** The file is truncated, corrupt, or a bundled/foreign object.
- **Check:** `file <bundle>.hsaco`; `sha256sum -c SHA256SUMS` in the bundle directory.
- **Fix:** Re-download or rebuild the bundle and verify its manifest before loading.

### `VJ-E0016` — Code object has no loadable segments

- **Message:** `<path> has no PT_LOAD segments`
- **Cause:** The object was linked for the wrong target, or stripped incorrectly.
- **Check:** `llvm-objdump -p <bundle>.hsaco | grep PT_LOAD`.
- **Fix:** Rebuild for `gfx906` with the release toolchain and regenerate the bundle.

## Build flavour

### `VJ-E0017` — Runtime API used before init

- **Message:** `Runtime is not open`
- **Cause:** A load/execute/reload call ran before the KFD runtime opened the device.
- **Check:** The command that produced it; on a CPU-only build only `plan`, `inspect`, `doctor`, `serve --mock`, `top`
  and `chat` are complete.
- **Fix:** Open the runtime first, or stay on the planning paths; this is a code path bug if it happens from the CLI.

### `VJ-E0018` — GPU path in a CPU-only build

- **Message:** `VegaJet was built with VEGAJET_CPU_ONLY=ON; the KFD runtime is disabled`
- **Cause:** The binary was configured CPU-only, so it cannot open the GPU.
- **Check:** `grep VEGAJET_CPU_ONLY build/cpu-release/CMakeCache.txt`.
- **Fix:** Reconfigure with `-DVEGAJET_CPU_ONLY=OFF` (the `gpu-gfx906` preset) and rebuild on a host with the ROCm
  toolchain.

### `VJ-E0019` — Execution requested in a CPU-only build

- **Message:** `step plans cannot execute in a CPU-only build`
- **Cause:** A GPU execution path was invoked in a CPU-only build.
- **Check:** `vegajet --version` and the preset used for the build; `vegajet plan "$MODEL" --gpus 2 --vram 32` is the
  CPU path.
- **Fix:** Use `vegajet plan` / the fit advisor for CPU planning, or rebuild with `-DVEGAJET_CPU_ONLY=OFF`.

### `VJ-E0020` — Code-object load in a CPU-only build

- **Message:** `code objects cannot be loaded in a CPU-only build`
- **Cause:** The runtime is disabled, so code objects cannot be mapped.
- **Check:** `grep VEGAJET_CPU_ONLY build/cpu-release/CMakeCache.txt`.
- **Fix:** Rebuild with `-DVEGAJET_CPU_ONLY=OFF` for GPU execution.

## Planning and budgets

### `VJ-E0021` — Arena does not fit the detected cards

- **Message:** `<size> allocation exceeds usable VRAM (<budget>)`
- **Cause:** The requested arena, KV cache and workspace are larger than the cards can hold.
- **Check:** `vegajet plan "$MODEL" --gpus 2 --vram 32` for the breakdown, or `vegajet plan "$MODEL" --matrix` to see
  what another card would buy.
- **Fix:** Add cards, lower `--ctx`, choose a smaller quant, or prune; `python3 tools/vegajet_fit.py --cards
  mi50-32:3 --goal coding` ranks the models that fit.

### `VJ-E0035` — Unknown CLI command

- **Message:** `unknown command <name>`
- **Cause:** The subcommand is misspelled or not present in this build.
- **Check:** `vegajet --help`.
- **Fix:** Use one of `inspect`, `plan`, `autocut`, `bench`, `run`, `qualify`, `doctor`, `soak`, `serve`, `top`,
  `chat`; see `release/docs/CLI_REFERENCE.md`.

### `VJ-E0036` — Unknown or unsupported card

- **Message:** `unknown gpu '<key>' / unsupported card in hw profile`
- **Cause:** The `--cards` shorthand is misspelled, or the detected card is outside the supported table.
- **Check:** `python3 tools/vegajet_fit.py --help`.
- **Fix:** Use `mi50-32`, `mi50-16`, `mi60`, `pro-vii`, `radeon-vii`, `mi100` or `mi25` with an optional `:N` count, or
  pass the `hw_profile.json`.

## Model file (GGUF)

### `VJ-E0022` — Unsupported GGUF version

- **Message:** `unsupported GGUF version`
- **Cause:** The model file uses a GGUF version this build does not parse.
- **Check:** `vegajet inspect "$MODEL" | head -1`.
- **Fix:** Re-export the model with a supported GGUF writer, or upgrade VegaJet.

### `VJ-E0023` — Truncated GGUF header or table

- **Message:** `truncated header`
- **Cause:** The file is incomplete: an interrupted download or a disk error.
- **Check:** `vegajet inspect "$MODEL"`; compare `sha256sum "$MODEL"` with the published digest.
- **Fix:** Re-download the model and verify its SHA-256 before loading.

### `VJ-E0024` — GGUF alignment is not a power of two

- **Message:** `general.alignment must be a power of two`
- **Cause:** The GGUF metadata is malformed or came from a non-conforming writer.
- **Check:** `vegajet inspect "$MODEL" --all-keys | grep alignment`.
- **Fix:** Re-export the model; reject the file if it came from an untrusted mirror.

### `VJ-E0025` — Implausible GGUF tensor or KV count

- **Message:** `implausible tensor/kv count`
- **Cause:** The header is corrupt or hostile and would allocate unbounded memory.
- **Check:** `vegajet inspect "$MODEL" | head -1`.
- **Fix:** Reject the file, verify its SHA-256 and re-download from a trusted source.

### `VJ-E0026` — GGUF family detection failed

- **Message:** `gguf family detection failed: <detail>`
- **Cause:** The architecture is not supported by the IR, or required metadata is missing.
- **Check:** `vegajet inspect "$MODEL" | head -3`; `python3 tools/vegajet_fit.py --json`.
- **Fix:** Check the catalog and `vegajet fit` support for the family, or convert the model to a supported one.

## Hardware profile cache

### `VJ-E0027` — Hardware profile is not valid JSON

- **Message:** `invalid JSON text`
- **Cause:** The `hw_profile.json` cache was truncated or edited by hand.
- **Check:** `python3 -m json.tool "$HOME/.config/vegajet/hw_profile.json"`.
- **Fix:** Remove the cached `hw_profile.json` and rerun calibration (`vegajet doctor --bench` on a GPU build).

### `VJ-E0028` — Unsupported hardware-profile schema

- **Message:** `unsupported schema <n> (expected 1)`
- **Cause:** The cache was written by a different VegaJet version.
- **Check:** `head -c 200 "$HOME/.config/vegajet/hw_profile.json"`.
- **Fix:** Delete the cached `hw_profile.json` and recalibrate with this binary.

### `VJ-E0029` — Hardware profile field missing or invalid

- **Message:** `missing or invalid "<field>"`
- **Cause:** The JSON is incomplete: a required GPU field is absent or has the wrong type.
- **Check:** `python3 -m json.tool "$HOME/.config/vegajet/hw_profile.json"`.
- **Fix:** Recalibrate to rewrite the profile; do not hand-edit the cache.

## Catalog and advisor

### `VJ-E0037` — Catalog or hardware profile input is invalid

- **Message:** `catalog <path> is not valid JSON / has no "models" array`
- **Cause:** The catalog download was truncated, the path is wrong, or the schema is newer than this build.
- **Check:** `python3 -m json.tool <catalog>`; `python3 tools/vegajet_fit.py --catalog <catalog> --json`.
- **Fix:** Re-download the catalog from the trusted mirror, verify its SHA-256 manifest, and pass it with
  `--catalog`.

### `VJ-E0038` — Catalog SHA-256 mismatch

- **Message:** `catalog SHA-256 mismatch: manifest says <expected>, file is <actual>`
- **Cause:** The catalog was modified in transit, or the manifest belongs to another revision.
- **Check:** `sha256sum <catalog>` against the manifest.
- **Fix:** Do not use the file. Re-download both the catalog and its manifest from the trusted mirror and retry.

### `VJ-E0039` — Catalog signature required but absent

- **Message:** `catalog signature required but no SHA-256 manifest was supplied`
- **Cause:** Strict verification was requested without a manifest or an expected digest.
- **Check:** `python3 tools/vegajet_fit.py --cards mi50-32:3 --require-signature`.
- **Fix:** Pass `--manifest <catalog>.sha256` or `--sha256 <hex>`; with no network, point `--catalog` at a bundled
  snapshot and pass the digest you verified when you fetched it.

### `VJ-E0040` — Catalog model is missing planner dimensions

- **Message:** `catalog model '<id>' is not in the planner and lacks <fields>`
- **Cause:** A new catalog entry omitted layers, experts, active parameters or KV bytes per token.
- **Check:** `python3 tools/vegajet_fit.py --cards mi50-32:3 --json`.
- **Fix:** Fix the catalog entry (see `docs/specs/catalog.example.json`) or wait for a planner release that knows the
  model.

### `VJ-E0041` — Catalog Ed25519 signature verification failed

- **Message:** `catalog Ed25519 signature does not verify (<detail>)`
- **Cause:** The catalog or its detached signature was modified, the signature names a key id that is not pinned in this
  build, the pinned key is still the shipped placeholder, or the signature file is malformed.
- **Check:** `python3 tools/vegajet_fit.py --cards mi50-32:3 --catalog catalog.json --keys catalog/keys/pinned.json`;
  a `key id` in the message that is absent from the keyring means this build does not pin the signer.
- **Fix:** Do not use the file. Re-download `catalog.json` and `catalog.json.sig` from the trusted mirror and retry; a
  new key id needs a client release that pins it (see `catalog/README.md`). While the shipped key is the placeholder,
  every signature is rejected on purpose, so verify with `--sha256` or `--manifest` until the real key is pinned.

### `VJ-E0042` — Not enough disk space for the model download

- **Message:** `not enough disk space in <dir>: need <n> GiB + margin, free <m> GiB`
- **Cause:** The destination filesystem cannot hold the remaining artifact bytes plus the fixed safety margin.
- **Check:** `df -h <dir>`; the download only starts after this check passes, so nothing was written.
- **Fix:** Free space or pass `--dest` / `--models-dir` on a larger filesystem, then re-run the pull.

### `VJ-E0043` — Downloaded model failed SHA-256 verification

- **Message:** `SHA-256 mismatch for <file>: catalog says <sha>, file is <sha>`
- **Cause:** The transfer was corrupted, a mirror served a different revision, or the catalog entry and the file disagree.
- **Check:** `sha256sum <file>` against the `sha256` field of the signed catalog entry.
- **Fix:** The partial file is deleted so a bad transfer is never resumed. Re-run `python3 tools/vegajet_models.py pull <key>`;
  do not use the file.

### `VJ-E0044` — Model download failed

- **Message:** `GET <url> failed: <detail>`
- **Cause:** Network, proxy or HTTP error, an unexpected status, or a short read from the mirror.
- **Check:** `curl -I <url>` (range support: `Accept-Ranges: bytes`) and the proxy settings.
- **Fix:** Re-run the pull: it resumes from the `.part` file with an HTTP Range request.

### `VJ-E0045` — Model is not in the signed catalog

- **Message:** `model '<key>' is not in the signed catalog`
- **Cause:** The model id is misspelled, the local catalog is older than the model, or `--catalog` points at the wrong file.
- **Check:** `python3 tools/vegajet_models.py list --catalog <catalog> --keys <keyring>`.
- **Fix:** Use a listed id, or update the signed catalog when the model is missing from it.

### `VJ-E0046` — User-level VegaJet files are missing

- **Message:** `no user config at <path> / cache directory missing / systemd user unit not installed`
- **Cause:** First run on this account: the config file, cache directory or systemd user unit has not been created yet.
- **Check:** `vegajet doctor --fix` (dry run) lists the missing paths and their content.
- **Fix:** `vegajet doctor --fix --yes` creates the user-level files; existing files are never overwritten.

### `VJ-E0047` — Bench report file cannot be read or written

- **Message:** `--report/--compare: cannot read|write <path>: <strerror>`
- **Cause:** The path does not exist, its directory is not writable, or `--compare` was given a file that is not a
  `vegajet.bench.v1` JSON scorecard.
- **Check:** `ls -l <path>` and the first bytes of the file: a scorecard starts with `{"schema":"vegajet.bench.v1"`.
- **Fix:** Check the path and permissions; `--report` writes one JSON scorecard and `--compare` reads two. Run again
  from a writable directory.

### `VJ-E0048` — Model file cannot be opened

- **Message:** `cannot open model file <name>: <strerror>`
- **Cause:** The model path is wrong, the file is not readable by this user, or the download did not finish.
- **Check:** `ls -l <model>` and `vegajet inspect <model>`; the inspect command prints the GGUF header when it opens.
- **Fix:** Check the path and file permissions, re-download the model and verify its SHA-256.

### `VJ-E0049` — RoCE verbs library is unavailable

- **Message:** `dlopen(libibverbs.so.1) failed: <dlerror>`
- **Cause:** rdma-core is not installed, the library is not on the loader path, or the process is 32-bit on a
  64-bit-only install. VegaJet resolves libibverbs at run time and never needs the rdma-core headers.
- **Check:** `ldconfig -p | grep ibverbs` and `ldd --version` (same word size as the installed library).
- **Fix:** Install `libibverbs1` from rdma-core, or keep that stage link on TCP; the transport refuses rather than silently changing the wire.

### `VJ-E0050` — No RDMA device for the RoCE transport

- **Message:** `no RDMA device for the RoCE link: <detail>`
- **Cause:** No RoCE-capable NIC, the driver module is not loaded, the configured device name does not exist, or
  soft-RoCE was never created.
- **Check:** `rdma link show` and `ls /sys/class/infiniband` list the ports; the message names the devices the
  provider did list.
- **Fix:** Load the NIC driver (for example `modprobe mlx5_core`) or, as root, add a soft-RoCE port with
  `rdma link add rxe0 type rxe netdev <if>`; otherwise run the stage link on TCP.

### `VJ-E0051` — No RoCEv2 GID on the RDMA port

- **Message:** `no RoCEv2 GID on <device> port <n>`
- **Cause:** The port is InfiniBand (not RoCE), its GID table only holds RoCEv1 link-local entries, or the
  configured GID index is not the RoCEv2 (IPv4-mapped) entry.
- **Check:** `show_gids` prints the table per device and port; a RoCEv2 entry is IPv4-mapped (`10.x.y.z`).
- **Fix:** Use an Ethernet/RoCE port and leave the GID index unset so the transport picks the RoCEv2 entry, or
  select that index explicitly.

### `VJ-E0052` — RoCE path MTU mismatch

- **Message:** `path MTU mismatch: local <n> B, peer <m> B`
- **Cause:** The two ranks configured different path MTUs, or the port negotiated less than the transport asked
  for (for example a 1500 B link MTU with a 4 KiB request).
- **Check:** Compare the `mtu=` in both ranks' startup line and the port's active MTU (`ibv_devinfo -v`).
- **Fix:** Run both ranks with the same `--mtu` (256/512/1024/2048/4096) that the link supports; the transport
  refuses instead of fragmenting.

## Not a `VJ-E` code

`401` responses with a `VJ_UNAUTHORIZED` body mean the server has an API key and the request did not carry it; send it
with `curl --oauth2-bearer "$VEGAJET_API_KEY"` or set the key in your client. A refused non-loopback bind means
`--host` was not passed explicitly: the server will not listen off-host by accident.
