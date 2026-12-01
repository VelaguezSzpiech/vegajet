# sdk-v1 KFD ABI policy

`include/vegajet/kfd.h` is the device-only sdk-v1 candidate. Its ABI version is 1,
its ELF symbol version is `VEGAJET_KFD_1`, and the installed library is
`libvegajet-kfd.so.1` (target `vegajet_kfd`). The owner creates the `sdk-v1` tag
only after review and rig qualification; this branch creates no tag. The separate
VJ-221 engine API in `c_api.h` remains a draft and is not exported here.

## Boundary and ownership

The shared object compiles the ops-free `core/kfd_device.hpp` surface and
`core/kfd_runtime.cpp`, plus code-object validation and device helpers. The
source-compatible `kfd::Runtime` facade, `execute`, and `execute_plan` live only
in the engine (`core/kfd_execute.cpp`). No C++ interface is exported or installed.

The C header specifies ownership, external serialization, device ordinal meaning,
struct sizes, borrowed-storage lifetime, and error values. Context creation and
enumeration only snapshot sysfs. Hardware initialization is lazy, using the
existing runtime with a 2 MiB device arena and 4 MiB transfer staging area; the
engine's initialization and dispatch behavior are unchanged. Queues lease the
runtime's single AQL queue per device. A queue permits one dispatch at a time.
Timeout is not cancellation; a failed barrier submission retains its staged
packet and `wait` retries it. Buffers must outlive successful terminal wait.

The CPU-only target `vegajet_kfd_stub` has the same exports and layouts, zero
devices, and explicit UNAVAILABLE for device operations. It never opens a device
node. It is not installed and is not a GPU emulator or evidence of GPU support.

## Gates

```sh
cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON
cmake --build build-cpu --target vegajet_kfd_stub test_kfd_cabi test_kfd_capi_mock \
    test_kfd_device_header test_kfd_arena_tiers vj_kfd_devices -j2
bash tools/abi_check.sh build-cpu/libvegajet_kfd_stub.so.1
ctest --test-dir build-cpu -R '^test_kfd_' --output-on-failure
```

`nm -D --defined-only` must exactly match `abi/vegajet_kfd.symbols`, including
symbol versions and the version node. Unexpected C++ exports fail the gate.
The linker version script is an explicit allowlist, not a wildcard.

When `abigail-tools` is available, the gate also runs `abidw`/`abidiff` against
`abi/vegajet_kfd.abixml`; missing tools print SKIP (the nm gate is still mandatory).
The baseline is generated from the x86-64 CPU stub with GCC debug information,
using `--exported-interfaces-only --no-show-locs --no-corpus-path
--no-comp-dir-path --no-elf-needed --header-file include/vegajet/kfd.h
--drop-private-types`; only the translation-unit path metadata is made relative.
Opaque handle implementations are excluded, but public descriptor layouts and
function signatures are checked. SONAME differences are ignored because the
stub has a deliberately distinct SONAME. Real library SONAME is set by CMake.

Do not refresh the baseline to make an unintended ABI break pass. Changing or
removing a symbol, a descriptor layout, error value, ownership rule, or calling
convention requires explicit owner review and a new major symbol version and
SONAME. New compatible symbols require a reviewed list/baseline update. Public
functions must remain available for at least two minor releases after deprecation.

`ops/rig_jobs/MANUAL_RUN.sh` checks the real library after J0 and enumerates one
selected card through the rig queue. Existing J2 parity/performance/ECC gates
remain required before claiming unchanged GPU behavior or a release ABI freeze.
