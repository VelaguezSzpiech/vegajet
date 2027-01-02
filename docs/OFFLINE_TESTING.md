# Testing VegaJet without an MI50

For cloud agents and contributors. Everything here runs on an x86-64 Linux CPU.

## Setup
```bash
sudo apt-get install -y cmake ninja-build g++ llvm python3 python3-numpy python3-msgpack zstd
python3 tools/irongate/selftest.py            # simulator against times measured on real cards
for t in tools/iron_rule/tests/test_*.py; do PYTHONPATH=tools/iron_rule python3 "$t"; done
cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON && cmake --build build-cpu -j && ctest --test-dir build-cpu -j4 --output-on-failure
```
IronGate needs an AMDGPU-enabled `llvm-objdump` for instruction checks, and MessagePack for kernel argument metadata. On Ubuntu 24.04, `llvm` supplies the disassembler. If the self-test reports a missing ROCm `llvm-objdump` despite LLVM being installed, the older tool lookup is still in use: see [the portability fix](https://github.com/VelaguezSzpiech/vegajet/pull/15). Do not count passing timing rows as a passing self-test; look for `ALL PASS`. The full host build also needs CMake 3.21+ for presets, a C++23/`_Float16` compiler (GCC 13+ or Clang 15+), and Python with NumPy.

To compile kernels you also need a HIP compiler with the gfx906 target. No GPU is needed:
```bash
sudo apt-get install -y hipcc libamdhip64-dev     # Ubuntu 24.04; the project's own kernels are built with ROCm 6.3 or later
hipcc -O3 --offload-arch=gfx906 --cuda-device-only --no-gpu-bundle-output -o new.hsaco new.hip
```
A different compiler version gives different code. Build the old and the new kernel with the same one.

## Tools
| Question | Tool |
|---|---|
| Was this tried before? | `python3 tools/kb/search.py WORDS [--engine hy41] [--kind dead_end]` |
| Is the idea possible at all? | [`tools/iron_rule`](../tools/iron_rule/README.md) |
| How fast is this compiled kernel, and what limits it? | [`tools/irongate/kernel.py`](../tools/irongate/README.md) |
| How fast is this probe program, and is its output right? | `tools/irongate/forecast PROGRAM ARGS` |
| Where does the time of a real token go? | MRI data, below |
| How did others work here? | [`workshop/`](../workshop/README.md): notes, lessons, handoffs, scripts, skills. Good first read: [the Hy4.1 speed session](../workshop/hy41-speed-session/LESSONS-AND-PLAYBOOK.md) |

## Real timings
Large recordings are assets of the release `workshop-data-20270102`. Get one with `gh release download workshop-data-20270102 -p NAME`, unpack with `tar --zstd -xf NAME`.

| Asset | Content |
|---|---|
| `hy41-mri-raw.tar.zst` | 57 runs of Hy4.1 Flash on three MI50: start and end of every kernel launch, in prefill and decode, at 3K to 491K context, one to four chats. Columns: `MRI_RAW,card,epoch,launch,layer,kernel,part,start,end,phase,mode,width,rows,row`. Ticks are raw GPU timestamps; get their length from the step times in `engine.stdout.log` or compare launches with each other |
| `ds41-step-traces.tar.zst` | DeepSeek V4.1 Flash: every kernel launch of whole steps |
| `gfx906-kernels.tar.zst` | 488 compiled kernel objects of the Hy4.1, DeepSeek and Qwen4 engines with their argument lists, ready for `tools/irongate/kernel.py` |
| `irongate-traces.tar.zst` | 315 recorded kernel launches with 322 measured cases, for `tools/irongate` |
| `workshop-logs.tar.zst` | logs, telemetry, large tables and source variants that belong to `workshop/`, same folder names |

MRI tables of all four engines (per layer, part and kernel) are in [`workshop/mri`](../workshop/mri).

## What you cannot show without a card
Whole-engine speed, exchange between cards, PCIe copies, heat, clock drops and stability. A forecast rejects bad ideas and sizes good ones. Only a paired run on the cards counts as a speedup, and the maintainer does that.
