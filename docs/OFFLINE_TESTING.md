# Testing VegaJet without an MI50

For cloud agents and contributors. Everything here runs on an x86-64 Linux CPU.

## Setup
```bash
sudo apt-get install -y cmake ninja-build g++ llvm python3 python3-jinja2 python3-numpy python3-msgpack zstd
python3 tools/irongate/selftest.py            # simulator against times measured on real cards
for t in tools/iron_rule/tests/test_*.py; do PYTHONPATH=tools/iron_rule python3 "$t"; done
cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON && cmake --build build-cpu -j && ctest --test-dir build-cpu -j4 --output-on-failure
```
IronGate needs an AMDGPU-enabled `llvm-objdump` for instruction checks and MessagePack for kernel argument metadata. On Ubuntu 24.04, `llvm` supplies the disassembler. Use `IRONGATE_OBJDUMP` to select an installed AMDGPU-enabled disassembler when the default lookup is unsuitable. The bundled self-test does not require ROCm. Do not count passing timing rows as a passing self-test; look for `ALL PASS`. The full host build also needs CMake 3.21+ for presets, a C++23/`_Float16` compiler (GCC 13+ or Clang 15+), and Python with NumPy.

To compile kernels you also need a HIP compiler with the gfx906 target. No GPU is needed:
```bash
sudo apt-get install -y hipcc libamdhip64-dev     # Ubuntu 24.04; the project's own kernels are built with ROCm 6.3 or later
HIP_PLATFORM=amd hipcc -O3 --offload-arch=gfx906 --cuda-device-only --no-gpu-bundle-output -o new.hsaco new.hip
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
| How did others work here? | [vegajet-workshop](https://github.com/VelaguezSzpiech/vegajet-workshop): notes, lessons, handoffs, scripts, skills. Good first read: [the Hy4.1 speed session](https://github.com/VelaguezSzpiech/vegajet-workshop/blob/main/hy41-speed-session/LESSONS-AND-PLAYBOOK.md) |

## Real timings
Large recordings are in the release [`data-20270102`](https://github.com/VelaguezSzpiech/vegajet-workshop/releases/tag/data-20270102) of the workshop repository. Clone it and run `./get-data.sh [NAME]`; the files land in `data/`.

| Asset | Content |
|---|---|
| `hy41-mri-raw.tar.zst` | 57 runs of Hy4.1 Flash on three MI50: start and end of every kernel launch, in prefill and decode, at 3K to 491K context, one to four chats. Columns: `MRI_RAW,card,epoch,launch,layer,kernel,part,start,end,phase,mode,width,rows,row`. Ticks are raw GPU timestamps; get their length from the step times in `engine.stdout.log` or compare launches with each other |
| `ds41-step-traces.tar.zst` | DeepSeek V4.1 Flash: every kernel launch of whole steps |
| `gfx906-kernels.tar.zst` | 4,786 compiled kernel objects of the Hy4.1, DeepSeek, Qwen4, Nano and older engines, for `tools/irongate/kernel.py`. `INDEX.tsv` lists them |
| `irongate-traces.tar.zst` | 315 recorded kernel launches with 322 measured cases, for `tools/irongate` |
| `workshop-raw.tar.zst` | Hy4.1 certification wire recordings, million-token launch tables, instruction tables, long telemetry |

MRI tables of all four engines (per layer, part and kernel) are in [`mri/`](https://github.com/VelaguezSzpiech/vegajet-workshop/tree/main/mri).

## HY4 serving boundaries (no sealed bundle required)
Run `python3 -B -m unittest discover -s tests -p 'test_tools_hy41_api.py' -v`.
On Linux this exercises the supported HTTP/SSE host, production parser, native
command/cancellation pipes and `vegajet-run delegate --model hy41`. It copies
the same Python assets that the pack builder installs, but substitutes a tiny
tokenizer vocabulary and a deterministic native worker. It does **not** build
the guarded native pack. Cases cover partial UTF-8, the one-to-four verifier
widths seen in [real HY4 traces](https://github.com/VelaguezSzpiech/vegajet-workshop/blob/99e475aa4336ce03742db85c30f1273f42c58da2/mri/hy41-flash/1227/steps.csv),
client stop accounting and the shared reasoning/answer token budget.

For the upstream parser/template and HTTP/pipe integrity suite, supply the real
[tokenizer JSON at the tested Tencent revision](https://huggingface.co/tencent/Hy4.1-flash/blob/e08355106a4203e212bc512c809912a28d2509ff/tokenizer.json)
(SHA-256 `2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83`):

```bash
HY41_TEST_TOKENIZER=/path/to/tokenizer.json python3 -B tools/hy41/test_tool_integrity.py -v
```

This runs 28 CPU tests; it does not need or fetch inference weights. A synthetic
byte vocabulary cannot stand in for the official tokenizer in template-cache
sizing or special-token controls.

For local qualification, build a **new** pack with the approved sealed inputs;
do not change an installed file, manifest, rig guard or historical workshop
snapshot. Repeat the delegate/client cases on the new pack. The pinned
multislot certification packages have separate integrity and evidence checks.

## What you cannot show without a card
Whole-engine speed, exchange between cards, PCIe copies, heat, clock drops and stability. A forecast rejects bad ideas and sizes good ones. Only a paired run on the cards counts as a speedup, and the maintainer does that.
