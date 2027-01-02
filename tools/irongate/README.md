# IronGate simulator: MI50 kernel times on any x86 Linux CPU

Executes compiled gfx906 kernels (`.hsaco`) instruction by instruction on the CPU and forecasts their time on an AMD MI50. Needs Python 3, numpy, msgpack, g++ and any LLVM with the AMDGPU target (`llvm` on Ubuntu; set `IRONGATE_OBJDUMP` to select an installed disassembler). No GPU, no ROCm.

```bash
python3 tools/irongate/selftest.py                 # about a minute: does this copy work here, and how exact is it?
python3 tools/irongate/kernel.py CODE.hsaco        # list kernels; with a name and arguments: forecast one
tools/irongate/forecast PROGRAM ARGS...            # run a whole probe program (core/kfd_runtime.cpp or HIP) without a card
```

`selftest.py` replays launches that were **measured on real MI50 cards** and compares. On the development machine the bundled sample gives 59 whole kernels with a mean error of 6.6 % (worst 27.9 %). The full set (322 cases, 5.8 GB unpacked, 74 MB download) is a release asset:

```bash
gh release download data-20270102 -R VelaguezSzpiech/vegajet-workshop -p 'irongate-traces.tar.zst' && mkdir -p ig && tar --zstd -xf irongate-traces.tar.zst -C ig
IRONGATE_DATA=$PWD/ig python3 tools/irongate/selftest.py --all
```

**What a forecast is worth.** It is a forecast, not a measurement. Differences under about 3 % between two versions of a kernel are a tie. It does not cover exchange between cards, host time, PCIe copies, heat or clock drops. Call a result "simulated" in a pull request. Values are really computed, so wrong results, reads outside a buffer and missing `s_waitcnt` are found.

| File | |
|---|---|
| [MODEL.md](MODEL.md) | the hardware rules, accuracy, known misses |
| `cases/` | measured times and compressed traces of the sample |
| `engine.py` | compare every kernel of a traced engine step with the forecast |
| `judge_model.py` | judge a change of the model against the measured cases |
| `bench/` | the single-instruction tests and their measured logs |
| `tests/bounds.sh` | out-of-bounds checks, needs `hipcc` |
