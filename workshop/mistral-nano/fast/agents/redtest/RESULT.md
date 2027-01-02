# Redtest (`collapse`) Standalone CPU Oracle & gfx906 HIP Probe

Strictly offline deliverable prepared under `/srv/dev-bulk/builds/m5n/fast/agents/redtest` (`VJ_ALLOW_GPU=0`; no GPU, simulator, network, CMake trees, or live/source edits). No performance claims.

## Files

- [candidate.hip](file:///srv/dev-bulk/builds/m5n/fast/agents/redtest/candidate.hip) — initial substitute target, byte-identical to [stock.hip](file:///srv/dev-bulk/builds/m5n/fast/agents/redtest/stock.hip) (`collapse(const GemvSetFastKA)` prototype).
- [oracle_common.hpp](file:///srv/dev-bulk/builds/m5n/fast/agents/redtest/oracle_common.hpp) — shared fixture loader and layout builder reusing `/srv/dev/projects/m5n-fast/tests/m5n_once/fixture.hpp` (`diag/real20.bin`, `ten100.xSt4H2/route.bin`), generating real `S=4`/`S=8` partials in ascending 32-element blocks (`u=0..95`), exact ordered binary-tree reference (`(a[0]+a[2])+(a[1]+a[3])`, with `a[j]+=a[j+4]` first for `S=8`), non-256-aligned offsets, strides, multi-segment layouts, and canary regions (`y` poisoned `0x55`/`0xaa`, `y_xd` canaries `0xffffffff`).
- [cpu_oracle.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/redtest/cpu_oracle.cpp) — standalone CPU scalar oracle testing `S=4,8`, `M=2..12`, `real0` (`row_offset=0`), `real_tail` (`row_offset=20-M`), `route0`, 4 layouts (`{256}`, `{300}`, `{192,320,64,513,257}`, `{1024,3072,1536,512,768}` for `S=4` / `{1024,3072,1536,512}` for `S=8`), and 2 poison patterns (`0x55`, `0xaa`).
- [probe.hip](file:///srv/dev-bulk/builds/m5n/fast/agents/redtest/probe.hip) — gfx906 HIP microbench probe comparing `stock` vs `candidate` (`collapse` loaded via `hipModuleLoad`/`hipModuleLaunchKernel`). Default build is cold 64 MiB `scrub` alternating 41 measured pairs (+2 warmup) reporting median/paired_delta/p10/p90 `us`; `-DPROBE_ONLY` builds a single-pair simulator probe (`FAKEKFD_FD` required, default `{192,64}` multisegment). Both modes verify bitwise equality of all `y` outputs and all `y`/`y_xd` canaries.
- [compile.sh](file:///srv/dev-bulk/builds/m5n/fast/agents/redtest/compile.sh) — sequential single-process compile script wrapping every compile in `bash "$B/verified-build"`. Supports `all`, `cpu`, `co [4|8|all]`, `probe [4|8|all]`, `probe_only [4|8|all]`.
- Built binaries & code objects:
  - `cpu_oracle`
  - `stock_s4.co`, `cand_s4.co` (and `.hsaco`)
  - `stock_s8.co`, `cand_s8.co` (and `.hsaco`)
  - `probe` (one compiled cold 64 MiB host/HIP probe)
- Verification logs (outside `tmp`):
  - [compile_cpu.log](file:///srv/dev-bulk/builds/m5n/fast/agents/redtest/compile_cpu.log)
  - [cpu_oracle.log](file:///srv/dev-bulk/builds/m5n/fast/agents/redtest/cpu_oracle.log)
  - [compile_probe.log](file:///srv/dev-bulk/builds/m5n/fast/agents/redtest/compile_probe.log)

## Verification Performed

1. `VJ_ALLOW_GPU=0 bash ./compile.sh cpu` -> `1737/1737` `PROTECTED.sha256` pass (`redtest-cpu build rc=0`).
2. `VJ_ALLOW_GPU=0 ./cpu_oracle /srv/dev-bulk/builds/m5n/release/work` -> `ALL PASS CPU scalar oracle: 264 cases (S=4,8; M=2..12; offsets/strides/canaries/multisegment bitwise exact)`.
3. `cmp stock.hip candidate.hip` -> byte-identical (`sha256: d7b15fb5e8ddcf5c126a4777886ea329af8d72bbb076590664071536effc8b4a`).
4. `VJ_ALLOW_GPU=0 bash ./compile.sh probe` -> sequential builds all passed `1737/1737` `PROTECTED.sha256` (`redtest-stock_s4`, `redtest-cand_s4`, `redtest-stock_s8`, `redtest-cand_s8`, `redtest-probe-cold`, all `rc=0`).
5. `cmp stock_s4.co cand_s4.co` and `cmp stock_s8.co cand_s8.co` -> byte-identical.
6. No GPU or simulator runs were executed (`probe` was compiled only, not executed; `probe_only` was not compiled).

## Coordinator Commands (for future substitute `candidate.hip`)

```bash
cd /srv/dev-bulk/builds/m5n/fast/agents/redtest
# Rebuild code objects + probes after replacing candidate.hip:
VJ_ALLOW_GPU=0 bash ./compile.sh all

# Strict gates on candidate code objects:
python3 -B /srv/dev/projects/m5n-fast/tools/vj_strict_gate.py \
  --max-vgpr 48 --src candidate.hip \
  --kernarg-map /srv/dev/projects/m5n-fast/tools/m5n/compact_abi.txt \
  cand_s4.co cand_s8.co

# Simulator single-pair check (inside fakekfd env):
./probe_only /srv/dev-bulk/builds/m5n/release/work 4 real 4

# Hardware cold 64MiB 41-pair check (inside authorized gpuq with VJ_ALLOW_GPU=1):
./probe /srv/dev-bulk/builds/m5n/release/work 4 real 4
```
