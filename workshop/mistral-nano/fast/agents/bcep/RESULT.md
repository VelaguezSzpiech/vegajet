# Standalone `collapse` + `ep` (`collapse_ep`) Simulator & Cold A/B Harness

## Deliverables
All files live under `/srv/dev-bulk/builds/m5n/fast/agents/bcep`:
- `probe.cpp`: Standalone HIP harness comparing shipped `collapse` + `ep` vs a command-line candidate `.co` (`collapse_ep`).
- `build`: Build script invoking `bash "$B/verified-build" bcep-probe` with standalone `hipcc` (`--offload-arch=gfx906 -O3 -std=c++20`, no CMake trees).
- `probe`: Compiled standalone harness binary.
- `build.log`: Build verification output (`1737/1737 bcep-probe build rc=0`).
- `smoke.log`: CPU oracle self-smoke and CPU simulator (`irongate/sim/forecast`) baseline verification output across all 9 `(M, N)` shapes.
- `sim-baseline.json`: Simulator summary JSON from the baseline smoke run.

## Harness Specification & ABI
- **Baseline (side 0)**:
  1. Shipped `/srv/dev-bulk/builds/m5n/fast/production/q8/long20_b11.co`, symbol `collapse` (`SPLIT_K = 8`): `GemvSetFastKA` with `nseg = 1`, `m = M`, `seg[0].rows = N`, `seg[0].y_stride = out_stride`, `seg[0].y_q_cols = out_stride`, `seg[0].y = d_y`, `seg[0].y_xd = d_partial` (`[8, M, N]`).
  2. Shipped `/srv/dev-bulk/builds/m5n/fast/production/q8/long20_vj_m5n_reg8.co`, symbol `ep`: `GemvSetFastKA` with `nseg = 1`, `m = M`, `seg[0].rows = N`, `seg[0].y_stride = out_stride`, `seg[0].y_q_cols = out_stride`, `seg[0].y = d_y`, `seg[0].y_xq = d_xq`, `seg[0].y_xd = d_xd`.
  - Paths may be overridden via `COLLAPSE_CO` and `EP_CO`.
- **Candidate (side 1)**:
  - Command-line `.co`, symbol `collapse_ep`: same `GemvSetFastKA` (`nseg = 1`) as `ep`, plus `seg[1].y = d_partial` (`[8, M, N]`).
- **Grid & Block**:
  - `grid = (ceil(N / 256), M, 1)`, `block = (256, 1, 1)`.
- **Shapes & Strides**:
  - `M` in `{4, 8, 12}`, `N` in `{1344, 1376, 4096}`.
  - `out_stride = y_stride = y_q_cols = N + 256` for `N in {1344, 1376}` (`1600`, `1632`); `4096` exact for `N == 4096`.
- **Independent CPU Oracle & Guards**:
  - Independent 8-way binary-tree collapse, `crelu2` (`16 * tanhf(max(v, 0) / 16)` squared), and `store_q8_lane` (per-32-element block max, IEEE binary32->binary16->binary32 round-to-nearest-even scale `y_xd`, and `roundf(v * id)` int8 `y_xq`, including `amax == 0` blocks).
  - Bytewise guards on `partial` (read-only), leading/trailing `256 B` guards on `y`, `y_xq`, `y_xd`, and per-row `[N .. out_stride)` / `[N/32 .. out_stride/32)` padding sentinels.
  - Bytewise parity (`memcmp == 0`) between baseline (`collapse` + `ep`) and candidate (`collapse_ep`) on `y`, `y_xq`, `y_xd`, and all guards/padding.
- **Cold Cache A/B Mode (GPU only, `VJ_ALLOW_GPU=1`)**:
  - Alternating 41 cold 64 MiB cache-flush pairs via `/srv/dev-bulk/builds/m5n/fast/joint/post-coll/flush.co` (`cold`, overrideable via `FLUSH_CO`), followed by post-timing bytewise re-verification.

## Invocation
- **Build**:
  ```bash
  cd /srv/dev-bulk/builds/m5n/fast/agents/bcep && bash build
  ```
- **Pure CPU oracle smoke**:
  ```bash
  LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib VJ_ALLOW_GPU=0 ./probe --cpu-oracle-smoke
  ```
- **Simulator baseline smoke (no GPU)**:
  ```bash
  LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib VJ_ALLOW_GPU=0 /srv/dev/projects/irongate/sim/forecast ./probe --baseline-only [M N]
  ```
- **Simulator A/B vs candidate `.co` (no GPU)**:
  ```bash
  LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib VJ_ALLOW_GPU=0 /srv/dev/projects/irongate/sim/forecast ./probe /path/to/candidate.co [M N]
  ```
- **Cold 41-pair GPU A/B (only when GPU authorized, `VJ_ALLOW_GPU=1`)**:
  ```bash
  LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib VJ_ALLOW_GPU=1 ./probe /path/to/candidate.co [M N]
  ```

## Verification Results (No GPU Used)
- Build (`bash build`): PASS (`1737/1737 bcep-probe build rc=0`, see `build.log`).
- `./probe --cpu-oracle-smoke`: PASS (`M=4/8/12 x N=1344/1376/4096`).
- `irongate/sim/forecast ./probe --baseline-only` (all 9 shapes): PASS (`max_y=4.58e-05`, `max_xd=0`, `xq_tie1=0`, all guards and row padding untouched, zero simulator buffer warnings; see `smoke.log`).
