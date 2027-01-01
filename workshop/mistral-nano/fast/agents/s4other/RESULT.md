# Track 4 Offline Preparation Result (`s4other`)

Strictly offline (`VJ_ALLOW_GPU=0`), CPU-only preparation of Card0-ready isolated C++ benchmarks vs golden for `M=10, 20, 30` (`runs=10` where applicable). No GPU, no `gpuq`, no subagents, no network, no edits outside `/srv/dev-bulk/builds/m5n/fast/agents/s4other`. **No performance claims are made.** All `.co` kernels are exact unmodified copies of existing binaries (no new kernels, no kernel edits).

## Reused Kernel Binaries (Exact SHA-256 Copies)

| Benchmark | File | Source (read-only) | SHA-256 | Strict Gate (`vj_strict_gate.py`) |
|---|---|---|---|---|
| `stageone` | `stageone/stock.co` | `B/joint/stageone/test/stock.co` | `0e732154295de4ca665d1104ee595f51412932df04d13f54d65950f53296a8a5` | `29 VGPR, 61 SGPR, 2864 LDS, 0 SCR/FLAT/MUL32/BFE64` — `PASS(<=40 6-wave)` |
| `stageone` | `stageone/stage.co` | `B/joint/stageone/test/stage.co` | `a40cc915c8404b6b0a226b8d21920158a0583ff81947bb8de8ad9d7557054e8a` | `22 VGPR, 74 SGPR, 16 LDS, 0 SCR/FLAT/MUL32/BFE64` — `PASS(<=40 6-wave)` |
| `recur` | `recur/stock.co` | `B/joint/scalar/stock.co` | `0e732154295de4ca665d1104ee595f51412932df04d13f54d65950f53296a8a5` | (pre-step conv kernel; gated under `stageone`) |
| `recur` | `recur/recur.co` | `B/joint/scalar/recur.co` | `6cc7afc7e5ed5b551e4f5f93aa565574dfacb1d69d7601eeafd118007df9b81e` | `35 VGPR, 48 SGPR, 2832 LDS, 0 SCR/FLAT/MUL32/BFE64` — `PASS(<=40 6-wave)` |
| `recur` | `recur/alt.co` | `B/joint/recur/tmp/stage.co` | `eb3e375f177a6bed8d68bb41b41391ef56f03f8b3d6e5c9e9d03800e0cfd4629` | `39 VGPR, 79 SGPR, 2048 LDS, 0 SCR/FLAT/MUL32/BFE64` — `PASS(<=40 6-wave)` |
| `latent` | `latent/stock.co` | `B/joint/latent/test/stock.co` | `3457191bdd0fa09be1d990aec324a652b59dac8020ccee6585168d20cd52602e` | `47 VGPR, 80 SGPR, 5120 LDS, 0 SCR/FLAT, 91 MUL32, 0 BFE64` — `PASS(5-wave >40)` |
| `latent` | `latent/latent.co` | `B/joint/latent/test/latent.co` | `cadeb7343d615caf1cdee47ec59f52b40167549da4761df762ae1ceff47e5bb2` | `39 VGPR, 31 SGPR, 48 LDS, 0 SCR/FLAT/MUL32/BFE64` — `PASS(<=40 6-wave)` |
| all | `*/flush.co` | `B/joint/{stageone/test,scalar,latent/test}/flush.co` | `12b2bf1767a36e4d72165b5cdf73f039ad8204fe0cbad24aae0ab6b390829b0c` | 64 MiB L2 flush kernel (used only in `screen` mode) |

Verified kernel source identity: `diff -u` confirmed `B/joint/stageone/stage.hip == P/ops/kernels/m5n/vj_m5n_conv_parallel.hip`, `B/joint/recur/stage.hip == P/ops/kernels/m5n/vj_m5n_recur64.hip`, and `B/joint/latent/test/latent.hip == P/ops/kernels/m5n/vj_m5n_latent_row.hip` (0 lines diff). Also verified `B/joint/recur/tmp/stage.co == B/joint/scalar/alt.co` byte-for-byte.

## Built Deliverables & Checksums

All three harnesses were compiled **sequentially** (one compiler at a time) through `bash "$B/verified-build"` with `PROTECTED.sha256` intact (`1737/1737`, `rc=0`):

- [card-track4](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/card-track4) — Card0-ready script (`gpuq verify`, `sha256sum --quiet -c`, `iron.log` & `gate.log` checks, `all|stageone|recur|latent`, `TRACK4_M="10 20 30"`). **Not executed on GPU.**
- `stageone/`:
  - Sources: [probe.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/probe.cpp), [replay.hpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/replay.hpp), [cases.hpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/cases.hpp), [capture.hpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/capture.hpp), [emu.hpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/emu.hpp)
  - Binary: `stageone/probe` (`efc803c2825877a95adf9e6db0d620949f018f48b1d3a93592c002dab7baa744`)
  - Logs: [build.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/build.log) (`RSS_KB=327884`), [gate.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/gate.log), [iron.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/iron.log), [screen.sha256](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/screen.sha256), [cpu.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/stageone/cpu.log), `sim-m{10,20,30}-r10.{log,json}`
- `recur/`:
  - Sources: [probe.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/recur/probe.cpp) (reuses `stageone/{replay,emu,cases,capture}.hpp`)
  - Binary: `recur/probe` (`43cb2ab30637fa74ad383b2b22f06442f1261b6acf3521cc6603c27f3b04e9e4`)
  - Logs: [build.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/recur/build.log) (`RSS_KB=328064`), [gate.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/recur/gate.log), [iron.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/recur/iron.log), [screen.sha256](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/recur/screen.sha256), [cpu.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/recur/cpu.log), `sim-m{10,20,30}-r10.{log,json}`, [sim-m10-r10-log1pf-sim-limit.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/recur/sim-m10-r10-log1pf-sim-limit.log)
- `latent/`:
  - Sources: [probe.cpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/latent/probe.cpp), [replay.hpp](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/latent/replay.hpp)
  - Binary: `latent/probe` (`193872f82d747569c09e0ca06ba6351484b966822caa7939190ac44541cd4943`)
  - Logs: [build.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/latent/build.log) (`RSS_KB=205160`), [gate.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/latent/gate.log), [iron.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/latent/iron.log), [screen.sha256](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/latent/screen.sha256), `cpu-m{10,20,30}.log`, [cpu-extra.log](file:///srv/dev-bulk/builds/m5n/fast/agents/s4other/latent/cpu-extra.log), `sim-m{10,20,30}.{log,json}`

## Verification Summary (Real Captures, Peak RSS ≤ 328 MiB / 900 MiB Limit)

### 1. Real Captures Used
- `stageone` and `recur`: `B/bench/8192-prose.taps` (257 records, 288 tokens; first 64 tokens read) + GGUF `blk.21` Q8_0/F32 weights (`NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf`, rank 0).
- `latent`: `R/work/ten100.xSt4H2/blk10.bin` (7 samples: M=10, 16, 20, 30, 10, 20, 30) + GGUF `blk.10` MXFP4/F32 weights. `sim` and `card-track4` use `sample=6` (M=30 truncated to M=10/20/30, matching `B/joint/pmc/card-latent`); `cpu-extra.log` also verifies exact-width samples `0, 2, 3` and ranks `1` (padded) and `2` (plain).

### 2. CPU Parity
- `stageone` (`cpu.log`): 75 cases (`M=1..30`, incl. `M=10/20/30 runs=10` and `runs=1`, ring wraps, 20-bit positions, sparse lanes), 6,448,640 outputs, stock/stage ucontext emulator (fwd/rev/shuf) **byte-wise + guards PASS**, peak RSS `228720 KiB` (~223 MiB).
- `recur` (`cpu.log`): `bounds PASS` for `M=1/10/12/20/30`, `runs=1/2/4/10`; 14 CPU oracle configs (M=10/20/30 r10 at `pos=0, 6, 7, max_p` + `M=30 r1` multi-chunk, both softplus branches `dt=0.125, neg=-0.5` and `dt=21.0, neg=-0.025`), worst fp32-vs-fp64 error **`5.53e-09` ≤ `2e-5`**, peak RSS `134144 KiB` (~131 MiB).
- `latent` (`cpu-m{10,20,30}.log`, `cpu-extra.log`): `bounds PASS M2..30 rows=1344/1376 lf=0/256/512 plain/padded (Q8 only, never INT8)`; adversarial checks (`-0.0f`, zero-scale, cancellation, padded) **PASS**; `sample=6` M=10/20/30 + exact samples `0, 2, 3` + rank `1` padded / rank `2` plain **PASS** (100/200/300 slots, all 3 ranks), peak RSS ≤ `196632 KiB` (~192 MiB).

### 3. Offline Simulator (`irongate/sim/forecast`, NOT performance claims)
- `stageone`:
  - `M=10, runs=10` (`sim-m10-r10.log`): byte-wise stock vs stage + rings vs CPU + guards **PASS**, `max_rel_vs_cpu=9.03e-08`, `live_guard=IN_RANGE`, RSS `67216 KiB`.
  - `M=20, runs=10` (`sim-m20-r10.log`): byte-wise **PASS**, `max_rel_vs_cpu=4.57e-08`, `live_guard=OUT_OF_RANGE_M_GT_12`, RSS `70180 KiB`.
  - `M=30, runs=10` (`sim-m30-r10.log`): byte-wise **PASS**, `max_rel_vs_cpu=7.77e-08`, `live_guard=OUT_OF_RANGE_M_GT_12`, RSS `73312 KiB`.
- `recur` (`dt=21.0, neg=-0.025`, `z>20` branch only — see Limitations):
  - `M=10, runs=10` (`sim-m10-r10.log`): `EXACT S+Y+conv guards CPU max<=2e-5` (`S=1.19e-07 Y=3.73e-09 fp64=2.29e-09`), `live_guard=IN_RANGE`, RSS `158876 KiB`.
  - `M=20, runs=10` (`sim-m20-r10.log`): `EXACT S+Y+conv guards CPU max<=2e-5` (`S=8.94e-08 Y=2.79e-09 fp64=2.97e-09`), `live_guard=OUT_OF_RANGE_M_GT_12`, RSS `159464 KiB`.
  - `M=30, runs=10` (`sim-m30-r10.log`): `EXACT S+Y+conv guards CPU max<=2e-5` (`S=1.19e-07 Y=3.73e-09 fp64=4.86e-09`), `live_guard=OUT_OF_RANGE_M_GT_12`, RSS `159844 KiB`.
- `latent` (`sample=6, rank=0, plain`, Q8-only, simulated local peers):
  - `M=10` (`sim-m10.log`): stock and latent bitwise **PASS** vs CPU oracle, guards **PASS**, RSS `169752 KiB`.
  - `M=20` (`sim-m20.log`): stock and latent bitwise **PASS** vs CPU oracle, guards **PASS**, RSS `180972 KiB`.
  - `M=30` (`sim-m30.log`): stock and latent bitwise **PASS** vs CPU oracle, guards **PASS**, RSS `192152 KiB`.

## Applicability Matrix & Explicit Exclusions

1. **Live engine dispatch guard (`M <= 12`)**: In `P/tools/m5n/vj_m5n_engine.cpp`, lines `2502` (`stageone`/`recur`) and `2397` (`latent`) currently restrict dispatch to `M <= 12`.
   - `M=10`: **IN_RANGE** (live-dispatched + kernel-valid).
   - `M=20, M=30`: **OUT_OF_RANGE_M_GT_12** (kernel ABI/bounds/sim PASS, but **not dispatched** by the current live engine without raising the guard).
2. **`latent` INT8**: **EXCLUDED** — `vj_m5n_up_lat_fast_m4` is Q8-only (`kSegQ8Out`, `!use_int8`).
3. **`latent` `down_chunks() > 1`**: **EXCLUDED** — `latent.hip` hardcodes `reduce_row<1, true>` (`nchunk=1`).
4. **`latent` `runs=10`**: **N/A** — `vj_m5n_up_lat_fast_m4` is token-parallel (`gridDim.x = M`); `UpLatFastKA` has no `LaneRows` or `runs` field.
5. **`latent` non-cell `ar_sum` fallback (`kArCap = 16384`)**: **EXCLUDED for `M >= 22`** — `ar.count = M * 768 = 23040 > 16384` at `M=30`; only `ar_cells<3>` (`a.tag != kNoTag`) applies (and `kExchangeTiles = max(kLaneMaxRows, kCellTiles) = 30` in `vj_m5n_engine.cpp:446`).
6. **`recur` `z <= 20.0f` (`log1pf`) simulator proof**: **EXCLUDED from `mi50-sim` proof** — `irongate/sim/forecast` reports unknown instruction (`v_frexp`) at PCs `6692` and `7164` (`sim-m10-r10-log1pf-sim-limit.log`, rc=70; matches pre-existing `B/joint/scalar/unknown-frexp.log`). Offline `sim` covers `dt=21.0, neg=-0.025` (`z>20`) only; CPU oracle covers both branches; `card-track4` runs `dt=0.125, neg=-0.5` on Card 0.
7. **`recur` `final_only` mode (`gdp.pos == ~0u`)**: **EXCLUDED** (not tested).
8. **`stageone` non-GDP branches**: **EXCLUDED** (only GDP head branch `g < gdp_wgs` is tested; layernorm, quant, kv_append, attn_q excluded).
9. **`stageone` `m >= 6` prefix-barrier branch in `runs=10` card screen**: With `runs=10` and `M=10/20/30`, run lengths are `1/2/3` (`m <= 5` branch). `m >= 6` (up to `M=30, runs=1`) is covered in `stageone/cpu.log` only, not in `card-track4`.
10. **Formal speed proofs**: **INCOMPLETE / NONE** — all three copied `iron.log` files report `1 of 1 functions keep every compiler rule; findings: {}; speed proof: none (no Nano baseline in the prover)`.

## Limitations & Disclosures

- **No hardware execution**: Card 0 was never touched; `card-track4` has only been syntax-checked (`bash -n`), not executed.
- **No real peer traffic in `latent`**: `tx_dev`/`rx_dev` emulate peer BAR0 writes in local device memory; results do not measure multi-card PCIe traffic.
- **Disclosed synthetic inputs**:
  - `stageone`: `proj` tail `[5632..6144)` qNaN guard; `conv_ring` init (captured stream for `pos>0`, unique qNaN sentinels for `pos==0`); deterministic `LaneRows` schedules.
  - `recur`: gate prefix `ab`, `dt_bias`, `neg_exp_a`, `s_ring` init, and `proj` tail `[5632..6144)` match `B/joint/scalar/probe.cpp`.
  - `latent`: deterministic router weights `rw` scaled to `3.16f` and `tag=1`, matching `B/joint/latent/test/probe.cpp`.
- **No `maintain.py bug` report emitted**: Left uncalled to strictly obey the write-only-under-`s4other` constraint; `mi50-sim`'s missing `v_frexp` instruction is recorded in `recur/sim-m10-r10-log1pf-sim-limit.log` (already seen in `B/joint/scalar/unknown-frexp.log`).
- **Peak memory stayed far below 900 MiB** across every step (max recorded `328064 KiB` ≈ `320.4 MiB` during `recur` compilation).
