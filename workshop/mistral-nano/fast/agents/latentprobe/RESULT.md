# Standalone HIP Parity & Cold-L2 Harness: `vj_m5n_up_lat_fast_m4`

Offline CPU bounds/oracle verification and host harness build completed under `VJ_ALLOW_GPU=0`. No GPU execution, no forecast (`sim`/`fakekfd`), no kernel edits, and no performance claims.

## Deliverables

All files reside under [`/srv/dev-bulk/builds/m5n/fast/agents/latentprobe`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe):

- [`build`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/build): Isolated build script running every compile and unbundle step through `bash "$B/verified-build"`. Compiles `B/joint/latent/stock.hip` -> `stock.co`, `B/joint/latent/latent.hip` -> `latent.co` (checked with `P/tools/vj_strict_gate.py --max-vgpr 40 --kernarg-map abi --require-abi-set` and byte-compared against `B/joint/latent/latent.co`), `flush.hip` -> `flush.co`, and `probe.cpp` + `P/core/gguf_reader.cpp` -> `probe`.
- [`probe.cpp`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/probe.cpp): Modeled on `B/joint/csafe/probe.cpp`. Implements:
  - Exhaustive CPU bounds check (`bounds()`) across `M = 2..12`, `up.rows in {1344, 1376}`, `lat_first in {0, 256, 512}`, `plain` (`y_stride = y_q_cols = up.rows + 256`) and `padded` (`+64`) strides, `red.nchunk = 1`, `ref = 0..119`.
  - Adversarial CPU oracle check (`adversarial_cpu_checks()`) covering `-0.0f` normalization, zero-scale Q8 rows, cancellation, and padded strides.
  - Real-capture input loader (`Data` reading `blk10.bin` samples `0..6` and `Weights` reading `blk.10.ffn_up_exps.weight`, `blk.10.ffn_down_exps.weight`, and `blk.10.ffn_routed_norm.weight` from GGUF, computing `part[0..2]` on CPU for all 3 ranks and `tokref` / `rw`).
  - Bitwise CPU oracle (`run_oracle`) modeling both `stock.hip` (`base.isa`) and `latent.hip` (`latent.isa`), comparing `ar.tx[0..2]`, `ar.x`, `norm.out`, `up.y_xq`, and `up.y_xd` bit-for-bit.
- [`replay.hpp`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/replay.hpp): Modeled on `B/joint/csafe/replay.hpp`. Implements isolated `hipModuleLaunchKernel` replay (`grid = (M, 1, 1)`, `block = (256, 1, 1)`, `red.nchunk = 1`):
  - Preloads remote peer `ar_cells<3>` expected 64-bit cell words (`ar.rx[p0]`, `ar.rx[p1]`) and peer flags (`ar.flags[0..2]`, `ar.inbox[0..2]`) in distinct local device allocations (`ar.status` guarded and initialized to `0`). No real peer traffic.
  - Poisons all output and guard buffers (`0x55` for `stock`, `0xaa` for `latent`) before each launch and verifies every written byte, interior untouched slice/padding, guard band, and `status == 0` bitwise against the CPU oracle.
  - Short alternating cold-L2 mode (`screen`): flushes 64 MiB via `flush.co` (`cold`) before alternating `AB`/`BA` pairs (default `16` measured pairs after 2 warmup pairs, override via `LATENT_PAIRS`) and reports per-pair and median `hipEventElapsedTime` microseconds without speed claims.
- [`flush.hip`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/flush.hip): 64 MiB global-load L2 flush kernel modeled on `B/joint/cdown/flush.hip`.
- [`cpu-check`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/cpu-check): Runs `./probe cpu` across all `M = 2..12` and `rank = 0, 1, 2` (33 runs, alternating `plain`/`padded`).
- [`run-screen`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/run-screen): Helper wrapper for running `./probe screen` only when explicitly authorized (`VJ_ALLOW_GPU=1`).
- [`abi`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/abi): `vj_m5n_up_lat_fast_m4=320`.
- Compiled artifacts & logs:
  - [`stock.co`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/stock.co) (`sha256: 3457191bdd0fa09be1d990aec324a652b59dac8020ccee6585168d20cd52602e`), [`stock.isa`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/stock.isa)
  - [`latent.co`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/latent.co) (`sha256: dd9865cae38c3f3f23b58d204a0598ac726464de2e16b45aabf894610e477140`), [`latent.isa`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/latent.isa), [`latent.gate`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/latent.gate)
  - [`flush.co`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/flush.co) (`sha256: 12b2bf1767a36e4d72165b5cdf73f039ad8204fe0cbad24aae0ab6b390829b0c`), [`flush.isa`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/flush.isa)
  - [`probe`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/probe) (`sha256: 9bd3bec5b701443be40c74f60e912458f204d5af5bda0a8808b7c0c2b513a1c2`)
  - [`build.log`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/build.log)
  - [`cpu.log`](/srv/dev-bulk/builds/m5n/fast/agents/latentprobe/cpu.log)

## Offline Verification Observed

1. **`bash build 2>&1 | tee build.log`** (`rc=0`):
   - All 7 `bash "$B/verified-build"` steps (`latentprobe-stock-hip`, `latentprobe-stock-unbundle`, `latentprobe-latent-hip`, `latentprobe-latent-unbundle`, `latentprobe-flush-hip`, `latentprobe-flush-unbundle`, `latentprobe-host`) passed with `1737/1737` `PROTECTED.sha256` intact.
   - `vj_strict_gate.py` on `latent.co`: `vj_m5n_up_lat_fast_m4 VGPR=39 SGPR=31 LDS=48 SCR=0 TEXT=3532 FLAT=0 MUL32=0 BFE64=0 PASS(<=40 6-wave)`.
   - `latent.co` matches `B/joint/latent/latent.co` byte-for-byte.
   - `stock.co` ELF metadata: `.vgpr_count: 47`, `.sgpr_count: 80`, `.group_segment_fixed_size: 5120`, `.kernarg_segment_size: 320`, `.private_segment_fixed_size: 0`, `.wavefront_size: 64`.
2. **`./cpu-check 2>&1 | tee cpu.log`** (`rc=0`):
   - All 33 runs (`M = 2..12` x `rank = 0, 1, 2`, alternating `plain` and `padded`) printed `bounds PASS`, `adversarial CPU oracle PASS`, and `CPU oracle PASS` against `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf` and `blk10.bin`.
3. **Offline GPU guard check**:
   - `./probe screen ...` with `VJ_ALLOW_GPU=0` exited with `FAIL screen disabled (VJ_ALLOW_GPU!=1)`.
4. **Integrity check**:
   - `sha256sum --quiet -c /srv/dev-bulk/builds/m5n/fast/PROTECTED.sha256` passed (`1737/1737`).

## Usage

```bash
cd /srv/dev-bulk/builds/m5n/fast/agents/latentprobe

# 1. Build code objects (stock.co, latent.co, flush.co) and host binary (probe):
bash build

# 2. Run offline CPU bounds + real-capture bitwise parity oracle across M=2..12, ranks 0..2:
./cpu-check

# 3. Single CPU case:
./probe cpu \
  /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf \
  /srv/dev-bulk/builds/m5n/release/work/ten100.xSt4H2/blk10.bin \
  4 6 0 plain

# 4. Authorized GPU parity + short alternating cold-L2 local-memory replay (under gpuq, VJ_ALLOW_GPU=1):
VJ_ALLOW_GPU=1 ./run-screen 4 6 0 plain 16
# Optional overrides: STOCK_CO=/path/to/stock.co LATENT_CO=/path/to/latent.co FLUSH_CO=/path/to/flush.co LATENT_PAIRS=16
```
