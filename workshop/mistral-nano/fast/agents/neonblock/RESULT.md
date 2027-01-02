# Neon Block Score Patch Result

## Status
**FAILED STRICT GATE** (`FAIL(scratch=68,vgpr_spill=20)`). Stopped immediately after the single allowed `bash compile >gate.log` run as instructed.

## Concrete Files
- [block.hip](/srv/dev-bulk/builds/m5n/fast/agents/neonblock/block.hip) — gfx906 coalesced split-4 (`4 lanes/key`) packed signed int4 `vj_m5n_block_score` implementation using exact `v_dot8_i32_i4` decomposition (`q = 16*q_hi + q_lo + 8`, with shared `-8*sum(k)` via `sdot8(k, 0x88888888)`) and DPP quad reduction (`0xb1`, `0x4e`), preserving the `216`-byte `IdxScoreLanesKA` ABI and exact causal/oracle semantics for both stages.
- [block.co](/srv/dev-bulk/builds/m5n/fast/agents/neonblock/block.co) — unbundled `gfx906` code object produced via `verified-build`.
- [block.isa](/srv/dev-bulk/builds/m5n/fast/agents/neonblock/block.isa) — `llvm-objdump -d --mcpu=gfx906` disassembly of `block.co`.
- [gate.log](/srv/dev-bulk/builds/m5n/fast/agents/neonblock/gate.log) — full output of the single `bash compile` invocation.

## Launch Geometry
- **Grid:** `(M, (nmax + 63) / 64, 1)` — one query per `blockIdx.x`, 64 keys per workgroup (`4` batches x `16` keys/wave, `4` lanes/key covering `131072` keys in `2048` Y-blocks, identical to stock).
- **Block:** `(64, 1, 1)` — single wave64 per workgroup (`__launch_bounds__(64, 6)`), `768` bytes LDS (`256B lq_hi + 256B lq_lo + 256B lscore`).
- **ABI:** `vj_m5n_block_score` kernarg size `216` bytes (`IdxScoreLanesKA`, unchanged).

## Verification (`gate.log`)
Command executed once (offline, `VJ_ALLOW_GPU=0`):
```bash
mkdir -p tmp && P=/srv/dev/projects/m5n-fast B=/srv/dev-bulk/builds/m5n/fast VJ_ALLOW_GPU=0 bash compile >gate.log 2>&1
```

Observed results (`EXIT_CODE=1`):
- `block-1m-neon build rc=0` (`1737/1737` `PROTECTED.sha256` verified)
- `block-1m-extract build rc=0` (`1737/1737` `PROTECTED.sha256` verified)
- Strict gate table:
  - `kernel`: `vj_m5n_block_score`
  - `VGPR`: `40` (cap `<=40`)
  - `SGPR`: `52`
  - `LDS`: `768`
  - `SCR`: `68` (**FAIL**, expected `0`)
  - `TEXT`: `4720` (cap `<=24576`)
  - `FLAT`: `0`
  - `MUL32`: `4` (prologue only)
  - `BFE64`: `0`
  - `STATUS`: `FAIL(scratch=68,vgpr_spill=20)`

## Failure Note
Full 4-batch unrolling of `load_batch`/`score_batch` combined with double-buffered `k0`/`k1` and 4-head unrolling under `__launch_bounds__(64, 6)` allowed LLVM instruction scheduling to keep live values exceeding 40 VGPRs, resulting in 68 bytes of scratch (`vgpr_spill=20`). Per instructions, no second design or recompile was attempted.
