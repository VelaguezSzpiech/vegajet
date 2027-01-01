# Lane 10A — DFly2.1 BAR0 grids (offline)

**CPU and gfx906 code-object checks passed. No device run.** The 2.0–2.3 ms `bind_us` goal is unmeasured. Packet counts are observed from host dispatch callbacks, not a latency prediction. GPU scheduling, physical BAR0 visibility, real timeouts and end-to-end model parity still need hardware verification.

## Integration

`10a.patch` contains 13 source/test changes, including two new HIP translation units. SHA-256: `93fef930974f20f6ce1c5ea0a7e959d60ef9dd4f204c6f9fa5877456a025bba9`. Generated against the initial lane files using the independent `build/base.git` index, since `source/.git` points outside the lane. `git diff --check`, forward `git apply --cached --check` on the baseline and reverse `git apply --check` on the edited tree passed.

`HY41_WIDE_DFLY_BAR0_BATCH=1` requires the existing `HY41_WIDE_DFLY_FULL=1`, `HY41_WIDE_DFLY_FUSED=1`, `HY41_WIDE_DFLY_BATCH=1` chain in wide DFly service. Invalid values fail closed. Unset/0 requires no new symbols or memory and retains the old packet, ticket and doorbell policy. With opt-in, the existing loader must find both new `.hsaco` files from `build/`. A one-request wave uses the original body and copies.

### Production arm: site + duo + skip + wide

Per card, normal wave, excluding the closing AQL completion packet:

| Active N | Exchange packets / tags | Body (incl. results) | Init | Total dispatches | Intermediate `ring(c)` calls |
|---:|---:|---:|---:|---:|---:|
| 2 | 32 → 16 | 119 → 103 | 12 → 1 | 131 → 104 | 8 → 3 |
| 3 | 48 → 16 | 135 → 103 | 18 → 1 | 153 → 104 | 12 → 3 |
| 4 | 64 → 16 | 151 → 103 | 24 → 1 | 175 → 104 | 14 → 3 |

Ten `site`, one `ar_cell`, two `ar_cell_s`, one `pick_cell` and two `pick_cell_s`. Each grid reads `slot[blockIdx.y]` with its own status, stop trailer, data and peer addresses; the three cards and all active slots receive the same stage tag. No arithmetic reduction across slots. The remaining 87 body packets are the existing local grids and paired products. Line and non-site cell arms also tested (127 and 113 body packets respectively).

One 71-group-per-slot init grid copies 192 rotary words and clears five separate 3,456-word tails. `SynthGuard` rechecks every copy span and the grid whitelist. Distinct row validation and private rotary windows precede publication. Packet windows are 9, 40, 40, 15, with one final submit/wait per card; the 2,048-entry AQL/kernarg rings have ample room. All new grids use `barrier=true` and the existing enqueue path, with no change to AGENT/AGENT dispatch policy.

## BAR0 storage and epoch safety

`tools/hy41_engine.cpp` expands `draft_box[c]` itself (`PUBLIC | COHERENT | UNCACHED`, writable VRAM, `map_all_gpus=true`). The original full-BO registration and zeroing cover the suffix. The increment is charged to both the room estimate and the public-byte reservation/committed total, not the private workspace allocator. All sizes below are 4 KiB aligned. The local slab still rounds down to 2 MiB under the aggregate cap.

| Configured width | Extra public bytes/card (site) | Total draft inbox bytes/card (site) |
|---:|---:|---:|
| Off / 1 | 0 | 688,128 |
| 2 | 163,840 | 851,968 |
| 3 | 327,680 | 1,015,808 |
| 4 | 491,520 | 1,179,648 |

Slot zero retains `draft_site_addr` / `draft_cell_addr` / `draft_line_addr`. Slots 1..width−1 follow the solo allocation, with two non-self source indices and two alternating banks per source. Site bank = 1,024 small-cell bytes (128-value correction needs 688 bytes) + 12 waves × 52 live lines × 64 bytes = 40,960. Wave stride is 4,096 for slot zero and 3,328 for the compact slots. The displaced-value load duplicates valid quads for lanes 16–63, never accessing padding past the last wave. Non-site arms allocate 49,152 bytes/bank to fit a 9,216-value cell or line sum: +196,608 bytes/extra slot, +589,824 at width four. Shape and capacity are checked before service.

On 16-bit ticket rollover the enabled path adds one full-inbox clear dispatch and a separate submit/wait per card **before any new peer write**. The solo service path records a rollover too, so a slot dormant for a whole epoch cannot accept its own old ticket. Normal waves do not clear mailboxes. The site receiver streams checked quarters, polling both peers together at hubs, with one 5,000,000-tick deadline per wave, rather than holding all eight vectors live. A validated line remains immutable until bank reuse. Card order, displaced values, FMA order, wave XOR tree and residual commit rule are preserved. Failed receives set status; failed norm blocks write no output/residual. Cell/line exchanges reuse the original HIP routines by reference to avoid a private kernarg array copy.

## Iron Gate

ROCm HIP 6.4, clang 19; `hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20 -I. -Iinclude`. Unbundled the gfx906 ELF with `clang-offload-bundler-18`. `llvm-readelf -n` and `llvm-objdump -h -d --mcpu=gfx906` retained in `build/*.notes` and `build/*.dis`. Metadata independently checked for zero private bytes and zero SGPR/VGPR spills on all nine exports. The two object `.text` sections are **16,064 B** (`bar0`) and **14,824 B** (`site`), including alignment. Also recompiled the affected solo `draft_ex` and existing `draft_batch_ops` TUs.

| `vj_hy41_draft_batch_` suffix | Host KA bytes | VGPR | SGPR | LDS B | Scratch / spills | Symbol text B |
|---|---:|---:|---:|---:|---:|---:|
| site | 480 | 37 | 43 | 2,448 | 0 / 0 | 14,824 |
| ar_cell | 352 | 19 | 35 | 0 | 0 / 0 | 1,884 |
| ar_cell_s | 416 | 19 | 35 | 0 | 0 / 0 | 1,940 |
| pick_cell | 352 | 9 | 20 | 0 | 0 / 0 | 968 |
| pick_cell_s | 416 | 9 | 20 | 0 | 0 / 0 | 1,020 |
| ar | 352 | 26 | 44 | 0 | 0 / 0 | 3,608 |
| pickp | 352 | 28 | 42 | 2,048 | 0 / 0 | 3,448 |
| pick | 352 | 28 | 40 | 0 | 0 / 0 | 2,284 |
| init | 224 | 5 | 12 | 0 | 0 / 0 | 192 |

`tools/vj_strict_gate.py --max-vgpr 40 --max-lds 4096 --require-abi-set` passed with host `sizeof` map (`build/abi.cpp`, `build/kernarg.map`), both new sources scanned, local `vj_isa_scan` and `vj_hsaco_gate` built from this checkout and the updated manifest. Zero flat ops and LDS-direct dword loads. `tools/hy41_hazard_check.py`: 9/9 passed. See `build/gate.log`, `build/hazards.log`. Rebuild from lane root: `(source build/env; hip bar0 && hip site) && bash build/gate`.

## Offline verification

- `tests/test_hy41_draft_batch.cpp`: PASS, N=1..4, TP3 true-position packet differential across three arms, OFF/ON, both banks, compact address formulas, all active rows and unused KA tails, ticket counts, direct and intervening-solo wrap, short BO rejection, bad init span, duplicate rows and rank/status faults. Paired Q8 and one-tile head numerical checks passed, also with `HY41_EMU_GRID_HEAD`. Logs: `build/batch.log`, `build/grid_head.log`.
- `tests/test_hy41_draft_batch_bar0.cpp`: PASS N=2,3,4, **0 ULP** vs solo on simulated three-card exchanges. Three site forms, scaled 128-value and full 9,216-value sums, gated/ungated and line picks, ties, stop words, torn messages (emulator immediate timeout), isolation of the other slots, unchanged failed site outputs, and init canaries. Log: `build/bar0_test.log`. The emulator primes sends in separate passes then restores local inputs; this is not a concurrent PCIe stress test.
- All above compiled with `g++ -std=c++20 -O2 -DHY41_EMU -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -fno-inline -I. -Iinclude -no-pie`; no sanitizer findings on passing runs. `g++ -std=c++20 -I. -Iinclude -DHY41_WITH_PROMPT -fsyntax-only tools/hy41_engine.cpp`: PASS (`build/syntax.log`).

Reproduce the two main sanitizer runs from the lane root:

```bash
source build/env  # enters source/, sets B and the san compiler function
for x in q8 skip site; do san -c tests/hy41_draft_${x}_emu.cpp -o "$B/$x.o"; done
for x in bar0 site; do san -x c++ -c ops/kernels/vj_hy41_draft_batch_$x.hip -o "$B/grid_$x.o"; done
san tests/test_hy41_draft_batch.cpp "$B"/{q8,skip,site}.o -o "$B/test_batch" && "$B/test_batch"
san tests/test_hy41_draft_batch_bar0.cpp "$B"/{grid_bar0,grid_site,skip,site}.o -o "$B/test_bar0" && "$B/test_bar0"
```
