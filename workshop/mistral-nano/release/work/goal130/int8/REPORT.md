# M5N standalone INT8 exchange prototype

Base 60b8abcc652fc5c7455b4640245aedd48ed9beef. CPU only. The checkout at inspection differed from the base only in tools/m5n/HANDOFF.md and LEARNED.tsv. Those later entries describe the 60b8abcc profile. No deployment or commits.

**Offline gate PASS. Quality and latency unverified. Keep disabled.** Synthetic FP16 comparisons show appreciable error. This is a lossy change to the standalone exchange. It cannot claim FP16 parity or the requested 0.5 ms saving.

## Wire and synchronization

Each sender computes one FP32 absolute maximum over 3,072 FP32 inputs. Each of 16 waves reduces three values per lane, exchanges half-wave maxima, then contributes one LDS word. After a barrier each 16-lane subgroup reduces those 16 words. Use m = max(peak, 2^-118), scale = m * float(1/127), and signed round-to-nearest-even of x * float(127/m). The floor keeps the inverse finite and the scale normal. Zero rows decode to zero. Nonfinite inputs or magnitudes above 65504 set status and abort the row before publication. Peers use the existing bounded timeout. Reject the entire failed submission.

Within the original 8,192-byte row slot, lane i writes signed bytes for i and i+1024 together at 2i and 2i+1, and for i+2048 at 2048+i. Lane zero writes the FP32 scale at 3072 and the existing 32-bit epoch at 6144. Each rank reconstructs even its own values from bytes and scale. FP32 addition starts at +0 and proceeds in rank order 0,1,2. The original FP32 output stores and write_mix_wg<true> remain.

After peer payload and scale stores, drain VMEM on all waves, synchronize the group, issue the existing system fence and publish release flags. Poll both epochs, propagate timeout uniformly, invalidate L1 and load both remote payloads and scales. The ISA shows coherent vector scale loads and distinct dequantization multiplies before rank additions. CPU checks cannot establish cross-device ordering or progress.

## Host dispatch

* host.patch is an opt-in change to load_kernels in tools/m5n/vj_m5n_engine.cpp. Apply only to an isolated build copy at the base. For the packed M30 host add -DM5N_ROW_INT8 to the host compile flags in build_engine.sh. Put long20_vj_m5n_row_mix_i8.co beside the matching packed modules. K adds long20_ and .co to vj_m5n_row_mix_i8. The symbol is vj_m5n_row_mix_i8. Without the define the FP16 module remains selected. Use one format on all ranks for the process lifetime, fresh cells and separate cache identity.
* Reuse exchange_mix unchanged. The existing row_mix predicate requires compact, lanes > 1, M9..30, fast_m(), cells, half and merged(). Keep half enabled for cell_args. Launch M groups of 1024, dynamic LDS 0, barrier true, unchanged ar_system. Pass MixFastKA (280 bytes) with cell_args(ar_args(k,s.*buf,M*D),layout) and mix(s). Leave fused down, latent, prefill and other widths unchanged.
* Count once before the rank loop for layout kLaneCellClasses + M - 9. Use the full used[layout] epoch and parity bank. Preserve recorded-step rollback, sender slots and kExchangeTiles * 1024 uint64_t stride per sender. Keep Queue submit() in m5n_hsa.hpp with its closing BARRIER_AND SYSTEM acquire and SYSTEM release, completion and status checks. Per-dispatch scope does not replace the closing packet.

## Target sizing, derived only

The fast path has 12 non-expert X1 calls and 32 FFN X2 calls per 40-block verifier (core/m5n_model.hpp and engine block path). Each row per peer falls from 6148 to 3080 logical bytes including scale and flag, a 49.90% reduction. Allocations stay fixed. Saved outbound bytes per rank equal 44 × M × 2 × 3068. Receive traffic mirrors that count and is not added again.

| Width | Profile AR + latent, slowest rank | Target | Saved bytes | Time at assumed 10 GB/s | Added time budget per call for 0.5 ms |
|---|---:|---:|---:|---:|---:|
| M20 | 2.253 ms | ≤1.753 ms | 5,399,680 | 0.540 ms | 0.91 µs |
| M30 | 3.148 ms | ≤2.648 ms | 8,099,520 | 0.810 ms | 7.04 µs |

This scenario assumes all saved traffic is exposed at the stated aggregate per-rank rate. At 12 GB/s the gross deltas fall to 0.450 and 0.675 ms. Latent traffic, flags, launch and wait costs remain. Scale transactions, packing, extra barrier, reduction, division and overlap can erase the margin, especially at M20. The profile includes unrelated work. Only paired end-to-end measurements can establish a win.

## Reproduction and evidence

Run bash build.sh, bash test.sh and bash check_host.sh here. All output and compiler temporaries stay in this folder. The host check patches a local copy streamed from git and checks syntax only.

* TheRock 7.12 hipcc --genco gfx906, unbundled ELF, release strict gate with 48 VGPR limit and 280-byte ABI. See row.gate and row.isa. Final 47 VGPR, 30 SGPR, 196 B LDS, 6588 B text, zero scratch, FLAT, MUL32 and BFE64. Initial generic shuffles spilled (first.gate). DS swizzles fixed pressure. Confirmed SWAP 16/8/4/2/1 and 8/4/2/1 after correcting a rotate encoding.
* cpu.cpp runs the shared codec with a CPU reduction and bank model under UBSan. M9..30 interleaved, six epochs crossing 65535, poisoned padding, all peak positions, 65,025 signed pairs, zeros, tiny rows, outliers, invalid peak detection, cancellation and all three rank orders. It checks bits against the ordered quantized sum. It does not execute the HIP kernel or model asynchronous polling.
* cpu.log compares 6,285,312 synthetic Gaussian sums (rank standard deviations 1,2,3) against sums of FP16-rounded operands. RMSE 0.031814, relative L2 0.8502%, max absolute 0.102746. 6,271,059 differences reached 1e-4. This fixture exceeds the numerical tolerance used for reordered projections. No real capture, token or full-model quality result. Before considering promotion check real captures, teacher logits at M10/20/30 (≥634/640 top-one and mean KL <0.005), retrieval 3/3 on each of ten copies, and paired verifier timings. No acceptance criterion was relaxed.
