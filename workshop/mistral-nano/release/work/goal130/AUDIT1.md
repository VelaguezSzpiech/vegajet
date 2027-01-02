# Phase driver and fused expert exchange audit

Scope covers the offline safety of gen.py, phase.cpp, pol.hpp, modules/, the phase launch scripts, the fused expert candidate and the recorded Card 0 evidence. It does not authorize promotion. I used CPU checks, source inspection and existing logs only.

## Findings

P0 count 0. P1 count 0 for the instrumented measurement run.

P2. The initial result.py attributed recall drafting to the last 250K speed arm. The RECALL branch now resets the draft array. Treat missing arms, run lengths below 256 or incomplete recall as disqualifying. The driver reports candidate teacher results and raw recall outputs. It leaves scoring to the postprocessor. The side-zero control has no fresh teacher pass in this wave.

P2. The separate Iron Rule compiler checker reports an extra SGPR reservation for both rowdown modules and both existing production down modules. This is a static compiler contract exception and remains open for release review. vj_strict_gate.py passed both candidates. Details follow below.

## Dispatch and input checks

* SHA-256 comparisons matched all 110 deployed modules, both generated rowdown files and the INT8 exchange object to their sources. The remaining benchmark module provides timestamps. Both active rowdown paths use 1,024 threads, a 352-byte argument, M external mix workgroups and three workgroups per expert item. Group size 4 or 8 switches at M > 17 with the same predicate as routing and up projection. Only the leading M groups changed. The FP16 transport implementation follows the released standalone exchanger. The remaining down product code is identical.
* Row layouts span the additional 22 indices after the original lane layouts. The latent layout stays below them. I checked the address bounds for all 22 widths and three rank slots over 20 epochs crossing 65,535. The 6,144-byte payload and 4-byte epoch fit the 8,192-byte row stride. Standalone and fused row operations advance the same counter when they use the same width, with alternating banks and a 32-bit epoch. The queue retains its closing SYSTEM acquire and release. The Turbo arm changes only the standalone format. The optional base-fused switch selects the same expert transport in both Turbo arms.
* Both policy variants retain at most 30 verifier rows. The second policy can skip the second draft below four eligible lanes at nine or ten active chats. It leaves target verification and first drafts unchanged. The driver requests K=1 or 2 only. Each test has a fresh scheduler.
* Independently parsed the private prompts. Lengths were 250,006–250,008. The ten recall tails all contain 50 tokens. The maximum recall length is 249,984 + 50 + 844 = 250,878 within a 250,880-position slot. The prefill loop explicitly rejects more than 32 rows before forwarding. All test calls request 32-row chunks. The driver sets the 175 W cap and the monitor checks 1,140 MHz, VRAM and RAS. The thermal guard retains the configured 88/78 and 71/64 thresholds.
* Recomputed both stored fixture digests independently from the headers, 4-byte tokens, 57 planes and 1,024-row pages. The 143,456 image has 7,619 hashed units and the 249,984 image has 13,235. Both match. A one-bit digest mutation failed as expected. The shorter sweep clears the common and ten resident token sets, loads the 143,456 image into lane zero with the full-fixture layout, and restores the last 2,048 MTP positions in ring order. For 8K the first 8,160 tokens are prefetched from position zero. Tails of 22–24 tokens yield checkpoints of exactly 8,160 and 143,456. Cloning copies KV, index and checkpoint data into independent lanes.
* Re-ran the CPU capture reader and model packer. All seven captures matched their logged widths and group counts, with 287,440,896 bytes per bank. card-expert.log has seven byte-exact results at M10/16/20/30, each with 41 alternating pairs. Each paired p10–p90 interval crosses zero. The loopback cannot measure PCIe savings. Peak 50/44 °C, 0.757 GiB, pause 0 and zero engine release errors.
* Teacher replay verifies all 640 lane-position pairs with the full vocabulary and the original forced token IDs at widths 1, 2 and 3. A synthetic negative with 614/640 and mean KL 0.004092 misses the top-one floor despite low KL. An inconsistent forced reference raised an error. The standard teacher_gate.py CLI applies the stricter Q8 thresholds. Turbo evaluation uses the numbers against 615/640 and KL at most 0.015. Both require all three visible recall strings for each distinct lane.

## Compiler detail

I re-ran the strict ABI and resource gate. Group 4 used 47 VGPR, 31 reported SGPR, 6,468 B LDS and 13,884 B of code. Group 8 used 47 VGPR, 33 reported SGPR, 12,804 B LDS and 22,544 B of code. Both had zero scratch, spills, flat loads, MUL32 and BFE64.

The auxiliary Iron Rule checker expects rounded SGPR counts of 32 and 40. Raw ELF descriptors independently decode to RSRC1 0xaf020b and RSRC2 0x8c on all four objects, which reserve 48 VGPR and 72 SGPR. The 72 reservation covers the reported usage. The checker requires a digest-bound reservation entry and reports compiler drift for the existing and new binaries alike. An in-memory compiler rerun confirmed that LLVM emits a higher next-free SGPR value. This does not constitute a clean Iron Rule compiler verdict. No descriptors, reservations or checker files were modified.

VERDICT: PASS
