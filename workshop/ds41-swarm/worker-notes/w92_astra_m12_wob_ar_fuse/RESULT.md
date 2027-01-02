# M=7–12 wo_b + BAR0 fusion — offline PASS

Base: `ead8ab7`. Deliverables: `lane.patch`, `hsaco/vj_ds41_verify_wob_ar_v6.hsaco`, `hsaco/SHA256SUMS` (verified three-column manifest). `git apply --check` passed against the requested shared checkout and the clean ead8ab7 index. The former had local M=1 edits; the patch leaves those predicates intact. Shared checkout not modified.

Use `VJ_DS41_VERIFY_AR_V6=1` with the patched host and updated object. `core/ds41_dispatch_hot.cpp` already emits the correct wide vjburst DualArgs; the width cap was in `core/vm_engine.cpp`. The host matches plain single W4A4, whole 1024-column slices, adjacent V5 / V5_OPT attention AR, and preserves collective metadata and epoch patches. Missing symbols or ineligible packets retain the separate dispatches.

M12 stages twelve tokens × 32 blocks, fetching weight pairs in lane order 0,8,16,24. A WG barrier separates activation reads from FP32 partial reuse of the same LDS. The 40 × 1024 launch keeps the V5 BAR0 protocol, FP16 wire and FP32 source order. The shared V5 finish template defaults to 256 threads; the fused path uses 1024 to avoid repeating in-place HC for quads 256–383.

## Evidence

- TheRock 7.12 gfx906 offline build (`build.sh`); `gate.sh` runs strict gate with max VGPR 40, max LDS 12288, no atomics, kernarg map and local manifest/ISA tools. All three symbols passed. M12: **38 VGPR, 45 SGPR, 8660 B LDS, zero spills/scratch, 6580 B kernel text**. Entire `.text` 17332 B; no `s_bfe_i64`; hidden block count offset 232, epoch offset 120. ISA audit drains OK, zero hazards; advisory low x4/wait (0.41 for M12). See `build.log`, `gate.log`, `meta`, `isa`.
- `clang++ -std=c++17 -O2 -ffp-contract=off -Isrc -Isrc/include src/tests/test_ds41_verify_wob_ar_v6_cpu.cpp -o oracle && ./oracle`: 110 bit-exact TP3 replays M=2–12 (both banks, HC on/off, timeout, edge values and wire corruption control). Separate independent signed-nibble dense oracle checked every lane and reduced row of a 128-row tile for each M=7–12 at K=2048 and 3072. Synthetic 40-layer runs went from 80 to 40 packets for each wide M, preserving epoch patches. Forcing the wrong 256 stride in the fused replay failed HC memcmp as expected (`negative.log`).
- Existing V5/AR_OPT CPU suite: 616 replays passed. CPU syntax checks passed for `core/vm_engine.cpp` and `tests/test_ds41_verify_m12_packets_cpu.cpp`. `git diff --check` and privacy audit passed.
- No GPU, model pack, or live inference run. CPU results do not establish device token parity, BAR0 timing, acceptance, or the targeted 1.5 ms saving. Confirm those on the coordinator's rig.

SHA-256 `lane.patch`: `004132dc0407f825a6badebb52c5c3e3935f8150d74f53eda50f00dc69c4d53f`

SHA-256 HSACO: `126dd36e1f4c3744f5f1335d28619c0ccf5850f4245e96d4156b8c6adf7b0343`
