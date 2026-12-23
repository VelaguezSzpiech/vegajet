# W34A — partial: weight-once draft WoA

Bound M=4 proposal, per rank: straight **212**, prior Ultra **187**, new Ultra with W4 WoA **164** (zero VM). `VJ_DSPARK_AUDIT_SCHEDULE=1` shows `vj_dspark_woa_w4` at packets 20, 72 and 124, replacing 13 casts and 13 projections. The final confidence packet is 164. This misses the ≤75 target.

The new entry takes separate input/output addresses for up to five queries, rounds F32 to BF16 during activation staging, and reuses a 16-byte W4 code load and scale across the queries. Non-W4 and six-query paths retain the previous launches. No BAR0 changes.

Offline verification:
- TheRock 7.12 gfx906, `tools/vj_strict_gate.py --max-vgpr 48`: draft 32 VGPR, 12,800 B LDS, 3,132 B text, no spills, 104-byte explicit argument at offset zero. Final legacy W4 decode and verify entries passed at 38/39 VGPR. Disassembly: `build/woa.isa`.
- `VJ_DSPARK_AUDIT_SCHEDULE=1 ctest --test-dir build/cpu-release -R '^test_ds41_dspark' -V`: 7/7 including shortlist (`build/audit.log`). `test_ds41_woa_w4_parity` passed CPU emulation against single-row decode for Q=1–5, including padding, K tails and a corruption control.

Not implemented: batching HC, router/top-k or MoE, routed-ID deduplication, and their new parity tests. Even batching the seven-packet chain and attention pre alone would leave 82 packets (164 − 70 − 12). Further reductions need additional sites. No GPU measurements or latency claim.
