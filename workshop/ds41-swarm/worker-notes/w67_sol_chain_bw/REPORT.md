# gfx906 SOL chain — offline only

`bash build.sh` ran the requested fast compile gate. Strict gate PASS: 34 VGPR, 46 SGPR, 0 LDS, 0 scratch/spills, 0 MUL32/BFE64/hazards, 9,272 B text. Symbol `vj_ds41_sol_chain`; ELF argument list matches baseline, hidden block at 256 B, segment 512 B.

Each stripe on both grids issues four x4 weights, four FP16 scales and one x4 activation before its first VM wait. The two grid specializations are mutually exclusive. Whole-symbol static x4/vmcnt(0) = **21/11 = 1.909** (baseline 10/12). Meets 1.8, below the 2.0 goal and the audit's advisory 2.5 threshold. Cached activation reads replace LDS staging and its barrier; immutable RoPE frequencies use scalar reads. Increased activation cache traffic is a tradeoff. No GPU timing or device parity measured.

`bash test.sh` extracts the baseline and candidate HIP helpers into `replay.inc` and builds `oracle.cpp` using repository CPU emulation. Zero lane or rotated-output bit mismatches for 8,192 / 11,264 / 12,288 rows (360 / 360 / 384 WGs); all 31,744 one-bit corruptions detected. Ring and rotation helper source equality checked, not ring execution. Baseline HIP SHA256: `460ad9478dc935b83549e09a0c583b8c51a6868179229bc2b81fbb262ef3ae7e`.

Manifest columns: SHA256, bytes, file.
