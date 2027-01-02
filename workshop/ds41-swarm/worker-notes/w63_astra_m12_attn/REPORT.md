# M=12 short macro attention + WoA — offline handoff

Directory: `/srv/dev-bulk/vj-ds41-swarm/w63_astra_m12_attn/`. VJ_ALLOW_GPU=0. Two ABI-matched swap candidates. No server, device, timing, or end-to-end generation test. **The ≥2 ms/step goal and GPU bit parity remain unverified.**

## Candidates, in test order

|Object in this directory|VGPR old → new|LDS bytes old → new|.text bytes new|
|---|---:|---:|---:|
|`vj_ds41_verify_macro_attn.hsaco`|42 → 36|11380 → 8244|5980|
|`vj_ds41_verify_woa_v3_m12.hsaco` prep / project|12 / 40 → 10 / 40|0 → 0|6588 total|

Both Wave64 gfx906, WG256 unchanged; 0 scratch/spills, flat, v_mul_lo_u32, s_bfe_i64, slc. `vj_hsaco_gate`, `vj_isa_scan`, `vj_strict_gate.py --max-vgpr 40 --max-lds 12288` with manifest kernarg maps PASS. Separate `--audit` reports clean drains and no hazards but retains low x4/wait advisories (0.22 macro, 1.92 project), **not** a `--require-audit-pass` result. See `gates.log`, `abi.log`, `SHA256SUMS`.

`verify.py` compares full AMDHSA notes to existing build excluding only VGPR count and fixed LDS. `vj_verify_macro_attn`: by-value 192, hidden_block_count_x offset 192, segment 448. `vj_woa_w4_verify_prep_v3_m12`: 56, no hidden block. `vj_woa_w4_verify_v3_m12`: 56, hidden offset 56, segment 312. Exact kernel names and .kd symbols. No host/grid changes. For coordinator swap_one: use matching module and absolute path, test separately, confirm swap and active dispatch, refresh cached launch metadata including LDS (old allocation is safe but forfeits occupancy), compare all token IDs and intermediate output bytes against baseline before timing. Short macro is not splitKV + macro_reduce; folded prep skips standalone prep. Do not infer improvements from dispatch count.

### Why these changes

1. `vj_ds41_verify_csa_attn_m.hiph` under VJ_MACRO_WOA: overlay the two codec LUTs, scale LUT and selection array on the four merge planes. Decode uses 4160 disjoint bytes within 8192; existing unconditional pre-merge WG barrier retires every reader. Other scalars remain separate. Four barriers retained; unchanged FP32 opcode histogram, traversal, undo, compression, softmax, inverse RoPE, BF16 and Q8 emission. Launch bounds 256,7 and register cap 40. With 64 KiB LDS the static WG ceiling rises 5→7 (36 VGPR permits seven waves/SIMD); not a measured occupancy or speedup. No paired-query traversal: W62's proposed half grid is not a host-free swap. At full coverage the target needs 50 µs/layer; less coverage raises this. The W62 2–6 ms short CSA budget was a sensitivity estimate, not a trace.
2. `vj_ds41_verify_woa_v3.hip`: **baseline already loads W4+scale once per row/K block across all 12 tokens**. For G groups, R rows, dg columns, logical weight bytes = G×R×(dg/32)×18, not 12 times this. No 12× HBM saving. Baseline `glc slc` on its two weight instructions replaced by default cacheable loads; this is a cache-policy experiment, not evidence of L2 misses or guaranteed gain. X remains cached. The paired-row X-reuse attempt spilled and was reverted (DIAGNOSIS.md). Instead batch independent wave reductions before the single lane-zero branch, using DPP for the final quad XORs; tree stays 32,16,8,4,2,1. Dot/FMA ordering unchanged. Static projection audit instructions 1140→1052; object `s_waitcnt lgkmcnt` lines 90→63. Standalone prep uses wave-first block division and one carry (also works at odd nb), eliminating three vector multiplies. Smaller M computes extra zero reductions but no extra X loads or stores. Watch for cache pollution and small-M regressions.

## Baseline first audit

Existing `../repo/build-gpu/hsaco` audited before candidate work; raw notes, ISA and diagnostic output in `baseline/`. All scratch/flat zero. VGPR / LDS / MUL32 / slc sites: macro_attn 42/11380/0/0; macro_chain 38/4992/3/2; csa_attn_m 40/12404/0/0; WoA prep 12/0/3/0; project 40/0/0/2. Chain is not the macro attention object. Manifest lines 326–328, 356, 466, 498–501 and generated Ninja commands: TheRock 7.12 hipcc `--genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I <repo>`; macro_attn and macro_chain no extras, standalone csa_attn_m `-DVJ_DS41_CSA_PART=5`, WoA M12 `-DVJ_VERIFY_M12 -mllvm -disable-machine-licm`. Build adds kernel include directory for local copies. Macro .hip includes local macro_woa.hiph → local csa.hip → edited local verify_csa_attn_m.hiph; keep them together.

## Reproduction and verification

From this directory: `bash build.sh macro_attn woa_v3_m12`, `python3 verify.py`, `bash test.sh`, `sha256sum -c SHA256SUMS`. Repository `tools/privacy_audit.sh` PASS (`privacy.log`). No edits to repository.

`cpu.log` PASS with one-bit negative controls. `macro_cpu.py` uses the repository batch-attention numerical fixture, staged body and emit with CPU wave emulation, enabling the actual overlaid scale lookup. M=12 pos0=0 uncompressed and 119 compressed/sharded crossing wrap: serial BF16 byte comparison including padding, undo/key checks, packed Q8 codes/scales/sums. `woa_cpu.cpp` runs staged HIP through CPU shims against independent signed-nibble dot, serial block quantization and explicit ordered FP32 tree: M12 dg4096 8 rows FP32; M8 dg96 two groups 7 rows BF16; zero and random inputs, full output incl. stride padding. CPU tests exercise source semantics, not AMD machine code, GPU memory ordering, or full-model token generation.
