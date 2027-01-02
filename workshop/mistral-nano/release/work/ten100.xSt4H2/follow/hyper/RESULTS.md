# VegaJet Nano 1175a3e8 + mxfp4dot.hip — offline CPU candidate

**No GPU/KFD run, no timing measured.** Candidate replaces `fan.hip` compact up/down only; same symbols, kernargs, weight layout and API. One source supports both macros; two configs:

- UP: `-DM5N_ROUTE_UP=1 -DM5N_GROUP=8 -DSTRIP=1 -DEXTRA=6 -DUPBLOCK=256`
- DOWN: `-DM5N_PULSE=1 -DM5N_GROUP=8 -DSTRIP=2 -DEXTRA=6 -DUPBLOCK=1024`
- common: `-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_EX8`, local `ops/` copy, `-iquote.`

Built only with `/srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 -std=c++20 -fuse-cuid=none` (bundle unbundled with clang-offload-bundler). Source and headers are local copies; shared repo untouched.

## Candidate math and lever

1. **Exact XOR-free biased E2M1 decode (`e2m1_m16`).** The existing `e2m1_twice` costs per 16-byte weight fragment: 4×(and selector, v_perm, and sign, add, xor) = 44 VALU including the high-nibble shifts and final 8 XORs. The new 64-bit perm table bytes `[d8,e4,e8,ea,ee,f0,f4,00]` produce `e2m1_twice(n) - 16` per signed byte in four ops (selector mask, v_perm, sign mask, add), with all table bytes ≤0xf4 so the 0/8 sign add cannot carry across bytes. This removes **8 vector XORs per 32-weight block** for T=1..4. The −16 bias is corrected exactly using a per-(token,block) sum of the 32 signed Q8 bytes: `(p>>1) + (sum_q<<3) == (dot_true)>>1`; integers remain small and the shift/add is exact. `sum_q` is precomputed once per WG in shared memory with a no-division / no-vector-MUL32 mapping (8 sdot4 against `0x01010101`), not per row.
2. **Shorter integer dot dependency chains.** T≤4 uses biased decode and two independent sdot4 chains (`j=0,2` and `j=1,3`), summed as exact integers before the unchanged float FMA. For T=6/8 UP keeps the original serial order (keeps 40 VGPR / 6-wave); DOWN uses the two-chain order for all T to reduce the 8-deep sdot4 chain to depth 4, paying one integer add per token. Lane-rank xor1/xor2 order and per-block float FMA order are unchanged.
3. No weight LDS staging, no dequant precision change, no extra rounding, no changed API/layout.

## Gate / compile results

```
up.hsaco   vj_m5n_compact_up    40 VGPR 39 SGPR  7680 LDS 0 SCR  8132 TEXT FLAT 0 MUL32 0 BFE64 0 PASS(<=40 6-wave)
down.hsaco vj_m5n_compact_down  47 VGPR 36 SGPR 14208 LDS 0 SCR 22936 TEXT FLAT 0 MUL32 0 BFE64 0 PASS(5-wave >40)
```
Both ≤48 VGPR, zero spills, text <24576, no vector MUL32. UP keeps baseline 6-wave bucket; DOWN keeps 47 VGPR.

## CPU tests

`python3 -B test_cpu.py` PASS:
- exhaustive byte/table relation `m16 == e2m1_twice - 16` and carry-free sign add; 20k random 32-bit word decodes;
- exact 32-weight dot identity for T=1..8 and nt specializations, random signed Q8;
- full synthetic row FP32 FMA and xor1/xor2 rank reduction bit-equal baseline for cols 24/42/43, T=1..8;
- shared-sum precompute mapping coverage for cols 24/42/43, capacity 1..4;
- parses local gate files (PASS, zero spills, zero MUL32).

## Opportunity / honest limit

Decode is the dominant VALU block at small nt: removing 8 XORs per weight fragment is an ~15–18% reduction of decode VALU, plus chain-depth reduction for DOWN. However the captured M30 samples have `nitems≈55` for 300 slots (mean 5.45 tokens/group), so a large share of WGs are T=6/8; there the biased decode is deliberately not used (correction cost would cancel the saved XORs), and only DOWN's two-chain ILP applies. A >=1 ms across up+down is **plausible only if GPU scheduling shows substantial sdot4 dependency stalls and/or a useful nt≤4 item fraction**; this offline candidate does not establish that. GPU isolated and live mixed-grid screens are required.

## Files
`mxfp4dot.hip`, `up.hsaco`, `down.hsaco`, `up.gate`, `down.gate`, `test_cpu.py`, `up.dis`, `down.dis`, `up.co`, `down.co`, `up_cc.log`, `down_cc.log`, `checksums.txt`, local `ops/`.
