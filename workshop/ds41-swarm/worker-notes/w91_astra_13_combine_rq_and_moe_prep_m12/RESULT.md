# Wave 91 — offline results

`lane.patch` passed `git -C check apply --check ../lane.patch` in an isolated clean clone of repo HEAD **5d20625d7095045384240762ea6c96fa63e95c1e**. The shared checkout had staged changes including these edits; don't apply twice. All edits, compilation and CPU runs were isolated in this lane. No GPU execution, device access, or full build.

## Changes

- COMBINE_RQ: the assembled-list matcher omitted `vj_ds41_verify_moe_prep_pre6` (26 × M workgroups). Accept it with the existing Q8, shape, TP3, patch, cut and scratch checks. The new regression fails on unpatched HEAD (`negative.log`, `fold() == 1`) and passes patched. `three_flags.cpp` exercises the real host folds with synthetic M=4/6 TP3 streams: 40/40 combine folds per rank with both other fusions, epoch patches remapped correctly.
- WoA: HEAD **already staged** 2×64 Q8 blocks in LDS. `vj_woa_w4_verify_v3_q` now splits that copy across the two 256-thread halves and passes its 32 FP32 rows/token directly to quant via an additional 768 B of LDS. Preserves global FP32 output and relocated Q/scale, eliminates quant's global reread and intermediate agent fences. No measured latency claim.
- M=12 PMC: new `moe_prep_fused12` folds HC + macro router/GU preparation, using 12-row split scratch, both wide Q8 planes, and wide group collection/ranking for all 72 routes. Separate `moe_prep_pre12` replaces the upstream attention pre with the 26×12 flat launch; it is **not** folded across the intervening attention dependency. M=7..11 retain their original paths. New symbols, loader, manifest, ABI and gate entries are in the patch. Use both new objects when enabling wide MOE_PREP.

## gfx906 code objects in `hsaco/`

All six passed the requested `python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 <hsaco>` and a second pass with `--max-lds 12288 --kernarg-map ...`. ELF and disassembly checks: zero SGPR/VGPR spills, scratch, FLAT and signed/unsigned BFE64. Hidden block-count offsets match when present; both fused router objects have only the explicit 272 B argument.

| Object suffix | VGPR | LDS B | .text B | explicit args B |
|---|---:|---:|---:|---:|
| combine_rq |37|1008|7104|280|
| woa_quant |38|6912|5384|96|
| moe_prep_fused |37|10368|12408|272|
| moe_prep_pre6 |31|40|13100|152|
| moe_prep_fused12 |40|10368|13824|272|
| moe_prep_pre12 |31|40|13112|152|

## Reproduction from lane root

```sh
bash build.sh moe_prep_fused12 moe_prep_pre12 moe_prep_fused moe_prep_pre6 combine_rq woa_quant
bash verify.sh
clang++ -std=c++17 -O2 -ffp-contract=off -Isrc -Isrc/include three_flags.cpp -o three_flags && ./three_flags
sha256sum -c SHA256SUMS
```

`build.sh` uses TheRock 7.12 hipcc --genco --offload-arch=gfx906, then unbundles the ELF. See `finalbuild.log`, `gate.log`, `verify.log`. Host syntax and privacy audit passed. CPU oracles: zero bit mismatches for 80 combine rows, 48 MoE cases/256 tokens including wide tail masks and both Q8 planes, 30 WoA replays/1,582,080 bytes, and HC dot/x2/Sinkhorn/collapse comparisons through M=12. Corruption controls detected. Tests cover CPU models and host packet transforms; actual device scheduling, model token parity and timing require a coordinator GPU run.
