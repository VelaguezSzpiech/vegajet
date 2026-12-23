# W51B — opt-in Verify PMC kernels

**Offline only.** No GPU access, live token comparison, timing or counter collection. The requested latency, bank-conflict, L2-hit and tok/s targets remain unverified. Do not promote from static evidence alone.

`VJ_DS41_VERIFY_PMC_KILL=1` enables the compact GU and SOL v2 dispatch paths and substitutes separate PMC symbols, including the M7–12 paths. Keep the existing verifier width and model settings. Other values leave PMC off. Narrow prep, Q2, down combine and AR are unchanged. The packet template key distinguishes PMC; the paired HC grids have 13 rather than 25 groups per token.

## Changes

- M12 GU now issues gate and up inside the same K loop. Each owner activation is staged once **per eight-row group and K stripe**, shared by both projections. Two six-token banks reuse LDS. The last two pairs of accumulators use four unit-stride LDS planes. Singletons stage the entire K once for all 32 rows. For multi-owner experts the four row groups still reload the activation; a fourfold reduction in actual L2 hits is not established.
- M4/6 GU packs the `ds_read_b64` scale/sum operand at an 8-byte rather than 16-byte pitch. Down separates the two 16-byte halves of each 32-byte activation and pads each owner from 240 to 248 words. Eight lanes now cover all 32 banks in the modeled activation and metadata write phases, not 16. This is not a hardware conflict count.
- M12 prep and down use four waves of paired 36-route ballots plus stable heavy-first ranking. Duplicate, inactive and cross-bank slots retain their original semantics.
- HC already used float4. Each PMC group shares an HC vector across two dot rows, retaining each row's ordered FMA chains. Collapse holds five vectors per lane in LDS/registers rather than writing then rereading raw global scratch. This halves the HC input reads in the dot phase, not the weight reads. Both HC objects emit `global_load_dwordx4` and `global_store_dwordx4`.

## Offline checks

Built in `build_w51b` with `MAKEFLAGS=-j2`, gfx906, TheRock 7.12. All seven flag-off HSACOs compared byte-for-byte identical with fresh builds of the corresponding sources at `2fbd6f2`. All ten PMC entries passed the hard resource, ISA and kernarg gates. Zero private bytes, SGPR/VGPR spills, `s_bfe_i64` and reported load-use hazards; largest kernel 16,672 bytes. ELF hidden block offsets: GU/prep 192, down 112, HC/pre 152.

| Entry | VGPR | LDS bytes | static x4/wait |
|---|---:|---:|---:|
| GU4 | 33 | 7424 | 2.46 |
| GU6 | 37 | 9216 | 2.46 |
| GU12 | 47 | 14848 | 2.00 (reference 0.56) |
| Prep12 | 13 | 3232 | no x4 |
| Down6 | 36 | 9992 | 2.50 |
| Down12 | 39 | 15760 | 2.00 |
| HC6 / HC12 | 41 | 8304 | 1.46 |
| Pre6 / Pre12 | 36 | 8304 | 1.62 |

`tools/vj_strict_gate.py` ran separately in strict and `--audit` modes. The diagnostic flags nonzero ratios below 2.5, including GU12 at the requested 2.00 floor. It counts the whole symbol, including the singleton branch, not the dynamically executed path.

`bash tools/privacy_audit.sh` passed. Seven focused CTests passed: PMC, compact GU, M12, SOL v2 and the three dense schedule tests. `tests/test_ds41_verify_pmc_kill_cpu.cpp` checks exact enablement, route masks/order, Q3 expansion and Q4 bias, paired projections, down layouts, HC chains, and a deliberate last-token bit flip. Local evidence: `build_w51b/verified.log`, `build_w51b/final-build.log`, `build_w51b/pmc.sha256`.

## Coordinator handoff

Under the normal serialized Card-0 lease only, run `build_w51b/vj_bench_verify_pmc_kill build_w51b/hsaco`. It loads both arms directly, checks prep scratch, GU codes/scales/sums, all seven down planes, HC/pre outputs (including BF16/Q8/Q8_1), status and arrivals. M4 is parity-only. The seven M6/M12 comparisons share two seconds of HIP event timing, excluding setup/readback. Each comparison rotates over 32 MiB of disjoint inputs: four MoE images, 20 HC weight images or 144 prep activations. Recollect PMCs and check end-to-end token parity before interpreting speedups.
