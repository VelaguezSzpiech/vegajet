# Verify PMC GU/DOWN — offline candidates for ead8ab7570b8cf3bab8444f1b542f80d1b1a4b79

`lane.patch` passed `git -C ../repo apply --check "$PWD/lane.patch"`. Only the two device headers change. Use the four unbundled gfx906 objects in `hsaco/` listed in `SHA256SUMS`. No host code, launch shape, argument layout, weight format or scratch-buffer changes. Refresh the loaded kernel descriptor including fixed LDS on swap. No GPU execution or timing. The requested 1.5–2.5 ms/step and live token parity remain unverified.

| vj_ds41_verify_pmc_*.hsaco | VGPR | SGPR | LDS B | .text B | static x4/vmcnt(0) |
|---|---:|---:|---:|---:|---:|
| gu4 | 40 | 85 | 11264 | 15580 | 2.55 |
| gu6 | 40 | 91 | 11776 | 17380 | 2.55 |
| down4 | 38 | 56 | 8456 | 10456 | 4.00 |
| down6 | 38 | 56 | 9848 | 10508 | 2.86 |

## Schedule changes

- GU pairs: resolve token ranks outside K. Stage stripes 2+2+1 using alternating four-slot banks. Three publications per row group, including parity carry across groups. Inner workgroup barriers per tile fall from 20 to 12, excluding the common epilogue.
- GU triples: compact to three owners and issue gate/up dwordx4 loads together before consuming either. Reuse each activation for both projections instead of staging twice. Two three-slot banks remove retirement barriers. Inner barriers fall from 40 to 20 on GU4 and 80 to 20 on GU6. Arithmetic stays in lane order j=0..4 followed by sum32. Larger owner sets retain the original projection loop. The singleton sliding weight window is inherited.
- DOWN: owner compaction was already outside the task loop at HEAD. Alternate low/high activation panels per local iteration, including the final shared task. Publication retires the previous bank; DOWN4 needs no per-tile retirement. DOWN6 uses nine slots, inserting a retirement only if adjacent counts sum to more than nine. The original three-deep dwordx4 weight burst is retained. This is activation double buffering, not a second full set of next-task weights across a barrier.
- HBM weight bytes are unchanged. Static audit ratios are not measured bandwidth. GU6 LDS grows from 9216 to 11776 B (five rather than six 256-thread groups by LDS alone); test the tradeoff against pair/triple frequency and singleton throughput. See `DIAGNOSIS.md` for rejected alternatives.

## Evidence and reproduction

From this directory: `bash build.sh gu4 gu6 down4 down6` then `bash verify.sh`. See `final-build.log`, `checks.log`, `SHA256SUMS`. Strict gate `--max-vgpr 40 --max-lds 12288` with explicit ABI map and separate `--audit --require-audit-pass` passed all four. No spills, scratch, FLAT, s_bfe_i64, load-use hazards, barrier or terminal drain flags. ELF hidden block offsets GU=192, DOWN=112. Working-tree privacy audit passed (history unavailable in isolated snapshot).

`oracle.cpp` passed 31,744/31,744 FP32 bit comparisons on synthetic packed inputs: all 45 pair/triple masks across widths 4 and 6, 224 DOWN transitions including overlap and shared handoff. A one-ULP negative control failed at comparison zero as expected. Repository `test_ds41_verify_pmc_kill_cpu` also passed. This checks CPU schedule replay against direct indexing, not execution of the compiled ISA or end-to-end model outputs. Benchmark each object separately on identical acceptance traces and verify exact tokens/logits before promotion.
