# CPU analysis of old vs new index_merge (assignment step 1)

Old `vj_hy41_index_merge` (`core/src/ops/kernels/vj_hy41_index.hip`, one workgroup 256 threads / 4 waves):
1. Load: 6 cells/thread (2 per card) = 1536 cells in one asm block of 6 `global_load_dwordx4 glc slc`,
   then `s_waitcnt vmcnt(0)`; polls the same 6 cells until `cell_check` matches `tag`, timeout via
   `__builtin_readcyclecounter() > 400000000` (~0.2 s) -> status 101. Writes all scores/pools to
   shared (2 x 6 KB arrays; 12 KB).
2. `kth_best` cutoff: 3 passes of 11/11/10 bits. Per pass: zero 2048 hist words (8 stores/thread) +
   barrier; each thread scans its 6 shared entries with atomic histogram adds when prefix matches;
   barrier; thread sums its 8 hist bins; `prefix256` (3 barriers, 16+16 shared reads per thread) to
   find the one thread range containing `need`; that thread scans up to 8 bins; `wsum` across 4
   waves via DPP/shuffle; lane0 per wave writes 4 values; barrier; read 4-way sum; barrier.
   ~5-6 barriers and 16+ shared reads per thread per pass, 3 passes.
3. Tie rank (`score == cut && equal != need`): for each of the 6 entry chunks, a serial loop
   `for (k = 0; k < 1536; ++k)` counts `score[k] == cut && pool[k] < pool[i]`. Worst case all 1536
   are tied (repeated-seed text): up to 6 x 1536 = 9216 serial iterations per thread -> MEASURED
   720 us/layer in longtrace1 (8660 us/step at 200000). If `equal == need` (unique cutoff), skipped;
   old random total was 24.3 us sim / 27.03 us card.
4. Class counts: 6 chunks x shared atomicAdd into 4 `count[]` words + barrier.
5. Distribution: 6 chunks; each chunk calls `prefix256(mir)` and `prefix256(mine)` (12 calls, each
   3 barriers + 16+16 shared reads) and writes `sel` in input order; ~36 barriers plus 16x6 shared
   scans/thread. Total old random: 24.3 us sim / 27.03 us card; all-equal 1008.9 us sim / 1091.3 us card.

New `vj_hy41_index_merge_fast` (one workgroup 256 threads; 52 VGPR / 81 SGPR, 0 spills, LDS 22564):
- Same 6-cell load/poll/timeout semantics (3 buffer descriptors); transposes the 3 x 512 cells once
  into 6 consecutive entries per thread in registers (`sp[1536]` shared only for the transpose).
- Score cutoff: all-equal-score fast path (compare to `ms[0]`, one block sum; skips score passes);
  else 3 passes of 11/11/10 bits with histogram `hist[bins-1-digit]`, per-thread own sum of 8 bins,
  two-level 256-thread scan (Hillis-Steele over shared, reused for all scans), wave broadcast via
  DPP min/sum; after pass 0 an exact-score shortcut checks the min full score among the chosen
  bucket via DPP min + block sum and skips the remaining two passes when all entries in that bucket
  share one exact score (tie blocks/repeated text).
- Pool cutoff only when `need < equal_total`: 2 passes of 9 bits over equal-score entries (same
  block scan); duplicate pools at the cutoff selected together, exact old rank rule.
- Class counts packed into two 32-bit sums (one `block_sum` each), own signed `deal` (no clamp
  instruction), then two scans over consecutive chunks write `sel` in input order; same status
  101/102, `sel_flag` release, and failure-exit valid addresses.
- Simulator timing: 16.26 us random, 12.09 us all-equal, 16.12 us tie_blocks (old 24.30 / 1008.95 /
  798.46 us); card `merge1` intermediate (before exact-score shortcut) 15.97 / 13.70 / 22.39 us,
  39/39 case-cards bit-identical; final kernel 67/67 CPU checks and 39/39 actual-hsaco simulator
  case-cards bit-identical.
