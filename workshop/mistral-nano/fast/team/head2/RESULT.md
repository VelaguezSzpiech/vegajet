# Lane 2b — offline candidate, not a measured win

Root `/srv/dev-bulk/builds/m5n/fast/team/head2`. **Do not promote on these results.** CPU and static compiler constraints passed. No simulator, GPU, queue, external agents, repository, index or ledger changes. DROP for any M/shape that fails exactness or does not beat current direct W4 in matched cold measurements. Separately compare against the old screen before using the short path. In particular 21,856 × 1,728 weight bytes at 842 GB/s is already ~44.9 µs cold before pick/top2, above the old M1 screen's 42.08 µs; don't expect that crossover.

## Staging and integration

Only the following two files overlay the same relative paths in `/srv/dev/projects/m5n-fast` (P):

- `ops/kernels/m5n/vj_m5n_draft_w4.hip` — production replacement for the existing optional drafter projection.
- `tests/test_m5n_draft_w4.cpp` — CPU primitive and optional full-shape checks, must accompany the kernel.

Check `sha256sum --quiet -c INPUTS.sha256` before overlay. No other sources needed. Rebuild the existing `VJ_Q4_DOT8=1` long-swarm `draft_w4` module in `tools/m5n/build_engine.sh` (switch name unchanged despite internal dot4). Alternatively the tested module is `obj/long20_draft_w4.co`, SHA256 `d925dfb8a1e3ec60a60746363e1712400fb2a60ecdb1bea37abaf402b7b944da`. Existing `vj_m5n_draft_w4_m1` through `m4`, 40-byte `DraftW4KA`, N32 codes/scales, inline 3456-byte Q8 rows and fp32 output stride unchanged. Same `(rows+255)/256` groups of 256. No new dispatch, weight/activation transform outside kernel, selection, target verification or ABI changes. Leave `w4_pick` and top2 unchanged.

## Change and evidence

Move each W4 nibble to bits 7:4 of a signed byte by masking the shifted and unshifted packed word. This gives exactly 16*w, including -8. Two independent signed dot4 chains consume the original eight scalar activation words per row. Their sum has magnitude at most 524288, is divisible by 16, and is shifted back before conversion. Same rounded scale product and 96 ordered fp32 FMAs per output. M3/M4 keep scalar x8 loads separate to avoid excess SGPR live ranges. Four independent code/scale slots prefill, refill after each use for 23 iterations, then drain blocks 92–95. No paired K, activation LDS or overread.

| M | VGPR | SGPR | text B | old → new steady instructions per four K32 blocks | prior screen / full / short µs |
|---|---:|---:|---:|---:|---:|
|1|33|46|2064|284 → 145|42.080 / 319.041 / 90.560|
|2|36|69|2872|484 → 205|77.920 / 332.879 / 97.600|
|3|37|67|3812|688 → 280|113.600 / 357.360 / 131.920|
|4|39|68|4624|892 → 349|149.280 / 395.200 / 175.360|

Old ISA: `B/gates/work/merged/long20_draft_w4.co`, old measurements only: `B/joint/heads1.log`, B=`/srv/dev-bulk/builds/m5n/fast`. Counts are disassembled backward-branch loop lengths, normalized for unrolling, not cycles. Scalar work fell but vector instructions increased. Steady loop has only vmcnt(6/7) waits and no VGPR rotation moves; one vmcnt(0) in drain. Rejected a rotating version with moves and a wide-load version with 14 M4 SGPR spills.

## Verification and owner handoff

`bash check.sh all` offline, `checks.log`, `obj/long20_draft_w4.{isa,notes}`, `obj/iron{1..4}.json`, `sha256sum --quiet -c SHA256SUMS`. Protected manifest checked after every build/extraction (1,737 entries). P strict gate with matching manifest binaries, exact ABI set, no atomics, max 40 VGPR passed. Zero spills, scratch and LDS. ISA register high-water marks (including four reserved SGPRs), notes and descriptor granules agree. Iron Rule static contracts have **only** the missing PROVED verdict (`COMPILER_DRIFT`, no promotion); no speed proof requested or fabricated.

ASan/UBSan actual CPU lane passed production plane comparison, 12 tail/boundary sizes, ten input rows, guards, strides and 4,096 signed pairs. Optimized CPU also checked every logit at both requested N, M1–4, against independent scalar FMA using repeated real10 dense weights, **not** real head quality. Probe embeds the entire gated object; all four gated function bodies occur byte-identically in `obj/cold` built from unmodified P `tests/m5n_fast_head_bench.hip`.

For owner's forecast, working from this directory, TheRock 7.12 library path, `VJ_ALLOW_GPU=0`, `TMPDIR=$PWD/tmp`: pass `"$PWD/obj/probe" /srv/dev-bulk/builds/m5n/release/work/diag/real10.bin M N` to forecast, M=1..4, N=1024 for unique rows or 21856/87392 repeated. Probe requires fakekfd. For owner's authorized cold run use `obj/cold` in place of `B/head/cold` with the identical four arguments from `B/head/card` (GGUF, 54318558368, `B/freq64.ids`, real10.bin). Compare baseline and candidate under matched conditions. Each executable rotates screen/full/short with a 64 MiB sweep, 42 measured samples, checks top2 per arm, and includes pick/top2. Not a paired old/new timing within a single executable.
