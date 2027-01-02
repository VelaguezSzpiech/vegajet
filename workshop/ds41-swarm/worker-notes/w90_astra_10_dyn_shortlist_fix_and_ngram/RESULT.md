# DSpark dynamic shortlist — offline findings

**Status: fixed a demonstrated planner defect and removed request-time artifact reads. Task-629 acceptance causality and live end-to-end latency are unverified.** `lane.patch` passed `git apply --check` against repo HEAD `7fd95c81aa7b2ba27e8cb56ab7a38d36ea2184e5`. No GPU activity or kernel changes; no HSACOs generated, so no ISA gate targets.

## What failed

`build_plan` computed missing tokens against the static table, then evicted the first eligible tail rows without excluding prompt hits. A hit removed this way could never be in the injection queue. The original test even expected token 300 to disappear on `{300,1,7000}`. Against the revised assertions the original planner fails six checks (`before.log`); the patch skips prompt hits and drops overflow if all eligible slots are occupied.

This is **not evidence that this caused task-629**. With the checked-in binary `tests/data/dspark_shortlist_32k.bin` and the P_RAW / P_CODE fixtures, the original victims are respectively `[127995,127994,127990,127989,127988,127987]` and `[127995,127994]`. Neither intersects its prompt. The live text table can have a different frequency tail. Neither a live table/weight snapshot nor aligned baseline/dynamic window predictions were supplied. Correct logits do not imply increased acceptance: a new candidate can outrank the previously correct draft without being the verifier winner, or a victim can be needed later. Host time alone does not change a deterministic argmax.

## Image audit and patch

* The static gather consumes global shards of settled `output.weight`; Q4 codes use K/2 bytes, Q8 K, both use K/32 FP16 scales in a separate plane. Destination is the **one owning stripe**, not three copies. Rowmap is local uint32 global token ID. F32/BF16 bias is row-major; Q8Exact uses signed codes (-128 means negative zero) then FP32 scales starting at local_rows × bias_cols. No DS41 stride/stripe mismatch found. A separate generic hazard: `upload_ranges_to_vram` rounds byte counts to dwords; disable dynamic for odd numbers of half scales. This is not a 4096-column issue.
* `core/vm_engine.cpp` previously called `WeightStreamer::image` separately per token and tensor, with fresh staging/reads per plane for converted Q4. It also built and checked dense maps and re-sorted the entire domain. Now retain the exact source planes used by the static gather plus one pre-gather F32 image per Markov tensor. This bypasses re-conversion and file reads altogether. Additional resident CPU memory per replica for vocab 129280, K=4096: 284.06 MiB Q4 or 536.56 MiB Q8 plus 126.25 MiB per 256-wide bias. No extra VRAM. Opt-in only.
* `core/dspark_dyn_shortlist.cpp` caches eviction priority at setup, merges sorted old/new sparse layouts (including restores), and stages the complete delta before uploading. The engine submits ranges by owning rank; only after success does it commit the resident layout and update the diagnostic bitmap. Incomplete bias bindings now disarm dynamic instead of silently omitting a tensor.
* Existing `host=` still includes backend upload and waits. `stage=` separates preparation. `VJ_DS41_DSPARK_TRACE=1` now labels neural rejections `rejected_injected` and `bonus_evicted`. Compare the first differing window at the same anchor, context, depth and neural path; if neither changed candidate explains it, compare actual compact-device readback with the cached rows and investigate replay/ordering. No silicon measurements were attempted.

## Fresh verification

CPU-only, isolated clone `src/`. Commands from `src/` (set `TMPDIR` to the work directory):

```sh
for t in dspark_shortlist dspark_dyn_shortlist dspark_dyn_logits; do
  clang++ -std=c++17 -O3 -I. -Iinclude -ffunction-sections -Wl,--gc-sections \
    tests/test_$t.cpp core/{dspark_dyn_shortlist,dspark_shortlist,fr_spec}.cpp -o ../$t && ../$t || exit 1
done
clang++ -std=c++17 -I. -Iinclude -fsyntax-only core/vm_engine.cpp
bash tools/privacy_audit.sh
```

* Static stripes OK. Dynamic **496503 checks passed**, P_RAW 18/18 and P_CODE 40/40 unique coverage. That test times the dense validation API, not the new engine path.
* `tests/test_dspark_dyn_logits.cpp` uses synthetic global-indexed source planes, 32768 compact slots, K=4096, bias width 256, all three stripe boundaries and all three bias formats. Same production range builder, independent RAM destination decode vs full source, byte comparisons, three activation patterns, six slots over injection/no-op/replacement/restoration. **Q4 72/72 and Q8 72/72 bitwise logits**, matching argmax among tested slots; deliberate scale corruption detected. This checks row parity, not equality of unrestricted vs restricted argmax or live GPU arithmetic.
* 1000 warm six-row iterations of sparse selection, range staging and RAM copy: Q4 p50 **7.25 µs**, p99 **8.71 µs**; Q8 p50 **6.11 µs**, p99 **13.95 µs** (`dspark_dyn_logits.log`). Below 200 µs for CPU preparation, **not** a measurement of the old 5.4 ms interval including KFD submission/waits. No assertion about live mean_accept recovery.
* VM syntax, privacy audit, diff whitespace and patch application checks passed. Patch SHA256 `cce5154377bcab056470bc8fef02d170a54869c91593f46980317eba96b8678d`.
