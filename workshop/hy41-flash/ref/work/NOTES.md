# lane ref: CPU reference (read with FORWARD.md)
## What exists
- FORWARD.md: exact op order, shapes, rope/pool/Engram rules, differences to Hy4.
- ref/src/tools: hy41_golden.{hpp,py} (HYG1 format, reader+writer), hy41_compare.py (engine dump vs golden),
  hy41_chat_cases.py (prompts/token ids from tencent files), hy41_engram.py (row ids + table rows),
  hy41_draft_npy.py, hy41_llamacpp_exact.patch (against llama.cpp b13681), hy41_ref/{hy41_ref_dump.cpp,
  build.sh, golden.sh, test_exact.cpp, fake_model.py}.
- work/golden: golden_prompts.jsonl (32), golden_tokens.jsonl (14), en/de/code/tool/long .i32.
- Bulk: /srv/dev-bulk/builds/hy41/ref (llama.cpp build, bin, tencent/, golden/<mode>/, fake/).
## Run
  ref/src/tools/hy41_ref/build.sh                       # build dumper (heavy.sh inside)
  ref/src/tools/hy41_ref/golden.sh exact short long     # needs weights VERIFIED
  ref/src/tools/hy41_ref/golden.sh exact draft          # for lane draft
  ref/src/tools/hy41_compare.py ENGINE.hyg GOLDEN.hyg [--rope-interleaved] [--tol 1e-3]
## Modes
exact = HY_EXACT=1: every non-F32 weight widened to F32, F32 activations (test_exact: 2e-8 of sum|terms| for
all types used). stock = plain llama.cpp: Q8 activations, ~7e-4 of sum|terms| per matmul. Cache F16 in both.
Compare FP32-activation kernels with exact, int8-activation kernels with stock.
## Memory (MEASURED on the zero-weight model, ctx 256): RssAnon 127 MB, fits heavy.sh's 1.5 GiB.
## Open (22:20)
- Weights not VERIFIED (part 1 about 28 of ~72 GB; the part-2 link in the weights folder has no target yet).
  Then run in this order: golden.sh exact short; stock short; exact draft (tell draft/work/INBOX.md); exact long.
  After the first run check: logits make sense (greedy text decodes), indexer_sel drops cells from pos 2048 in
  long, engram_rows equals hy41_engram.Table(part2).read(engram_ids) (row reader is untested on real data).
- Duration ESTIMATE: short and draft minutes to tens of minutes; long about 15 min holding the heavy.sh lock.
- Not checked: the GGUF vocabulary (llama.cpp tokenizer) against tencent tokenizer.json.
## Paused 23:2x (owner wants fewer agents). One command for the golden runs
    nohup /srv/dev/projects/hy41-flash/ref/src/tools/hy41_ref/golden.sh all > /srv/dev-bulk/builds/hy41/ref/golden-all.log 2>&1 &
It waits for VERIFIED, builds the dumper (llama.cpp is already built), then: exact short, stock short, exact draft,
exact long; each step takes the heavy.sh lock on its own and stops the chain on failure.
- Memory: heavy.sh's 1.5 GiB. MEASURED on zero weights, ctx 256: 127 MB private; ESTIMATE under 1 GB private for long
  (ctx 3072, ubatch 256). The rest of the limit is page cache. Disk: about 2 GB in ref/golden (ESTIMATE).
- Time with the lock free, ESTIMATE, never run on real weights: short exact + stock 5-20 min, draft (2 x 300 tokens)
  10-30 min, long 15-30 min. The lock is held per step, up to 30 min; lock waits come on top.
- Each case writes <name>.hyg and <name>.experts.tsv (layer, pos, token, 16 expert ids, every token).
  draft_en/, draft_code/: the .npy files; then tell draft/work/INBOX.md.
- hy41_compare.py prints differing index pools with their golden score margin to the 511th pool.
Not run yet: checks.sh (GGUF vocabulary vs tokenizer.json; weight decoders on real blocks of every format, needs only
part 1), golden.sh layer0 (needs build.sh first), Engram row reader on real data. The last dumper change (experts
file, HY_STOP_LAYER) passes a syntax check only.

- 04:45 long reference run ENDED BY THE MEMORY LIMIT at about 1500 of 3000 tokens (coordinator had freed the heavy.sh lock, a compile started beside it, limit of 1.7 GiB for the slice). Files kept: golden/exact/long.*.partial-0445; long.hyg is cut off in the block of position 600, so treat only positions 0, 1 and 16 as complete. en, de, code, tool, draft_en and draft_code are complete. Next time: positions up to about 1250 are enough (0,1,16,600,1200), not beside compiles, and with a save after every position.
