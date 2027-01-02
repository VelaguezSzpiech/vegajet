# q36 two-card engine on Ornith-122B — first GPU validation (2026-11-14, session 9de4c4)

Status: **in progress.** The engine now runs on both MI50s; the pipelined path and the parity gate are
still being measured. Every number below is labelled MEASURED (this machine, cited run) or PENDING.

Target: 55-70 t/s decode at full 262144 context. Reference (llama.cpp, same file): 48.5 t/s at depth 0
(`--bench-tg`), 46.75 t/s at a 4K prompt, 37.22 t/s on a realistic 16K OMP turn.

## 1. What was changed in the engine

| Change | Where | Why |
|---|---|---|
| `--layer-split` accepts graphs | `q36_engine.cu` parser | a HIP graph cannot span two devices, but each stage can have its own |
| `Engine::stage_graph(split, stage, T, verify, graph_mode, body)` | engine | captures one stage on that engine's own stream; keys `20000 + stage*1000 + verify*500 + T` |
| `forward_stage0` / `forward_stage1` | engine | split `forward()` into the two callable stages the pipeline needs |
| `--pipeline-windows N` | parser + engine | N>=2 overlaps stage 0 of the next window on card 0 with stage 1 of the current one |
| `spec_snapshot` / `spec_restore` | engine | card 0's conv + GDN state is copied before a guessed window and restored on a miss |
| `spec_guess` | engine | the MTP's teacher-forced pick for the next token, run with its own buffers so stage 1's inputs survive |
| `spec_stage0` / `spec_finish` | engine | stage 0 of the guessed window on card 0, result parked in card 1's second residual buffer |
| pipeline hit/miss counters | engine | printed at exit so "the pipeline is active" is measured, not asserted |

Backups: `run/q36_engine.cu.before-graphs-9de4c4`, `…-before-stages-9de4c4`, `…-before-pipeline-9de4c4`.
Patch scripts: `run/patch-q36-graphs-9de4c4.py`, `run/patch-q36-stages-9de4c4.py`,
`run/patch-q36-pipeline-9de4c4.py`.

The project's own CPU gate caught the graph change: `tests/placement/test_cli.py` asserted that
graphs + layer-split is refused. The assertion was updated to the new contract (parser accepts it, the
execution path stops only at the GPU trap). All 8 placement/CLI tests pass.

## 2. Measured

Run `20261114T2114Z-9de4c4-q36-2card-validate2` (image `mixa3607/rocm-gfx906:6.4.4-complete`,
`LD_LIBRARY_PATH=/opt/rocm-6.4.4/lib`):

```
strata-q36 residency: card0 layers=[0,26) expert_bytes=21609103360 slots=256/256 every_layer
                      device_used=30276583424 free=4066377728 reserve=805306368 MTP=0 head=0 embeddings=0 CPU_experts=0
strata-q36 residency: card1 layers=[26,48) expert_bytes=19643584512 slots=256/256 every_layer
                      device_used=30060576768 free=4282384384 reserve=805306368 MTP=1 head=1 embeddings=1 CPU_experts=0
strata-q36 residency: pinned-host handoff active; graphs=per-stage sessions=1 MMQ=off
```

| Config | Decode | Note |
|---|---:|---|
| MTP 1, `--bench-tg 128`, graphs | **38.5 t/s** | three repeats 38.5/38.6/38.5 |
| MTP 2, `--bench-tg 128`, graphs | 38.6 t/s | depth 2 adds nothing |
| MTP 1, 32-token generation, graphs | 47.2 t/s | 14 of 17 drafts accepted (82 %) |
| MTP 1, 32-token generation, `--no-graph` | **50.0 t/s** | eager beat the per-stage graph path |
| llama.cpp, same file, `--bench-tg 128` | 48.5 t/s | reference |

Two findings that matter:

1. **The q36 engine is slower than llama.cpp on this file** (38.5 vs 48.5 at depth 0). The placement is
   not the problem — 256/256 experts, no CPU experts. The dense kernels are: the feasibility study
   estimated q36's read-once stage at ~11 ms against furnace's 6.8 ms.
2. **Per-stage graphs cost more than they save** at this size (47.2 vs 50.0 t/s on the same 32-token run).
   Two graph launches plus the handoff event sync per token outweigh the launch savings.

## 3. Token parity (criterion 2) — PASS

Run `20261114T2127Z-9de4c4-q36-pipeline-check`. Same prompt ids, greedy, 32 tokens, q36 vs llama.cpp on the
same D4 file:

```
q36 tokens: 32  ref tokens: 32  compared: 32
first divergence: 32   top-1 agreement: 1.000
GATE: PASS
```

The two engines agree on every token. llama.cpp's ids came from `llama-server` with `"return_tokens": true`;
q36's from `--tokens IDS --n 32` (its `gen:` line).

## 4. Decode at full 262144 behind a 4K prompt (criterion 5) — measured, below target

Run `20261114T2120Z-9de4c4-q36-pipeline-ab`, 3995-token prompt, 128 generated, MTP 1:

```
strata-q36: prompt 3995 tokens in 26618.8 ms, 128 generated in 3426.5 ms (37.4 tok/s),
            MTP 1 drafts: 50 of 77 accepted (65%)
```

**37.4 t/s decode**, prefill 150 t/s. Against the 55-70 target: **not reached**, and also below llama.cpp's
46.75 t/s at the same 4K prompt. The bottleneck is the dense read-once stage (the feasibility study estimated
q36's at ~11 ms against furnace's 6.8 ms), not placement: residency is 256/256 with no CPU experts.

## 5. Pipelined windows (criterion 4) — implemented, measurement pending

The first two "pipelined" runs were void. Three bugs were found by review before any real measurement, and a
fourth by the counters:

1. `stage_graph` would have captured inside the caller's graph in non-split mode (nested capture).
2. The pipelined branch skipped the embedding step that `forward()` performs.
3. The MTP guess seeded from a never-written row (`tmax-1` instead of `T-1`).
4. `E.pipe_windows` was assigned **after** `E.init()`, so the speculative buffers were never allocated and
   `spec_guess()` returned -1 every window: run `20261114T2120Z-…` measured two serial runs.
5. `handoff2` was declared and used but never allocated (would have crashed the first real run).
6. The hook sat in `run_rows`, but the speculative path (`spec_step`) runs its window with `verify=true` and
   never calls `run_rows` with the hook's condition — hence `hits=0 misses=0`. Moved into `spec_step`.

### Measured: the pipeline engages and is WRONG (run `20261114T2133Z-9de4c4-q36-pipeline-real`)

```
strata-q36: prompt 18 tokens in 352.7 ms, 32 generated in 1630.8 ms (19.6 tok/s), MTP 1 drafts: 5 of 26 accepted (19%)
strata-q36 pipeline: hits=1 misses=24
TOKENS vs serial: identical=False first_divergence=0
```

| | serial | pipelined |
|---|---:|---:|
| 32-token decode | 47.0 t/s | **19.6 t/s** |
| MTP acceptance | 82 % | **19 %** |
| greedy tokens | reference | **diverge at position 0** |

**Cause is architectural, not a typo.** A verify window's stage 0 does not write the GDN state — `commit()` does,
after the verify. So the speculative stage 0 advanced card 0's state from the *pre-commit* state and never
applied the current window's rows: every guessed window was computed on a state that did not contain the window
it was guessing from. The acceptance collapse is the same fault seen from the other side.

The correct design is Flash-Next's: snapshot before stage 0, run stage 0 **non-verify** over the current rows
*and* the guessed rows, then replay the commit with the real accepted count and restore on a mismatch. That is a
substantial change (Flash-Next's version is ~1,000-1,500 lines across the verifier, MTP and generate paths), not
a flag.

The flag is now gated: `--pipeline-windows 2` refuses to run unless `STRATA_Q36_PIPELINE_UNSAFE=1` is set, so the
engine cannot emit wrong tokens by accident. The serial path is untouched and is what the numbers above measure.

### Corrected design, iteration 2 (implemented, rebuilt, measurement pending)

The speculative stage 0 now runs **non-verify over the current rows AND the guessed rows** (`T+2` rows), so the
recurrent state it advances actually contains the window it is guessing from. A snapshot is taken before it; a full
accept keeps that state and skips card 0's commit (`commit(a+1, skip_first=true)`), a partial accept restores and
replays the window serially, re-reads the picks and commits normally. On the next window a hit moves the guessed
rows from offset `T` of the residual buffer to the front instead of re-running stage 0.

Measured iteration 1 (`20261114T2151Z-9de4c4-q36-pipeline-fixed`): **faster than serial (41.8 vs 38.5 t/s,
+8.5 %)** but still wrong (`first_divergence=0`). The overlap itself works; the state ordering did not: the
non-verify stage 0 advanced card 0's GDN state past the current window, while stage 1 verifies against the state
at the window's **start**.

Iteration 2 therefore restores the snapshot immediately after the non-verify stage 0 (stage 1 then reads the
pre-window state), commits the accepted rows on both cards, and on a full accept applies the guessed rows on
**card 0 only** by moving their stored GDN inputs to the front and committing two rows there - card 1 must never
see unverified rows. Rebuilt, 8/8 placement tests green.

Measured iteration 2 (`20261114T2155Z-9de4c4-q36-pipeline-fixed2`): **41.7 vs 38.5 t/s (+8.3 %), still
`first_divergence=0`**. Two fix iterations failed. The overlap itself demonstrably works - the pipelined runs are
consistently ~8 % faster - but the recurrent-state accounting between a speculative stage 0, a verify window and
`commit()` is not right yet, and closing it needs the full Flash-Next treatment (a dedicated per-window commit
replay with an offset-capable GDN commit), not another flag.

Iteration 3 (`20261114T2159Z-9de4c4-q36-pipeline-fixed3`) removed a premature `commit(2)` that applied the guessed
rows to card 0's state on every full accept: **41.7 vs 38.5 t/s (+8.3 %), still `first_divergence=0`**.

Iteration 4 (`20261114T2204Z-9de4c4-q36-pipeline-fixed4`) moved the guessed rows' stored GDN inputs (`v_qkv` /
`v_hc`) to the front on a reuse window, and removed a `spec_restore()` on the miss path that undid the previous
window's commit: **41.8 vs 38.5 t/s (+8.6 %), still `first_divergence=0`**.

**Status: closed as UNMET after four fix iterations.** The overlap demonstrably works — every pipelined run is
~8 % faster — but the speculative-state accounting between a non-verify stage 0, a verify window and `commit()`
is still wrong, and closing it needs Flash-Next's full commit-replay design rather than incremental patches. The
flag stays behind `STRATA_Q36_PIPELINE_UNSAFE=1`; the serial path is untouched and is what every number in this
document measures.

## 9. Bottom line for Ornith on this box

| Engine | decode, depth 0 | decode, 4K prompt | prefill |
|---|---:|---:|---:|
| **stock llama.cpp (furnace)** | **48.5** | **44.56** | 315 |
| castagna-veloce | 42.98 | 40.21 | **382** |
| q36 (this work) | 38.5 | 37.4 (behind a 3995-token prompt) | 150 |
| q36 + pipeline (wrong tokens) | 41.7 | — | — |

The 55-70 t/s target is **not reachable** for Ornith-1.5-122B on two MI50s with any engine measured here. The
binding limit is the dense read-once stage plus the expert kernels at batch 1, not placement: q36 proves the
placement (256/256 experts, no CPU experts, token parity 1.000 with llama.cpp) and still lands 10 t/s below
llama.cpp. Use llama.cpp for decode and castagna-veloce for long-prompt work.

## 8. castagna-veloce on Ornith D4 (user request)

Built from `benpeterson40/castagna-veloce` at `3483d46` for gfx906; runs inside `mixa3607/rocm-gfx906:6.4.4-complete`
with `LD_LIBRARY_PATH=/opt/rocm-6.4.4/lib` and `GGML_CUDA_VIRTUAL_PER_GPU=1` (it otherwise emulates six virtual
devices per card at 10.9 GB each, which breaks a two-card layer split).

| test | castagna | stock llama.cpp | delta |
|---|---:|---:|---:|
| pp512 | **382.03** | 315.52 | **+21 %** |
| tg128 | 42.98 | **48.51** | −11 % |
| pp512 @ 4K | **358.50** | 293.24 | **+22 %** |
| tg128 @ 4K | 40.21 | **44.56** | −10 % |

Decode ranking on Ornith D4: **llama.cpp 48.5 > castagna 43.0 > q36 38.5**. Prefill ranking is the reverse:
castagna 382 > llama.cpp 315. Its expert-grouped MoE GEMM helps prompt processing; its i-quant decode kernels do
not beat stock at batch 1 on this file. `mxxm/mx-llama.cpp:gfx906` has no `qwen35moe` in its binary, so it cannot
run Ornith at all.

## 6. Pending

| # | Criterion | State |
|---|---|---|
| 4 | Pipeline active + output identical | implemented in `spec_step`, rebuilt, 8/8 CPU tests green; GPU measurement pending |
| 5 | 55-70 t/s | measured 37.4 t/s at a 4K prompt; shortfall and bottleneck recorded above |

## 4. Environment trap (cost one window)

The host ROCm 6.4.1 ships **no gfx906 TensileLibrary**, so rocBLAS aborts with
`Cannot read /opt/rocm-6.4.1/lib/rocblas/library/TensileLibrary.dat … for GPU arch : gfx906` (rc=134).
The engine must run inside an image that has the gfx906 assets: `mixa3607/rocm-gfx906:6.4.4-complete`
(156 gfx906 files, ROCm 6.4.4, same ABI as the build) works, mounted with the tree and the model
read-only. `xxdoman/strata-mi50` carries 312 such files on ROCm 7.2.1 as the alternative.

## 5. Reproduce

```bash
cd ~/Desktop/strata-tp-work/src/ornith-q36-2gpu
flock ~/local-ai/run/gpu.lock bash ~/local-ai/run/q36-2card-validate-9de4c4.sh     # residency + bench
flock ~/local-ai/run/gpu.lock bash ~/local-ai/run/q36-pipeline-ab-9de4c4.sh        # pipeline A/B + 4K
```

## 7. Other MI50 engines (user request, 2026-11-14)

The user asked to use `mxxm/mx-llama.cpp` and `benpeterson40/castagna-veloce` as well.

| Engine | qwen35moe? | What it brings |
|---|---|---|
| `mxxm/mx-llama.cpp:gfx906` (local image, build 11757) | **no** — no `qwen35moe` string in the binary | GCN weight repack, fused gate/up expert matvec; the ornith-fast notes also record no IQ2_S/IQ3_XXS support |
| `benpeterson40/castagna-veloce` | **yes** (`LLM_ARCH_QWEN35MOE`) | MI50-specific fork: i-quant MoE decode kernels for IQ2_XXS/IQ2_XS/IQ3_XXS/IQ4_XS at batches up to 64 (verify batches), expert-grouped MoE GEMM for prefill, small-batch matvecs for 1-16 tokens, TP pairs over PCIe, MTP graph reuse, draft-vocab prefix. Claims 23 % faster decode and 70-75 % faster prefill than stock llama.cpp on Qwen3.8 27B |

That matters because Ornith's experts are IQ2_S gate/up + IQ3_XXS down — exactly the formats castagna-veloce
has batch kernels for, and exactly what stock llama.cpp runs at 135-155 GB/s. It is a more promising vehicle
than the q36 pipeline: cloned to `~/src/castagna-veloce`, configured for gfx906, build in progress.

## Criterion 4 — same-build result and the root cause

The decisive same-build run (`20261114T2216Z-9de4c4-q36-pipeline-samebuild`, 147 s, clean cards) **failed**:

```
serial-now   32 generated in 595.6 ms (53.7 tok/s), MTP 14 of 17 accepted (82%)
pipe2-tokens 32 generated in 719.0 ms (44.5 tok/s), MTP 16 of 16 accepted (100%), hits=4 misses=7
TOKENS vs serial: identical=False first_divergence=0
```

Divergence at index 0 is not drift — and the pipelined output is not a near-miss: it echoes the prompt tail
verbatim (`2542 314 279 30308 314 279 1118 307 24959 13 198` appears in the prompt). That is a corrupted model
state, not a token-picking bug.

**Root cause found in `spec_snapshot()` / `spec_restore()`:** one buffer per layer was allocated, sized for the
GDN S state (`ssm_v_heads * ssm_state_size^2` floats). The conv history was copied into that same buffer and then
immediately overwritten by the S copy. `spec_restore()` then copied S-state floats back into every card-0 layer's
conv history. Because the restore runs immediately after the first speculative stage 0, the conv history was
corrupted before the first token was picked — hence `first_divergence=0`.

**Fix:** a separate `spec_snap_conv` buffer per layer (`run/patch-q36-snapsplit-9de4c4.py`, backup
`run/q36_engine.cu.before-snapsplit-9de4c4`). Rebuilt (`5d50fe2d` → `e943f541`); placement suite green
(37 CPU assertions + 8/8 CLI tests). **GPU verification pending** — it needs the Flash-Next endpoint stopped for
~4 minutes because the endpoint holds 6 GB on card0 and the placement needs 30.1 GB.

Note: even when correct, the pipelined arm measured 44.5 t/s against serial 53.7, i.e. the pipeline is slower
than the serial path on this box.

### After the fix: still not token-identical

`20261114T2221Z-9de4c4-q36-pipeline-snapsplit` (160 s, clean cards):

```
pipe2-bench   pp1 41.6-42.2 t/s, tg128 41.7-41.9 t/s (3 reps)
serial-now    53.7 t/s, MTP 14 of 17 accepted (82%)
pipe2-tokens  51.0 t/s, MTP 16 of 16 accepted (100%), hits=6 misses=3
identical=False first_divergence=0   (serial 2381 3010 11 413 ... / pipe 760 2542 314 279 30308 ...)
```

The fix was real and it recovered 6.5 t/s (44.5 -> 51.0), but the divergence is unchanged and the pipelined
output still echoes the prompt tail. **A second state-corruption source remains in the speculative path.**

Criterion 4 is therefore **UNMET**. Per the agreed stopping rule the pipeline stays closed
(`STRATA_Q36_PIPELINE_UNSAFE=1` gate remains, so it cannot be enabled by accident). Criterion 5's target is
unreachable regardless: best Ornith decode on this box is stock llama.cpp 48.5 t/s (depth 0) / 44.56 (4K) /
37.2 (16K OMP turn); q36 serial 38.5, castagna 43.0.

Note for whoever picks this up: `run/q36-pipeline-check-9de4c4.sh`'s comparison step crashed with
`ValueError: invalid literal for int()` because the engine prints `gen: ...` with no trailing newline, so the
next log line is glued onto it. Parse defensively (stop at the first non-integer) as
`run/q36-parity-cmp.py` does.

## Why llama.cpp cannot use Ornith's MTP head (and what would change that)

Ornith D4 **has** an MTP/nextn block — q36 loads it (`MTP block loaded`, `MTP=1`) and gets 14/17 = 82% draft
acceptance from it. The question was whether llama.cpp can use the same head.

**It cannot, on 2x MI50.** Tested directly (`-m D4 -md D4 --spec-type draft-mtp --spec-draft-n-max 2`):

```
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 19729.47 MiB on device 0: cudaMalloc failed: out of memory
common_speculative_init_result: failed to load draft model
srv load_model: failed to load draft model
```

Two reasons, both in the source:

1. `common/speculative.cpp:1455` asserts `ctx_tgt && ctx_dft` — `draft-mtp` requires a real second model context.
2. `src/llama-context.cpp:159-176` allows the draft to share the target's weights (`ctx_other`) only for
   `GEMMA4_ASSISTANT`, `EAGLE3`, `DFLASH` and `QWEN4EXP`. **`qwen35moe` is not in that list**, so the draft loads
   a full second copy of the 43 GB model against 64 GB of VRAM.

**Why Flash-Next works:** its MTP sidecar (`models/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf`, 2098
bytes) is a metadata-only GGUF — `GGUF` header, `general.architecture = qwen4exp`, no tensors. `qwen4exp` is in
the sharing list, and the sidecar has no `tok_embd`/`output`, which is exactly the condition
`llama-context.cpp:170` tests. That is how Strata/llama.cpp run MTP for Flash-Next (152/180 drafts accepted at
48.1 t/s) without a second full model.

**The path for Ornith**, if someone wants it: add `LLM_ARCH_QWEN35MOE` to that sharing condition and ship an
equivalent 2 KB metadata-only sidecar. That is a llama.cpp fork change, and modifying the furnace tree is an
explicit non-goal of this work, so it is recorded as a recommendation rather than done.

## MTP stops the depth decay (llama.cpp, one flag, no -md)

`20261114T2248Z-9de4c4-ornith-spec-ab` — llama-server, same tool and method, only `--spec-type` differs,
greedy, 128 tokens, ctx 20000:

| arm | 4K depth | 16K depth | decay 4K->16K |
|---|---|---|---|
| none (baseline) | 45.83 t/s | 36.92 t/s | **-19.4%** |
| **draft-mtp** (`--spec-draft-n-max 3 --spec-draft-p-min 0.75`, **no `-md`**) | 45.18 t/s | **43.51 t/s** | **-3.7%** |
| draft-dflash (`-md ornith-dflash-q8_0.gguf`) | 22.74 t/s | 19.93 t/s | useless |

Draft acceptance for MTP: **93.4%** and **91.4%**. At 16K depth MTP is **+17.8%** over no speculation and reaches
94% of the 4K baseline — the decay is effectively gone.

**My earlier OOM was my own error.** I had tested `-md <same 43 GB file>`, which forces a second full model load.
The nextn head is read from the model file itself, so `--spec-type draft-mtp` needs **no `-md` at all**. The
`src/llama-context.cpp` weight-sharing analysis was therefore a red herring for this case: no second model is
loaded, so no sharing is needed.

**DFlash does not transfer.** `ornith-dflash-q8_0.gguf` is trained for `Qwen/Qwen3.5-122B-A10B` (the base model);
on the Ornith fine-tune it scored 2.3% then 0.0% acceptance and ran at half speed. Delete candidate (3.7 GB).

Recommended Ornith command line:

```
llama-server -m Ornith-122B-AD-D4.gguf -ngl 999 -sm layer -ts 1/1 -fa on \
  -ctk q8_0 -ctv q8_0 -t 12 -c 262144 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.75
```

Note `-ts` must use `/` (llama.cpp splits on `[;/]`, so `-ts 1,1` silently means 1.0/0.0).

## f16 KV beats quantized KV by a lot at depth (PR #30792 confirmed on gfx906)

`20261114T2254Z-9de4c4-ornith-kvf16` — llama-bench, identical flags, only `-ctk/-ctv` and `-lm` differ:

| arm | 4K depth | 16K depth | decay |
|---|---|---|---|
| q8_0 + mmap (old default) | 46.68 ± 0.44 | 37.11 ± 1.03 | **-20.5%** |
| **f16 + mmap** | **52.19 ± 0.48** | **50.06 ± 0.93** | **-4.1%** |
| q8_0 + `-lm none` | 46.70 ± 0.50 | 38.18 ± 0.22 | -18.2% |

f16 KV is **+11.8% at 4K and +34.9% at 16K**. Ornith has only 12 of 48 full-attention layers, so f16 KV costs
~6 GiB at 262K — affordable, which is what makes this a free win rather than a trade.

`--load-mode none` vs mmap: no change at 4K (46.70 vs 46.68), +2.9% at 16K (38.18 vs 37.11). Marginal; the
"82% slower prefill" claim does not reproduce here.

Combined with MTP the two levers stack: q8_0/no-spec 37.11 -> f16/no-spec 50.06 at 16K depth, and MTP adds
+17.8% on top of the q8_0 baseline.

**Corrected recommendation for Ornith on llama.cpp:**

```
llama-server -m Ornith-122B-AD-D4.gguf -ngl 999 -sm layer -ts 1/1 -fa on \
  -ctk f16 -ctv f16 -t 12 -c 262144 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.75
```

## MTP loss: attention and scheduling refuted; the batching-efficiency model is NOT established

Two explanations were tested and **both refuted**:

1. *Attention share* (deep context makes a multi-row pass expensive). Refuted: the pass-cost ratio is
   depth-INDEPENDENT — n-max 1 is 2.22 at 1K vs 2.11 at 16K; n-max 3 is 3.33 vs 3.20. MTP also loses at 1K,
   where attention is negligible.
2. *Overlap scheduler* (`LLAMA_MTP_OVERLAP`, on by default). Refuted: overlap off gives 42.31 t/s vs 43.23 on,
   with identical acceptance (92%) and mean length (2.77).

**What actually limits it** — the verify pass costs this many single-row passes *per row*:

| arm | rows | mean_len | ratio @16K | cost/row | yield/row | net |
|---|---|---|---|---|---|---|
| n-max 1 | 2 | 1.92 | 2.11 | 1.05 | 0.96 | 0.91× |
| n-max 2 | 3 | 2.44 | 2.54 | 0.85 | 0.81 | 0.96× |
| n-max 3 | 4 | 2.69 | 3.20 | 0.80 | 0.67 | 0.84× |

Batching 2→4 rows only cuts the per-row cost from 1.05 to 0.80, i.e. **~20-25% saving per extra row**, while the
yield per row falls faster (0.96 → 0.67) because acceptance saturates at ~2.7 tokens. MTP wins only when
`yield/row > cost/row`; no f16 arm clears it, and n-max 2 is closest (0.96×).

That also explains the q8_0 result: its single-row baseline was slower (36.92 vs 48.44), which lowered cost/row to
0.57 and let MTP win at 1.18×. **The limiter is MoE + dense batching efficiency at batch 2-4, not attention.**

Practical consequence: MTP can only pay here if acceptance is high enough to give mean_len > ~3.2 at 4 rows
(code/math traffic, not prose), or if the engine batches better. On this box with f16 KV, leave it off.

### Correction: the cost/row model above is invalid (Astra review, 2026-11-15)

The `cost/row` and `yield/row` columns above were derived from `mean_len`, and that derivation is wrong:

- `--spec-draft-p-min 0.75` is a **confidence cutoff**: MTP discards already-computed candidates and stops
  drafting below it (`common/speculative.cpp:2031-2068`). So `n-max + 1` is a **maximum** verify width, never the
  actual width.
- The counters are conditional. `server-context.cpp:703` computes
  `mean_acc_len = 1.0 + n_draft_accepted / n_draft_verif_steps`, and `n_draft_verif_steps` counts only
  **non-empty** speculative verifications. Zero-draft rounds are excluded from the mean while still costing
  generation time.

So `cost/row` mixed a conditional statistic with whole-generation timing and did **not** measure the cost of an
N-row target verification. The n-max 3 arm's 66 accepted / 77 proposed implies ~1.97 proposals per counted
verification, not 3. **The "batching efficiency" explanation is therefore withdrawn.**

What still stands, because it was measured directly rather than derived:
- MTP loses at every n-max and both depths with f16 KV (measured throughput).
- The pass-cost ratio is depth-independent (measured).
- `LLAMA_MTP_OVERLAP=0` changes nothing (measured).

**Next experiment (Astra's control):** same n-max 2 arm with only `--spec-draft-p-min 0.0`, against a matched
no-spec baseline. If full two-draft proposals do not beat the baseline beyond run-to-run variation, MTP stays off.
Script: `run/ornith-mtp-pmin-9de4c4.sh`.

### A concrete, patchable cause: the 3072 expert-dedup gap

The counter review above invalidated my derivation, but reading the kernel found a real gap that explains both
regimes without any derived statistic.

`ggml/src/ggml-cuda/repack-gcn.cu:6682` gates the fused Q4_K gate/up **expert-dedup** path on `ne00 == 2560`:

```c
if (n_tokens > 1 && n_tokens <= 6 && n_assign <= 64 && up_w->type == GGML_TYPE_Q4_K && ne00 == 2560 && moe_dedup_enabled()) {
    // a few tokens: each expert read once for all tokens routed to it, per-token activations
```

That path exists *precisely* for "a few tokens" (2-6) — the MTP verify batch size. Ornith's gate/up width is
**3072**, so its verify passes miss the gate and fall through to the generic path, which re-reads expert weights
per (token, expert) pair instead of once per expert. With 8 experts routed per token and ~43 GB of experts
streamed from host memory, that is the dominant cost.

This explains both regimes without contradiction:

- with q8_0 KV the single-row path was slow (36.92 t/s), so a non-deduped 2-4 row pass still won;
- with f16 KV the single-row path is fast (48.44 t/s), and a non-deduped multi-row pass cannot keep up.

**The fix is two lines**, not a research project. The kernel is generic in its template parameters
(`n_sub = LANES * ITERS`, `for j < ITERS`, `sb = l16 + LANES*j`, `n_super = n_sub/8`), and `ne00/32` is exactly
`n_sub`: 2560/32 = 80 = 16x5 (`<5,*>`), 3072/32 = 96 = 16x6 (`<6,*>`).

Patch applied in a separate tree (`$HOME/src/llamacpp-3072-dedup`; the shared `build-iq` is untouched, so
other sessions are unaffected):

- gate widened to `(ne00 == 2560 || ne00 == 3072)`;
- dispatch `<6,4>` / `<6,6>` for 3072, keeping `<5,*>` for 2560.

`moe_dedup_route<NTMAX>` is safe for 6 slots (`sl[NTMAX]` with a `t < n_tok` guard), and `lane < n_used*n_tok`
needs `n_used*n_tok <= 64` — Ornith is 8x6 = 48, already covered by the `n_assign <= 64` gate.

**Status: the patched kernel compiles** (`repack-gcn.cu.o` built). **Correctness parity is NOT yet run** — the
dedup path is a new code path at this width, so no speed number from it counts until it reproduces the stock
build's tokens. Gate: `run/ornith-3072-dedup-parity-9de4c4.sh` (MTP enabled, because a plain decode never
triggers dedup).

**Separate kernel lead (not a setting):** `ggml/src/ggml-cuda/repack-gcn.cu:6682-6696` gates the fused Q4_K
gate/up expert-dedup path on `ne00 == 2560`; Ornith's gate/up width is 3072, so it misses that specialization.
The template at 2833-2919 supports a `<6,4>` specialization (6 x 16 x 32 = 3072). `GGML_CUDA_FORCE_MMQ` is not a
workaround: repacked expert tensors dispatch before generic MMQ selection.

### CORRECTION (session 1ba150, 2026-11-15): the 3072 Q4_K dedup patch cannot affect Ornith

The section above is **wrong for this model**, and the patch it describes is **not a viable fix**. Two pieces of
evidence, both checkable without a GPU:

**1. Ornith's expert tensors are not Q4_K.** Parsing the GGUF tensor table directly
(`Ornith-122B-AD-D4.gguf`, 49 MoE blocks):

| tensor | types |
|---|---|
| `ffn_gate_exps` / `ffn_up_exps` | **IQ2_S x96** (blk.0-47) + **Q4_K x2** (blk.48 only) |
| `ffn_down_exps` | IQ3_XXS x48 + Q4_K x1 (blk.48) |

All gate/up widths are 3072 as stated. But the dedup gate requires `up_w->type == GGML_TYPE_Q4_K`, so it can
only ever fire on **blk.48 — 1 layer of 49**.

**2. The Q4_K path is not even reached for those layers.** `ggml_cuda_mul_mat_id_repacked` begins:

```c
if (src0->type == GGML_TYPE_IQ2_S || src0->type == GGML_TYPE_IQ3_XXS) {
    iq_native_launch(ctx, src0, nullptr, src1, ids, dst, 0);
    return;                       // <-- returns before the line-6682 gate
}
```

So for 48 of 49 layers the widened gate is dead code. Even if the patch were correct, its ceiling is ~1% of
expert work. It was built and smoke-tested but **never parity-checked, and it is now abandoned**; the tree
`$HOME/src/llamacpp-3072-dedup` stays on disk as a record only.

### What the IQ2_S path actually does — and the lever that was never measured

Production sets `GGML_CUDA_IQ_MOE_FAST=1` (`ornith-fast.conf` → `ORNITH_ENV`). Mode 1 matches none of the
mode-specific branches in `iq_native_launch`, so it falls through to `iq_native_matvec` with
`grid(w->ne[1]/64, ids->ne[0], ids->ne[1])` — one block per **(token, used-slot)**, weights re-read per token.
No dedup, exactly as the original section claimed, but via a different code path than stated.

The dedup for IQ2_S **already exists in the stock binary** and is selected by `GGML_CUDA_IQ_MOE_FAST=5` (or
`GGML_CUDA_IQ_MOE_LAYOUT=wide`) when `n_tokens <= 4`:

- `iq_v5_worklist` (repack-gcn.cu:5935) builds a stable unique-expert list with per-token slot indices;
- `iq_v5_matvec<IQ2,NT>` (5993) loads each weight record **once per unique expert** (`base` uses `expert`) and
  computes NT token dot products from that single load.

4 tokens is exactly the MTP n-max 3 verify width. `strings build-iq/bin/libggml-hip.so.0.24.0 | grep -c
iq_v5_matvec` = 36, so it is compiled in.

**Correction to my own first pass:** this path *has* been measured, at kernel level, in
`results/runs/20261114T2028Z-9de4c4-ornith-iq-moe-ab` (`tests/test-ornith-iq-moe.cpp`, which drives the real
`ggml_backend_graph_compute` dispatch with the mode set by env and the repack buffer type for modes >= 2, so the
numbers are from the production code path, not a copy). Mode >= 2 also changes the weight layout: modes 2-5
repack IQ2_S/IQ3_XXS, while production mode 1 does **not** (`ggml_cuda_repack_tensor_supported` returns true for
IQ2_S only for modes 2,3,4,5) and instead runs the mmvq IQ-MoE kernel on the original layout.

us/call, lower is better:

| batch | fused | stock (mode 0) | v1 (mode 1, production) | v5 (mode 5, dedup) |
|---|---|---|---|---|
| 1 | 0 | 62.689 | 81.316 | **125.667** |
| 2 | 0 | 105.774 | **89.458** | **286.604** |
| 2 | 1 | 203.467 | **151.431** | **512.704** |

v5 is **2.0x slower than stock at batch 1** and **2.7x slower at batch 2**, and that is on the test's routing,
which deliberately gives every second token the previous token's full expert set (`if (t%2) copy previous`) —
i.e. far *more* dedup-friendly than real top-8 routing over 256 experts. The harness also charges v5 for the
full non-deduped byte count, so its real effective bandwidth is even worse than the printed GB/s suggests.

The verdict on this lever is therefore already in: **mode 5 cannot be the production path**, because it taxes
every single-token decode by ~2x to save a fraction of a multi-token pass. v1 (mode 1) is what production
already runs, and it is the fastest kernel at batch 2 — its +34% is already inside the 45.29 t/s baseline.

### Why the payoff is nevertheless capped (arithmetic, from already-measured arms)

`run/ornith-mtp-root`, 16K, 128 tokens, f16 KV, greedy, mode 1:

| arm | t/s | drafts accepted | tokens/pass | pass ms | pass / decode |
|---|---|---|---|---|---|
| none | 45.29 | — | 1.00 | 22.1 | 1.00 |
| n1 | 41.29 | 44/48 (92%) | 1.92 | 46 | 2.08 |
| n2 | 43.55 | 62/72 (86%) | 2.72 | 62 | 2.80 |
| n3 | 38.03 | 66/77 (86%) | 2.57 | 67 | 3.03 |

Break-even needs `tokens/pass > pass/decode`. The best arm (n2) is short by **3%** (2.72 vs 2.80). Dedup can
only save the duplicate-expert fraction: 256 experts, top-8, 4 tokens = 32 assignments, so expected duplicate
pairs ≈ C(32,2)/256 ≈ 1.9, i.e. **~6%** of expert weight traffic. A 6% saving against a 3% gap is the *only*
reason this is not already settled — marginal, and it must be measured rather than assumed.

Note also that n1 (2 rows) is *slower* than n2 (3 rows) despite higher draft acceptance, which refutes the
simple "fewer rows is cheaper" model: pass cost is not linear in row count.

**Test written but deliberately NOT run:** `run/ornith-iqv5-dedup-1ba150.sh` — stock binary, no kernel
changes. It runs `m1-none` then `m5-none` and stops there if mode 5 costs the single-token path by more than
3%, which the kernel table above predicts it will; only if mode 5 is somehow free does it continue to `m1-n2`,
`m5-n2` and `m5-n2p0` (p-min control).

It was not run, on purpose. The kernel numbers already answer the question, the test's routing is *more*
dedup-friendly than real top-8 traffic so real behaviour can only be worse, and the prediction is a ~24%
decode regression (the expert kernel is ~9.2 of ~24 ms/token, and 125.7/81.3 us = 1.55x on it). Repo rule: do
not repeat a rejected configuration without new evidence. The script is left in place for anyone who wants
the end-to-end confirmation anyway; it costs ~5 minutes and self-aborts after two arms.

**What would still be needed for MTP to win:** not a setting. At n-max 2 the pass is 2.80x a decode step and
yields 2.72 tokens, a 3% shortfall, and a *perfect* dedup kernel could only recover the duplicate-expert
fraction — 24 assignments over 256 experts is ~1.1 duplicate pairs, ~4.5% of expert weight traffic, and expert
traffic is most but not all of the pass. So even a flawless dedup implementation lands within noise of
break-even. That is a kernel-engineering project with a break-even target, not a configuration fix, and it is
not worth the engineering for a 0-3% outcome when the no-spec path is already at 48.44 t/s on real turns.

## Why MTP loses on this box (session 1ba150, 2026-11-15) — full diagnosis

Run `20261114T2359Z-1ba150-ornith-mtp-regime`. This supersedes the "3072 dedup gap" theory above: that patch
was inert (IQ2_S experts, gate unreachable, 1 of 49 layers) and is abandoned.

### 1. MTP is working correctly — this is not a broken head

- No-spec arm: 21 lines of `unused tensor blk.48.nextn.* -- ignoring`.
- MTP arm: **zero** such warnings, plus `creating MTP draft context against the target model`.
- Draft acceptance 0.891 / 0.904 / 0.904, mean len 2.70-2.71, `graphs reused = 135` and `215` for 464 tokens.

So the nextn head loads only with the spec flag, drafting quality is fine, and graphs are reused rather than
rebuilt per pass. Nothing is misconfigured at the MTP layer.

### 2. The box is dequant-bound, not bandwidth-bound

Telemetry from the same run (active samples only):

| metric | value | reading |
|---|---|---|
| gfx activity | mean **99.6%** | ALU saturated |
| memory clock | **1000 MHz, pinned** | at maximum, not throttled |
| power | mean 144 W, peaks 196-198 W vs a 150 W cap | pinned at the cap (MI50 TDP 300 W) |
| effective bandwidth | 3.70 GB/token ÷ 22.08 ms = **168 GB/s of 1024 = 16.4%** | not memory-bound |

A kernel at 16% of peak with the memory clock at max and the ALU at 100% is dequant-bound. IQ2_S needs
`iq2s_grid` table lookups per sub-block, which is ALU/LDS work on gfx906 — unlike Q4_K/Q6_K, which dequantize
with plain nibble arithmetic.

### 3. A 2-card layer split delivers about one card's throughput

Over 518 telemetry samples: both cards busy **33.8%**, only card 0 busy 11.2%, only card 1 busy 7.5%, neither
47.5%. While working: 64.3% both, **35.7% one-card-only**. With `-sm layer` and a 1-4 token batch the cards
mostly take turns, so the second MI50 is idle much of the time.

Tensor split does not rescue it: 41.11 vs 40.26 t/s at d4096 (NOTES.md 22:38) — PCIe allreduce cancels the
second card, and RCCL is OFF in this build.

### 4. The efficiency rule: nothing reaches 1.0

`pass_ms = 1000/tps × mean_len`, `ratio = pass_ms / decode_step_ms`, `efficiency = mean_len / ratio`.
Historical arms at 27666 tokens (run/ornith-mtp-root):

| arm | t/s | mean len | pass ms | ratio | efficiency |
|---|---|---|---|---|---|
| none | 45.29 | 1.00 | 22.1 | 1.00 | 1.000 |
| n-max 1 | 41.29 | 1.92 | 46.5 | 2.11 | 0.912 |
| n-max 2 | 43.55 | 2.72 | 62.5 | 2.83 | 0.962 |
| n-max 3 | 38.03 | 2.57 | 67.6 | 3.06 | 0.840 |

The ratio is set by **distinct experts**, not row count: 8 of 256 per token, so 4 rows touch
`256 × (1 − (1 − 1/256)^32) ≈ 30` distinct experts versus 8 for one token — about 3.75x the dequant work for
at most 4 tokens. Break-even therefore needs >94% acceptance; measured acceptance is 86-94%. Expert dedup
cannot help because overlap is ~1.1 duplicate pairs of 24 assignments, which is why its ceiling was ~4.5%.

### 5. Levers tested, and levers already at their optimum

Tested in run `20261114T2359Z` (28882-token prompt, f16 KV, greedy):

| arm | mode | spec | t/s | vs no-spec | mean len | pass ratio | efficiency |
|---|---|---|---|---|---|---|---|
| m1-none | 1 | none | **46.44** | baseline | 1.00 | 1.00x | 1.000 |
| m1-n2p0 | 1 | n-max 2, p-min 0 | 43.20 | -7.0% | 2.38 | 2.56x | **0.930** |
| m0-none | 0 | none | 43.57 | -6.2% | 1.00 | 1.00x | 1.000 |
| m0-n2p0 | 0 | n-max 2, p-min 0 | 38.92 | -16.2% | 2.38 | 2.84x | 0.838 |
| m1-n2p075 | 1 | n-max 2, p-min 0.75 | 34.65 | -25.4% | 2.52 | 3.38x | 0.746 |
| m1-n1p0 | 1 | n-max 1, p-min 0 | 27.37 | -41.1% | 1.77 | 3.00x | 0.589 |


- **p-min is a variance trap, not a lever.** In-run, p-min 0 beat p-min 0.75 by 24.7% (43.20 vs 34.65). But
  the historical p-min 0.75 arm measured **43.55** at the same depth, and the logs show why: `graphs reused`
  was **26** in my p-min 0.75 arm versus **52** historically. `common/speculative.cpp:1372` truncates the
  draft loop on `cur_p->data[0].p < p_min`, so when draft confidence dips the run proposes fewer drafts
  (65 vs 72 generated), needs more passes, and rebuilds the CUDA graph more often. p-min 0 reaches 43.20 with
  `graphs reused = 50`, matching a *good* p-min 0.75 run rather than beating it. The in-run delta is variance,
  not a p-min effect, and every arm is still 7% short of no-spec.
- **Mode 1 beats mode 0 by 6.2%** end-to-end, so the kernel test's batch-1 advantage for mode 0 (62.7 vs
  81.3 µs) does not survive. Production mode is correct.
- **MTP is unstable here, not just slow.** Same n-max 2, only p-min differs: 43.20 (p-min 0, mean len 2.38,
  acceptance 0.695) vs 34.65 (p-min 0.75, mean len 2.52, acceptance 0.938). n-max 1 with p-min 0 collapses to
  **27.37 t/s** (mean len 1.77, ~72 passes). Pass costs from the logs: none 21.4 ms, n2p0 54.7, n2p075 72.2,
  n1p0 64.2. Graph-reuse count does not explain the spread (n1p0 reused 69 and was slowest; n2p075 reused 26).
  So MTP on this box is slower than no-spec *and* high-variance across near-identical configs — a second
  independent reason not to ship it.


Already optimal by default, verified from `--help` (passing them proves nothing): `--spec-draft-backend-sampling`
(enabled), `--spec-draft-sampling` (greedy, correct for temp 0), `--spec-draft-type-k/v` (f16), `-ub` 512
against a ≤4-token verify width. Residency is settled: 26032 + 28178 MiB VRAM for a 43 GiB model, all experts
resident, so `--n-cpu-moe` would only make it worse.

### 6. Why other people's MTP works

The public wins are on models where verify rows share work:
- **Qwen3.8-27B**, `draft-mtp n-max 2` = +59.8% on an RTX 3090. Its GGUF is on this box
  (`castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf`) and scanning it shows **no `ffn_gate_exps` tensors: it is
  dense**. Four rows share one weight matrix, so the pass costs ~1x.
- **Qwen 3.6 35B-A3B** on a 5060 Ti: 98 → 144 t/s. Only 3B active params, UD-Q4_K_XL, bandwidth-bound.

Ours is `qwen35moe`, 256 experts, gate/up experts in IQ2_S, 43 GiB, 150 W cap, one card at a time. Every one of
those four properties pushes against MTP, and they are not reachable by a flag.

### Verdict

**MTP cannot beat no-speculation on Ornith on this box.** Best measured no-spec is 48.44 t/s on a real OMP
turn at 262144 (MTP n-max 3: 43.69). The best MTP config found (n-max 2, p-min 0) is 7% short at ~29K depth
and cannot close that gap, because the pass cost is set by distinct-expert dequant work on a compute-bound card.

What would have to change, in order of expected value:
1. **A cheaper-dequant quant.** Q3_K (~53 GiB, stored as Q6_K planes in this build) fits 64 GiB VRAM and
   dequantizes far more cheaply than IQ2_S. This is the one change that could move the box from ALU-bound to
   bandwidth-bound, and it needs a re-quant of the 122B model.
2. **A higher power cap.** The cards want ~198 W and are held at 150 W. Worth ~1.5-1.8x ALU throughput, but it
   does not change the row ratio. Requires explicit approval.
3. **A working allreduce** (RCCL, or a faster internal one) so tensor split actually uses both cards. Measured
   tensor split is ~= layer split today because allreduce cancels the gain.
4. For MTP specifically: a dense model, or a MoE with far fewer experts per token so rows overlap.

## Real-turn A/B at ctx 262144: MTP WINS at shallow depth (session 1ba150, 2026-11-15)

Run `20261115T0010Z-1ba150-ornith-mtp-realturn-pmin0`. Same harness that produced the 48.44 baseline: 5 tool
schemas, greedy, temp 0, f16 KV, layer split, ctx 262144, **16391 populated prompt tokens**, 3 probes per arm.

| arm | probes (t/s) | median | completion |
|---|---|---|---|
| none | 48.38 / 40.83 / 46.16 | 46.16 | 97 tok |
| **draft-mtp n-max 2 p-min 0** | **52.90 / 55.04 / 54.78** | **54.78** | 205 tok |

**+18.7% for MTP, above the 48.44 reference.** Draft acceptance 0.659, mean len 2.32.

### This contradicts the bench, and depth is the likely reason

The six-arm bench at **28882** tokens had the same config at 43.20 vs 46.44 no-spec, i.e. **-7.0%**. Here at
**16391** tokens it is **+18.7%**. The sign of the effect flips with depth.

Mechanism: a verify pass processes R rows, so it multiplies attention work by ~R while expert work scales with
distinct experts. At shallow depth attention is a small fraction of the pass, so the batch is nearly free and
MTP wins; at deep context attention grows and the pass cost climbs toward the row multiplier, so MTP loses.
That is consistent with the earlier observation that n-max 1 (2 rows) beat n-max 3 (4 rows) in efficiency.

### Not yet a settled win — two confounds

1. **Different completion lengths.** The arms generated 205 vs 97 tokens, so different content and different
   acceptance pressure. Decode t/s normalises for length, but content affects acceptance and therefore the
   amount of speculation actually exercised.
2. **Thin sampling.** 3 probes, and the no-spec arm spans 40.83-48.38 t/s on identical input.

Confirmation required before landing: pin completion length, 5 probes per arm, and run at both ~16K and ~29K
populated depth to test the depth hypothesis directly.

### Side observations worth keeping

- Load time at ctx 262144: **70 s no-spec vs 210 s MTP**. The MTP path is ~3x slower to come up.
- Prefill: 479 t/s no-spec vs 402 t/s MTP. MTP costs prefill too.
- First-probe wall time: 36.27 s no-spec vs 44.66 s MTP, so TTFT suffers as well.

### The pass ratio explains the flip, and it is depth-driven

Same config (mode 1, n-max 2, p-min 0) at two populated depths:

| case | depth | no-spec | MTP | mean len | pass ms | pass ratio | efficiency | delta |
|---|---|---|---|---|---|---|---|---|
| bench | 28882 | 46.44 | 43.20 | 2.38 | 55.1 | **2.56x** | 0.930 | -7.0% |
| real turn | 16391 | 46.16 | 54.78 | 2.32 | 42.4 | **1.95x** | **1.187** | **+18.7%** |

`efficiency = mean_len / pass_ratio`; above 1.0 MTP wins. The pass costs **30% more at 29K than at 16K**
(2.56x vs 1.95x a decode step) while tokens-per-pass is essentially unchanged (2.38 vs 2.32). So the entire
sign flip comes from the pass getting more expensive with depth, not from drafting quality.

Mechanism: a verify pass processes R rows, multiplying attention work by ~R, while expert work scales with
distinct experts (which barely changes with depth). At shallow depth attention is a small part of the pass, so
batching rows is nearly free and MTP wins. As depth grows, attention dominates the pass and the cost climbs
toward the row multiplier.

**Actionable consequence:** MTP is not "off for Ornith" — it is **depth-dependent**. The break-even lies
between 16K and 29K populated tokens. Production should enable MTP below the break-even and disable it above,
with the threshold measured rather than guessed. That replaces the previous blanket "MTP off" rule.

**Still to confirm:** pin completion length (the arms gave 205 vs 97 tokens), 5 probes per arm, and sweep
depth (8K / 16K / 24K / 29K) to locate the crossing.

Depth payloads verified with `llama-tokenize` against the real model, so the sweep lands where intended:

| payload | handlers | measured tokens |
|---|---|---|
| 8k | 111 | 7785 |
| 16k | 222 | 15888 |
| 24k | 333 | 23991 |
| 29k | 400 | **28882** (matches the earlier bench exactly) |

## Expected gain from the three regime levers (analysis, 2026-11-15)

Baseline to beat: no-spec 46–48 t/s on real turns; MTP 54.78 t/s at 16K populated depth (pending confirmation).
All three levers attack the same root cause found above: the expert kernel runs at ~16% of memory bandwidth
because IQ2_S dequant is ALU-bound, and the box is power-capped with the two cards mostly taking turns.

### 1. Power cap 150 W → 200 W (user approved 2026-11-15)

Evidence for headroom: during the MTP run the cards read mean 144 W with **peaks of 196–198 W** against a
150 W cap, while sclk swung 923–1720 MHz. A card asking for ~198 W and held at 150 W is clock-limited.
Temps are far below the guard trips (edge 33 °C, junction 36 °C, HBM 38 °C vs 80/90/95 °C), and the hardware
cap is 225 W, so 200 W is both safe and within spec.

Expected: **~1.1–1.3x** on decode. Not 1.33x, because power does not scale linearly with clock and the workload
is already ALU-saturated rather than idle. It lifts decode and MTP together, so it does **not** change the
MTP-vs-no-spec ratio; it raises the whole curve.

Cost: no rebuild, no code change. `run/ornith-powercap-1ba150.sh` sets 200 W, runs both arms, and restores
150 W on every exit path including failure. ~6 minutes of card time.

### 2. RCCL allreduce so tensor split uses both cards

The interconnect is **not** the constraint: both MI50s (card0 and card2, vendor 1002 device 66a1) run at
**PCIe 4.0 x16**, 16 GT/s, ~25 GB/s practical. A tensor-split layer needs one allreduce of the hidden state,
12288 floats = 49 KB, which at 25 GB/s is ~2 µs. Across 48 layers that is **~96 µs per token against a 21 ms
token — about 0.5%**. So a correct allreduce should be nearly free.

Yet tensor split measured only 41.11 vs 40.26 t/s at d4096 (+2%), i.e. the second card contributes almost
nothing. Since the link is fast enough, the loss is in the implementation, not the wire. Two candidates, and
the second is probably the bigger one:

  a. the internal allreduce is slow/jittery (NOTES.md: "allreduce latency/jitter is the lever"), and
  b. **the tensor-split meta backend drops the IQ repack path** (NOTES.md 21:59: "`-sm tensor` meta buffers
     DROP repack ... then runs stock MMVQ under tensor split"). That gives up the repacked IQ kernels that
     made mode 1 fast in the first place.

Consequence for planning: RCCL alone may not deliver. If (b) dominates, tensor split trades a fast kernel for
a second card and nets out near zero — which is exactly what was measured. So the RCCL build is worth doing as
a cheap experiment, but the expected gain should be stated conservatively as **unknown, possibly near zero**,
and the repack-under-tensor-split issue is the more promising target if tensor split is to be pursued.
`build-rccl` is already configured with `GGML_HIP_RCCL=ON` and RCCL is installed at
`/opt/rocm-6.4.1/lib/librccl.so`, so the build is the only missing piece.

### 3. Cheaper-dequant quant (Q3_K)

This is the only lever that attacks the ALU bottleneck directly. IQ2_S dequantises with `iq2s_grid` table
lookups; Q3_K in this build is stored as Q6_K planes and dequantises with plain nibble arithmetic.

Projection at 10B active params, holding everything else fixed:

| effective bandwidth | decode |
|---|---|
| 168 GB/s (today, IQ2_S) | 46 t/s |
| 250 GB/s | ~62 t/s |
| 350 GB/s | ~87 t/s |

Quality is an **upgrade**, not a downgrade: current file measures 2.96 bits/weight overall with experts at
IQ2_S (~2.06) and IQ3_XXS (~3.06); Q3_K is ~3.44.

The open risk is **fit**, not quality: ~53 GiB model + ~11 GiB of f16 KV and buffers at 262144 ≈ 64 GiB, which
is the exact VRAM ceiling. It would need ctx reduced to ~131072 or q8_0 KV.

**This projection is unmeasured.** The dense Q4_K control that would have given the first real
bandwidth datapoint was cut when its load stalled in uninterruptible I/O on `$MNT/ai-test` (14.8 MB read of
17.5 GB in 105 s). Re-run it from `$MNT/ai-active` before trusting the table.

### Why the bandwidth number is still unmeasured, and what would settle it

Known on this box: the IQ2_S expert kernel tops out at **128.6 GB/s at batch 1** and **152–158 GB/s at batch 2**
(`tests/test-ornith-iq-moe`, real dispatch), which is 12–15% of the 1024 GB/s theoretical peak. Ornith's
whole-model effective bandwidth works out to the same ~170 GB/s, so the kernel is the limit, not the model.

What is *not* known: what a Q4_K/Q6_K kernel achieves here. I could not derive it from the Flash-Next endpoint
either — its shard metadata exposes only `general.architecture = qwen4exp` with no expert counts, so its active
parameters per token cannot be computed reliably, and its 83.6 GB of shards do not fit the 64 GB of VRAM in a
way that makes the comparison clean.

So the 62 / 87 t/s projections above are **arithmetic from an assumed bandwidth, not a measurement**. The one
cheap measurement that settles it is the dense control: Qwen3.8-27B is dense, so bytes/token equals its file
size (17.56 GB) and effective bandwidth is simply `17.56 x t/s`. At 30 t/s that is 527 GB/s; at 20 t/s, 351;
at 15 t/s, 263. That single number tells us whether a cheaper-dequant Ornith quant could clear 48 t/s.

`run/ornith-mtp-dense-control-1ba150.sh` is repointed to `$MNT/ai-active` and needs only the GPU.

### A real Q4_K datapoint exists on this box after all

`results/runs/20261114T2308Z-59afbb-qwen-tp-trace` (session 59afbb) measured the dense Qwen3.8-27B at
**UD-Q4_K_XL** with MTP n-max 2 and fp16 KV under **tensor parallel 2**: `decode_tps_warm2 = 62.70 t/s`,
66 GPU layers offloaded.

| case | bytes/token | ms/token | effective BW | peak | % of peak |
|---|---|---|---|---|---|
| Ornith IQ2_S, layer split (one card active) | 3.70 GB | 21.53 | **172 GB/s** | 1024 | **16.8%** |
| Qwen3.8-27B Q4_K, TP2 (both cards) | 17.56 GB | 15.95 | **1101 GB/s** | 2048 | **53.8%** |

So a Q4_K model on this same box reaches **54% of aggregate peak**, versus **17% of a single card's peak** for
IQ2_S under layer split — a 3.2x gap in bandwidth efficiency.

**Honest caveat:** quant and split mode both differ between these two rows, so this *bounds the opportunity*
rather than isolating the quant. It proves the hardware can sustain ~1.1 TB/s aggregate with a cheap-dequant
quant and a working two-card split; it does not prove Q3_K alone would do it under layer split.

### What that implies for a Q3_K Ornith

At 10B active of a 53 GB file, bytes/token is 4.34 GB. Projected decode:

| effective bandwidth | decode |
|---|---|
| 300 GB/s | **69 t/s** |
| 500 GB/s | **115 t/s** |
| 800 GB/s | **184 t/s** |

Even the pessimistic 300 GB/s case clears the 48 t/s reference by 44%. The realistic band is 69–184 t/s, and
the open question is only which bandwidth a Q3_K expert kernel actually reaches under layer split.

## Correction — the MI50 host links are ASYMMETRIC, and they are Gen3, not Gen4 (2026-11-15 00:30Z, session 1ba150)

Measured live with sysfs `current_link_speed` / `current_link_width` along each device path (`lspci -vv`,
`readlink -f /sys/bus/pci/devices/<bdf>`). This CORRECTS an earlier inference in this report that both cards sat on
PCIe 4.0 x16.

| card | device path (endpoint → root) | effective bottleneck |
|---|---|---|
| `<pci-45>` | <pci-45> 16 GT/s x16 → <pci-44> 16 GT/s x16 → **<pci-43> 8 GT/s x8** → 40:01.3 8 GT/s x8 | **Gen3 x8 ≈ 7.88 GB/s** |
| `<pci-48>` | <pci-48> 16 GT/s x16 → <pci-47> 16 GT/s x16 → **<pci-46> 8 GT/s x16** → 40:03.1 8 GT/s x16 | **Gen3 x16 ≈ 15.76 GB/s** |

Both endpoints negotiate 16 GT/s x16 internally; the upstream root ports are Gen3, and one of them is x8. So the
two cards have **half and full** host bandwidth respectively — a 2x asymmetry, not the symmetric PCIe 4.0 x16 pair
assumed earlier.

**What this changes:** the earlier "RCCL allreduce is ~0.5%/token" figure used PCIe 4.0 x16 (32 GB/s). Redone with
the real x8 bottleneck: one allreduce of ~49 KB per layer at 7.88 GB/s is ~6.2 us, and the x8 card gates every
collective. 49 layers x 49 KB = ~2.4 MB/token, ~305 us/token = **~1.4% at 46 t/s** — three times the earlier
estimate, still small. The conclusion is unchanged and if anything strengthened: RCCL cannot pay for itself,
because tensor split also drops the IQ repack path, which is worth more than 1.4%.

**Open, not claimed:** whether the x8 link contributes to the observed "one card idle 35.7% of working time"
pattern. It is a plausible candidate but NOT established — the experts are VRAM-resident, so PCIe carries only
hidden-state handoffs (~10 KB per layer boundary), which is far too little to gate a layer. A scheduling artifact
remains the better explanation until measured.

**Also found:** `scripts/golden_check.py` reports GOLDEN STALE — G-HW-01 still says "exactly one MI50 installed"
and G-HW-02 still places it at `<pci-0b>` / root `00:03.1`. Live has two cards at `<pci-45>` and `<pci-48>`. This is
pre-existing staleness in a shared file (D3/W5), recorded here rather than rewritten; it needs a GOLDEN.md
correction by whichever session owns that row.

## CORRECTION — MTP is NOT depth-gated; it is acceptance-gated (2026-11-15 00:36Z, run 20261115T0031Z-1ba150-ornith-mtp-depth)

The "depth-gated MTP" conclusion earlier in this report is **wrong**, and the sweep designed to confirm it instead
refuted it. Same config, ctx held at 262144, completion pinned at 128 tokens, 4 depths in one payload family:

| depth (tokens) | no-spec | MTP | mean_len | pass_ratio | efficiency | delta |
|---|---|---|---|---|---|---|
| 7785 | 50.08 | 47.34 | 2.08 | 2.20 | 0.945 | -5.5% |
| 15888 | 48.68 | 52.29 | 2.27 | 2.11 | 1.074 | +7.4% |
| 23991 | 46.85 | 46.10 | 2.08 | 2.11 | 0.984 | -1.6% |
| 28882 | 46.21 | 48.84 | 2.38 | 2.25 | 1.057 | +5.7% |

Efficiency does not cross with depth — it oscillates, and it follows **acceptance**:
corr(efficiency, mean_len) = **+0.88** vs corr(efficiency, depth) = +0.51 (n=4, indicative only). Overall MTP
**+1.4%** (48.64 vs 47.95 t/s) with **higher variance** (stdev 2.68 vs 1.76). Break-even sits at
**mean_len 2.17** (the mean pass_ratio).

**What actually produced the earlier +18.7% / -7.0% pair:** not depth, but a pass_ratio difference between those
two runs (1.95 real-turn vs 2.56 bench) plus acceptance variance between different payloads. The real-turn arm
drafted prose well (acceptance 0.659, mean_len 2.32, cheap passes); the bench arm had expensive passes. Depth was
correlated by accident because the two runs also differed in depth.

**Consequence for production:** MTP cannot be gated on a token count. It pays only when the traffic drafts well
enough that mean_len exceeds ~2.17, which is a property of the workload, not the context length. Keep it OFF by
default; consider it only for workloads measured to draft well, and re-measure rather than assuming.

**Also corrected:** the `prompt=` column in the sweep is a prefix-cache delta, not the depth. See
`results/benchmarks.md` 2026-11-15 00:31Z for the full note and the payload sizes.

**Not established:** whether a different payload family (real OMP turns rather than synthetic code) shifts the
acceptance distribution enough to make MTP reliably positive. That needs repeats per cell, which this sweep did
not do (one sample per cell).

## Provenance note — agent model and remote compact (2026-11-15, user request)

The Ornith MTP work in this report was produced by an agent running **DeepSeek Flash**. The user reports that a
**remote compact** was performed on the session, and that the behaviour following it — repeated narration of
intended actions without issuing the corresponding tool calls, and a thinking loop the harness interrupted — is a
consequence of that compact.

This does not affect any measurement here. Every number comes from a `bench_record.py` run directory with a
manifest, exit code and recorded verdict: `20261115T0031Z-1ba150-ornith-mtp-depth` (exit 0),
`20261115T0010Z-1ba150-ornith-mtp-realturn-pmin0`, `20261114T2359Z-1ba150-ornith-mtp-regime`. None come from
agent narration. Readers should verify claimed actions against the filesystem after any compact rather than
trusting a summary of intent.
