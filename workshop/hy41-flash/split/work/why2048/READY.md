# why2048 — NOT FOUND as a small code fix (CPU read only, 12-26 23:25)

## Result
I did **not** find the cause in the time window, so there is **no commit, no build in `/srv/dev-bulk/builds/hy41/split/why_eng`** and no address check. `run_why.sh` is written as requested (reads `p2112.i32`, pass rule next token 50459) but has nothing new to run yet: it still points at the unchanged tree as of `b2865e88` (which gives 8482), and `mod/` there would need `vj_hy41_prefill_long` etc. copied/built.

## What the evidence pins down (DERIVED from the two measured facts)
- Tail mode (batched prefill positions 0..2047, then `StepBuilder` one-row decode kernels at 2048..2111) and full batched long prefill both give 8482, while `hy41_engine` one-row decode from position 0 gives 50459. `StepBuilder` at positions >= 2048 is the exact code `hy41_engine` runs (`tools/hy41_engine.cpp:188` and `tools/hy41_prefill_engine.cpp:2196-2200`), so the tail path differs from the reference **only in the prefilled state for positions 0..2047**.
- p1920 (batched prefill 0..1919 + 16 decode steps at 1920..1935) equals the one-row reference 16/16 tokens. At positions 1920..1935 `scan = sp && pos >= kTopPositions` is **false**, so those 16 steps never read the **index keys** and never test prefilled rows at **1920..2047**. They do read prefilled sparse/window cache rows for 0..1919.
- Therefore the divergence must be in one of: prefilled sparse index keys (pools 0..511), or prefilled cache rows (sparse/window, and the hidden state that produced them) at positions 1920..2047. Wrong keys alone only change which 1..16 of 512..527 pools are dropped at 2048..2111, so if it is keys it is a large systematic key error; otherwise it is the last pre-2048 batch (pos 1920, N=128).

## Ruled out by reading the code
1. **Long kernels vs decode kernels** (`ops/kernels/vj_hy41_prefill_long.hip` vs `ops/kernels/vj_hy41_step.hip`):
   - `vj_hy41_pre_long_query`: iw = row j of F32 `ix_proj` . cur, same 64-lane sequential sum as `vj_hy41_dense` (`index w`); iq rope over heads 0..15, dims 64..127, with `rope_s` row m (theta 1e7), same pairs/formula as `vj_hy41_index_query`.
   - `vj_hy41_pre_long_score`: n=(pos+m)/4, reads `keys[key_row(b)]` b<n, same 128-dim two-per-lane dot, relu, w[j], scale `1/sqrt(2048)` as `vj_hy41_index_score`.
   - `vj_hy41_pre_long_pick`: same `order_bits`, bisection over 32 bits, lower-pool tie order, ascending output, `sel[511]=key_row(own)` as `vj_hy41_index_pick`.
   - `vj_hy41_pre_long_attend`: same qh indexing, 9*64 dot with stride 4, wsum order, sink/softmax, latent accumulation in increasing i (`sel[i/4]*4+i%4`), same `*inv`.
2. **Prefill cache-row writers** (`vj_hy41_pre_query_s` `ops/kernels/vj_hy41_prefill_small.hip:77-99`, `vj_hy41_pre_query` `ops/kernels/vj_hy41_prefill_attn.hip:22-47`, `vj_cell` line 19): sparse tile path `((pos>>2)*576+d)*4+(pos&3)` equals `sparse_at` for pos < kMirrored; window `(pos&1023)*576+d`; latent 512 dims and rotary key 64 dims both written, theta 1e7 for sparse / 1e4 for window; pool_rope at pool start.
3. **Prefill index-store writers** (`vj_hy41_pre_index_store_s` `prefill_small.hip:159-194`, `vj_hy41_pre_index_store` `prefill_step.hip:256-282`, key rotation `prefill_step.hip:200-214`): 4-token pools aligned to batch pos (pos multiple of 32), fp16-rounded iv and gate, gate+ape per member, softmax pool average, rms*c_norm, last 64 rotated by pool_rope at first member, key at `cache_row(pool*4)/4`; same math as `vj_hy41_index_store` `vj_hy41_step.hip:416-462`.
4. **Token-major layouts**: `index k` (`kTokenMajor` -> `[token][128]`) and `index q` (`[token][2048]`) in `vj_hy41_pre_diag` (`prefill_dense.hip:67-76`) match what the small index-store/`pre_long_query` read and write. `pre_long_query`'s iw is self-written `[m][16]` and read the same by score.
5. **Allocator/aliasing**: `alloc_model` `get` is a bump allocator (unique addresses); keys/sparse buffers are `context`-sized (2144 -> 536 pools, 512 tiles used). `alloc_step_aliasing_caches` aliases the prefill cache/key pointers.
6. **Bounds/off-by-one at 2048**: W at pos=1920,N=128 is 32 (exact fit of e/mz/f sized from `pf_context=2048`); `latent_pieces(true,1920,128)=16`, chunks=16 scratch fits; same_vals/attend_sparse loops were checked for pool/tile boundary and prefetch clamping.
7. **Input feeding / RoPE / Engram / prompt parsing**: `p2112.i32` is read completely (2112 tokens); full prefill uses `token[p]` at position p and `fill_pre_rope(pos,batch)` with pos+m theta 1e7/1e4/pool; decode tail uses `fill_rope(din,dpos)` and `tokens[dpos]`; reference `hy41_engine.cpp` uses the same `tokens[pos]`, `fill_rope(in,pos)`.

## What was NOT checked on hardware (no GPU allowed)
- Actual prefilled sparse `keys[l]` bytes vs one-row decode for pools 0..511, and prefilled sparse/window cache rows at 1920..2047. Existing `--against N` in `tools/hy41_prefill_engine.cpp:671` refuses N>1024, which is why caches/keys below 2048 were never compared with decode; raising that limit to 2112 (or adding a dump of `b.keys[l]`/`b.sparse[l]` after p2112 prefill and after 2112 one-row steps) would identify the wrong buffer in one card run.
- My best remaining suspects, in order: (a) sparse keys for pools 0..511, (b) the batch at pos=1920..2047 (its `same_vals`/`attend_sparse` output and therefore deeper-layer cache rows), (c) a long-kernel/data-layout wrinkle that a CPU reference cannot see without the real weights.

## Exact command (coordinator only, when there is something to test)
```
VJ_LANE=split /srv/dev/projects/hy41-flash/card.sh -c 0,1,2 -t 180 -m exact \
  -d "Checks p2112 next token against the one-row decode reference 50459" \
  why1 -- /srv/dev/projects/hy41-flash/split/work/why2048/run_why.sh why1
```
Run script: `/srv/dev/projects/hy41-flash/split/work/why2048/run_why.sh`. PASS rule: exit 0 and `READ p2112 ... next token 50459`.
