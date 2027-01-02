# Ornith serving setup — strict audit (session 1ba150, 2026-11-15)

Scope: the whole Ornith serving stack as it actually exists on this machine — launcher, unit, config, builds, model
file, and the prior measurement record. Question asked: is there a small thing being missed, in the way one flag
(KV cache f16) moved Flash-Next from 48 to 70 t/s?

## 1. Why that specific win cannot repeat here

Flash-Next is a conventional attention stack, so quantizing its KV cache touched every layer and dominated at long
context. Ornith is a **hybrid**: its GGUF carries `qwen35moe.attention.recurrent_layers` as `1,1,1,0` repeating
(12 times) plus a trailing `0`, over 49 layers. That is **36 gated-delta-net recurrent layers and 13 layers with a
KV cache at all**.

So the f16 KV flag can only touch 13 of 49 layers here. It still paid — +30% (37.22 → 48.44 t/s on a real OMP turn
at 262144) — but it paid less than Flash-Next's +42%, and there is no second KV-shaped lever to find. The remaining
per-token cost is not concentrated in one tensor; it is spread across many small operations.

Model geometry read from the GGUF header: `block_count=49`, `embedding_length=3072`, `head_count=32`,
`head_count_kv=2`, `expert_count=256`, `expert_used_count=8`, `expert_feed_forward_length=1024`,
`context_length=262144`, `nextn_predict_layers=1`.

## 2. Where the time actually goes (quoted from the prior measured trace)

From `ORNITH-75-FEASIBILITY.md` §1.2, measured on this machine with a kernel trace (49 decode tokens, 64,295
kernels), per token:

| component | ms | note |
|---|---:|---|
| routed experts (stock `mul_mat_vec_q`, IQ2_S) | 9.17 | 1.236 GB → **135 GB/s** |
| dense Q4_K repacked + shared-expert GLU | 5.19 | 2.58 GB → ~500 GB/s |
| head Q6_K | 0.87 | |
| router / F32 matvecs | 0.71 | |
| everything else (norms, GDN 0.78, quantize 0.69, top-k 0.56, FA 0.53, small ops) | 5.96 | 27% of GPU time |
| **GPU busy** | **21.9** | |
| host/idle | ~2.0 | |
| **wall** | **23.9** | 41.8 t/s at the time |

Consequence: the expert kernel runs at 135 GB/s while the dense path runs at ~500 GB/s. That asymmetry, not a flag,
is the gap. A single-token ceiling of ~73 t/s holds even with expert reads made free.

## 3. Defects found

### 3.1 CPU pinning contradicts the thread count

`ornith-serve.sh` line 46 pins with `taskset -c 6-11` — **6 logical CPUs** — while line 16 passes
`--threads "${ORNITH_THREADS:-12}"` — **12 threads**. The SMT siblings of CPUs 6–11 are 18–23, so a 12-thread pin
would be `6-11,18-23`.

Impact: host/idle is ~2 ms of 23.9 ms per token (~8%), so this is worth a couple of percent at most, not a step
change. It is still a defect and untested.

### 3.2 Two of the five builds cannot run

| build | ROCm | llama-server | missing libs |
|---|---|---|---:|
| build-hip | 6.4.1 | 2026-11-08 | 0 |
| build-iq (used by the live config) | 6.4.1 | 2026-11-13 | 0 |
| build-npc | 6.4.1 | 2026-11-13 | 0 |
| build-r72 | — | 2026-11-13 | **3** |
| build-rnew | — | 2026-11-13 | **3** |

Only `/opt/rocm-6.4.1` is installed. `build-r72` and `build-rnew` were built against a ROCm that is gone, so the
README's "Not yet measured: … ROCm 7.2 build" cannot be measured as-is — it will not start.

`build-npc` is runnable and newer than the `build-iq` the config uses, and has never been A/B'd on D4 with f16 KV.

### 3.3 The measured-results table is stale in a way that misleads

Every decode number in `ornith-fast/README.md` was taken with `-ctk q8_0 -ctv q8_0`. The f16 KV win came later and
is not in the table, so the table's best figure (D4, layer split, 42.31 t/s) reads as current when the real number
is ~48. Anyone planning from that table will under-estimate the baseline by ~13%.

### 3.4 The unit disagrees with itself

`ornith-server.service` begins "[quote removed]" — but the unit **is**
installed at `~/.config/systemd/user/ornith-server.service` and is `enabled`, with two drop-ins
(`full-context.conf` setting `ORNITH_CONF=…/ornith-fast.conf`, and `router-slots.conf` adding `--slots`). It was not
running when checked.

### 3.5 The shipped q36 serve config points at a deleted model

`strata-ornith-122b-2gpu.json` targets `ornith122b-iq3xxs-b/…`, whose directory no longer exists. See
`results/ornith-q36-2card-1ba150.md` for the D4 replacement that was created.

## 4. What is not a defect

- `--cache-type-k q8_0 --cache-type-v q8_0` hardcoded in the launcher is **overridden** by `$ORNITH_ARGS`
  (`-ctk f16 -ctv f16`), because llama.cpp takes the last value for these flags. Verified by reading the launcher.
- `--tensor-split 1,1` with `--split-mode layer` is even layer distribution, which is what the measurements used.
- The model on disk is the **D4 requant** (43,064.54 MiB, 2.90 BPW per `requant-d4.log`), i.e. the variant that
  measured faster than AD (42.31 vs 34.15 t/s). Not the heavier original.

## 5. Ranked next actions

1. **First GPU run of the two-card q36 engine** — armed, see `results/ornith-q36-2card-1ba150.md`. This is the only
   path to the 55–85 t/s band.
2. `taskset 6-11,18-23` vs current, one window, cheap.
3. `build-npc` vs `build-iq` on D4 with f16 KV, one window, cheap.
4. Re-measure and republish the README table with f16 KV so the record stops under-selling the baseline.

Everything above needs a GPU window; none of it may preempt another session's running measurement.
