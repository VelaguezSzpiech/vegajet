# REPORT: incremental per-layer RAZOR scorer (DeepSeek-V4.1-Flash-1214)

Work dir: `/srv/dev-bulk/builds/vj-ds41-1214/w25-rolling-razor-scorer` (every write stayed here; the checkpoint
was read only, never modified).
CPU + Python only (`/srv/dev/opt/venvs/ds41-ref/bin/python`), re-niced to 10, BLAS/OpenMP capped at 8 threads.
No GPU call, no `/dev/kfd`, no `gpuq`, no `rocm-smi`.

## Status

| Item | Value |
|---|---|
| Layers scored **now** | **20 of 40** (`0`–`19`), i.e. every layer whose shards are byte-complete on disk |
| Per-layer cache | `layer_scores/layer_00.json` … `layer_19.json` |
| Merged keep-lists | `model.keep160.vjscore` (Recipe B), `model.keep136.vjscore`, `model.keep128.vjscore`, each 20/40 layers |
| Watch runner | tmux session **`ds41score`**, polling every 300 s until all 40 layers are scored and merged |
| Wall clock | 20 layers in **3 984 s** total (mean 199 s/layer, 135–281 s), peak RSS **580 MB** |
| Exactness | ranking identical to w7 on all 5 blocks w7 ever scored (0 mismatches); FP4 energy bit-identical |
| Pack check | `vj_fp8_pack --dry-run` accepts all three keep-lists; prune counts match exactly |

Monitoring (three equivalent views):

```bash
tmux attach -t ds41score                          # live runner output (detach: Ctrl-b d)
tail -f /srv/dev-bulk/builds/vj-ds41-1214/w25-rolling-razor-scorer/rolling_score.log
cd /srv/dev-bulk/builds/vj-ds41-1214/w25-rolling-razor-scorer && \
  /srv/dev/opt/venvs/ds41-ref/bin/python rolling_score_ds41.py --status   # table: ready / scored / in-flight shards
```

One-line progress: `grep -c "scored in" rolling_score.log` (diag runs add `energy 0.0s` lines, filter with
`grep -v "energy 0.0s"`), and `ls layer_scores | wc -l`.

## 1. Layers scored so far (exact)

| layer | scored at | total s | energy s | routing s | peak RSS MB | shard |
|---:|---|---:|---:|---:|---:|---|
| 00 | 17:54:57 | 135 | 131 | 4.5 | 550 | 00003 |
| 01 | 17:57:08 | 131 | 123 | 7.2 | 550 | 00004 |
| 02 | 18:00:04 | 176 | 166 | 10.7 | 551 | 00005 |
| 03 | 18:03:52 | 228 | 223 | 5.2 | 551 | 00006 |
| 04 | 18:07:21 | 209 | 204 | 4.9 | 551 | 00007 |
| 05 | 18:11:09 | 228 | 221 | 6.5 | 551 | 00008 |
| 06 | 18:17:54 | 178 | 173 | 4.6 | 526 | 00009 |
| 07 | 18:20:40 | 165 | 154 | 11.1 | 527 | 00010 |
| 08 | 18:23:17 | 157 | 152 | 5.1 | 580 | 00011 |
| 09 | 18:26:11 | 174 | 169 | 4.4 | 580 | 00012 |
| 10 | 18:29:50 | 219 | 209 | 10.3 | 580 | 00013 |
| 11 | 18:32:38 | 168 | 163 | 4.6 | 580 | 00014 |
| 12 | 18:35:42 | 184 | 178 | 6.0 | 580 | 00015 |
| 13 | 18:39:46 | 243 | 233 | 9.8 | 580 | 00016 |
| 14 | 18:44:27 | 281 | 218 | 62.9 | 580 | 00017 |
| 15 | 18:47:16 | 169 | 164 | 4.7 | 580 | 00018 |
| 16 | 18:51:13 | 237 | 181 | 55.5 | 580 | 00019 |
| 17 | 18:55:13 | 239 | 228 | 11.0 | 580 | 00020 |
| 18 | 18:58:42 | 209 | 191 | 18.0 | 580 | 00021 |
| 19 | 19:02:56 | 254 | 247 | 6.2 | 580 | 00022 |

Not scored yet (shard still downloading or absent): **20–39**. `20` sits in the in-flight shard `00023`.
Layers `14` and `16` spent 63 s / 55 s in the routing step because a competing 3.8 GB read was running; the
energy pass dominates every layer.

Every record stores its own `timing_s` (router/energy/routing), `rss_mb` (current/peak), the shards it read and the
exact score vectors, so the table above is regenerable from the cache alone.

## 2. Completeness gate

`rolling_score_ds41.py` reads `model.safetensors.index.json`, maps each layer's `layers.N.ffn.*` tensors to their
shards, and scores a layer only when **every** shard holding those tensors satisfies
`file_size == 8 + header_len + max(data_offsets[1])`. Shards that fail (still being written) are listed by
`--status` as in-flight and are never opened for payload. Current in-flight: `00023`–`00027` (16–52% each);
absent: `00028`–`00048`.

Tensors the score does *not* read are ignored for readiness but reported: layers **1 and 14** own `engram.*`
tensors in the absent shards `00047` / `00048`. The router/energy for those layers live in `00004` / `00017`, which
are complete, so both layers are scored now, and each record is written with a log line naming the pending shard.

Measured byte total: 3.8 GB read per layer (1 152 expert matrices + scales), ~37 MB/s sustained with four
read-ahead threads. Without those threads the same pass ran at 11 MB/s (the mount charges ~250 ms per 2.9 MB
read), which is why the pipelined reader exists: 135 s instead of ~330 s per layer.

## 3. Merge output and `vj_fp8_pack` verification

`--merge` writes one JSON per recipe from all cached `layer_*.json`, atomically, sorted by layer:

| file | keep/block | keep total (20 layers) | `vj_fp8_pack` report on the probe dir |
|---|---:|---:|---|
| `model.keep160.vjscore` | 160/384 | 3 200 | `160 of 384 kept per block, 13440 dropped, 9600 re-indexed` |
| `model.keep136.vjscore` | 136/384 | 2 720 | `136 of 384 kept per block, 14880 dropped, 8160 re-indexed` |
| `model.keep128.vjscore` | 128/384 | 2 560 | `128 of 384 kept per block, 15360 dropped, 7680 re-indexed` |

Verified with w16's binary,
`/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/build-cpu/vj_fp8_pack --dry-run --expert-keep-list …`:

```
experts         : 160 of 384 kept per block, 13440 expert tensor(s) dropped, 9600 re-indexed
scale grids     : 23203 consumed, 0 FP8/FP4 tensors left verbatim (no companion)
```

13 440 = (384−160)×3×20 and 9 600 = 160×3×20; likewise 14 880/8 160 = 248×3×20 / 136×3×20 and
15 360/7 680 = 256×3×20 / 128×3×20. Every layer's list was applied and re-indexed exactly. All three runs exit 0.

Two things about *where* that check can run:

* The real checkpoint dir cannot be packed yet: `vj_fp8_pack` refuses the file set with
  `index names a missing shard: model-00028-of-00048.safetensors`. So the check runs against
  `pack_probe/model` — a `$WORK`-local directory of symlinks to the 22 complete shards plus a filtered index.
  No payload was copied; nothing in the checkpoint was touched.
* `--limit 1 --metrics none` keeps the audit to one tensor read; a full dry-run would quantise all 160 GB.

Pass the keep-list **alone**. `vj_fp8_pack` falls back to "keep all" for a layer missing from the file (its
`want` becomes the source count), so a partial merge never mis-prunes — but adding `--keep-experts 160` as well
would make every unscored layer silently keep the *first* 160 expert ids. The generated `.meta.json` next to each
file records the covered and missing layers.

## 4. Exactness against w7

`w7-calib-corpus/scorer/score_ds41_from_calib.py` was imported read-only (never modified) as the reference.

| Check | Result |
|---|---|
| FP4 `sumsq` vs `w7.fp4_sumsq` on 40 real layer-0 tensors | **40/40 bit-identical** |
| Pipelined reader (4 threads, window 8) vs serial loop | bit-identical |
| Per-layer ranking vs `w7` blocks 0–4 (`model.keep160.vjscore`) | **0 mismatches**, top-5 identical on all 5 |
| Max abs score difference vs w7 | 3.4e-09 … 5.7e-09 |
| Gate mass sum per block | 1.000000000000 |
| Layer record vs a fresh process (same code) | ≤3e-11, ranking identical |

Details on the residual: energy (the FP4 decode) is *exactly* identical everywhere. Gate mass differs in the last
bits because the router pass is a float32 GEMM whose SIMD summation depends on buffer alignment/heap state; two
processes of the same code differ by ≤3e-11, and w7's *archived* file (produced by a different numpy in an earlier
session) differs by 7e-9. Re-running w7's own script in this interpreter reproduces this scorer's numbers exactly
(0.0 difference) on block 0, so the residual is the archived run's environment, not a divergence in the math.
Keep-list membership is far from that noise: the smallest score gap at any recipe boundary (128/136/160) over
layers 0–19 is **1.7e-06**, about 8 000× the observed run-to-run difference.

Evidence of the pipeline on the real checkpoint: `--crosscheck` output (`scratch_crosscheck.txt`) and
`tests/test_rolling.py` (all checks pass: serial vs pipelined, vs w7's function, order == stable descending score
permutation, gate mass sums to 1).

## 5. Bug found and fixed while verifying

The first run silently dropped `layers.L.ffn_norm.weight` and `layers.L.ffn.gate.bias`: a "scoring tensor" filter
keyed on `layers.N.ffn.` misses `ffn_norm` (underscore, not dot) and `gate.bias` (the filter only named
`gate.weight`). With the bias and the norm missing, layer 0 ranked differently from w7 (357/384 position
mismatches, gate mass off by 9.8e-3) — caught only because the cross-check ran against w7's archived output before
the long run started. The filter now names every role explicitly (`is_scoring_tensor`) and the failure mode is
documented in the code. Anyone reusing a prefix filter on this checkpoint will hit the same thing.

## 6. What the watch does next

Cycle: refresh shard headers → score every complete, uncached layer → merge all three keep-lists → print progress.
It sleeps 300 s and repeats until `len(cached) == 40`, then merges once more and exits 0 with
`COMPLETE: all 40 layers scored and merged`. Each merge is atomic (`tmp` + `rename`) and happens after **every**
layer, so the published files always match the cache.

Download state (read-only from `w1-download/download_progress.log`): 158 GB of 510 GB, 22/48 files, 0.6–2.8 MiB/s,
ETA 30–150 h. Layers 20+ will be picked up one shard at a time as they land; no rerun of anything already cached.

Restart after a reboot or a dead session (idempotent, skips cached layers):

```bash
cd /srv/dev-bulk/builds/vj-ds41-1214/w25-rolling-razor-scorer
tmux new-session -d -s ds41score -c "$PWD" ./run_watch.sh     # same command the current runner uses
```

## 7. Files in this work dir

- `rolling_score_ds41.py` — the scorer: `--status`, `--once`, `--watch`, `--merge`, `--crosscheck`.
- `run_watch.sh` — detached runner used by tmux `ds41score`.
- `layer_scores/layer_00.json` … `layer_19.json` — per-layer rankings, scores, gate mass, energy, timings, RSS.
- `model.keep160.vjscore`, `model.keep136.vjscore`, `model.keep128.vjscore` (+ `.meta.json`) — pack inputs.
- `tests/test_rolling.py` — self-checks (all pass).
- `rolling_score.log`, `watch.out`, `watch.err` — run log.
- `scratch_crosscheck.txt` — w7 comparison, layers 0–4.
- `pack_probe/model/` — symlink + filtered-index view of the complete shards, used for the pack audit.

Recipes are the ones asked for: `keep160` = Recipe B, `keep136` = Recipe D (all-Q3), `keep128` = Recipe D
conservative (all-Q3). The keep-lists are quantisation-independent (expert ids only), so the same file serves Q2
and Q3 packing.

## 8. Open items

- 20 layers remain, gated only on the download. Nothing else blocks them.
- A full `vj_fp8_pack --dry-run` against the real checkpoint becomes possible only when all 48 shards are present;
  until then the `pack_probe` audit is the closest equivalent.
- The proxy is inherited from w7 and unchanged: the router sees corpus embeddings through the layer's own
  `ffn_norm`, not the post-attention residual stream. Layer records carry the same statement in `proxy`.
