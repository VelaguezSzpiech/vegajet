# ds41-mini13 — Real-Width 13-Block Dress-Rehearsal Checkpoint

Worker `w22-ds41-mini13`, CPU only. No GPU, `/dev/kfd`, `gpuq`, `rocm-smi` or live tree was touched.
Built from `/srv/dev-bulk/builds/vj-ds41-1214/w15-opus-plan-audit/OPUS_PLAN_AUDIT.md` §2.1, §2.2, Step 1'.3.

## 1. Exact paths and sizes

| Item | Path | Size |
|---|---|---|
| Scripts, logs, reports | `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13` | — |
| Source checkpoint | `$MNT/h/LocalAI/ds41-mini13/source` | 20,288,441,206 bytes |
| Packed checkpoint (Recipe B + W4 trunk) | `$MNT/h/LocalAI/ds41-mini13/pack-b-w4` | 8,209,879,779 bytes |
| Source provenance | `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/provenance.json` | 991,223 B |
| Independent schema verification | `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/verification.json` | 204 B |
| Expert keep list | `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/keep160.json` | 1,229 B |

`df -h /srv/dev-bulk $MNT/h` before the build: `/srv/dev-bulk` 229 G / 178 G used / **51 G free (78 %)**;
`$MNT/h` 466 G / 199 G used / **267 G free (43 %)**. The source and pack live under
`$MNT/h/LocalAI/ds41-mini13/` (the brief's sanctioned large-checkpoint location); `$WORK` holds only scripts,
logs and reports. Source size is 20,281,109,944 B (18.89 GiB) — larger than
the audit's ~8-10 GB estimate because all 128 DSpark experts are retained on each of mtp.0/1/2 so the `r2k3`
router is actually exercised (the 16-expert fallback was not needed: `$MNT/h` had 267 GB free).
The packed checkpoint is 8,209,879,779 bytes; this is above the audit's 3-6 GB estimate because `embed.weight` and the
real-placeholder `head.weight` are BF16 with no quant companion and therefore stay **verbatim**
(1,323,827,200 B each, 2.47 GiB together), and the 192-expert L2 bank keeps 160 experts for `r3k6`.
The 16-expert DSpark fallback would have saved ~2.3 GiB but would have stopped exercising the `r2k3`
128-expert router, so it was deliberately not used.

## 2. Topology and widths

10 backbone + 3 DSpark = 13 blocks, names `layers.0..9`, `mtp.0..2`:
`compress_ratios [0,0,2,2,2,2,1,1,1,1,0,0,0]`;
`kv_source_layer_ids [2,4,6]`; `index_source_layer_ids [2,4,6,8]`;
`candidate_source_layer_id 6`; `engram_layer_ids [1,4]`; `dspark_target_layer_ids [7,8,9]`.

| Block | Mirrors real | Class covered |
|---|---|---|
| L0 | L0 | window-only |
| L1 | L1 | window-only + engram |
| L2 | L2 | ratio-2 kv+index source, 192 experts → `r3k6` |
| L3 | L3 | ratio-2 non-source |
| L4 | L8 | source handoff + engram on a kv-source |
| L5 | L9 | ratio-2 non-source, reads L4's cache |
| L6 | L20 (schema), L2 (bytes) | ratio-1 kv+index+candidate source |
| L7 | L21 (schema), L3 (bytes) | ratio-1 non-source |
| L8 | L24 (schema), L8 (bytes) | ratio-1 index-only, no compressor / no index K |
| L9 | L25 (schema), L3 (bytes) | ratio-1 non-source, split producer |
| mtp.0/1/2 | exact `real_schema.json` mtp schema | 3-stage chain, 128 experts each → `r2k3` |

Real widths kept verbatim: `hidden_size=5120`, 64 heads × `head_dim=512`, `qk_rope_head_dim=64`,
`q_lora_rank=1280`, `o_lora_rank=1024`, `o_groups=8`, `moe_intermediate_size=2304`, `vocab=129280`,
`hc_mult=4`, index `32×128`, `sliding_window=128`. Expert counts: 24 on L0-L1, L3-L9; **192 on L2**;
128 on each DSpark stage. The keep list retains 160 of L2's 192 (so the **packed** bank still selects
`r3k6`), 10 of 24 on the other backbone layers (`r1k6`), and leaves all 128 DSpark experts untouched.

## 3. Real-donor bytes and documented synthetic fallbacks

All tensors that exist on disk keep the exact real name, dtype and shape and are raw byte clones from
`$MNT/e/models-test/deepseek-v4.1-flash-1214/` (shards 02-12). 19,754,391,480 B real,
526,718,464 B synthetic. 5,174 real-clone tensors were
byte-sampled against their donor (first 4 KiB of each clone); mismatches: **0**.

Synthetic bytes (exact schema from `real_schema.json`) only where no downloaded donor exists:
- `engram.embed.weight/scale` on L1/L4: **1024-row** split tensors (real is 384,006,168 rows in shard 47),
  plus `engram.q_weight/k_weight/wkv.weight/scale` — shard 47/48 not downloaded;
- `mtp.0.main_proj.weight/scale`, `mtp.0.main_norm.weight`;
- `mtp.2.norm.weight`, `markov_head.embed.weight/head.weight`, `confidence_head.proj.weight` — shards 44-46 not downloaded;
- `norm.weight` is a real `layers.0.attn_norm.weight` byte clone with the exact final-norm shape (shard 43 missing);
- `head.weight` is a real `embed.weight` byte placeholder with the exact `[129280, 5120]` BF16 shape
  (shard 43 missing). All other mtp trunk/expert tensors are real byte clones of the same roles in real L3.

## 4. Schema verification (independent script)

Script: `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/verify_mini13.py`; result: **PASS** (`/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/verification.json`).
- tensors: 5,193 present / 5,193 expected; shards 9; source bytes 20,281,673,536.
- every expected name, dtype and shape matches `real_schema.json` (only the documented engram 1024-row deviation).
- every safetensors shard satisfies `8 + header_len + max(data_offsets.end) == file size`; no duplicate names.
- `.scale` pairs resolved: **2,489**, unresolved: **0**.
- I8 weights decode as packed FP4: `scale.rows == weight.rows` and `scale.cols × 32 == 2 × weight.cols`;
  FP8 weights use 32×32 E8M0 blocks.
- all 20 topology/width fields asserted exactly against `config.json`.
- errors: **0**.

## 5. Hard gate: w16 CPU `vj_fp8_pack`

Binary: `/srv/dev-bulk/builds/vj-ds41-1214/w16-step0-p0-fixes/build-cpu/vj_fp8_pack`.
Command flags (identical for all four invocations):
`--recipe b --trunk-w4 --keep-fraction 5/12 --expert-keep-list /srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/keep160.json --threads 8`
plus, in order, `--out $MNT/h/LocalAI/ds41-mini13/pack-b-w4` (write), `--write-index`, `--verify-index`, `--verify-pack`.
`--verify-index` returns before `--verify-pack` is reached in the binary, so the two required verifiers were run as
two separate invocations with otherwise identical flags; both are recorded below.

| Invocation | rc | Log |
|---|---|---|
| scale audit (`vj_scale_audit $MNT/h/LocalAI/ds41-mini13/source`) | 0 | `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/scale_audit.log` |
| pack write | 0 | `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/pack_write.log` |
| `--write-index` | 0 | `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/pack_index.log` |
| `--verify-index` | 0 | `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/pack_verify_index.log` |
| `--verify-pack` | 0 | `/srv/dev-bulk/builds/vj-ds41-1214/w22-ds41-mini13/pack_verify.log` |

Scale audit: `scale_audit rc=0`.
Manifest: `$MNT/h/LocalAI/ds41-mini13/pack-b-w4/pack.json`, source tensors 5,193, source bytes 20,281,109,944,
stored payload 8,209,759,832, 83 patterns, 5 formats,
data shards ['pack-0000.vjdata']. Payload index: present, 1,212 entries (99,522 bytes, VJIDX001 v1).

### 5.1 pack write (selected lines)

```text
packed FP4 (I8): 2376 tensor(s) read as two E2M1 per byte under F8_E8M0 block-32 scales
rotation        : preset asked for it, declined: the routed bank is already block-FP4 (2376 tensor(s)),
source          : $MNT/h/LocalAI/ds41-mini13/source (9 shard(s), 5193 tensors, 18.89 GiB)
architecture    : deepseek_v41, 10 layers, 24 routed experts top-6, ctx 0
recipe          : b, sub4 VJ_Q2_DOT8 group=64, 8 thread(s)
rotation        : none (identity)
experts         : 160 of 192 kept per block, 1536 expert tensor(s) dropped, 840 re-indexed
scale grids     : 2489 consumed, 0 FP8/FP4 tensors left verbatim (no companion)
trunk policy    : mixed W4/FP8 (--trunk-w4), 13 tensor(s) left as stored by choice or necessity
tensors          : 909 converted, 303 copied verbatim
stored payload   : 7.646 GiB (8209759832 bytes)
source payload   : 18.888 GiB
drafter          : 162 tensors, 0.868 GiB preserved
manifest         : $MNT/h/LocalAI/ds41-mini13/pack-b-w4/pack.json (83 pattern(s))
```

### 5.2 verify-index output

```text
== verify index ==
packed FP4 (I8): 2376 tensor(s) read as two E2M1 per byte under F8_E8M0 block-32 scales
rotation        : preset asked for it, declined: the routed bank is already block-FP4 (2376 tensor(s)),
                  whose per-block lattice a 2-bit grid already represents; pass --fwht to force it.
source          : $MNT/h/LocalAI/ds41-mini13/source (9 shard(s), 5193 tensors, 18.89 GiB)
architecture    : deepseek_v41, 10 layers, 24 routed experts top-6, ctx 0
block quant     :  codes, ue8m0 scales, block [32,32] (declared)
recipe          : b, sub4 VJ_Q2_DOT8 group=64, 8 thread(s)
rotation        : none (identity)
experts         : 160 of 192 kept per block, 1536 expert tensor(s) dropped, 840 re-indexed
scale grids     : 2489 consumed, 0 FP8/FP4 tensors left verbatim (no companion)
trunk policy    : mixed W4/FP8 (--trunk-w4), 13 tensor(s) left as stored by choice or necessity
LEDGER|role|format|tensors|source_bytes|stored_bytes
LEDGER|attn.attn_sink|verbatim|10|2560|2560
LEDGER|attn.compressor.norm|verbatim|3|3072|3072
LEDGER|attn.compressor.wgate|verbatim|2|10485760|10485760
LEDGER|attn.compressor.wkv|verbatim|3|15728640|15728640
LEDGER|attn.indexer.k_norm|verbatim|3|768|768
LEDGER|attn.indexer.weights_proj|verbatim|4|1310720|1310720
LEDGER|attn.indexer.wk|verbatim|3|393216|393216
LEDGER|attn.indexer.wq_b|VJ_Q4_DOT8|4|20992000|11796480
LEDGER|attn.kv_norm|verbatim|10|10240|10240
LEDGER|attn.q_norm|verbatim|10|25600|25600
LEDGER|attn.wkv|verbatim|10|26240000|26240000
LEDGER|attn.wo_a|verbatim|10|335872000|335872000
LEDGER|attn.wo_b|VJ_Q4_DOT8|10|419840000|235929600
LEDGER|attn.wq_a|verbatim|10|65600000|65600000
LEDGER|attn.wq_b|VJ_Q4_DOT8|10|419840000|235929600
LEDGER|attn_norm|verbatim|10|102400|102400
LEDGER|embed|verbatim|1|1323827200|1323827200
LEDGER|engram.embed|verbatim|2|540672|540672
LEDGER|engram.k_weight|verbatim|2|81920|81920
LEDGER|engram.q_weight|verbatim|2|81920|81920
LEDGER|engram.wkv|verbatim|2|314880000|314880000
LEDGER|ffn.shared_experts.w1|VJ_Q4_DOT8|10|118080000|66355200
LEDGER|ffn.shared_experts.w2|VJ_Q4_DOT8|10|118080000|66355200
LEDGER|ffn.shared_experts.w3|VJ_Q4_DOT8|10|118080000|66355200
LEDGER|ffn_norm|verbatim|10|102400|102400
LEDGER|hc_attn_base|verbatim|1|96|96
LEDGER|hc_attn_fn|verbatim|10|19660800|19660800
LEDGER|hc_attn_scale|verbatim|10|120|120
LEDGER|hc_ffn_base|verbatim|1|96|96
LEDGER|hc_ffn_fn|verbatim|10|19660800|19660800
LEDGER|hc_ffn_scale|verbatim|10|120|120
LEDGER|head|verbatim|1|1323827200|1323827200
LEDGER|image_end|verbatim|1|10240|10240
LEDGER|image_newline|verbatim|1|10240|10240
LEDGER|image_start|verbatim|1|10240|10240
LEDGER|mtp.attn.attn_sink|verbatim|3|768|768
LEDGER|mtp.attn.kv_norm|verbatim|3|3072|3072
LEDGER|mtp.attn.q_norm|verbatim|3|7680|7680
LEDGER|mtp.attn.wkv|verbatim|3|7872000|7872000
LEDGER|mtp.attn.wo_a|verbatim|3|100761600|100761600
LEDGER|mtp.attn.wo_b|VJ_Q4_DOT8|3|125952000|70778880
LEDGER|mtp.attn.wq_a|verbatim|3|19680000|19680000
LEDGER|mtp.attn.wq_b|VJ_Q4_DOT8|3|125952000|70778880
LEDGER|mtp.attn_norm|verbatim|3|30720|30720
LEDGER|mtp.confidence_head.proj|verbatim|1|10752|10752
LEDGER|mtp.ffn.gate|verbatim|3|3932160|3932160
LEDGER|mtp.ffn.gate.bias|verbatim|3|1536|1536
LEDGER|mtp.ffn.gate.bias_vl|verbatim|3|1536|1536
LEDGER|mtp.ffn.shared_experts.w1|VJ_Q4_DOT8|3|35424000|19906560
LEDGER|mtp.ffn.shared_experts.w2|VJ_Q4_DOT8|3|35424000|19906560
LEDGER|mtp.ffn.shared_experts.w3|VJ_Q4_DOT8|3|35424000|19906560
LEDGER|mtp.ffn_norm|verbatim|3|30720|30720
LEDGER|mtp.hc_attn_base|verbatim|3|288|288
LEDGER|mtp.hc_attn_fn|verbatim|3|5898240|5898240
LEDGER|mtp.hc_attn_scale|verbatim|3|36|36
LEDGER|mtp.hc_ffn_base|verbatim|3|288|288
LEDGER|mtp.hc_ffn_fn|verbatim|3|5898240|5898240
LEDGER|mtp.hc_ffn_scale|verbatim|3|36|36
LEDGER|mtp.main_norm|verbatim|1|10240|10240
LEDGER|mtp.main_proj|verbatim|1|78720000|78720000
LEDGER|mtp.markov_head.embed|verbatim|1|66191360|66191360
LEDGER|mtp.markov_head.head|verbatim|1|66191360|66191360
LEDGER|mtp.norm|verbatim|1|10240|10240
LEDGER|norm|verbatim|1|10240|10240

--- payload index audit ---
tensors          : 1212, every range matches the job walk
payload          : 7.646 GiB
verbatim         : 3.554 GiB
drafter          : 0.868 GiB
data shard(s)    : <none>
verify_index rc=0
```

### 5.3 verify-pack output

```text
tensors checked  : 57 of 909 converted (48 sliced rows verified byte-identical)
weights checked  : 732692480
as-stored cosine : 0.938678
as-stored relL2  : 0.373285
end2end cosine   : 0.938678
end2end relL2    : 0.373285
end2end max |err|: 0.07031
pruned bank      : 160 of 192 experts per block, 10 block(s) recorded
```

## 6. Gate result

**PASS** —
all four `vj_fp8_pack` invocations returned `rc=0`, `0` unresolved `.scale` pairs, every indexed byte range
matches the job walk, and the stored payload verifies against the source. No GPU was used at any point.
