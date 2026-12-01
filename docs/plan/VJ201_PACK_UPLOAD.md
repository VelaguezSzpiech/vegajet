# VJ-201: .vjpack weight planes - what exists, and the one oracle hook left

Status: the CPU side is complete and proved against the frozen runner. No GPU has executed a pack: every
claim below is a CPU byte comparison plus the existing upload-bridge unit tests.

## What exists

| Piece | Where | State |
| --- | --- | --- |
| Writer | `tools/vj_pack_write.cpp`, `core/autopack/planes.{hpp,cpp}`, `core/vjpack_write.cpp` | Writes `.vjpack` v2 (2 MiB rank blobs, 256-byte group offsets, trailing sha256, atomic rename). `--self-check` repacks every group twice; `--verify` re-reads a pack. |
| Plane producers | `core/quant_repacker.{hpp,cpp}` (`quantize_q4a8_row`, `quantize_q8_row`), `repack_to_vj_iq` | Verbatim transcriptions of the runner's per-row quantizers (`ornith_gpu.cpp:507-530`, `:645-656`), compiled with `-ffp-contract=off`. |
| Identity proof | `tests/test_vjpack_oracle_identity.cpp` (lane `cmake/lanes/vj201_pack.cmake`) | Re-runs the oracle's upload calls on real GGML Q4_K/Q8_0/IQ2_S blocks; 40/40 groups byte-identical, 45,481,984 payload bytes. Fails on any oracle change (`tools/oracle_freeze.sha256`, `d65a6aab...e6ceba5c`). |
| Verifier | `core/autopack/planes.cpp` (`read_pack`, `vj_pack_write --verify`) | Re-derives model identity and layout hash from the source GGUF, then every group digest. |
| Streaming uploader | `core/vjpack_upload.cpp`, `include/vegajet/vjpack_upload.hpp` (`upload_vjpack`) | Bounded, chunked copy into a `DeviceUploadSink`, per-group and per-rank digest checks. |

### What the pack covers (and what it does not)

Packed, each with the runner's own call geometry:

- **Trunk** - `attn_qkv` / `attn_q|k|v`, `attn_gate`, `ffn_gate_shexp`+`ffn_up_shexp`, `attn_output`
  (q-head column window), `ffn_down_shexp` (shared-expert column window), as VJ_Q4_A8.
- **Head** - `token_embd` and `output.weight` per-rank vocab rows, as VJ_Q8_DP4A (the runner requires a
  Q8_0 embedding table, `ornith_gpu.cpp:1616-1629`).
- **GDN alpha/beta** - staged with the row ids the runner builds (head ids used as row ids, `:1775-1776`):
  the pack stores what the runner uploads, not what it meant to upload. Fixing the oracle bug changes the
  bytes; the identity test then fails until the writer follows.

Left on the source path (refused, not half-packed):

- `ssm_out` (explicit, non-contiguous head column list), `ssm_a`/`ssm_dt`/`ssm_conv1d`/norms/routers (F32/F16
  copies), the nextn (`blk.48`) block, and every DOT8 / SUB4 / FWHT / `--dot8-ab` sidecar the runner derives
  itself.
- `--targets experts`: the routed-expert stacks (`ffn_{gate,up}_exps` IQ2_S merged g/u, `ffn_down_exps`
  IQ3_XXS) go through the runner's own merged split-planar repacks (`q3_repack_gu_iq2s_rows`,
  `dot8_repack_iq3xxs_rows*`), which interleave gate and up and depend on per-rank tile layout; there is no
  oracle upload to be identical to yet. The plan refuses the target with that reason.
- The whole plan refuses `ssm_alpha`/`ssm_beta` mapping to head ids it cannot address, `tp != 1..8`, unaligned
  rows, and any source type without a runtime decoder.

## The minimal oracle hook (owner-approved 2026-12-01)

> **Approved and implemented 2026-12-01 ("VJ-201 oracle hook").** `models/ornith/ornith_gpu.cpp` carries the calls
> into `include/vegajet/vjpack_load.hpp` / `core/vjpack_load.cpp` (selection, tp/split/identity binding, per-call
> planning), the two upload helpers take an optional `pack::vjload::Loaded*`, and `tools/oracle_freeze.sha256` was
> refreshed in the same commit. Default OFF: without `--pack <file>` / `VEGAJET_PACK` every uploaded byte is the
> repack path below. CPU tests: `tests/test_vjpack_load.cpp`; the writer identity proof stays
> `tests/test_vjpack_oracle_identity.cpp`. The default configuration still repacks
> `ssm_alpha`/`ssm_beta` inside the `gdn_qkv_gab` call (that call is multi-run, so the pack serves none of it), and
> `attn_qkv`/`ssm_out`/the nextn block stay on the source path: their row lists are not one contiguous run.

The text below is the pre-implementation proposal, kept as the design record.

`models/ornith/ornith_gpu.cpp` must not be edited by this lane. Consuming a pack is therefore one
owner-signed change, listed here as exact file:line anchors and diff text.

### 1. Loader: hand the pack to the upload calls

Anchor: `ornith_gpu.cpp:1443-1445` (`load_gpu_weights` prologue), `:1655-1661` (LM head),
`:1771-1795` (attention/GDN block), `:1828-1833` (shared experts).

```diff
@@                   // after the existing mmap and before the first upload
+    // VJ-201: pre-packed per-rank planes. Empty: every upload below repacks from the GGUF as before.
+    pack::PackedPlanes packed;               // vegajet::pack::load_packed(pack_path, tp, bw_vec)
+    auto packed_row = [&](size_t g, const std::string& tensor, const RowSource& src)
+            -> const pack::NativeGroup* { return packed.group_for(int(g), tensor, src.row_indices); };
@@ :1660  if (!upload_q8_tcc(rt, g, f, "output.weight", voc_off[g], voc_rows[g], out_w[g], &res.error))
-            if (!upload_q8_tcc(rt, g, f, "output.weight", voc_off[g], voc_rows[g], out_w[g], &res.error)) return res;
+            if (!upload_q8_tcc_tcc_packed(rt, g, packed, "output.weight", voc_off[g], voc_rows[g], out_w[g], &res.error))
+                return res;
@@ :1793  attn_output / :1779 ssm_out / :1787 attn_qkv / :1771 gdn_qkv_gab / :1828 shexp gate+up / :1832 shexp down
-                if (!upload_fused_q4a8_tcc(rt, g, f, {{p + "attn_output.weight", all_D_rows}},
-                                           gqa_q_off[g] * 256u, gqa_nq[g] * 256u, nullptr, lw.w_o, &res.error,
-                                           (fwht_dense && il < fwht_layer_cap) ? &lw.w_o_fwht : nullptr)) return res;
+                if (!upload_fused_q4a8_tcc_packed(rt, g, packed, p + "attn_output.weight", all_D_rows,
+                                                  gqa_q_off[g] * 256u, gqa_nq[g] * 256u, lw.w_o, &res.error,
+                                                  (fwht_dense && il < fwht_layer_cap) ? &lw.w_o_fwht : nullptr)) return res;
```

The `_packed` twins keep the signature and the `RowSource`/window arguments (the pack is keyed by
`(rank, tensor, first, rows, cb, cols)` and validated against them), and fall back to the existing body when
the pack has no group for the call - so a pack that covers only some targets stays safe.

### 2. The packed body: one contiguous copy instead of a decode + requantize

Anchor: `ornith_gpu.cpp:536-576` (the per-source decode loop in `upload_fused_q4a8_tcc`).

```diff
@@ bool upload_fused_q4a8_tcc(kfd::Runtime& rt, ...)
     const uint32_t stride_b = (lay.mode == quant::TccLayoutMode::XorTileSwizzle) ? (raw_rb + 256u) : lay.stride_bytes;
+    if (const pack::NativeGroup* pg = packed.group_for(rank, sources)) {   // every source row covered
+        VJ_CHECK(pg->qs_stride == stride_b && pg->dm_stride == (C / 32u) * 4u);
+        const uint8_t* native = packed.bytes(*pg);                        // qs plane || dm plane, verbatim
+        out.rows = pg->rows; out.cols = C; out.row_stride_bytes = stride_b;
+        out.qs_va = rt.vram_arena(rank).alloc(size_t(pg->rows) * stride_b, 4096);
+        out.dm_va = rt.vram_arena(rank).alloc(size_t(pg->rows) * (C / 32u) * 4u, 256);
+        if (!out.qs_va || !out.dm_va) { if (err) *err = "VRAM OOM (packed)"; return false; }
+        if (!rt.upload_to_vram(rank, out.qs_va, native, size_t(pg->rows) * stride_b) ||
+            !rt.upload_to_vram(rank, out.dm_va, native + size_t(pg->rows) * stride_b,
+                               size_t(pg->rows) * (C / 32u) * 4u)) { if (err) *err = "upload_to_vram failed"; return false; }
+        packed_account(packed_bytes_used, pg);                            // optional: keep the load log honest
+        return true;                                                      // fwht_out: host-side twin still needed
+    }
     std::vector<uint8_t>  qs(static_cast<size_t>(total_rows) * stride_b, 0);
```

`upload_q8_tcc` needs the same eight lines at `:631-635` (`stride_b = lay.stride_bytes`, `ds` packed as
`C/32 * 2`), and `token_embd` at `:1630-1645` is already a verbatim Q8_0 copy - the pack's q8 plane is that
same byte stream, so it can be uploaded straight from the pack.

### 3. Constraints on that hook

- The pack is only usable in the **default** load configuration: SUB4 off (`:532, :607`), TCC xor off
  (`:607`), no `--prefill-dot8 --dot8-fwht` twin (`:567-572` builds a *second*, FWHT-rotated copy; the pack has
  only the unrotated one). With any of those enabled the call must fall back to the repack body.
- `--dot8-ab`, `--dot8-gu-layers`, `VEGAJET_GU_Q3` and the MoE LRU cache consume routed-expert planes the pack
  does not carry; they keep their own repacks.
- Packed groups must be uploaded with `upload_to_vram` in one piece per plane: the runner's sub-4-bit sidecar
  (`sub4_integration::upload`, `:607-615`) reads the host `qs`/`dm` vectors, so a packed build either disables
  SUB4 or keeps the host copy.

## Rig result (2026-12-01, cards 0+2, TP=2)

- Real model: `vj_pack_write ... --tp 2 --bw 841.2,839.7` wrote `tp=2 weights=324 groups=1122 packed=4384555008`
  in 152 s (4.2 GB peak RSS); `--verify` against the source: OK.
- The pack is bound to the runner's split. The frozen runner takes its bandwidths from
  `$HOME/.config/vegajet/hw_profile.json` (line-based reader: one GPU object per line), NOT from
  `bench --hw-profile`, and at TP>=3 it live-probes unless `VEGAJET_TRUST_HW_PROFILE=1`. A first run against an
  unpinned profile was refused, as designed: `row split mismatch, rank 0, LM-head (vocab) row split: pack
  0/124256 vs runner 0/133664`. Run with a HOME whose profile is the one the pack was written for.
- A/B, both arms pinned (`TP=2 (841.2 / 839.7 GB/s)`): every result line identical apart from timing - Tier-1
  32/32, MTP 129/129, Hybrid 129/129 (117/117 and 469/469 acceptance), same pp512 first token. **Lossless.**
- **Coverage is small:** `[vjpack] ... groups_used=2/2 uploaded_from_pack=833.6 MiB` - only the LM head (one group
  per rank) is served; attn_output and the shared experts still repack, so the load took 140.5 s vs 129.6 s
  without the pack. Widening the served calls is the remaining VJ-201 work; the load-time win is not delivered.

## What is GPU-unverified

- `upload_vjpack` (the streaming uploader) is covered by `test_vjpack_upload` with a CPU `DeviceUploadSink` only.
- The claim "the pack is what the runner would have built" is a CPU byte identity against the oracle's own code
  at the frozen hash. It says nothing about kernel behaviour, Vram layout, TCC anti-camping actually improving,
  or SUB4/DOT8 interactions.
- Token-level equivalence is verified only for the LM-head groups the hook serves today (above).

## Reproduce

```sh
cmake --build build-cpu --target vj_pack_write test_vjpack_oracle_identity -j8
./build-cpu/test_vjpack_oracle_identity
vj_pack_write <source.GGUF> out.vjpack --tp 2 --self-check
vj_pack_write --verify out.vjpack <source.GGUF>
```
