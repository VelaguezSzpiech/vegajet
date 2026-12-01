# VJ-201: .vjpack weight planes - what exists, and the one oracle hook left

Status: the CPU side is complete and proved against the frozen runner, and the hook serves the dense trunk.
No GPU has executed a pack since the trunk widening: every claim below is a CPU byte comparison plus the
upload-bridge unit tests. A rig A/B of the widened pack is the remaining VJ-201 evidence.

## What exists

| Piece | Where | State |
| --- | --- | --- |
| Writer | `tools/vj_pack_write.cpp`, `core/autopack/planes.{hpp,cpp}`, `core/vjpack_write.cpp` | Writes `.vjpack` format 3 (2 MiB rank blobs, 256-byte group offsets, trailing sha256, atomic rename). Format 2 packs are refused by name. `--self-check` repacks every group twice; `--verify` re-reads a pack. |
| Plane producers | `core/quant_repacker.{hpp,cpp}` (`quantize_q4a8_row`, `quantize_q8_row`), `repack_to_vj_iq` | Verbatim transcriptions of the runner's per-row quantizers (`ornith_gpu.cpp:507-530`, `:645-656`), compiled with `-ffp-contract=off`. |
| Identity proof | `tests/test_vjpack_oracle_identity.cpp` (lane `cmake/lanes/vj201_pack.cmake`) | Re-runs the oracle's upload routines (multi-source fused calls, row lists, windows) on real GGML Q4_K/Q8_0/IQ2_S blocks at TP=2 and TP=3 (asymmetric); 20 groups per tp byte-identical, and every runner call the hook serves is re-checked against its plan's groups. Fails on any oracle change (`tools/oracle_freeze.sha256`). |
| Verifier | `core/autopack/planes.cpp` (`read_pack`, `vj_pack_write --verify`) | Re-derives model identity and layout hash from the source GGUF, then every group digest. |
| Streaming uploader | `core/vjpack_upload.cpp`, `include/vegajet/vjpack_upload.hpp` (`upload_vjpack`) | Bounded, chunked copy into a `DeviceUploadSink`, per-group and per-rank digest checks. |

### What the pack covers (and what it does not)

One pack group is one runner upload call. A call that joins several `sources` (`gdn_qkv_gab`: attn_qkv +
attn_gate + ssm_alpha + ssm_beta; `attn_qkv`: q + k + v; shared `ffn_gate_shexp` + `ffn_up_shexp`) is ONE "fused"
group whose segments are those sources in call order, each recording its own tensor, row run or explicit row
list, and column window. A call whose rows are a gathered list (the GDN branch passes `row_indices` lists) is one
"list" group; a contiguous run is a "run" group.

Packed, each with the runner's own call geometry (`core/autopack/planes.cpp`):

- **Trunk** - the GDN fused call, the GQA q/k/v fused call, `attn_output` (q-head column window),
  `ssm_out` is NOT packed (explicit column list), the shared gate+up fused call and `ffn_down_shexp`
  (shared-expert column window), all as VJ_Q4_A8.
- **Head** - `token_embd` and `output.weight` per-rank vocab rows, as VJ_Q8_DP4A (the runner requires a
  Q8_0 embedding table, `ornith_gpu.cpp:1736-1751`).
- **GDN alpha/beta** - part of the GDN fused call, staged with the row ids the runner builds (head ids used as
  row ids, `:1929-1930`): the pack stores what the runner uploads, not what it meant to upload.

A rank the planner gives no GDN work or no attention head stages zero rows for some of these calls; those calls
are left unserved ("not-in-pack") and the report counts them.

Left on the source path (refused, not half-packed):

- `ssm_out` (explicit, non-contiguous head column list - `Skip::NotIndexed`), the FR-Spec indexed LM head,
  `ssm_a`/`ssm_dt`/`ssm_conv1d`/norms/routers (F32/F16 copies), the nextn (`blk.48`) block, and every DOT8 /
  SUB4 / FWHT / `--dot8-ab` sidecar the runner derives itself.
- `--targets experts`: the routed-expert stacks (`ffn_{gate,up}_exps` IQ2_S merged g/u, `ffn_down_exps`
  IQ3_XXS) go through the runner's own merged split-planar repacks (`q3_repack_gu_iq2s_rows`,
  `dot8_repack_iq3xxs_rows*`), which interleave gate and up and depend on per-rank tile layout; the plan refuses
  the target with that reason.
- Never mis-loaded: a call is served only when its sources match one group's segments exactly (tensors, order,
  row run or row list, column window) AND the group's native strides are the ones the call allocates; anything
  else is `Skip::Stride` / `Skip::Segments` / `Skip::NotPacked` and repacks from the GGUF.

## The minimal oracle hook (owner-approved 2026-12-01)

> **Approved and implemented 2026-12-01 ("VJ-201 oracle hook").** `models/ornith/ornith_gpu.cpp` carries the calls
> into `include/vegajet/vjpack_load.hpp` / `core/vjpack_load.cpp` (selection, tp/split/identity binding, per-call
> planning), the two upload helpers take an optional `pack::vjload::Loaded*`, and `tools/oracle_freeze.sha256` was
> refreshed in the same commit. Default OFF: without `--pack <file>` / `VEGAJET_PACK` every uploaded byte is the
> repack path below. CPU tests: `tests/test_vjpack_load.cpp`; the writer identity proof stays
> `tests/test_vjpack_oracle_identity.cpp`.
>
> **Widened 2026-12-01/02 (owner decision DEC-012).** The hook now serves the whole dense trunk, not just the LM
> head: fused multi-source calls, GDN row-list calls and column-window calls are one group each, pack format 3.
> The report line is per call kind and byte total with a skip histogram, e.g.
> `[vjpack] ... groups_used=22/26 uploaded_from_pack=48.9 MiB repacked=0.0 MiB
> kind[served/repacked]={fused=12+0/33.0MiB run=10+4/16.0MiB} skip={explicit-rows=4} layout=...`.
> `tests/test_vjpack_oracle_identity.cpp` now also drives every call `load_gpu_weights` makes at TP=2 and TP=3
> through `plan_call` and checks that the plan's groups concatenate to the oracle's own bytes.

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
- **Coverage was small at that run:** `[vjpack] ... groups_used=2/2 uploaded_from_pack=833.6 MiB` - only the LM
  head (one group per rank) was served; the trunk still repacked, so the load took 140.5 s vs 129.6 s without
  the pack. The trunk widening (DEC-012, format 3) is the answer to that line; it is proved only on the CPU
  (`tests/test_vjpack_oracle_identity.cpp`: every trunk call served, its plan's groups byte-identical to the
  oracle's own staging arrays at TP=2 and TP=3) and needs a new rig A/B to claim the load-time win.
- The format-3 pack writes fused groups (one per fused call) instead of per-source runs: same payload for the
  single-run calls, one fewer boundary for the fused ones. A pack written by the previous writer refuses. The
  next rig run should rewrite the pack (`vj_pack_write --tp 2 --self-check`) before the A/B.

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
