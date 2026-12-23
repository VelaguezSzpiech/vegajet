# Verify dense audit (incomplete)

The task brief reports 189 `vj_verify_dense_v3_m6` launches, including 88
W4A4 and 81 W4A8 launches, but does not provide a per-dispatch trace or the
bound model descriptors. Those aggregate counts do not identify the matrix,
shape, layer, or input of each launch. An exhaustive 189-call inventory needs
the corresponding offline trace with those fields; the counts cannot be
reconstructed reliably from the lowering source alone.

Static findings from `core/vm_lower_ds41.cpp` and `core/vm_engine.cpp`:

| Projection roles | Input | Finding |
| --- | --- | --- |
| `attn_q_a.weight`, `attn_kv.weight` | `arq,ars` | Same input; the task gives 1280 x 5120 and 576 x 5120 respectively. Raw lowering can combine them into `trunk_gemv_dual` for compatible formats. Verify currently expands that dual descriptor into two dense steps. |
| `attn_comp_kv.weight`, `attn_comp_gate.weight` | `arq,ars` | Same input when the compressor and gate exist; actual shapes, format, and occurrence depend on model descriptors. |
| `indexer.proj.weight` | `arq,ars` | Shares the attention input with the projections above when an index source is present. |
| `attn_q_b.weight`, `indexer.attn_q_b.weight` | `qq,qs` | Same input where the index query exists; actual formats and dispatch eligibility must be checked. |
| `indexer.attn_k.weight` | `clq,cls` | Depends on the pooled and normalized compressor output; it does not share the index query input. |
| `ffn_gate_shexp.weight`, `ffn_up_shexp.weight` | `frq,frs` or `frb,frt` | Same shared-expert input in lowering; whether these appear as dense-v3 calls depends on the selected path. |
| `ffn_down_shexp.weight` | `sq,ss` | Consumes the shared-expert intermediate, not the gate/up input. |

These are source-level candidates, not an attribution of the 189 measured calls.
No new fused dispatch or parity claim is established by this audit.
