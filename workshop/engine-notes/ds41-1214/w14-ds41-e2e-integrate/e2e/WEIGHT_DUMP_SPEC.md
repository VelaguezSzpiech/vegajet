# Weight dump for `ref_model.py --weights <dir>`

One float32 `.npy` per tensor, file name = `<tensor name>.npy` (dots kept), logical row-major shape, **dequantised values
exactly as the runner computes with them** (for packed formats: the decoded Q2/Q3/Q4/FP8 value incl. scale/zero).
Reference list of the 155 names (pruned model): `ref/WEIGHT_LIST.txt`; a ready dump of the SOURCE (pre-pack) weights is
`ref/src_weights_dump/` (`dump_src_weights.py`).

Naming = the checkpoint's names, with these rules
* no `.scale` tensors (folded into the dequantised weight); `wo_a.weight`, `wq_*`, `wkv`, experts etc. are plain `[rows, K]` float32.
* routed experts of backbone layers are **pruned and re-indexed densely**: `layers.L.ffn.experts.K.w{1,2,3}.weight`,
  K = 0..9 = position in the keep list (`pack.json` prune.layers). `layers.L.ffn.gate.weight` is `[10,256]`, `gate.bias` `[10]`
  (rows in keep order). `mtp.0` is not pruned: experts 0..3, gate `[4,256]`, bias `[4]`.
* shapes: `embed.weight`/`head.weight` [512,256]; `norm.weight` [256]; per layer `attn_norm.weight`, `ffn_norm.weight` [256];
  `attn.{wq_a [1280,256], wq_b [1024,1280], wkv [256,256], wo_a [64,512], wo_b [256,64], q_norm [1280], kv_norm [256], attn_sink [4]}`;
  `hc_{attn,ffn}_{fn [24,1024], base [24], scale [3]}`; `ffn.shared_experts.w{1,3} [768,256]`, `w2 [256,768]`;
  `ffn.experts.K.w{1,3} [768,256]`, `w2 [256,768]`.
* layer 1 extra: `attn.compressor.{wkv [256,256], wgate [256,256], norm.weight [256]}`,
  `attn.indexer.{wq_b [256,1280], weights_proj [4,256], wk [64,256], k_norm.weight [64]}`,
  `engram.{embed.weight [890,32] (dequantised fp8 table), wkv.weight [1280,128], q_weight [4,256], k_weight [4,256]}`.
* `mtp.0.*`: same attn/ffn/hc names (ratio 0, no compressor/indexer) plus `main_proj.weight [256,512]`, `main_norm.weight [256]`,
  `norm.weight [256]`, `markov_head.embed.weight [512,32]`, `markov_head.head.weight [512,32]`, `confidence_head.proj.weight [1,288]`.
  (MTP embed/head are tied to the backbone `embed.weight`/`head.weight`; not stored under `mtp.0`.)

Which tensors the reference treats as "quantised linears" (activation goes through act_quant e4m3/ue8m0 block 32 first) is a
fixed rule on the name in `ref_model.py::is_q` (wq_a, wq_b, attn.wkv, wo_b, indexer.wq_b, engram.wkv, main_proj, shared experts, routed experts);
everything else is a plain matmul (wo_a uses an act-quantised input too, see attention()).
