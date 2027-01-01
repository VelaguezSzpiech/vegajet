diff --git a/gguf-py/gguf/tensor_mapping.py b/gguf-py/gguf/tensor_mapping.py
index 707797fec008..4ba971e58b09 100644
--- a/gguf-py/gguf/tensor_mapping.py
+++ b/gguf-py/gguf/tensor_mapping.py
@@ -7,6 +7,8 @@
 
 class TensorNameMap:
     mappings_cfg: dict[MODEL_TENSOR, tuple[str, ...]] = {
+        MODEL_TENSOR.HC_HEAD_READ: ("wide_residual_readout.read_logit",),
+
         # Token embeddings
         MODEL_TENSOR.TOKEN_EMBD: (
             "gpt_neox.embed_in",                         # gptneox
@@ -3511,6 +3513,35 @@ class TensorNameMap:
 
     # architecture-specific block mappings
     arch_block_mappings_cfg: dict[MODEL_ARCH, dict[MODEL_TENSOR, tuple[str, ...]]] = {
+        MODEL_ARCH.NEMOCHONK: {
+            MODEL_TENSOR.HC_ATTN_READ:     ("layers.{bid}.attention_connection.reader.read_logit",),
+            MODEL_TENSOR.HC_ATTN_WRITE:    ("layers.{bid}.attention_connection.writer.write_logit",),
+            MODEL_TENSOR.HC_ATTN_MIX:      ("layers.{bid}.attention_connection.writer.discount.retention_logit",),
+            MODEL_TENSOR.HC_FFN_READ:      ("layers.{bid}.ffn_connection.reader.read_logit",),
+            MODEL_TENSOR.HC_FFN_WRITE:     ("layers.{bid}.ffn_connection.writer.write_logit",),
+            MODEL_TENSOR.HC_FFN_MIX:       ("layers.{bid}.ffn_connection.writer.discount.retention_logit",),
+            MODEL_TENSOR.HC_MOE_READ:      ("layers.{bid}.shortcut_moe_reader.read_logit",),
+            MODEL_TENSOR.FFN_PRE_EXP_NORM: ("layers.{bid}.shortcut_moe_pre_norm",),
+            MODEL_TENSOR.ATTN_GATE:        ("layers.{bid}.attention.wo_gate",),
+            MODEL_TENSOR.SSM_ALPHA:        ("layers.{bid}.attention.w_decay",),
+            MODEL_TENSOR.SSM_BETA:         ("layers.{bid}.attention.w_beta",),
+            MODEL_TENSOR.SSM_A:            ("layers.{bid}.attention.decay.A_log",),
+            MODEL_TENSOR.SSM_DT:           ("layers.{bid}.attention.decay.dt_bias",),
+            MODEL_TENSOR.SSM_NORM:         ("layers.{bid}.attention.o_norm",),
+            MODEL_TENSOR.SSM_CONV1D:       ("layers.{bid}.attention.conv1d",),
+            MODEL_TENSOR.INDEXER_ATTN_Q_B: ("layers.{bid}.attention.indexer.wq_b",),
+            MODEL_TENSOR.INDEXER_ATTN_K:   ("layers.{bid}.attention.indexer.wk",),
+            MODEL_TENSOR.INDEXER_PROJ:     ("layers.{bid}.attention.indexer.weights_proj",),
+            MODEL_TENSOR.INDEXER_K_NORM:   ("layers.{bid}.attention.indexer.k_norm",),
+            MODEL_TENSOR.INDEXER_Q_NORM:   ("layers.{bid}.attention.indexer.q_input_norm",),
+            MODEL_TENSOR.FFN_UP:           ("layers.{bid}.ffn.ffn.w1",),
+            MODEL_TENSOR.FFN_DOWN:         ("layers.{bid}.ffn.ffn.w2",),
+            MODEL_TENSOR.FFN_UP_SHEXP:     ("layers.{bid}.shared_experts.w1",),
+            MODEL_TENSOR.MOE_LATENT_DOWN:  ("layers.{bid}.routed_expert_down_proj",),
+            MODEL_TENSOR.MOE_LATENT_UP:    ("layers.{bid}.routed_expert_up_proj",),
+            MODEL_TENSOR.FFN_ROUTED_NORM:  ("layers.{bid}.routed_expert_norm",),
+            MODEL_TENSOR.FFN_EXP_PROBS_B:  ("layers.{bid}.router_biases",),
+        },
         MODEL_ARCH.ZAYA1: {
             MODEL_TENSOR.ATTN_Q:        ("model.layers.{bid}.self_attn.qkv_proj.q_proj",),
             MODEL_TENSOR.ATTN_K:        ("model.layers.{bid}.self_attn.qkv_proj.k_proj",),
@@ -3619,10 +3650,9 @@ def __init__(self, arch: MODEL_ARCH, n_blocks: int):
             self.mapping[tensor_name] = (tensor, tensor_name)
             for key in keys:
                 self.mapping[key] = (tensor, tensor_name)
-        if arch in self.arch_block_mappings_cfg:
-            self.block_mappings_cfg.update(self.arch_block_mappings_cfg[arch])
+        block_mappings = self.block_mappings_cfg | self.arch_block_mappings_cfg.get(arch, {})
         for bid in range(n_blocks):
-            for tensor, keys in self.block_mappings_cfg.items():
+            for tensor, keys in block_mappings.items():
                 if tensor not in MODEL_TENSORS[arch]:
                     continue
 
