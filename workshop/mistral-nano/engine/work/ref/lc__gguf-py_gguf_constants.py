diff --git a/gguf-py/gguf/constants.py b/gguf-py/gguf/constants.py
index 539fc4f8e143..530e2556a819 100644
--- a/gguf-py/gguf/constants.py
+++ b/gguf-py/gguf/constants.py
@@ -129,6 +129,7 @@ class LLM:
         EXPERT_WEIGHTS_SCALE              = "{arch}.expert_weights_scale"
         EXPERT_WEIGHTS_NORM               = "{arch}.expert_weights_norm"
         EXPERT_GATING_FUNC                = "{arch}.expert_gating_func"
+        ROUTER_BIAS_SPACE                 = "{arch}.router_bias_space"
         EXPERT_GROUP_SCALE                = "{arch}.expert_group_scale"
         EXPERT_LATENT_LENGTH              = "{arch}.expert_latent_length"
         EXPERTS_PER_GROUP                 = "{arch}.experts_per_group"
@@ -346,6 +347,7 @@ class Metis:
 
     class SSM:
         CONV_KERNEL    = "{arch}.ssm.conv_kernel"
+        DECAY_MIN      = "{arch}.ssm.decay_min"
         INNER_SIZE     = "{arch}.ssm.inner_size"
         STATE_SIZE     = "{arch}.ssm.state_size"
         TIME_STEP_RANK = "{arch}.ssm.time_step_rank"
@@ -780,6 +782,7 @@ class MODEL_ARCH(IntEnum):
     DFLASH           = auto()
     MISTRAL4         = auto()
     MISTRAL_LARGE4   = auto()
+    NEMOCHONK        = auto()
     PADDLEOCR        = auto()
     MIMO2            = auto()
     STEP35           = auto()
@@ -940,6 +943,8 @@ class MODEL_TENSOR(IntEnum):
     CONT_HIDDEN_ROUTE    = auto()
     CONT_HIDDEN          = auto()
     CONT_OUTPUT          = auto()
+    HC_HEAD_READ         = auto()
+    HC_MOE_READ          = auto()
     HC_ATTN_MIX          = auto()
     HC_ATTN_READ         = auto()
     HC_ATTN_WRITE        = auto()
@@ -1821,6 +1826,7 @@ class MODEL_TENSOR(IntEnum):
     MODEL_ARCH.DFLASH:           "dflash",
     MODEL_ARCH.MISTRAL4:         "mistral4",
     MODEL_ARCH.MISTRAL_LARGE4:   "mistral-large4",
+    MODEL_ARCH.NEMOCHONK:        "nemochonk",
     MODEL_ARCH.PADDLEOCR:        "paddleocr",
     MODEL_ARCH.MIMO2:            "mimo2",
     MODEL_ARCH.STEP35:           "step35",
@@ -1981,6 +1987,8 @@ class MODEL_TENSOR(IntEnum):
     MODEL_TENSOR.CONT_HIDDEN_ROUTE:         "cont_hidden_route",
     MODEL_TENSOR.CONT_HIDDEN:               "cont_hidden",
     MODEL_TENSOR.CONT_OUTPUT:               "cont_output",
+    MODEL_TENSOR.HC_HEAD_READ:              "hc_head_read",
+    MODEL_TENSOR.HC_MOE_READ:               "blk.{bid}.hc_moe_read",
     MODEL_TENSOR.HC_ATTN_MIX:               "blk.{bid}.hc_attn_mix",
     MODEL_TENSOR.HC_ATTN_READ:              "blk.{bid}.hc_attn_read",
     MODEL_TENSOR.HC_ATTN_WRITE:             "blk.{bid}.hc_attn_write",
@@ -6926,6 +6934,53 @@ class MODEL_TENSOR(IntEnum):
         MODEL_TENSOR.FFN_UP_SHEXP,
         MODEL_TENSOR.FFN_EXP_PROBS_B,
     ],
+    MODEL_ARCH.NEMOCHONK: [
+        MODEL_TENSOR.NEXTN_EH_PROJ,
+        MODEL_TENSOR.NEXTN_ENORM,
+        MODEL_TENSOR.NEXTN_HNORM,
+        MODEL_TENSOR.NEXTN_SHARED_HEAD_NORM,
+        MODEL_TENSOR.TOKEN_EMBD,
+        MODEL_TENSOR.OUTPUT_NORM,
+        MODEL_TENSOR.OUTPUT,
+        MODEL_TENSOR.HC_HEAD_READ,
+        MODEL_TENSOR.HC_ATTN_READ,
+        MODEL_TENSOR.HC_ATTN_WRITE,
+        MODEL_TENSOR.HC_ATTN_MIX,
+        MODEL_TENSOR.HC_FFN_READ,
+        MODEL_TENSOR.HC_FFN_WRITE,
+        MODEL_TENSOR.HC_FFN_MIX,
+        MODEL_TENSOR.HC_MOE_READ,
+        MODEL_TENSOR.ATTN_NORM,
+        MODEL_TENSOR.ATTN_Q,
+        MODEL_TENSOR.ATTN_K,
+        MODEL_TENSOR.ATTN_V,
+        MODEL_TENSOR.ATTN_OUT,
+        MODEL_TENSOR.ATTN_GATE,
+        MODEL_TENSOR.SSM_CONV1D,
+        MODEL_TENSOR.SSM_ALPHA,
+        MODEL_TENSOR.SSM_BETA,
+        MODEL_TENSOR.SSM_A,
+        MODEL_TENSOR.SSM_DT,
+        MODEL_TENSOR.SSM_NORM,
+        MODEL_TENSOR.INDEXER_K_NORM,
+        MODEL_TENSOR.INDEXER_Q_NORM,
+        MODEL_TENSOR.INDEXER_PROJ,
+        MODEL_TENSOR.INDEXER_ATTN_K,
+        MODEL_TENSOR.INDEXER_ATTN_Q_B,
+        MODEL_TENSOR.FFN_NORM,
+        MODEL_TENSOR.FFN_UP,
+        MODEL_TENSOR.FFN_DOWN,
+        MODEL_TENSOR.FFN_GATE_INP,
+        MODEL_TENSOR.FFN_EXP_PROBS_B,
+        MODEL_TENSOR.FFN_UP_EXP,
+        MODEL_TENSOR.FFN_DOWN_EXP,
+        MODEL_TENSOR.FFN_UP_SHEXP,
+        MODEL_TENSOR.FFN_DOWN_SHEXP,
+        MODEL_TENSOR.MOE_LATENT_DOWN,
+        MODEL_TENSOR.MOE_LATENT_UP,
+        MODEL_TENSOR.FFN_ROUTED_NORM,
+        MODEL_TENSOR.FFN_PRE_EXP_NORM,
+    ],
     MODEL_ARCH.MISTRAL_LARGE4: [
         MODEL_TENSOR.TOKEN_EMBD,
         MODEL_TENSOR.OUTPUT_NORM,
