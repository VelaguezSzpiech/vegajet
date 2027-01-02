diff --git a/gguf-py/gguf/gguf_writer.py b/gguf-py/gguf/gguf_writer.py
index e9052edbfeb7..6c46a1dc6970 100644
--- a/gguf-py/gguf/gguf_writer.py
+++ b/gguf-py/gguf/gguf_writer.py
@@ -926,6 +926,9 @@ def add_expert_weights_norm(self, value: bool) -> None:
     def add_expert_gating_func(self, value: ExpertGatingFuncType) -> None:
         self.add_uint32(Keys.LLM.EXPERT_GATING_FUNC.format(arch=self.arch), value.value)
 
+    def add_router_bias_space(self, value: str) -> None:
+        self.add_string(Keys.LLM.ROUTER_BIAS_SPACE.format(arch=self.arch), value)
+
     def add_swiglu_clamp_exp(self, values: Sequence[float]) -> None:
         self.add_array(Keys.LLM.SWIGLU_CLAMP_EXP.format(arch=self.arch), values)
 
@@ -1335,6 +1338,9 @@ def add_rope_scaling_yarn_beta_slow(self, value: float) -> None:
     def add_ssm_conv_kernel(self, value: int) -> None:
         self.add_uint32(Keys.SSM.CONV_KERNEL.format(arch=self.arch), value)
 
+    def add_ssm_decay_min(self, value: float) -> None:
+        self.add_float32(Keys.SSM.DECAY_MIN.format(arch=self.arch), value)
+
     def add_ssm_inner_size(self, value: int) -> None:
         self.add_uint32(Keys.SSM.INNER_SIZE.format(arch=self.arch), value)
 
