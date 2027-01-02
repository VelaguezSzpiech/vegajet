diff --git a/conversion/pixtral.py b/conversion/pixtral.py
index acd9ce1cf702..bd7a1102809a 100644
--- a/conversion/pixtral.py
+++ b/conversion/pixtral.py
@@ -1,6 +1,8 @@
 from __future__ import annotations
 
-from typing import Sequence
+from typing import Callable, Sequence
+
+from torch import Tensor
 
 from .base import gguf
 
@@ -12,6 +14,13 @@ class PixtralModel(LlavaVisionModel):
     hf_arch = ""
     is_mistral_format = True
 
+    @classmethod
+    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
+        # keep the text embeddings for [IMG_BREAK], skip the quantized experts
+        if item[0].startswith(("layers.", "mtp_")):
+            return None
+        return super().filter_tensors(item)
+
     def set_gguf_parameters(self):
         super().set_gguf_parameters()
         self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.PIXTRAL)
@@ -23,6 +32,10 @@ def set_gguf_parameters(self):
 
         self.gguf_writer.add_vision_use_silu(True)
 
+        if self.global_config.get("gdp") is not None:
+            self.gguf_writer.add_vision_preproc_image_size(self.find_vparam(["max_image_size"]))
+            self.gguf_writer.add_vision_image_resize_algo("bicubic_opencv")
+
         # spatial_merge_size
         if self.find_vparam(["mm_projector_id"], optional=True) == "patch_merge":
             self.gguf_writer.add_vision_spatial_merge_size(
