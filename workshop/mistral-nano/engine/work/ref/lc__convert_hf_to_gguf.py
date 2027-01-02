diff --git a/convert_hf_to_gguf.py b/convert_hf_to_gguf.py
index f6f1cbac47a1..254c5fa3f83f 100755
--- a/convert_hf_to_gguf.py
+++ b/convert_hf_to_gguf.py
@@ -268,6 +268,9 @@ def main() -> None:
             assert hparams.get("vision_encoder") is not None, "This model does not support multimodal"
             from conversion.pixtral import PixtralModel
             model_class = PixtralModel
+        elif hparams.get("gdp") is not None and hparams.get("hybrid_layer_pattern"):
+            from conversion.nemochonk import NemoChonkModel
+            model_class = NemoChonkModel
         elif hparams.get("moe") is not None and hparams.get("dsa") is not None:
             from conversion.mistral4 import MistralLarge4Model
             model_class = MistralLarge4Model
