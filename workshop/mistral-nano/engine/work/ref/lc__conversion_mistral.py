diff --git a/conversion/mistral.py b/conversion/mistral.py
index b2b5b255786a..2cdcdd9f7085 100644
--- a/conversion/mistral.py
+++ b/conversion/mistral.py
@@ -71,6 +71,8 @@ def get_community_chat_template(vocab: MistralVocab, templates_dir: Path, is_mis
             template_file = "Mistral-Small-3.2-24B-Instruct-2506.jinja"
         elif vocab.tokenizer.version == TokenizerVersion.v13:
             template_file = "unsloth-mistral-Devstral-Small-2507.jinja"
+        elif vocab.tokenizer.version == TokenizerVersion.v15:
+            template_file = "mistralai-NemoChonk.jinja"
         else:
             err_message = f"Unknown tokenizer type: {vocab.tokenizer_type} and version {vocab.tokenizer.version}"
             if is_mistral_format:
