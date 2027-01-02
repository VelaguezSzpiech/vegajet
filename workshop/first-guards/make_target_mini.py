import json
import os
import shutil

from safetensors import safe_open
from safetensors.torch import save_file

SRC = r"H:\LocalAI\models\hf-122b"
DST = r"H:\LocalAI\models\target-mini-122b"
os.makedirs(DST, exist_ok=True)

tensors = {}
for name, key in [
    ("255e06c50502ed64ce276e41434d7872362bef1b8c9c0f3dc4dc47df9fa7fa2b", "model.language_model.embed_tokens.weight"),
    ("31941de3e023bf3c6c41acce5c02180b1dc8d996edc466a8e4c3be47eca8834e", "lm_head.weight"),
]:
    with safe_open(os.path.join(SRC, name), "pt") as f:
        tensors["model.embed_tokens.weight" if "embed_tokens" in key else key] = f.get_tensor(key)

for k, v in tensors.items():
    print(k, tuple(v.shape), v.dtype, flush=True)
save_file(tensors, os.path.join(DST, "model.safetensors"), metadata={"format": "pt"})

for f in ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
          "chat_template.jinja", "generation_config.json"]:
    src = os.path.join(SRC, f)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(DST, f))
print("target-mini ready:", os.listdir(DST))
