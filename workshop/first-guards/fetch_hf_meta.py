"""Download every non-weight file (config, tokenizer, chat template) of a public HF repo into a folder.
  python fetch_hf_meta.py ricursiveAI/Ripple-65B-Preview D:\\LocalAI\\models\\hf-ripple
"""
import json
import os
import sys
import urllib.request

repo, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
files = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main"))
for f in files:
    p = f["path"]
    if f["type"] != "file" or p.endswith((".safetensors", ".bin", ".gguf", ".pt")):
        continue
    urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{p}", os.path.join(out, p))
    print(p, os.path.getsize(os.path.join(out, p)))
