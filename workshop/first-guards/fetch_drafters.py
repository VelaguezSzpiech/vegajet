import os
from huggingface_hub import snapshot_download

BASE = r"H:\LocalAI\models"
SMALL = ["*.json", "*.txt", "*.model", "*.jinja", "generation_config.json"]

jobs = [
    ("ornith-ai/Ornith-1.5-122B", os.path.join(BASE, "hf-122b"), SMALL),
    ("ornith-ai/Ornith-1.5-35B-A3B", os.path.join(BASE, "hf-35b"), SMALL),
    ("ornith-ai/Ornith-1.5-35B-A3B-DFlash", os.path.join(BASE, "DFlash-35B"),
     SMALL + ["*.safetensors"]),
]

for repo, dest, patterns in jobs:
    print("=== ", repo, flush=True)
    path = snapshot_download(repo_id=repo, local_dir=dest, allow_patterns=patterns,
                             max_workers=8)
    print("done", path, flush=True)
