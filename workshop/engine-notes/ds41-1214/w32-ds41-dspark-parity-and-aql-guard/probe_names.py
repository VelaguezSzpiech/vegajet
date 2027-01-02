import json, os, sys
sys.path.insert(0,"/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref")
import ref_env, torch
m = ref_env.load_model()
cfg = json.load(open("$MNT/h/LocalAI/ds41-mini13/source/config.json"))["text_config"]
print("cfg keys:", sorted(cfg.keys()))
idx = json.load(open("$MNT/h/LocalAI/ds41-mini13/source/model.safetensors.index.json"))["weight_map"]
import collections
pref = collections.Counter()
for k in idx:
    parts = k.split(".")
    pref[".".join(parts[:2]) + ("." + parts[2] if len(parts)>2 and parts[0]=="layers" else "")] += 1
print("\n--- checkpoint key prefixes ---")
for k,v in sorted(pref.items()): print(f"  {k}: {v}")
print("\n--- layers.0 / layers.1 / layers.2 non-expert keys ---")
for k in sorted(idx):
    if k.startswith(("layers.0.","layers.1.","layers.2.")) and ".experts." not in k: print(" ", k)
