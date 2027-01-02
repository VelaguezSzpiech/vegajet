---
name: gguf-decode-byte-budget
description: "Compute a GGUF model's per-token decode byte budget and bandwidth roofline ceiling from its tensor table, to judge whether an engine change or more VRAM can help"
---

# GGUF decode byte budget and roofline ceiling

Use when someone asks whether a model can go faster, whether a custom engine would help, or whether more VRAM is the answer. It turns "it feels slow" into bytes per token and a t/s ceiling.

## Why this works

Decode reads every dense weight once per token plus only the routed experts. The ratio dense:experts decides which lever matters:
- dense-dominated (e.g. Ornith 80% dense) -> capacity and dense streaming, not expert kernels
- expert-dominated (e.g. Flash-Next 92% experts) -> expert residency and MoE fusion

## Steps

1. Read the tensor table. System python usually lacks numpy; use the Strata venv:

```bash
cd ~/src/llama.cpp && ~/src/strata-0.2.12/.venv/bin/python - <<'EOF'
import sys, collections
sys.path.insert(0,'gguf-py')
from gguf import GGUFReader
files=[ '<shard1>.gguf', '<shard2>.gguf' ]   # every weight shard; exclude separate Engram/PLE tables
tot=collections.Counter(); cnt=collections.Counter()
for f in files:
    r=GGUFReader(f)
    for t in r.tensors:
        n=t.name; b=t.n_bytes
        if 'exps' in n: role='experts'
        elif 'token_embd' in n: role='embd'
        elif n.startswith('output'): role='head'
        elif 'attn' in n or 'linear' in n or 'conv' in n: role='attn_linear'
        else: role='other'
        tot[role]+=b; cnt[role]+=1
for k,v in sorted(tot.items(), key=lambda x:-x[1]): print(k, round(v/1e9,2),'GB', cnt[k])
EOF
```

2. Get `expert_count` / `expert_used_count` from the metadata (same reader, `r.fields[f'{arch}.expert_used_count'].contents()`).

3. Budget per token = dense roles (all of attn_linear + other + head; NOT the embedding table, only one row is read) + `experts * used/total`.

4. Ceiling = budget / achievable bandwidth. Use 0.70-0.85 TB/s for MI50-class HBM2 (measured anchors in `results/dsv41-engine-landscape-80346f.md`), not the datasheet number.

5. Compare with the measured t/s. The share of roofline tells you which lever:
   - <25% -> something structural (CPU offload, capacity, serialization)
   - 50-60% -> normal for a 2-card layer split; remaining gains are fusion/overlap, 1.2-1.3x

## Traps

- Layer split across cards is sequential: it buys capacity, not bandwidth. Per-token time stays bytes / one card's bandwidth. Only tensor split raises the ceiling (needs kernels >= 22-32 us).
- A separate Engram/PLE table is streamed by row cache, not read per token; keep it out of the budget but check it fits in RAM.
- Label the result INFERENCE, not a measurement. The ceiling is a sanity bound, never a forecast.
- Check RAM too: a 28.8 GB Engram table plus a 51.7 GB model load cannot coexist on a 62.7 GB box.
