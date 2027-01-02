#!/usr/bin/env python3
import json, sys
sys.path.insert(0, '/srv/dev-bulk/builds/m5n/neonmtp/src/tools/m5n')
from m5n_tok import Tekken

tok = Tekken('/srv/dev-bulk/builds/m5n/mtp-prefill/work/tekken.json')

# Held-out benchmark prompts (NEVER tune on these).
# 6 varied prose prompts x 220 tokens = 1,320 prose tokens (both chat and raw continuation).
# 3 code prompts x 220 tokens = 660 code tokens.
bench = [
    ("prose_history", "chat", "low", 220,
     "Write a clear, multi-paragraph essay explaining how the invention of the printing press transformed European cities, literacy, science, and trade during its first century. Write directly without bullet lists."),
    ("prose_biology", "chat", "low", 220,
     "Explain in several well-written paragraphs how coral reefs form, why they support extraordinary marine biodiversity, and how rising ocean temperatures disrupt the symbiosis between corals and algae."),
    ("prose_story", "chat", "low", 220,
     "Write a vivid, literary short story about a lighthouse keeper on a remote northern island who finds an unusual handwritten letter sealed inside a brass cylinder after a winter storm."),
    ("prose_econ", "chat", "low", 220,
     "Explain in plain prose how central banks use policy interest rates and open market operations to influence inflation, borrowing, and employment, using concrete everyday examples."),
    ("prose_cont_nav", "raw", None, 220,
     "For centuries, navigators crossing open ocean faced a deceptively simple problem: while latitude could be determined from the altitude of the sun or the North Star, longitude required knowing the exact time at a reference meridian. In the eighteenth century, a self-taught English clockmaker named John Harrison set out to solve this challenge by building"),
    ("prose_cont_city", "raw", None, 220,
     "Modern cities are shaped as much by what lies beneath their streets as by the skyscrapers rising above them. Beneath the asphalt runs a hidden web of cast-iron water mains, high-voltage electrical conduits, storm drains, fiber-optic cables, and deep transit tunnels that keep millions of residents supplied every hour of the day. When engineers plan"),
    ("code_lru", "chat", "low", 220,
     "Write a complete Python implementation of an O(1) LRU cache using a dictionary and a doubly linked list, with type hints and a short test suite."),
    ("code_ringbuf", "chat", "low", 220,
     "Write a single-producer single-consumer lock-free ring buffer in C++20 with power-of-two capacity, proper acquire and release memory ordering, and a brief example."),
    ("code_parser", "chat", "low", 220,
     "Write a clean Python recursive-descent parser and evaluator for arithmetic expressions supporting +, -, *, /, parentheses, unary minus, and named variables."),
]

# Completely disjoint dev/tuning prompts (different topics & domains).
dev = [
    ("dev_aqueduct", "chat", "low", 180,
     "Explain in several paragraphs how Roman engineers surveyed, built, and maintained long-distance gravity-fed aqueducts across uneven terrain."),
    ("dev_ferment", "raw", None, 180,
     "When flour and water are mixed and left at room temperature, wild yeasts and lactic acid bacteria already present on the grain husks begin to multiply. Over several days of regular refreshment, the microbial community stabilizes into a resilient sourdough culture whose"),
    ("dev_geology", "chat", "low", 180,
     "Describe how plate tectonics drives mountain building, volcanic arcs, and deep ocean trenches along convergent plate boundaries."),
    ("dev_rust_heap", "chat", "low", 180,
     "Write a minimal binary min-heap in Rust with push, pop, peek, and unit tests."),
]

def dump(items, path):
    with open(path, 'w') as f:
        for pid, mode, effort, max_new, text in items:
            if mode == 'chat':
                ids = tok.encode_chat(text, effort=effort)
            else:
                ids = [tok.bos] + tok.encode(text)
            f.write(json.dumps({"id": pid, "ids": ids, "max_new": max_new}) + "\n")
            print(f"{path.split('/')[-1]}: {pid:18s} mode={mode:4s} prompt_toks={len(ids):3d} max_new={max_new}")

dump(bench, '/srv/dev-bulk/builds/m5n/neonmtp/work/bench_prompts.jsonl')
dump(dev, '/srv/dev-bulk/builds/m5n/neonmtp/work/dev_prompts.jsonl')
