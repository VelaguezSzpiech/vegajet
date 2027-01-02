#!/usr/bin/env python3
"""Reference harness: runs the REAL inference/engram.py against the REAL tokenizer.json.

Nothing here is reimplemented -- engram.build_compressed_token_map,
engram.compute_hash_multipliers, engram.EngramLayout and engram.NgramHashState are imported
straight from $MNT/e/models-test/deepseek-v4.1-flash-1214/inference/engram.py and executed with
torch CPU.  Everything this script emits is therefore *ground truth* for the C++ port.

Outputs (into --out, default ./build):
  ref_token_map.bin    u32[129280]  compressed token map, python indexing order
  ref_meta.json        compressed vocab size, primes, offsets, multipliers, pad id, layout
  ref_hash_ids.bin     int64[sum(cases*pos*2*24)] reference hash ids
  ref_cases.json       the token sequences + start_pos + token_mask of each case
"""
import argparse
import json
import os
import sys

import numpy as np

MODEL_DIR = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
INF_DIR = os.path.join(MODEL_DIR, "inference")


class _TokShim:
    """What engram.py expects: `.backend_tokenizer` (raw Rust tokenizer) + `len()`.

    transformers' PreTrainedTokenizerFast exposes exactly this; transformers is not installed
    here, so this shim supplies the same two attributes and nothing else.
    """

    def __init__(self, path):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(path)
        vocab = self._tok.get_vocab_size()
        added = json.load(open(path))["added_tokens"]
        self._len = max(vocab, (max(a["id"] for a in added) + 1) if added else 0)

    @property
    def backend_tokenizer(self):
        return self._tok

    def __len__(self):
        return self._len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build")
    ap.add_argument("--model-dir", default=MODEL_DIR)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sys.path.insert(0, os.path.join(args.model_dir, "inference"))
    import engram  # the real module
    import torch

    cfg = json.load(open(os.path.join(args.model_dir, "inference", "config.json")))

    class A:
        pass

    a = A()
    for k, v in cfg.items():
        setattr(a, k, v)
    a.engram_layer_ids = cfg["engram_layer_ids"]
    a.engram_num_embeddings = cfg["engram_num_embeddings"]
    a.engram_max_ngram_size = cfg["engram_max_ngram_size"]
    a.engram_vocab_size = cfg["engram_vocab_size"]
    a.engram_n_heads = cfg["engram_n_heads"]
    a.engram_head_dim = cfg["engram_head_dim"]
    a.engram_pad_id = cfg["engram_pad_id"]
    a.engram_compressed_vocab_size = cfg["engram_compressed_vocab_size"]
    a.max_batch_size = 8
    a.max_seq_len = 4096

    tok = _TokShim(os.path.join(args.model_dir, "tokenizer.json"))
    print(f"[ref] len(tokenizer) = {len(tok)}")

    # ---- 1. compressed token map (asserts vocab size == config) -------------------------
    tmap, vsize = engram.build_compressed_token_map(tok)
    print(f"[ref] compressed vocab = {vsize} (config {a.engram_compressed_vocab_size})")
    assert vsize == a.engram_compressed_vocab_size, (vsize, a.engram_compressed_vocab_size)
    tmap_np = np.asarray(tmap, dtype=np.uint32)
    assert tmap_np.shape == (len(tok),), tmap_np.shape
    tmap_np.tofile(os.path.join(args.out, "ref_token_map.bin"))
    print(f"[ref] token map: {tmap_np.shape[0]} entries, max compressed id {tmap_np.max()}")

    # ---- 2. layout: primes / offsets ---------------------------------------------------
    layout = engram.EngramLayout.from_args(a)
    primes = np.asarray(layout.primes, dtype=np.int64)  # [L][3][8]
    flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
    offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat])
    print(f"[ref] primes shape {primes.shape} offsets shape {offsets.shape}")
    for li, lid in enumerate(layout.layer_ids):
        print(f"[ref] layer {lid}: primes {primes[li].ravel().tolist()[:3]}... "
              f"offsets {offsets[li].tolist()[:3]}... max id {int(offsets[li].max() + primes[li].ravel().max() - 1)}")

    # ---- 3. hash multipliers -----------------------------------------------------------
    mult = engram.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vsize)
    mult = np.asarray(mult, dtype=np.int64)
    print(f"[ref] multipliers shape {mult.shape} (all odd: {bool((mult % 2 == 1).all())})")

    # ---- 4. hash ids over real decode + speculative steps ------------------------------
    state = engram.NgramHashState(a, layout, tok)
    print(f"[ref] pad compressed id = {state.pad_id}")

    from tokenizers import Tokenizer

    raw = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    plain = type("P", (), {"encode": lambda self, t: raw.encode(t, add_special_tokens=False).ids})()
    with open(os.path.join(args.model_dir, "README.md"), encoding="utf-8") as fh:
        readme = fh.read()
    text = "The quick brown fox jumps over the lazy dog. " + readme[:1200] + "  THE  SaMe  Word"
    prompt = plain.encode(text)
    prompt = prompt[:64]
    print(f"[ref] prompt tokens: {len(prompt)}")

    # Each case is an ordered script of ops replayed against one NgramHashState, so the C++ port
    # has to reproduce not just the arithmetic but the cache carried across prefill/decode.
    def script(ops, fresh=True):
        st = engram.NgramHashState(a, layout, tok)
        out = []
        for start_pos, toks, mask in ops:
            tm = None if mask is None else torch.tensor([mask], dtype=torch.bool)
            ids = st.forward(torch.tensor([toks]), start_pos, tm).cpu().numpy().astype(np.int64)
            assert ids.shape[1] == len(toks), (ids.shape, len(toks))
            out.append({"start_pos": int(start_pos), "tokens": [int(t) for t in toks],
                        "mask": mask, "n_pos": len(toks), "ids": ids.reshape(-1).tolist()})
        return out

    prefill = prompt[:32]
    dec = [(0, prefill, None)]
    for i in range(32, 40):
        dec.append((i, [prompt[i]], None))
    dec.append((40, prompt[40:46], None))          # one M=6 DSpark-sized speculative step
    pad_seq = [2, 2, 2, 1000, 1000, 1000, 1000, 5]  # pad tokens: blocked n-gram path
    texts = [
        ("prefill_decode", dec),
        ("pad_blocked", [(0, pad_seq, None)]),
        ("masked_dead", [(0, [7, 1000, 1001, 1002, 1003, 1004, 1005, 8],
                          [1, 1, 0, 1, 1, 0, 1, 1])]),
        ("long_prefill", [(0, prompt, None)]),
    ]

    n_ids = 0
    with open(os.path.join(args.out, "ref_cases.txt"), "w") as fh:
        for name, ops in texts:
            fh.write(f"CASE {name}\n")
            for o in script(ops):
                mask = "-" if o["mask"] is None else "".join(str(int(x)) for x in o["mask"])
                fh.write(f"OP {o['start_pos']} {o['n_pos']} {mask} {len(o['tokens'])}\n")
                fh.write("TOK " + " ".join(str(t) for t in o["tokens"]) + "\n")
                fh.write("IDS " + " ".join(str(i) for i in o["ids"]) + "\n")
                n_ids += len(o["ids"])
            fh.write("END\n")
    print(f"[ref] wrote ref_cases.txt: {len(texts)} cases, {n_ids} hash ids")

    meta = {
        "compressed_vocab_size": int(vsize),
        "tokenizer_vocab_size": int(len(tok)),
        "pad_compressed_id": int(state.pad_id),
        "engram_pad_id": int(a.engram_pad_id),
        "max_ngram_size": int(layout.max_ngram_size),
        "n_heads": int(layout.n_heads),
        "head_dim": int(layout.head_dim),
        "layer_ids": [int(x) for x in layout.layer_ids],
        "num_embeddings": [int(x) for x in layout.num_embeddings],
        "engram_vocab_size": int(a.engram_vocab_size),
        "n_hash_cols": int((layout.max_ngram_size - 1) * layout.n_heads),
        "primes": primes.tolist(),
        "offsets": offsets.tolist(),
        "multipliers": mult.tolist(),
        "torch_version": torch.__version__,
    }
    with open(os.path.join(args.out, "ref_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("[ref] wrote", args.out)


if __name__ == "__main__":
    main()
