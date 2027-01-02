#!/usr/bin/env python3
"""Build engram_hash_tables.bin -- the compact binary the C++ streamer mmaps.

Contents: the compressed token map (129280 -> 99092 ids), the per-(layer,column) bucket
moduli + offsets, and the per-(layer,lookback) hash multipliers.

Two independent implementations of engram.build_compressed_token_map are provided and
cross-checked entry by entry over the whole vocabulary:

  --impl tokenizers : call the Rust normalizer through the `tokenizers` wheel (what engram.py
                      itself does). Authoritative.
  --impl stdlib     : pure-stdlib reimplementation (unicodedata + re), no wheel needed.
  --impl auto       : tokenizers if importable, else stdlib; cross-check both when possible.

The hash multipliers come from numpy's PCG64 exactly as engram.compute_hash_multipliers draws
them (`np.random.default_rng(10007 * layer_id)`); the primes are re-derived here with an
independent deterministic Miller-Rabin and also checked against sympy when available.
"""
import argparse
import json
import os
import re
import struct
import sys
import unicodedata
import zlib

import numpy as np

MODEL_DIR = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
MAGIC = b"VJENGTB\x00"
VERSION = 1
MAX_LAYERS = 4
MAX_COLS = 32
MAX_NGRAM = 8
HEADER_BYTES = 2048  # 8+64+4+16+16+512+512+256 = 1388 used; tail fields live at HEADER_BYTES-16

# ---------------------------------------------------------------- byte-level BPE decoding


def bytes_to_unicode():
    """GPT-2 byte <-> printable-unicode table (the byte-level BPE alphabet)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


CHAR_TO_BYTE = {v: k for k, v in bytes_to_unicode().items()}
SENTINEL = "\ue000"
WS_RUN = re.compile(r"[ \t\r\n]+")


def decode_single_token(token_str: str) -> str:
    """`ByteLevel` decoder applied to one token: byte-alphabet chars -> bytes, utf8-lossy."""
    out = bytearray()
    for ch in token_str:
        b = CHAR_TO_BYTE.get(ch)
        if b is None:
            out.extend(ch.encode("utf-8"))
        else:
            out.append(b)
    return out.decode("utf-8", "replace")


def normalize_stdlib(text: str) -> str:
    """The normalizer Sequence in engram.build_compressed_token_map, in stdlib terms."""
    s = unicodedata.normalize("NFKC", text)
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if not unicodedata.category(c).startswith("M"))  # StripAccents
    s = s.lower()                                                            # Lowercase
    s = WS_RUN.sub(" ", s)                                                   # [ \t\r\n]+ -> " "
    if s == " ":                                                             # ^ $  -> sentinel
        s = SENTINEL
    s = s.strip()                                                            # Strip
    return s.replace(SENTINEL, " ")                                          # sentinel -> " "


def load_vocab(model_dir):
    """id -> raw vocab string, with added tokens taking precedence (as id_to_token does)."""
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as fh:
        tj = json.load(fh)
    base = tj["model"]["vocab"]
    id_to_tok, dup = {}, 0
    for tokstr, i in base.items():
        if i in id_to_tok:
            dup += 1
            continue
        id_to_tok[i] = tokstr
    n_base = len(id_to_tok)
    for a in tj["added_tokens"]:
        id_to_tok[a["id"]] = a["content"]
    vocab_size = max(n_base, max(id_to_tok) + 1)
    return id_to_tok, vocab_size, dup, tj


def build_map_stdlib(model_dir, verbose=True):
    id_to_tok, vocab_size, dup, _ = load_vocab(model_dir)
    if verbose and dup:
        print(f"[map] note: {dup} duplicate vocab entries (kept lowest id)")
    key_to_new, lookup = {}, np.zeros(vocab_size, dtype=np.uint32)
    n_repl = 0
    for tid in range(vocab_size):
        raw = id_to_tok[tid]
        text = decode_single_token(raw)
        if "\ufffd" in text:
            n_repl += 1
            key = raw
        else:
            norm = normalize_stdlib(text)
            key = norm if norm else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid
    if verbose:
        print(f"[map] stdlib: {vocab_size} tokens -> {len(key_to_new)} compressed ids "
              f"({n_repl} raw-byte tokens)")
    return lookup, len(key_to_new)


def build_map_tokenizers(model_dir, verbose=True):
    from tokenizers import Regex, normalizers

    id_to_tok, vocab_size, _, _ = load_vocab(model_dir)
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as fh:
        tj = json.load(fh)
    from tokenizers import Tokenizer

    backend = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    sentinel = SENTINEL
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    key_to_new, lookup = {}, np.zeros(vocab_size, dtype=np.uint32)
    for tid in range(vocab_size):
        text = backend.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = id_to_tok[tid]
        else:
            norm = normalizer.normalize_str(text)
            key = norm if norm else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid
    if verbose:
        print(f"[map] tokenizers: {vocab_size} tokens -> {len(key_to_new)} compressed ids")
    return lookup, len(key_to_new)


# ---------------------------------------------------------------- primes / multipliers


def is_prime_u64(n: int) -> bool:
    """Deterministic Miller-Rabin (all 64-bit bases) -- matches sympy.isprime's verdict."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start, seen):
    c = start + 1
    while not is_prime_u64(c) or c in seen:
        c += 1
    return c


def build_primes(layer_ids, max_ngram_size, n_heads, engram_vocab_size):
    primes, seen = [], set()
    for _ in layer_ids:
        per_ngram = []
        for _ in range(max_ngram_size - 1):
            sizes, current = [], engram_vocab_size - 1
            for _ in range(n_heads):
                current = find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(sizes)
        primes.append(per_ngram)
    return primes


# ---------------------------------------------------------------- .bin writer


def write_bin(path, tmap, meta, primes, offsets, mult):
    n_layers = len(meta["layer_ids"])
    assert n_layers <= MAX_LAYERS
    hdr = bytearray(HEADER_BYTES)
    struct.pack_into("<8s", hdr, 0, MAGIC)
    fields = [
        ("version", VERSION),
        ("header_bytes", HEADER_BYTES),
        ("tokenizer_vocab_size", meta["tokenizer_vocab_size"]),
        ("compressed_vocab_size", meta["compressed_vocab_size"]),
        ("max_ngram_size", meta["max_ngram_size"]),
        ("n_layers", n_layers),
        ("n_heads", meta["n_heads"]),
        ("head_dim", meta["head_dim"]),
        ("n_hash_cols", meta["n_hash_cols"]),
        ("engram_vocab_size", meta["engram_vocab_size"]),
        ("pad_token_id", meta["pad_token_id"]),
        ("pad_compressed_id", meta["pad_compressed_id"]),
        ("row_bytes", meta["row_bytes"]),
        ("emb_bytes", meta["emb_bytes"]),
        ("scale_block", meta["scale_block"]),
        ("scale_bytes", meta["scale_bytes"]),
    ]
    off = 8
    for _, v in fields:
        struct.pack_into("<I", hdr, off, v)
        off += 4
    # +4 for n_extra (unused, keeps 8-byte alignment of the u32 blocks at 72 -> use 76)
    struct.pack_into("<I", hdr, off, 0)
    off += 4  # off = 76
    off = 80
    for i in range(MAX_LAYERS):
        struct.pack_into("<I", hdr, off, meta["layer_ids"][i] if i < n_layers else 0xFFFFFFFF)
        off += 4
    for i in range(MAX_LAYERS):
        struct.pack_into("<I", hdr, off, meta["num_embeddings"][i] if i < n_layers else 0)
        off += 4  # off = 112
    for li in range(MAX_LAYERS):
        for c in range(MAX_COLS):
            v = primes[li][c // meta["n_heads"]][c % meta["n_heads"]] if li < n_layers and c < meta["n_hash_cols"] else 0
            struct.pack_into("<I", hdr, off, v)
            off += 4
    for li in range(MAX_LAYERS):
        for c in range(MAX_COLS):
            v = offsets[li][c] if li < n_layers and c < meta["n_hash_cols"] else 0
            struct.pack_into("<I", hdr, off, v)
            off += 4
    for li in range(MAX_LAYERS):
        for k in range(MAX_NGRAM):
            v = mult[li][k] if li < n_layers and k < meta["max_ngram_size"] else 0
            struct.pack_into("<Q", hdr, off, int(v))
            off += 8
    assert off <= HEADER_BYTES - 24, (off, HEADER_BYTES)
    payload = tmap.astype("<u4").tobytes()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    # tail: u64 token_map_off, u32 token_map_bytes, u32 crc32, u32 reserved
    struct.pack_into("<Q", hdr, HEADER_BYTES - 24, HEADER_BYTES)
    struct.pack_into("<I", hdr, HEADER_BYTES - 16, len(payload))
    struct.pack_into("<I", hdr, HEADER_BYTES - 12, crc)
    struct.pack_into("<I", hdr, HEADER_BYTES - 8, 0)
    with open(path, "wb") as fh:
        fh.write(bytes(hdr))
        fh.write(payload)
    return crc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--out", default="engram_hash_tables.bin")
    ap.add_argument("--impl", choices=["auto", "tokenizers", "stdlib"], default="auto")
    ap.add_argument("--json", default="build/hash_tables_meta.json")
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model_dir, "inference", "config.json")))
    layer_ids = cfg["engram_layer_ids"]
    max_ngram = cfg["engram_max_ngram_size"]
    n_heads = cfg["engram_n_heads"]
    head_dim = cfg["engram_head_dim"]
    exp_vocab = cfg["engram_compressed_vocab_size"]

    impl = args.impl
    have_tok = True
    if impl in ("auto", "tokenizers"):
        try:
            import tokenizers  # noqa: F401
        except ImportError:
            if impl == "tokenizers":
                sys.exit("tokenizers not importable but --impl tokenizers requested")
            have_tok = False
            impl = "stdlib"

    print(f"[bin] impl={impl} (tokenizers available: {have_tok})")
    tmap_t, vs_t = (None, 0)
    tmap_s, vs_s = (None, 0)
    if have_tok:
        tmap_t, vs_t = build_map_tokenizers(args.model_dir)
    if impl == "stdlib" or have_tok:
        tmap_s, vs_s = build_map_stdlib(args.model_dir)

    if have_tok and tmap_t is not None:
        mism = np.nonzero(tmap_t != tmap_s)[0]
        print(f"[bin] cross-check stdlib vs tokenizers: {mism.size} mismatched ids out of {tmap_t.size}")
        for tid in mism[:10]:
            print(f"      id {tid}: tokenizers->{tmap_t[tid]} stdlib->{tmap_s[tid]} "
                  f"raw={json.dumps(load_vocab(args.model_dir)[0][int(tid)])}")
        if mism.size:
            print("[bin] WARNING: stdlib replica diverges; shipping tokenizers-derived map")
        tmap, vsize = (tmap_t, vs_t) if impl != "stdlib" else (tmap_s, vs_s)
    else:
        tmap, vsize = tmap_s, vs_s

    if vsize != exp_vocab:
        sys.exit(f"compressed vocab {vsize} != config {exp_vocab}")
    print(f"[bin] compressed vocab {vsize} == config {exp_vocab}  OK")

    # primes: independent Miller-Rabin chain, cross-checked against engram.py's sympy-based one
    primes = build_primes(layer_ids, max_ngram, n_heads, cfg["engram_vocab_size"])
    try:
        from sympy import isprime

        nchk = 0
        for layer in primes:
            for sizes in layer:
                for p in sizes:
                    assert isprime(p) and is_prime_u64(p)
                    nchk += 1
        print(f"[bin] {nchk} primes agree with sympy.isprime")
    except ImportError:
        pass
    flat = [[p for per in layer for p in per] for layer in primes]
    offsets = [[int(x) for x in np.cumsum([0, *sizes[:-1]])] for sizes in flat]

    for li, lid in enumerate(layer_ids):
        span = offsets[li][-1] + flat[li][-1]
        print(f"[bin] layer {lid}: rows {cfg['engram_num_embeddings'][li]} "
              f"bucket span {span} (slot-exact: {span == cfg['engram_num_embeddings'][li]})")

    # multipliers: exactly engram.compute_hash_multipliers
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // vsize) // 2)
    mult = []
    for lid in layer_ids:
        g = np.random.default_rng(10007 * lid)
        v = g.integers(low=0, high=bound, size=(max_ngram,), dtype=np.int64)
        mult.append([int(x) for x in (v * 2 + 1)])
    print(f"[bin] multiplier_bound={bound}; multipliers={mult}")

    meta = {
        "layer_ids": list(layer_ids),
        "num_embeddings": list(cfg["engram_num_embeddings"]),
        "max_ngram_size": max_ngram,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "n_hash_cols": (max_ngram - 1) * n_heads,
        "engram_vocab_size": cfg["engram_vocab_size"],
        "pad_token_id": cfg["engram_pad_id"],
        "pad_compressed_id": int(tmap[cfg["engram_pad_id"]]),
        "tokenizer_vocab_size": int(tmap.size),
        "compressed_vocab_size": int(vsize),
        "row_bytes": head_dim + (head_dim // 32),  # fp8 row + e8m0 scale per 32-block
        "emb_bytes": head_dim,
        "scale_block": 32,
        "scale_bytes": 1,
    }
    print(f"[bin] pad token {meta['pad_token_id']} -> compressed id {meta['pad_compressed_id']}")
    crc = write_bin(args.out, tmap, meta, primes, offsets, mult)
    size = os.path.getsize(args.out)
    print(f"[bin] wrote {args.out}: {size} bytes (header {HEADER_BYTES} + map {int(tmap.size)*4}), crc32 {crc:08x}")

    os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump({"meta": meta, "primes": primes, "offsets": offsets, "multipliers": mult,
                   "token_map_crc32": crc, "impl": impl,
                   "stdlib_matches_tokenizers": bool(have_tok and tmap_t is not None
                                                     and np.array_equal(tmap_t, tmap_s))}, fh, indent=1)
    print(f"[bin] wrote {args.json}")


if __name__ == "__main__":
    main()
