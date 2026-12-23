#!/usr/bin/env python3
"""Generate golden BF16 lookup records for the real Engram shards.

The hash ids come from the reference `inference/engram.py` NgramHashState (real tokenizer,
real config), and the row decode is the reference `ParallelEngramEmbedding.forward`
dequantisation (`e4m3 * e8m0` in fp32, then `.to(torch.bfloat16)`) run with CPU torch on the
bytes read straight out of the real safetensors shards. The C++ real-shard test replays the
same tokens through HashPlanner + EngramStreamer and compares bit for bit.

Usage:
  python3 tools/gen_engram_real_golden.py \
      --model-dir /path/to/model \
      --shard-dir /path/to/engram/shard/dir \
      --out tests/data/engram_real_shard_golden.dat
"""
import argparse
import json
import os
import struct
import sys


class _TokShim:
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


def _read_header(path):
    with open(path, "rb") as fh:
        hl = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hl))
    return hl, hdr


def _find_pair(shard_paths, layer_id):
    wname = f"layers.{layer_id}.engram.embed.weight"
    sname = f"layers.{layer_id}.engram.embed.scale"
    for path in shard_paths:
        hl, hdr = _read_header(path)
        if wname in hdr and sname in hdr:
            w, s = hdr[wname], hdr[sname]
            if w["dtype"] != "F8_E4M3" or s["dtype"] != "F8_E8M0":
                raise RuntimeError(f"{path}: unexpected dtypes {w['dtype']} / {s['dtype']}")
            if w["shape"] != s["shape"][:1] + [256] or s["shape"][1] != 8:
                raise RuntimeError(f"{path}: unexpected shapes {w['shape']} / {s['shape']}")
            return path, hl, w, s
    raise RuntimeError(f"no shard holds {wname} + {sname}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="checkpoint dir with config.json + tokenizer.json + inference/engram.py")
    ap.add_argument("--shard-dir", required=True, help="directory holding model-00047/48-of-00048.safetensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default="1000,2000,1000,2000", help="comma-separated token ids")
    args = ap.parse_args()

    import numpy as np
    import torch

    infer = os.path.join(args.model_dir, "inference")
    sys.path.insert(0, infer)
    import engram

    cfg_path = os.path.join(infer, "config.json")
    if not os.path.isfile(cfg_path):
        cfg_path = os.path.join(args.model_dir, "config.json")
    cfg = json.load(open(cfg_path))
    if "engram_layer_ids" not in cfg and "text_config" in cfg:
        cfg = {**cfg, **cfg["text_config"]}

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
    a.max_batch_size = 4
    a.max_seq_len = 64

    tok = _TokShim(os.path.join(args.model_dir, "tokenizer.json"))
    layout = engram.EngramLayout.from_args(a)
    state = engram.NgramHashState(a, layout, tok)
    tokens = [int(x) for x in args.tokens.split(",") if x != ""]
    n_pos = len(tokens)
    ids = state.forward(torch.tensor([tokens]), 0, None).cpu().numpy().astype(np.uint32)
    n_layers = len(layout.layer_ids)
    n_cols = ids.shape[-1]
    dim = layout.head_dim
    block = 32
    assert ids.shape == (1, n_pos, n_layers, n_cols), ids.shape
    assert dim // block == 8, dim

    shard_paths = sorted(
        os.path.join(args.shard_dir, n)
        for n in os.listdir(args.shard_dir)
        if n.endswith(".safetensors")
    )
    layer_files = []
    for li, lid in enumerate(layout.layer_ids):
        path, hl, w, s = _find_pair(shard_paths, lid)
        if w["shape"][0] != layout.num_embeddings[li] or s["shape"][0] != layout.num_embeddings[li]:
            raise RuntimeError(
                f"layer {lid}: shard rows {w['shape'][0]}/{s['shape'][0]} != config {layout.num_embeddings[li]}"
            )
        base = 8 + hl
        layer_files.append(
            {
                "layer": lid,
                "path": path,
                "n_rows": int(w["shape"][0]),
                "w_off": base + int(w["data_offsets"][0]),
                "s_off": base + int(s["data_offsets"][0]),
            }
        )
        print(f"[golden] layer {lid}: shard {os.path.basename(path)} rows {w['shape'][0]} "
              f"weight@{base + int(w['data_offsets'][0])} scale@{base + int(s['data_offsets'][0])}")

    records = []
    scale_hist = {}
    nan_rows = 0
    non_unit_rows = 0
    for pos in range(n_pos):
        for li in range(n_layers):
            info = layer_files[li]
            with open(info["path"], "rb") as fh:
                for c in range(n_cols):
                    row = int(ids[0, pos, li, c])
                    fh.seek(info["w_off"] + row * 256)
                    wb = fh.read(256)
                    fh.seek(info["s_off"] + row * 8)
                    sb = fh.read(8)
                    if len(wb) != 256 or len(sb) != 8:
                        raise RuntimeError(f"short read layer {info['layer']} row {row}")
                    wt = torch.frombuffer(bytearray(wb), dtype=torch.uint8).view(torch.float8_e4m3fn)
                    st = torch.frombuffer(bytearray(sb), dtype=torch.uint8).view(torch.float8_e8m0fnu)
                    out = (wt.float().unflatten(-1, (-1, block)) * st.float().unsqueeze(-1)).flatten(-2)
                    bf = out.to(torch.bfloat16)
                    u16 = bf.view(torch.uint16).numpy().astype("<u2")
                    if np.any((u16 & 0x7FFF) > 0x7F80):
                        nan_rows += 1
                    if any(int(x) != 127 for x in sb):
                        non_unit_rows += 1
                    for x in sb:
                        scale_hist[int(x)] = scale_hist.get(int(x), 0) + 1
                    records.append((row, u16.tobytes()))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fh:
        fh.write(b"VJENGOLD")
        fh.write(struct.pack("<7I", 1, n_pos, n_layers, n_cols, dim, block, len(tokens)))
        fh.write(struct.pack(f"<{n_pos}I", *tokens))
        fh.write(struct.pack(f"<{n_layers}I", *[int(x) for x in layout.layer_ids]))
        fh.write(ids.reshape(-1).astype("<u4").tobytes())
        for _, row_bytes in records:
            fh.write(row_bytes)

    print(f"[golden] wrote {args.out}: {len(records)} records ({n_pos} positions x {n_layers} layers x {n_cols} cols), "
          f"tokens={tokens}")
    print(f"[golden] unique rows={len({r for r, _ in records})}, scale histogram={dict(sorted(scale_hist.items()))}, "
          f"rows with non-unit scale={non_unit_rows}, nan_rows={nan_rows}")
    print(f"[golden] torch={torch.__version__} dim={dim} block={block} n_layers={n_layers} n_cols={n_cols}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
