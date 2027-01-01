#!/usr/bin/env python3
"""Byte-check the published GGUF against the official safetensors with HTTP range requests.
  m5n_bytecheck.py GGUF_HEAD_OR_FILE HDR_DIR
HDR_DIR holds hdr_0000N.json (safetensors headers, with _hlen). Only tensor slices are fetched."""
import json
import re
import struct
import sys
import urllib.request

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from m5n_gguf_min import Head  # noqa: E402

HF = "https://huggingface.co/"
OFF = HF + "mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18/"
GG = (HF + "sh0wie/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP-GGUF/resolve/408b4f2d8b0de45b1a7e57c6a93b2187dfef8331/"
      "NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf")


def fetch(url, start, n):
    rq = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + n - 1}", "User-Agent": "m5n-check"})
    with urllib.request.urlopen(rq, timeout=120) as r:
        assert r.status == 206, r.status
        b = r.read()
    assert len(b) == n, (len(b), n)
    return np.frombuffer(b, np.uint8)


def main():
    g = Head(sys.argv[1])
    T = {}
    for i in range(1, 5):
        h = json.load(open(f"{sys.argv[2]}/hdr_0000{i}.json"))
        for k, v in h.items():
            if k != "__metadata__" and not k.startswith("_"):
                T[k] = (i, v)
    hlen = {}

    def official(name, first=0, n=None):
        i, v = T[name]
        url = OFF + f"consolidated-0000{i}-of-00004.safetensors"
        if i not in hlen:
            hlen[i] = struct.unpack("<Q", fetch(url, 0, 8).tobytes())[0]
        a, b = v["data_offsets"]
        return fetch(url, 8 + hlen[i] + a + first, b - a - first if n is None else n)

    pattern = json.load(open("/srv/ai/work/mistral5-nano-meta/params.json"))["hybrid_layer_pattern"]
    blocks = re.findall(r"[M*][-E]?", pattern)
    bid = [b for b, s in enumerate(blocks) for _ in s]
    moe = sorted(int(m[1]) for k in T if (m := re.match(r"layers\.(\d+)\.experts\.0\.w1\.weight$", k)))
    bad = 0
    picks = [(f"layers.{moe[0]}", bid[moe[0]], 0), (f"layers.{moe[13]}", bid[moe[13]], 137),
             (f"layers.{moe[-1]}", bid[moe[-1]], 511), ("mtp_layers.0", len(blocks), 7)]
    for prefix, blk, e in picks:
        for w, kind in (("w1", "ffn_up_exps"), ("w2", "ffn_down_exps")):
            shape, t, off = g.tensors[f"blk.{blk}.{kind}.weight"]
            assert t == 39, t
            _, rows, cols = shape
            nb = cols // 32
            per = rows * nb * 17
            blob = fetch(GG, off + e * per, per).reshape(rows, nb, 17)
            codes = official(f"{prefix}.experts.{e}.{w}.weight").reshape(rows, nb, 16)
            exps = official(f"{prefix}.experts.{e}.{w}.weight_scale").reshape(rows, nb)
            # source: element 2i low nibble, 2i+1 high; ggml: element j low, element j+16 high
            src = np.stack((codes & 15, codes >> 4), -1).reshape(rows, nb, 32)
            dst = np.concatenate((blob[:, :, 1:] & 15, blob[:, :, 1:] >> 4), -1)
            diff = int((src != dst).sum()) + int((exps != blob[:, :, 0]).sum())
            bad += diff
            nz = exps[exps != 0]
            print(f"{prefix} expert {e} {w} [{rows}x{cols}] blk.{blk}: mismatches {diff}; "
                  f"scale byte range {nz.min()}..{nz.max()}, zero blocks {int((exps == 0).sum())}")
    # Trunk: how far is the published Q8_0 from the official BF16?
    for st, gg in (("layers.0.attention.wq.weight", "blk.0.attn_q.weight"),
                   ("layers.0.attention.w_decay.weight", "blk.0.ssm_alpha.weight")):
        shape, t, off = g.tensors[gg]
        assert t == 8
        rows, cols = shape
        n = min(rows, 256)
        q = fetch(GG, off, n * cols // 32 * 34).reshape(n, cols // 32, 34)
        d = q[:, :, :2].copy().view(np.float16).astype(np.float64)
        dec = (q[:, :, 2:].view(np.int8).astype(np.float64) * d).reshape(n, cols)
        ref = official(st, 0, n * cols * 2).view(np.uint16).astype(np.uint32) << 16
        ref = ref.view(np.float32).astype(np.float64).reshape(n, cols)
        cos = (dec * ref).sum() / np.sqrt((dec * dec).sum() * (ref * ref).sum())
        print(f"Q8_0 {gg} ({n} rows): cosine {cos:.8f} rel_l2 {np.linalg.norm(dec - ref) / np.linalg.norm(ref):.3e} "
              f"max_abs_err {np.abs(dec - ref).max():.3e} (max |w| {np.abs(ref).max():.3e})")
    print("expert mismatches:", bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
