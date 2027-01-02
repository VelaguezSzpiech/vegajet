# SPDX-License-Identifier: AGPL-3.0-only
"""CPU reference of one DFly2.1 draft step of Hy4.1 Flash (spec: draft/work/SPEC.md).

BF16 weights mapped from the Hub shard, FP32 activations. A matrix is converted where it is used and dropped again;
the output matrix is walked in chunks, so the whole step stays well below the lane memory limit.
Embedding and output matrix are the target's, read from the GGUF (Q8_0 row, BF16).
"""
import json
import mmap
import struct

import numpy as np

DRAFT = "/srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors"
GGUF = "/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf"
D, H, NOPE, ROT, VD, LAT, LAYERS, ROWS = 3072, 32, 192, 64, 256, 512, 5, 7
MASK, EPS, THETA = 120009, 1e-5, 1e7
TARGET_LAYERS = (25, 29, 33, 37, 41)
F = np.float32


def bf16(raw):
    """BF16 bytes/uint16 -> FP32, exact."""
    return (np.asarray(raw, np.uint32) << 16).view(np.float32)


class Draft:
    """Tensors of the shard by their name without `model.dfly_layers.`."""

    def __init__(self, path=DRAFT):
        f = open(path, "rb")
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        head.pop("__metadata__", None)
        self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.info = {}
        for name, v in head.items():
            assert v["dtype"] == "BF16" and name.startswith("model.dfly_layers.")
            self.info[name[len("model.dfly_layers."):]] = (tuple(v["shape"]), 8 + n + v["data_offsets"][0])
        self.used = set()

    def raw(self, name):
        shape, off = self.info[name]
        self.used.add(name)
        return np.frombuffer(self.map, "<u2", int(np.prod(shape)), off).reshape(shape)

    def __getitem__(self, name):
        return bf16(self.raw(name))


class Target:
    """token_embd (Q8_0) and output (BF16) of the GGUF."""

    def __init__(self, path=GGUF):
        f = open(path, "rb")
        self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        o = [8]

        def u(fmt):
            v = struct.unpack_from("<" + fmt, self.map, o[0])[0]
            o[0] += struct.calcsize("<" + fmt)
            return v

        def s():
            n = u("Q")
            o[0] += n
            return self.map[o[0] - n:o[0]].decode("utf8", "replace")

        fm = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def val(t):
            if t == 8:
                return s()
            if t == 9:
                et, n = u("I"), u("Q")
                if et in fm:  # skip number arrays in one step
                    o[0] += n * struct.calcsize(fm[et])
                    return None
                for _ in range(n):
                    val(et)
                return None
            return u(fm[t])

        assert self.map[:4] == b"GGUF"
        nt, nk = u("Q"), u("Q")
        align = 32
        for _ in range(nk):
            k = s()
            v = val(u("I"))
            if k == "general.alignment":
                align = v
        self.t = {}
        for _ in range(nt):
            name = s()
            dims = [u("Q") for _ in range(u("I"))]
            typ, off = u("I"), u("Q")
            self.t[name] = (dims, typ, off)
        self.base = (o[0] + align - 1) // align * align

    def _tensor(self, name, typ):
        dims, t, off = self.t[name]
        # GGUF may pad a matrix to four dimensions with trailing singleton axes.
        if t != typ or not 2 <= len(dims) <= 4 or dims[:2] != [D, self.vocab] or any(d != 1 for d in dims[2:]):
            raise ValueError((name, t, dims))
        return dims[:2], self.base + off

    def embed(self, tok):
        dims, off = self._tensor("token_embd.weight", 8)  # Q8_0
        if not 0 <= tok < dims[1]:
            raise IndexError(tok)
        row = np.frombuffer(self.map, np.uint8, D // 32 * 34, off + tok * (D // 32 * 34)).reshape(-1, 34)
        scale = row[:, :2].copy().view("<f2").astype(F)
        return (row[:, 2:].view(np.int8).astype(F) * scale).reshape(D)

    def output(self, lo, hi):
        dims, off = self._tensor("output.weight", 30)  # BF16
        if not 0 <= lo <= hi <= dims[1]:
            raise IndexError((lo, hi))
        return bf16(np.frombuffer(self.map, "<u2", (hi - lo) * D, off + lo * D * 2).reshape(hi - lo, D))

    vocab = 120832


def rms(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + F(EPS))


def silu(x):
    return x / (F(1) + np.exp(-x))


def rope(x, pos):
    """x [..., M, 64] interleaved pairs, pos [M] -> halves order [cos part | sin part] (FORWARD.md 3.1)."""
    inv = THETA ** (-np.arange(32, dtype=np.float64) / 32)
    phi = np.asarray(pos, np.float64)[:, None] * inv
    c, s = np.cos(phi).astype(F), np.sin(phi).astype(F)
    a, b = x[..., 0::2], x[..., 1::2]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def q_kv(w, i, n, pos):
    """Queries [M,H,256] and cache rows [M,576] of draft layer i from the normed input n."""
    p = f"{i}.self_attn."
    qr = rms(n @ w[p + "q_a_proj.weight"].T) * w[p + "q_a_layernorm.weight"]
    q = (qr @ w[p + "q_b_proj.weight"].T).reshape(len(n), H, NOPE + ROT)
    q[:, :, NOPE:] = rope(q[:, :, NOPE:].transpose(1, 0, 2), pos).transpose(1, 0, 2)
    kv = n @ w[p + "kv_a_proj_with_mqa.weight"].T
    lat = rms(kv[:, :LAT]) * w[p + "kv_a_layernorm.weight"]
    return q, np.concatenate([lat, rope(kv[:, LAT:], pos)], axis=1)


def attend(q, rows, mask, kvb, sinks):
    """q [M,H,256], rows [T,576], mask [M,T] bool, kvb [H,448,512], sinks [H] -> o [M,H,256]."""
    M = len(q)
    o = np.zeros((M, H, VD), F)
    lat, kpe = rows[:, :LAT], rows[:, LAT:]
    for h in range(H):
        qa = q[:, h, :NOPE] @ kvb[h, :NOPE]                      # absorbed query [M,512]
        s = (qa @ lat.T + q[:, h, NOPE:] @ kpe.T) * F(1.0 / 16)
        s = np.where(mask, s, F(-np.inf))
        top = np.maximum(s.max(axis=1), sinks[h])
        e = np.exp(s - top[:, None])
        p = e / (e.sum(axis=1) + np.exp(sinks[h] - top))[:, None]
        o[:, h] = (p @ lat) @ kvb[h, NOPE:].T
    return o


def layer_attention(w, i, x, a, hist):
    """x [M,D] residual-stream input of the attention, hist [T,576] selected cache rows of positions < a."""
    p = f"{i}.self_attn."
    M, T = len(x), len(hist)
    n = rms(x) * w[f"{i}.input_layernorm.weight"]
    pos = a + np.arange(M)
    q, own = q_kv(w, i, n, pos)
    rows = np.concatenate([hist, own])
    mask = np.ones((M, T + M), bool)
    mask[:, T:] = np.tril(np.ones((M, M), bool))
    o = attend(q, rows, mask, w[p + "kv_b_proj.weight"].reshape(H, NOPE + VD, LAT), w[p + "learnable_sink_param"])
    gate = n @ w[p + "linear_gate.weight"].T
    o = o.reshape(M, H * VD) * (F(1) / (F(1) + np.exp(-gate)))
    y = rms(o @ w[p + "o_proj.weight"].T) * w[p + "post_proj_norm.weight"]
    return y, own


def layer_mlp(w, i, x):
    z = rms(x) * w[f"{i}.post_attention_layernorm.weight"]
    p = f"{i}.mlp."
    act = silu(z @ w[p + "gate_proj.weight"].T) * (z @ w[p + "up_proj.weight"].T)
    return act @ w[p + "down_proj.weight"].T


def fuse(w, e, h):
    """e [M,D] embeddings of the block, h [D] target head output of the last accepted row."""
    f = np.concatenate([rms(e[0]) * w["mtp_fusion.enorm.weight"], rms(h) * w["mtp_fusion.hnorm.weight"]])
    f = w["mtp_fusion.eh_proj.weight"] @ f
    e = e.copy()
    for m, g in enumerate(("gate", "gate1", "gate2")[:len(e)]):
        e[m] += w["mtp_fusion." + g] * f
    return e


def backbone(w, x, a, hist):
    """x [M,D] fused block; hist = 5 arrays of cache rows. Returns hd [M,D] after final_norm and per-layer traces."""
    r, trace = 0, []
    for i in range(LAYERS):
        x = x + r
        r = x
        y, own = layer_attention(w, i, x, a, hist[i])
        x = y + r
        r = x
        x = layer_mlp(w, i, x)
        trace.append({"attn": y, "kv": own, "mlp": x})
    return rms(x + r) * w["final_norm.weight"], trace


def correct(w, tgt, hd, b, chunk=4096):
    """Logit correction, greedy tokens and confidence of the 7 slots."""
    n = len(hd)
    base = np.empty((n, tgt.vocab), F)
    for lo in range(0, tgt.vocab, chunk):
        hi = min(lo + chunk, tgt.vocab)
        base[:, lo:hi] = hd @ tgt.output(lo, hi).T
    p = "logit_correction."
    gate, up, down = w[p + "gate_proj.weight"], w[p + "up_proj.weight"], w[p + "down_proj.weight"]
    out = w[p + "out_proj.weight"]
    prev, toks, conf, lows, logits = b, [], [], [], []
    for s in range(n):
        u = np.concatenate([rms(hd[s]) * w[p + "hidden_norm.weight"], rms(tgt.embed(prev)) * w[p + "embed_norm.weight"]])
        low = (down @ (silu(gate @ u) * (up @ u))) * w[p + "slot_scale"][s]
        row = base[s] + out[:tgt.vocab] @ low
        prev = int(np.argmax(row))
        c = w["confidence_head.proj.weight"][0] @ np.concatenate([hd[s], low]) + w["confidence_head.proj.bias"][0]
        toks.append(prev)
        conf.append(float(1.0 / (1.0 + np.exp(-c))))
        lows.append(low)
        logits.append(row)
    return toks, conf, np.stack(lows), np.stack(logits)


def draft_step(w, tgt, b, h, a, hist, rows=ROWS):
    """b bonus token at position a; h target head output of position a-1; hist: per draft layer [T_i,576] cache rows."""
    e = np.stack([tgt.embed(b)] + [tgt.embed(MASK)] * (rows - 1))
    x = fuse(w, e, h)
    hd, trace = backbone(w, x, a, hist)
    toks, conf, low, logits = correct(w, tgt, hd, b)
    return {"tokens": toks, "conf": conf, "x0": x, "hd": hd, "trace": trace, "low": low, "logits": logits}
