#!/usr/bin/env python3
"""Independent numpy port of inference/model.py (+engram.py, kernel.py semantics) for the tiny-ds41 twin.

  python3 -I ref_model.py --weights src|<dir of .npy> [--fp32] [--out ref]

--fp32 turns the bf16 round-trips off (act_quant / fp4_act_quant emulation stays ON). Default = bf16-faithful
(generate.py runs with torch default dtype bfloat16).  Batch size is 1.  Sampling is greedy (temperature 0).
"""
import argparse, copy, json, math, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vjcodecs as C

HERE = os.path.dirname(os.path.abspath(__file__))
BF = True                                    # bf16 round-trips on/off
def rb(x):
    return C.bf16(x) if BF else np.asarray(x, np.float32)

# ------------------------------------------------------------------------------------------ weights
ST_DT = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}

def read_safetensors(d):
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    raw, cache = {}, {}
    for n, fn in idx.items():
        if fn not in cache:
            f = open(os.path.join(d, fn), "rb"); L = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(L)); cache[fn] = (np.memmap(os.path.join(d, fn), dtype=np.uint8, mode="r"), 8 + L, hdr)
        mm, base, hdr = cache[fn]; h = hdr[n]; a, b = h["data_offsets"]
        raw[n] = (h["dtype"], h["shape"], np.asarray(mm[base + a: base + b]))
    return raw

def dq(raw, name):
    """Dequantised float32 ground truth of a checkpoint weight."""
    dt, shape, buf = raw[name]
    if dt == "BF16": return C.bf16_from_bits(buf.view(np.uint16)).reshape(shape)
    if dt == "F32": return buf.view(np.float32).reshape(shape).copy()
    base = name[:-len(".weight")]
    sdt, sshape, sbuf = raw[base + ".scale"]
    s = C.e8m0_decode(sbuf).reshape(sshape)
    if dt == "F8_E4M3":
        v = C.e4m3_decode(buf).reshape(shape); R, K = shape
        bR, bK = R // sshape[0], K // sshape[1]
        return (v.reshape(sshape[0], bR, sshape[1], bK) * s[:, None, :, None]).reshape(R, K)
    if dt == "I8":
        R, K2 = shape; b = buf.reshape(R, K2)
        codes = np.empty((R, K2 * 2), np.uint8); codes[:, 0::2] = b & 15; codes[:, 1::2] = b >> 4
        mag = C.E2M1[codes & 7]; v = np.where(codes & 8, -mag, mag).astype(np.float32)
        return (v.reshape(R, K2 * 2 // 32, 32) * s[:, :, None]).reshape(R, K2 * 2)
    raise ValueError(dt)

def load_src(ckpt, pack_json):
    raw = read_safetensors(ckpt)
    keep = {int(l): ids for l, ids in json.load(open(pack_json))["prune"]["layers"]}
    W = {}
    for n in sorted(raw):
        if n.endswith(".scale"): continue
        m = None
        import re
        m = re.match(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.weight$", n)
        if m:
            L, E = int(m.group(1)), int(m.group(2))
            if L in keep:
                if E not in keep[L]: continue
                W[f"layers.{L}.ffn.experts.{keep[L].index(E)}.{m.group(3)}.weight"] = dq(raw, n); continue
        m = re.match(r"layers\.(\d+)\.ffn\.gate\.(weight|bias)$", n)
        if m and int(m.group(1)) in keep:
            a = dq(raw, n); W[n] = a[keep[int(m.group(1))]]; continue
        W[n] = dq(raw, n)
    return W

def load_dir(d):
    return {f[:-4]: np.load(os.path.join(d, f)).astype(np.float32) for f in os.listdir(d) if f.endswith(".npy")}

QUANT_SUF = (".attn.wq_a.weight", ".attn.wq_b.weight", ".attn.wkv.weight", ".attn.wo_b.weight", ".indexer.wq_b.weight",
             ".engram.wkv.weight", ".main_proj.weight")
def is_q(name):
    return name.endswith(QUANT_SUF) or ".shared_experts." in name or ".ffn.experts." in name

# ------------------------------------------------------------------------------------------ ops
def linear(x, W, name):
    w = W[name]
    if is_q(name):
        return rb(C.act_quant_pair(x) @ w.T)
    return rb(np.asarray(x, np.float32) @ w.T)

def rmsnorm(x, w, eps):
    x = np.asarray(x, np.float32)
    var = (x * x).mean(-1, keepdims=True)
    return rb(w * (x / np.sqrt(var + np.float32(eps))))

def rope_table(dim, seqlen, orig, base, factor, bfast, bslow):
    freqs = (1.0 / (np.float32(base) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))).astype(np.float32)
    if orig > 0:
        cd = lambda rot: dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(cd(bfast)), 0); high = min(math.ceil(cd(bslow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / np.float32(max(high - low, 1e-3)), 0, 1).astype(np.float32)
        smooth = 1 - ramp
        freqs = (freqs / np.float32(factor) * (1 - smooth) + freqs * smooth).astype(np.float32)
    ang = np.outer(np.arange(seqlen, dtype=np.float32), freqs).astype(np.float32)
    return (np.cos(ang) + 1j * np.sin(ang)).astype(np.complex64)

def apply_rope(x, fc, inverse=False):
    """x [..., s, (h,) d] adjacent pairs; fc [s, d/2] complex. x shape [s, d] or [s, h, d]."""
    x = np.asarray(x, np.float32)
    z = x.reshape(*x.shape[:-1], -1, 2); z = z[..., 0] + 1j * z[..., 1]
    f = np.conj(fc) if inverse else fc
    f = f.reshape(f.shape[0], *([1] * (z.ndim - 2)), f.shape[1])
    y = z * f
    out = np.stack([y.real, y.imag], -1).reshape(x.shape).astype(np.float32)
    return rb(out)

def window_topk(win, seqlen, start_pos):
    if start_pos == 0:
        end = np.arange(seqlen)[:, None]
        idx = np.clip(end - win + 1, 0, None) + np.arange(min(seqlen, win))
        return np.where(idx > end, -1, idx).astype(np.int32)
    oldest = start_pos % win + 1
    idx = np.concatenate([np.arange(oldest, win), np.arange(oldest)])
    return np.where(idx > start_pos, -1, idx).astype(np.int32)[None, :]

def sparse_attn(q, kv, sink, idxs, scale):
    """q [s,h,d], kv [n,d], idxs [s,topk] (-1 invalid). Kernel semantics incl. attn_sink; P cast to bf16 before PV."""
    s, h, d = q.shape; out = np.zeros_like(q)
    for t in range(s):
        ii = idxs[t]; ii = ii[ii >= 0]
        K = kv[ii]                                   # [n,d]
        sc = (q[t] @ K.T) * np.float32(scale)        # [h,n]
        m = sc.max(1, keepdims=True)
        p = np.exp(sc - m)
        den = p.sum(1) + np.exp(sink - m[:, 0])
        acc = rb(p) @ K
        out[t] = acc / den[:, None]
    return rb(out)

def hc_split_sinkhorn(mixes, scale, base, hc, iters, eps):
    n = mixes.shape[0]
    pre = 1 / (1 + np.exp(-(mixes[:, :hc] * scale[0] + base[:hc]))) + eps
    post = 2 / (1 + np.exp(-(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])))
    c = mixes[:, 2 * hc:].reshape(n, hc, hc) * scale[2] + base[2 * hc:].reshape(hc, hc)
    c = np.exp(c - c.max(-1, keepdims=True)); c = c / c.sum(-1, keepdims=True) + eps
    c = c / (c.sum(1, keepdims=True) + eps)
    for _ in range(iters - 1):
        c = c / (c.sum(2, keepdims=True) + eps)
        c = c / (c.sum(1, keepdims=True) + eps)
    return pre.astype(np.float32), post.astype(np.float32), c.astype(np.float32)

def is_prime(n):
    if n < 2: return False
    i = 2
    while i * i <= n:
        if n % i == 0: return False
        i += 1
    return True

class EngramHash:
    def __init__(self, a, token_map):
        self.a = a; ng, nh = a["engram_max_ngram_size"], a["engram_n_heads"]
        self.primes = a["engram_primes"]                          # [layer][ngram-1][head]
        flat = [[p for g in layer for p in g] for layer in self.primes]
        self.offsets = np.array([np.cumsum([0, *f[:-1]]) for f in flat], dtype=np.int64)
        V = a["engram_compressed_vocab_size"]; bound = max(1, (np.iinfo(np.int64).max // V) // 2)
        self.mult = np.stack([np.random.default_rng(10007 * l).integers(0, bound, size=(ng,), dtype=np.int64) * 2 + 1
                              for l in a["engram_layer_ids"]])
        self.tm = np.array(token_map, dtype=np.int64); self.pad = int(self.tm[a["engram_pad_id"]])
        self.ng = ng; self.cache = np.zeros(a["max_seq_len"], np.int64)
    def __call__(self, ids, start_pos):
        L = len(ids); self.cache[start_pos:start_pos + L] = self.tm[np.asarray(ids)]
        pos = np.arange(start_pos, start_pos + L); toks = []; blocked = np.zeros(L, bool)
        for sh in range(self.ng):
            src = self.cache[np.clip(pos - sh, 0, None)]
            blocked = blocked | (pos < sh)
            toks.append(np.where(blocked, self.pad, src))
        toks = np.stack(toks, -1)                                # [L, ng]
        prod = toks[:, None, :] * self.mult[None]                # [L, nl, ng]
        rolling = prod[..., 0]; out = []
        pr = np.array(self.primes, dtype=np.int64)               # [nl, ng-1, heads]
        for i in range(1, self.ng):
            rolling = np.bitwise_xor(rolling, prod[..., i])
            out.append(rolling[..., None] % pr[:, i - 1][None])
        return np.concatenate(out, -1) + self.offsets[None]      # [L, nl, cols]

# ------------------------------------------------------------------------------------------ model
class Model:
    def __init__(self, cfg, W, token_map):
        self.a, self.W = cfg, W
        a = cfg; self.eps = a["norm_eps"]; self.hc = a["hc_mult"]
        self.fc = {}
        for L in range(a["n_layers"] + a["n_mtp_layers"]):
            r = a["compress_ratios"][L]
            self.fc[L] = rope_table(a["rope_head_dim"], a["max_seq_len"], a["original_seq_len"] if r else 0,
                                    a["compress_rope_theta"] if r else a["rope_theta"], a["rope_factor"], a["beta_fast"], a["beta_slow"])
        self.engram_hash = EngramHash(a, token_map)
        self.st = self.new_state(); self.trace = None
        self.src = a["_n_kept"]
    def new_state(self):
        a = self.a; st = {"win": {}, "cmp": {}, "kvs": {}, "scs": {}, "ik": {}, "eh": None}
        for L in range(a["n_layers"] + a["n_mtp_layers"]):
            st["win"][L] = np.zeros((a["window_size"], a["head_dim"]), np.float32)
            r = a["compress_ratios"][L]
            if r and L in a["kv_source_layers"]:
                st["cmp"][L] = np.zeros((a["max_seq_len"] // r, a["head_dim"]), np.float32)
                st["kvs"][L] = np.zeros((r, a["head_dim"]), np.float32); st["scs"][L] = np.full((r, a["head_dim"]), -np.inf, np.float32)
                st["ik"][L] = np.zeros((a["max_seq_len"] // r, a["index_head_dim"]), np.float32)
        st["shared"] = {"topk": None}
        return st
    # state snapshot incl. engram cache
    def snapshot(self): return (copy.deepcopy(self.st), self.engram_hash.cache.copy())
    def restore(self, s): self.st = copy.deepcopy(s[0]); self.engram_hash.cache = s[1].copy()

    def N(self, x, name): return rmsnorm(x, self.W[name], self.eps)
    def T(self, key, val):
        if self.trace is not None: self.trace[key] = np.array(val)

    # ---- attention (backbone)
    def compressor(self, L, x, start_pos):
        a, W = self.a, self.W; p = f"layers.{L}.attn.compressor"; ratio = a["compress_ratios"][L]; st = self.st
        x = np.asarray(x, np.float32); seqlen = len(x)
        kv = x @ W[p + ".wkv.weight"].T; sc = x @ W[p + ".wgate.weight"].T       # fp32 path (weights fp32)
        if start_pos == 0:
            rem = seqlen % ratio; cut = seqlen - rem
            if rem:
                st["kvs"][L][:rem] = kv[cut:]; st["scs"][L][:rem] = sc[cut:]
            kvv = kv[:cut].reshape(-1, ratio, kv.shape[-1]); scv = sc[:cut].reshape(-1, ratio, sc.shape[-1])
            if cut == 0: return None
            e = np.exp(scv - scv.max(1, keepdims=True)); sm = e / e.sum(1, keepdims=True)
            lat = (kvv * sm).sum(1)
        else:
            slot = start_pos % ratio; st["kvs"][L][slot] = kv[0]; st["scs"][L][slot] = sc[0]
            if (start_pos + 1) % ratio: return None
            s_ = st["scs"][L]; e = np.exp(s_ - s_.max(0, keepdims=True)); sm = e / e.sum(0, keepdims=True)
            lat = (st["kvs"][L] * sm).sum(0, keepdims=True)
        return rmsnorm(rb(lat), W[p + ".norm.weight"], self.eps)

    def indexer(self, L, x, qr, latent, start_pos, offset):
        a, W, st = self.a, self.W, self.st; p = f"layers.{L}.attn.indexer"; ratio = a["compress_ratios"][L]
        rd, seqlen = a["rope_head_dim"], len(x); end_pos = start_pos + seqlen; fc = self.fc[L]
        IH, ID = a["index_n_heads"], a["index_head_dim"]
        if latent is not None:
            freqs = fc[:seqlen - seqlen % ratio:ratio] if start_pos == 0 else fc[start_pos + 1 - ratio][None]
            k = rmsnorm(rb(latent @ W[p + ".wk.weight"].T), W[p + ".k_norm.weight"], self.eps)
            k[..., -rd:] = apply_rope(k[..., -rd:], freqs)
            k = C.fp4_act_quant_inplace(k, 32, False, rb=BF)
            st["ik"][L][start_pos // ratio: start_pos // ratio + len(k)] = k
        q = linear(qr, W, p + ".wq_b.weight").reshape(seqlen, IH, ID)
        q[..., -rd:] = apply_rope(q[..., -rd:], fc[start_pos:end_pos])
        q = C.fp4_act_quant_inplace(q, 32, False, rb=BF)
        index_k = st["ik"][L][: end_pos // ratio]
        weights = rb(rb(x @ W[p + ".weights_proj.weight"].T) * np.float32(ID ** -0.5 * IH ** -0.5))
        score = rb(np.einsum("shd,td->sht", q, index_k))
        score = rb((np.maximum(score, 0) * weights[..., None]).sum(1))            # [s, t]
        if start_pos == 0:
            clens = (np.arange(1, seqlen + 1) // ratio)[:, None]
            score = np.where(np.arange(seqlen // ratio)[None] >= clens, -np.inf, score)
        else:
            clens = end_pos // ratio
        topk = min(a["index_topk"], end_pos // ratio)
        order = np.argsort(-score, axis=-1, kind="stable")[:, :topk]
        idxs = np.sort(order, axis=-1)
        return np.where(idxs < clens, idxs + offset, -1).astype(np.int32)

    def attention(self, L, x, start_pos):
        a, W, st = self.a, self.W, self.st; p = f"layers.{L}.attn"; rd = a["rope_head_dim"]; win = a["window_size"]
        NH, Hd, G, OR = a["n_heads"], a["head_dim"], a["o_groups"], a["o_lora_rank"]
        seqlen = len(x); fc = self.fc[L]; freqs = fc[start_pos:start_pos + seqlen]; ratio = a["compress_ratios"][L]
        qr = self.N(linear(x, W, p + ".wq_a.weight"), p + ".q_norm.weight")
        q = linear(qr, W, p + ".wq_b.weight").reshape(seqlen, NH, Hd)
        q[..., -rd:] = apply_rope(q[..., -rd:], freqs)
        kv = self.N(linear(x, W, p + ".wkv.weight"), p + ".kv_norm.weight")
        kv[..., -rd:] = apply_rope(kv[..., -rd:], freqs)
        kv = C.act_quant_inplace(kv, 32, rb=BF)
        ring = st["win"][L]
        if start_pos == 0:
            if seqlen <= win: ring[:seqlen] = kv
            else:
                cut = seqlen % win; ring[cut:win] = kv[-win:][:win - cut]; ring[:cut] = kv[-win:][win - cut:]
            window_kv = kv
        else:
            ring[start_pos % win] = kv[0]; window_kv = ring
        topk = window_topk(win, seqlen, start_pos)
        if topk.shape[0] == 1 and seqlen > 1: topk = np.repeat(topk, seqlen, 0)
        if ratio:
            offset = len(window_kv); end_pos = start_pos + seqlen; compress_len = end_pos // ratio; latent = None
            if L in a["kv_source_layers"]:
                latent = self.compressor(L, x, start_pos)
            if L in a["index_source_layers"]:
                cidx = np.zeros((seqlen, 0), np.int32) if compress_len == 0 else self.indexer(L, x, qr, latent, start_pos, offset)
                st["shared"]["topk"] = cidx
            else: cidx = st["shared"]["topk"]
            if latent is not None:
                self.T(f"cmp_latent_prerope_L{L}_p{start_pos}", latent)
                freqs2 = fc[:seqlen - seqlen % ratio:ratio] if start_pos == 0 else fc[start_pos + 1 - ratio][None]
                lat = latent.copy(); lat[..., -rd:] = apply_rope(lat[..., -rd:], freqs2)
                lat = C.fp4_act_quant_inplace(lat, 16, True, rb=BF)
                st["cmp"][L][start_pos // ratio: start_pos // ratio + len(lat)] = lat
                self.T(f"cmp_latent_final_L{L}_p{start_pos}", lat)
            ckv = st["cmp"][L][:compress_len]
            kv_all = np.concatenate([window_kv, ckv], 0); topk = np.concatenate([topk, cidx], -1)
            self.T(f"index_topk_L{L}_p{start_pos}", cidx)
        else: kv_all = window_kv
        o = sparse_attn(q, kv_all, W[p + ".attn_sink"], topk, Hd ** -0.5)
        o[..., -rd:] = apply_rope(o[..., -rd:], freqs, True)
        o = o.reshape(seqlen, G, -1)
        o = C.act_quant_inplace(o, 32, rb=BF)
        wo_a = W[p + ".wo_a.weight"].reshape(G, OR, -1)
        o = rb(np.einsum("sgd,grd->sgr", o, wo_a))
        return linear(o.reshape(seqlen, -1), W, p + ".wo_b.weight")

    def dspark_attention(self, L, x, start_pos, main_x):
        a, W, st = self.a, self.W, self.st; p = f"layers.{L}.attn" if L < a["n_layers"] else f"mtp.{L - a['n_layers']}.attn"
        rd, win, bs = a["rope_head_dim"], a["window_size"], a["dspark_block_size"]; NH, Hd, G, OR = a["n_heads"], a["head_dim"], a["o_groups"], a["o_lora_rank"]
        fc = self.fc[L]; seqlen = len(main_x)
        main_kv = self.N(linear(main_x, W, p + ".wkv.weight"), p + ".kv_norm.weight")
        main_kv[..., -rd:] = apply_rope(main_kv[..., -rd:], fc[start_pos:start_pos + seqlen])
        main_kv = C.act_quant_inplace(main_kv, 32, rb=BF); ring = st["win"][L]
        if start_pos == 0:
            if seqlen <= win: ring[:seqlen] = main_kv
            else:
                cut = seqlen % win; ring[cut:win] = main_kv[-win:][:win - cut]; ring[:cut] = main_kv[-win:][win - cut:]
            return x
        freqs = fc[start_pos + seqlen:start_pos + seqlen + bs]
        qr = self.N(linear(x, W, p + ".wq_a.weight"), p + ".q_norm.weight")
        q = linear(qr, W, p + ".wq_b.weight").reshape(bs, NH, Hd); q[..., -rd:] = apply_rope(q[..., -rd:], freqs)
        kv = self.N(linear(x, W, p + ".wkv.weight"), p + ".kv_norm.weight"); kv[..., -rd:] = apply_rope(kv[..., -rd:], freqs)
        kv = C.act_quant_inplace(kv, 32, rb=BF)
        topk = np.concatenate([np.arange(min(win, start_pos + 1)), win + np.arange(bs)]).astype(np.int32)
        topk = np.repeat(topk[None], bs, 0)
        ring[start_pos % win] = main_kv[0]
        kv_all = np.concatenate([ring, kv], 0)
        o = sparse_attn(q, kv_all, W[p + ".attn_sink"], topk, Hd ** -0.5)
        o[..., -rd:] = apply_rope(o[..., -rd:], freqs, True)
        o = C.act_quant_inplace(o.reshape(bs, G, -1), 32, rb=BF)
        o = rb(np.einsum("sgd,grd->sgr", o, W[p + ".wo_a.weight"].reshape(G, OR, -1)))
        return linear(o.reshape(bs, -1), W, p + ".wo_b.weight")

    # ---- MoE
    def moe(self, pfx, x, tag):
        a, W = self.a, self.W; n_exp = int(W[pfx + ".ffn.gate.weight"].shape[0]); topk = a["n_activated_experts"] if pfx.startswith("layers") else a["dspark_n_activated_experts"]
        sc = np.asarray(x, np.float32) @ W[pfx + ".ffn.gate.weight"].T
        sc = np.where(sc > 20, sc, np.log1p(np.exp(np.minimum(sc, 20)))); sc = np.sqrt(sc).astype(np.float32)
        order = np.argsort(-(sc + W[pfx + ".ffn.gate.bias"]), axis=-1, kind="stable")[:, :topk]
        wts = np.take_along_axis(sc, order, 1)
        if a["norm_topk_prob"] and topk > 1: wts = wts / (wts.sum(-1, keepdims=True) + np.float32(1e-20))
        wts = (wts * np.float32(a["route_scale"])).astype(np.float32)
        self.T(f"router_idx_{tag}", order); self.T(f"router_w_{tag}", wts)
        y = np.zeros_like(x, dtype=np.float32); lim = np.float32(a["swiglu_limit"])
        def expert(prefix, xx, wt=None):
            g = linear(xx, W, prefix + ".w1.weight"); u = linear(xx, W, prefix + ".w3.weight")
            u = np.clip(u, -lim, lim); g = np.minimum(g, lim)
            h = (g / (1 + np.exp(-g)) * u).astype(np.float32)
            if wt is not None: h = wt * h
            return linear(rb(h), W, prefix + ".w2.weight")
        for e in range(n_exp):
            tk, tp = np.where(order == e)
            if len(tk) == 0: continue
            y[tk] += expert(f"{pfx}.ffn.experts.{e}", x[tk], wts[tk, tp][:, None])
        y += expert(f"{pfx}.ffn.shared_experts", x)
        return rb(y)

    # ---- hyper-connection block
    def hc_mixes(self, x, p, kind):
        a, W = self.a, self.W; xf = x.reshape(len(x), -1).astype(np.float32)
        rs = 1 / np.sqrt((xf * xf).mean(-1, keepdims=True) + np.float32(self.eps))
        mixes = (xf @ W[f"{p}.hc_{kind}_fn"].T) * rs
        return hc_split_sinkhorn(mixes, W[f"{p}.hc_{kind}_scale"], W[f"{p}.hc_{kind}_base"], self.hc, a["hc_sinkhorn_iters"], a["hc_eps"])
    @staticmethod
    def hc_pre(x, pre): return rb((pre[..., None] * x).sum(1))
    @staticmethod
    def hc_post(x, res, post, comb): return rb(post[..., None] * x[:, None, :] + (comb[..., None] * res[:, :, None, :]).sum(1))

    def block(self, L, h, start_pos, pre_mix, main_x=None):
        a = self.a; mtp = L >= a["n_layers"]; p = f"mtp.{L - a['n_layers']}" if mtp else f"layers.{L}"
        res = h
        ap, apost, acomb = self.hc_mixes(h, p, "attn")
        x = self.N(self.hc_pre(h, pre_mix), p + ".attn_norm.weight")
        x = self.dspark_attention(L, x, start_pos, main_x) if mtp else self.attention(L, x, start_pos)
        self.T(f"attn_out_L{L}_p{start_pos}", x)
        h = self.hc_post(x, res, apost, acomb); res = h
        fp, fpost, fcomb = self.hc_mixes(h, p, "ffn")
        x = self.N(self.hc_pre(h, ap), p + ".ffn_norm.weight")
        x = self.moe(p, x, f"L{L}_p{start_pos}")
        self.T(f"ffn_out_L{L}_p{start_pos}", x)
        return self.hc_post(x, res, fpost, fcomb), fp

    def engram(self, L, h, hash_ids):
        a, W = self.a, self.W; p = f"layers.{L}.engram"; D, hc = a["dim"], self.hc
        # embed rows (fp8 table dequantised; bf16 cast)
        emb = rb(W[p + ".embed.weight"][hash_ids])                         # [s, cols, 32]
        kv = linear(emb.reshape(len(h), -1), W, p + ".wkv.weight")
        key, value = kv[:, :hc * D].reshape(-1, hc, D), kv[:, hc * D:]
        weight = W[p + ".q_weight"] * W[p + ".k_weight"]
        hf = h.astype(np.float32); eps = np.float32(a["norm_eps"])
        rstd = 1 / np.sqrt((hf * hf).mean(-1) + eps) / np.sqrt((key * key).mean(-1) + eps)
        dot = (hf * weight * key).sum(-1) * rstd * np.float32(D ** -0.5)
        gate = 1 / (1 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)))
        return rb(hf + gate[..., None] * value[:, None, :])

    # ---- transformer
    def forward(self, ids, start_pos, full_logits=False):
        a, W = self.a, self.W; ids = np.asarray(ids)
        eh = self.engram_hash(ids, start_pos)
        h = W["embed.weight"][ids]; h = np.repeat(h[:, None, :], self.hc, 1).astype(np.float32)
        main = []; pre = np.zeros((len(ids), self.hc), np.float32); pre[:, 0] = 1.0
        for L in range(a["n_layers"]):
            if L in a["engram_layer_ids"]:
                h = self.engram(L, h, eh[:, a["engram_layer_ids"].index(L), :]); self.T(f"engram_out_L{L}_p{start_pos}", h)
            if L in a["dspark_target_layer_ids"]: main.append(rb(h.mean(1)))
            h, pre = self.block(L, h, start_pos, pre)
        x = self.N(self.hc_pre(h, pre), "norm.weight")
        logits = x.astype(np.float32) @ W["head.weight"].T
        main_hidden = np.concatenate(main, -1) if main else None
        return (logits if full_logits else logits[-1]), main_hidden, eh

    def forward_spec(self, tok, main_hidden, start_pos):
        a, W = self.a, self.W; bs = a["dspark_block_size"]; p = "mtp.0"
        main_x = self.N(linear(main_hidden, W, p + ".main_proj.weight"), p + ".main_norm.weight")
        ids = np.full(bs, a["dspark_noise_token_id"]); ids[0] = tok
        h = np.repeat(W["embed.weight"][ids][:, None, :], self.hc, 1).astype(np.float32)
        pre = np.zeros((bs, self.hc), np.float32); pre[:, 0] = 1.0
        L = a["n_layers"]
        if start_pos == 0:
            self.dspark_attention(L, h, 0, main_x); return None
        h, pre = self.block(L, h, start_pos, pre, main_x)
        x = self.hc_pre(h, pre)
        logits = self.N(x, p + ".norm.weight").astype(np.float32) @ W["head.weight"].T
        out = [int(tok)]; mk = []
        for i in range(bs):
            emb = W[p + ".markov_head.embed.weight"][out[i]]
            logits[i] += emb.astype(np.float32) @ W[p + ".markov_head.head.weight"].T
            mk.append(emb); out.append(int(np.argmax(logits[i])))
        conf = np.concatenate([x.astype(np.float32), np.stack(mk)], -1) @ W[p + ".confidence_head.proj.weight"].T
        return np.array(out), logits, conf[:, 0]

# ------------------------------------------------------------------------------------------ driver
def build(weights, fp32):
    global BF
    BF = not fp32
    ck = os.path.join(HERE, "tiny-ds41-1214-full"); pj = os.path.join(HERE, "tiny-ds41-1214-full.vjpack", "pack.json")
    cfg = json.load(open(os.path.join(ck, "inference_config.json")))
    cfg["engram_primes"] = [json.load(open(os.path.join(ck, "config.json")))["tiny_model_args"]["engram_primes"]]
    W = load_src(ck, pj) if weights == "src" else load_dir(weights)
    cfg["_n_kept"] = 10
    return Model(cfg, W, json.load(open(os.path.join(ck, "engram_token_map.json"))))

def argmax(x): return int(np.argmax(x))

def scenario(m, out, tag):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20241214)
    A = [int(t) for t in rng.integers(3, 500, size=16)]; B = A + [int(t) for t in rng.integers(3, 500, size=3)]
    tr = {"promptA": A, "promptB": B, "bf16": BF}
    # ---- prompt A: prefill, 12 greedy decode steps with a draft after each step
    m.st = m.new_state(); m.engram_hash.cache[:] = 0; m.trace = {}
    lg_full, mh, eh = m.forward(A, 0, full_logits=True)
    np.save(f"{out}/prefill_A_logits_full.npy", lg_full.astype(np.float32)); np.save(f"{out}/prefill_A_main_hidden.npy", mh)
    inter = dict(m.trace); m.trace = None
    json.dump({"layer1_hash_ids": eh[:, 0, :].tolist()}, open(f"{out}/engram_hash_ids.json", "w"))
    lg = lg_full[-1]; t = argmax(lg); tr["prefill_A_argmax"] = t
    m.forward_spec(t, mh, 0)
    stream = [t]; steps = []; pos = 16; snaps = {}
    for j in range(12):
        lgj, mhj, _ = m.forward([stream[-1]], pos)
        tn = argmax(lgj); rec = {"pos": pos, "input": stream[-1], "next": tn}
        np.save(f"{out}/decode_{j}_logits.npy", lgj.astype(np.float32)); np.save(f"{out}/decode_{j}_main_hidden.npy", mhj)
        d = m.forward_spec(tn, mhj, pos)
        rec["draft_ids"] = d[0].tolist(); rec["draft_confidence"] = d[2].tolist()
        np.save(f"{out}/draft_{j}_logits.npy", d[1].astype(np.float32))
        # speculative verification emulated with sequential M=1 steps from a snapshot
        snap = m.snapshot(); vin = d[0].tolist()                   # [t_next, d1..d5] at positions pos+1..pos+6
        vl, vp = [], []
        for k, tk in enumerate(vin):
            l, _, _ = m.forward([tk], pos + 1 + k); vl.append(l.astype(np.float32)); vp.append(argmax(l))
        acc = 0
        while acc < 5 and vin[acc + 1] == vp[acc]: acc += 1
        rec.update(verify_inputs=vin, verify_preds=vp, accepted_drafts=acc, spec_output=vp[:acc + 1])
        np.save(f"{out}/verify_{j}_logits.npy", np.stack(vl))
        m.restore(snap)
        steps.append(rec); stream.append(tn); pos += 1
    tr["steps"] = steps; tr["greedy_stream"] = stream            # stream[0]=t1 (pos 16), stream[k]=pos 16+k
    # spec-vs-plain check inside the reference: per step, the accepted spec output must equal the plain greedy continuation
    ok = True
    for j, r in enumerate(steps):
        exp = stream[j + 2: j + 2 + len(r["spec_output"])]
        ok &= (r["spec_output"][:len(exp)] == exp)
    tr["spec_equals_plain_greedy_where_comparable"] = bool(ok)
    # ---- oracle / corrupted verify rounds (the random drafter never matches, so force acceptance cases):
    # inputs [t_next, g1..g5] = the true greedy continuation -> all 5 accepted; corrupting input[3] -> 2 accepted.
    tr["oracle_verify"] = []
    for j in (0, 3):
        for corrupt in (False, True):
            m.st = m.new_state(); m.engram_hash.cache[:] = 0
            _, mh2, _ = m.forward(A, 0); m.forward_spec(stream[0], mh2, 0)
            for q in range(j + 1):
                l, mq, _ = m.forward([stream[q]], 16 + q); m.forward_spec(stream[q + 1], mq, 16 + q)
            vin = stream[j + 1: j + 7]
            if corrupt: vin = list(vin); vin[3] = (vin[3] + 7) % 500 + 3
            vl, vp = [], []
            for k, tk in enumerate(vin):
                l, _, _ = m.forward([tk], 17 + j + k); vl.append(l.astype(np.float32)); vp.append(argmax(l))
            acc = 0
            while acc < 5 and vin[acc + 1] == vp[acc]: acc += 1
            name = f"oracle_verify_{j}{'_corrupt' if corrupt else ''}"
            np.save(f"{out}/{name}_logits.npy", np.stack(vl))
            tr["oracle_verify"].append({"name": name, "after_decode_step": j, "start_pos_of_first_input": 17 + j,
                                        "inputs": [int(v) for v in vin], "preds": vp, "accepted_drafts": acc,
                                        "plain_greedy_continuation": stream[j + 2: j + 8]})
    # ---- prompt B
    m.st = m.new_state(); m.engram_hash.cache[:] = 0
    lgB, mhB, ehB = m.forward(B, 0, full_logits=True)
    np.save(f"{out}/prefill_B_logits_full.npy", lgB.astype(np.float32)); tr["prefill_B_argmax"] = argmax(lgB[-1])
    np.savez(f"{out}/block_intermediates_{tag}.npz", **inter)
    json.dump(tr, open(f"{out}/ref_trace_{tag}.json", "w"), indent=1)
    return tr

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", default="src"); ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "ref")); args = ap.parse_args()
    m = build(args.weights, args.fp32)
    tag = "fp32" if args.fp32 else "bf16"
    out = os.path.join(args.out, tag if args.weights == "src" else tag + "_dirweights")
    tr = scenario(m, out, tag)
    print(tag, "stream", tr["greedy_stream"], "B argmax", tr["prefill_B_argmax"], "spec==plain", tr["spec_equals_plain_greedy_where_comparable"])
    print("accepted per step", [r["accepted_drafts"] for r in tr["steps"]])
