#!/usr/bin/env python3
"""CPU reference for the Mistral 5 Nano (NemoChonk 95B) hybrid: GDP / sparse-MQA mixers, clamped squared-ReLU dense
FFN and shortcut latent MoE, 3-stream wide residual. numpy only, reads the official safetensors.

Semantics follow the vLLM fork mistral/Mistral5-NemoChonk-Preview (mistral_large5/) and llama.cpp PR 35028.
Input is the official safetensors (BF16) or the published Q8_0+MXFP4 GGUF (m5n_gguf); weights go to f32 and FP8 activation quantisation of the reference server is not modelled, so compare
a quantised engine by cosine / argmax, not bit equality.

  m5n_oracle.py run  --ckpt DIR --prompt "..." -n 8 --dump OUT     greedy raw decode, per-layer taps for every position
  m5n_oracle.py cmp  --ref OUT --got DIR2                          layer-wise parity of two dumps
  m5n_oracle.py desc --ckpt DIR                                    print the 40-block plan
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

F32 = np.float32
TINY = F32(1e-36)  # below this 127 / amax overflows; such a block is zero after quantisation


# ---------------------------------------------------------------- checkpoint

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(F32)


class Checkpoint:
    def __init__(self, path, params=None):
        self.path = path
        self.index = {}
        for name in sorted(os.listdir(path)):
            if not name.endswith(".safetensors"):
                continue
            fp = os.path.join(path, name)
            if os.path.exists(fp + ".aria2"):
                raise SystemExit(f"{fp}: download incomplete (.aria2 control file present)")
            with open(fp, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            hdr.pop("__metadata__", None)
            for k, v in hdr.items():
                self.index[k] = (fp, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0],
                                 v["dtype"], tuple(v["shape"]))
        if not self.index:
            raise SystemExit(f"no safetensors in {path}")
        pp = params or os.path.join(path, "params.json")
        if not os.path.exists(pp):
            pp = os.environ.get("VJ_NANO_PARAMS", "params.json")
        with open(pp) as f:
            self.params = json.load(f)

    def __contains__(self, k):
        return k in self.index

    def raw(self, key):
        fp, off, size, dtype, shape = self.index[key]
        dt = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8}[dtype]
        a = np.fromfile(fp, dtype=dt, count=size // np.dtype(dt).itemsize, offset=off)
        if a.nbytes != size:
            raise SystemExit(f"{key}: short read")
        return a.reshape(shape), dtype

    def f32(self, key):
        a, dtype = self.raw(key)
        if dtype == "BF16":
            return bf16_to_f32(a)
        if dtype == "F32":
            return a
        raise SystemExit(f"{key}: unexpected dtype {dtype}")

    def expert(self, prefix, e, which):
        key = f"{prefix}experts.{e}.{which}.weight"
        return decode_mxfp4(self.raw(key)[0], self.raw(key + "_scale")[0])

    def rows(self, key, ids):
        """Selected rows of a 2-D BF16 tensor without reading the whole tensor."""
        fp, off, _, dtype, shape = self.index[key]
        assert dtype == "BF16" and len(shape) == 2
        out = np.empty((len(ids), shape[1]), F32)
        with open(fp, "rb") as f:
            for i, r in enumerate(ids):
                out[i] = bf16_to_f32(np.frombuffer(os.pread(f.fileno(), shape[1] * 2, off + r * shape[1] * 2), np.uint16))
        return out


# E2M1: sign bit 3, magnitude table; scale is UE8M0 (2^(byte-127)); first element in the LOW nibble.
_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], F32)
_FP4_PAIR = np.stack([_E2M1[np.arange(256) & 15], _E2M1[np.arange(256) >> 4]], axis=1)


def decode_mxfp4(codes, scales):
    """codes U8 [rows, cols/2], scales U8 [rows, cols/32] -> f32 [rows, cols]."""
    if (scales == 255).any():
        raise SystemExit("UE8M0 scale 0xFF")
    v = _FP4_PAIR[codes].reshape(codes.shape[0], -1, 32)
    s = np.ldexp(F32(1), scales.astype(np.int32) - 127).astype(F32)
    s[scales == 0] = 0
    return (v * s[:, :, None]).reshape(codes.shape[0], -1)


# ---------------------------------------------------------------- model description

def describe(params):
    """40 blocks: one mixer sublayer each, optionally followed by a dense ('-') or MoE ('E') sublayer.
    Checkpoint naming: dense FFN tensors sit at the '-' sublayer index, MoE tensors at the MIXER's index."""
    pat = params["hybrid_layer_pattern"]
    sharing = params["dsa"]["sharing"].split(",") if params["dsa"].get("sharing") else None
    blocks = []
    for i, c in enumerate(pat):
        if c in "M*":
            blocks.append(dict(mixer="gdp" if c == "M" else "mqa", mixer_idx=i, ffn="none", ffn_idx=None,
                               indexer=c == "*" and (sharing is None or sharing[i] == "full")))
        elif c == "E":
            blocks[-1].update(ffn="moe", ffn_idx=blocks[-1]["mixer_idx"])
        elif c == "-":
            blocks[-1].update(ffn="dense", ffn_idx=i)
        else:
            raise SystemExit(f"bad pattern symbol {c!r}")
    return blocks


# ---------------------------------------------------------------- math

def sigmoid(x):
    return F32(1) / (F32(1) + np.exp(-x))


def rms(x, w, eps):
    return x * (F32(1) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + F32(eps))) * w


def layernorm(x, w, b, eps):
    m = x.mean(axis=-1, keepdims=True)
    v = np.mean((x - m) ** 2, axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + F32(eps)) * w + b


def l2n(x, eps=1e-6):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + F32(eps))


def act(x, clamp):
    y = np.maximum(F32(clamp) * np.tanh(x / F32(clamp)), 0)
    return y * y


def gdp_recurrence(state, q, k, v, g, beta):
    """state [H, Dv, Dk] is updated in place. q [T,H,Dk]; k [T,H,R,Dk]; v [T,H,R,Dv]; g [T,H] log decay;
    beta [T,H,R]. Per token: decay once, R delta-rule updates S += beta (v - S k) k^T, then read S q."""
    T, H, R, _ = k.shape
    out = np.empty((T, H, state.shape[1]), F32)
    for t in range(T):
        state *= np.exp(g[t])[:, None, None]
        for r in range(R):
            kr = k[t, :, r]
            err = v[t, :, r] - np.einsum("hvk,hk->hv", state, kr)
            state += (beta[t, :, r, None] * err)[:, :, None] * kr[:, None, :]
        out[t] = np.einsum("hvk,hk->hv", state, q[t])
    return out


def q8_gemv(x):
    """Activation quantization of vj_gemv_q8_fused: per 32, scale amax/127 (stored as fp16), round half away."""
    v = np.asarray(x, F32).reshape(-1, 32)
    d = np.abs(v).max(1, keepdims=True) / F32(127)
    t = v * np.where(d > TINY, F32(1) / np.where(d > TINY, d, 1), 0)
    q = np.sign(t) * np.floor(np.abs(t) + F32(0.5))
    return (q * d.astype(np.float16).astype(F32)).astype(F32).reshape(np.shape(x))


def q8_sym(x, block):
    """Symmetric int8 per `block` values with fp32 scale amax/127 (sparse-attention Q, K, V and indexer rows)."""
    v = np.asarray(x, F32).reshape(-1, block)
    a = np.abs(v).max(1, keepdims=True)
    q = np.rint(v * np.where(a > TINY, F32(127) / np.where(a > TINY, a, 1), 0))
    return (q * (a * F32(1.0 / 127.0))).astype(F32).reshape(np.shape(x))


def q8_expert(x):
    """Activation quantization of the MXFP4 expert kernels: per 32, fp32 scale amax/127, round half even."""
    v = np.asarray(x, F32).reshape(-1, 32)
    a = np.abs(v).max(1, keepdims=True)
    q = np.rint(v * np.where(a > TINY, F32(127) / np.where(a > TINY, a, 1), 0))
    return (q * (a * F32(1.0 / 127.0))).astype(F32).reshape(np.shape(x))


class Model:
    int8_act = False  # emulate the engine's int8 activations (tight parity); default: fp32 reference

    def __init__(self, ckpt, cache_gb=30.0, taps=True):
        self.c = ckpt
        p = self.p = ckpt.params
        self.blocks = describe(p)
        self.dim = p["dim"]
        self.eps = p["norm_eps"]
        self.g = p["gdp"]
        self.moe = p["moe"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        self.streams = p["residual"]["wide_residual"]["num_residuals"]
        self.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        self.cache = {}
        self.cache_left = int(cache_gb * 1e9)
        self.want_taps = taps
        self.reset()

    def reset(self):
        self.pos = 0
        self.state = [dict() for _ in range(len(self.blocks) + 1)]

    # weights ------------------------------------------------------------
    def _cached(self, key, fn):
        a = self.cache.get(key)
        if a is None:
            a = fn()
            if a.nbytes <= self.cache_left:
                self.cache[key] = a
                self.cache_left -= a.nbytes
        return a

    def w(self, key):
        return self._cached(key, lambda: self.c.f32(key))

    def expert(self, prefix, e, which):
        return self._cached(f"{prefix}experts.{e}.{which}", lambda: self.c.expert(prefix, e, which))

    def lin(self, key, x):
        if self.int8_act and (key.endswith("wo_gate") or not key.endswith(("w_decay", "w_beta", "gate", "weights_proj"))):
            x = q8_gemv(x)
        return x @ self.w(key + ".weight").T

    # mixers -------------------------------------------------------------
    def gdp(self, pre, x, st, tap):
        g = self.g
        H, R, Dk, Dv = g["n_qk_heads"], g["num_householder"], g["qk_head_dim"], g["v_head_dim"]
        K = g["conv_kernel_size"]
        a = pre + "attention."
        T = x.shape[0]
        qkv = np.concatenate([self.lin(a + "wq", x), self.lin(a + "wk", x), self.lin(a + "wv", x)], axis=1)
        conv_w = np.concatenate([self.w(a + f"{n}_conv1d.weight") for n in "qkv"], axis=0)   # [C, K]
        hist = st.get("conv")
        if hist is None:
            hist = np.zeros((K - 1, qkv.shape[1]), F32)
        full = np.concatenate([hist, qkv], axis=0)
        st["conv"] = full[-(K - 1):].copy()
        conv = sum(full[j:j + T] * conv_w[:, j] for j in range(K))
        conv = conv * sigmoid(conv)
        q = l2n(conv[:, :H * Dk].reshape(T, H, Dk)) * F32(Dk ** -0.5)
        k = l2n(conv[:, H * Dk:H * Dk * (1 + R)].reshape(T, H, R, Dk))          # head-major [h][r][d]
        v = conv[:, H * Dk * (1 + R):].reshape(T, H, R, Dv)
        decay = self.lin(a + "w_decay", x) + self.w(a + "decay.dt_bias")
        lg = -np.exp(self.w(a + "decay.A_log")) * np.logaddexp(F32(0), decay)
        beta = sigmoid(self.lin(a + "w_beta", x)).reshape(T, H, R)
        if "S" not in st:
            st["S"] = np.zeros((H, Dv, Dk), F32)
        y = gdp_recurrence(st["S"], q, k, v, lg, beta).reshape(T, H * Dv)
        tap("gdp_conv", conv)
        tap("gdp_state_out", y)
        gate = self.lin(a + "wo_gate", x)
        y = y * (gate * sigmoid(gate))
        y = y.reshape(T, H, Dv)
        y = y * (F32(1) / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + F32(self.eps)))
        y = y.reshape(T, H * Dv) * self.w(a + "o_norm.weight")
        return self.lin(a + "wo", y)

    def mqa(self, pre, x, st, dsa, indexer_prefix, tap):
        a = pre + "attention."
        T = x.shape[0]
        d = self.p["head_dim"]
        nh = self.p["n_heads"]
        q = self.lin(a + "wq", x).reshape(T, nh, d)
        if self.int8_act:
            q = q8_sym(q, 128)
        for name in ("k", "v"):
            new = self.lin(a + "w" + name, x)
            if self.int8_act:
                new = q8_sym(new, 128)
            st[name] = new if name not in st else np.concatenate([st[name], new], axis=0)
        K, V = st["k"], st["v"]
        # Indexer keys are maintained even for short contexts, where selection keeps every causal position.
        ix = indexer_prefix + "indexer."
        ik = layernorm(self.lin(ix + "wk", x), self.w(ix + "k_norm.weight"), self.w(ix + "k_norm.bias"),
                       dsa["norm_eps"])
        if self.int8_act:
            ik = q8_sym(ik, 128)
        st["ik"] = ik if "ik" not in st else np.concatenate([st["ik"], ik], axis=0)
        n, start = K.shape[0], K.shape[0] - T
        topk = dsa["topk"]
        if n > topk:
            h, hd = dsa["n_heads"], dsa["head_dim"]
            qn = layernorm(x, self.w(ix + "q_input_norm.weight"), self.w(ix + "q_input_norm.bias"), dsa["norm_eps"])
            iq = self.lin(ix + "wq_b", qn).reshape(T, h, hd)
            if self.int8_act:
                iq = q8_sym(iq, 128)
            iw = self.lin(ix + "weights_proj", x) * F32((h * hd) ** -0.5)
        out = np.empty((T, nh, d), F32)
        for t in range(T):
            end = start + t + 1
            if end > topk:
                score = np.maximum(iq[t] @ st["ik"][:end].T, 0).T @ iw[t]
                sel = np.sort(np.argpartition(-score, topk - 1)[:topk])
                kk, vv = K[sel], V[sel]
            else:
                kk, vv = K[:end], V[:end]
            s = (q[t] @ kk.T) * F32(d ** -0.5)
            s -= s.max(axis=1, keepdims=True)
            s = np.exp(s)
            s /= s.sum(axis=1, keepdims=True)
            out[t] = s @ vv
        return self.lin(a + "wo", out.reshape(T, nh * d))

    # feed forward -------------------------------------------------------
    def dense(self, pre, x):
        return self.lin(pre + "ffn.ffn.w2", act(self.lin(pre + "ffn.ffn.w1", x), self.clamp))

    def route(self, pre, short):
        m = self.moe
        logits = short @ self.w(pre + "gate.weight").T
        s = sigmoid(logits)
        bias = self.w(pre + "router_biases")
        key = s + bias if m["router_bias_space"] == "score" else logits + bias
        ids = np.argsort(-key, axis=1, kind="stable")[:, :m["num_experts_per_tok"]]
        wt = np.take_along_axis(s, ids, axis=1)
        wt = wt / wt.sum(axis=1, keepdims=True) * F32(m["routed_scale"])
        return ids, wt

    def moe_ffn(self, pre, x, short, tap):
        ids, wt = self.route(pre, short)
        z = self.lin(pre + "routed_expert_down_proj", short)
        acc = np.zeros_like(z)
        for e in np.unique(ids):
            rows, cols = np.nonzero(ids == e)
            w1, w2 = self.expert(pre, int(e), "w1"), self.expert(pre, int(e), "w2")
            h = act((q8_expert(z[rows]) if self.int8_act else z[rows]) @ w1.T, self.clamp)
            acc[rows] += wt[rows, cols][:, None] * ((q8_expert(h) if self.int8_act else h) @ w2.T)
        tap("router_ids", ids.astype(F32))
        tap("moe_latent_in", z)
        tap("moe_latent_sum", acc)
        acc = rms(acc, self.w(pre + "routed_expert_norm.weight"), self.eps)
        shared = self.lin(pre + "shared_experts.w2", act(self.lin(pre + "shared_experts.w1", x), self.clamp))
        return shared + self.lin(pre + "routed_expert_up_proj", acc)

    # trunk --------------------------------------------------------------
    def forward(self, tokens):
        """Advance by len(tokens). Returns (normed hidden [T,dim], taps)."""
        taps = {}
        T = len(tokens)
        x = self.c.rows("tok_embeddings.weight", tokens)
        S = [x.copy() for _ in range(self.streams)]
        taps["embed"] = x

        def read(prefix):
            w = sigmoid(self.w(prefix + "read_logit"))
            return sum(w[i] * S[i] for i in range(self.streams))

        def write(prefix, u):
            wr = F32(2) * sigmoid(self.w(prefix + "writer.write_logit"))
            ret = F32(1) - F32(self.max_forget) * sigmoid(-self.w(prefix + "writer.discount.retention_logit"))
            for i in range(self.streams):
                S[i] = S[i] * ret[i] + wr[i] * u

        dsa_src = None
        for bi, b in enumerate(self.blocks):
            pre = f"layers.{b['mixer_idx']}."

            def tap(name, a, bi=bi):
                if self.want_taps:
                    taps[f"b{bi:02d}.{name}"] = np.array(a, F32)

            h = rms(read(pre + "attention_connection.reader."), self.w(pre + "attention_norm.weight"), self.eps)
            short = None
            if b["ffn"] == "moe":                       # shortcut read happens BEFORE the mixer write
                short = rms(read(pre + "shortcut_moe_reader."), self.w(pre + "shortcut_moe_pre_norm.weight"), self.eps)
            tap("mixer_in", h)
            if b["mixer"] == "gdp":
                u = self.gdp(pre, h, self.state[bi], tap)
            else:
                if b["indexer"]:
                    dsa_src = pre + "attention."
                u = self.mqa(pre, h, self.state[bi], self.p["dsa"], dsa_src or pre + "attention.", tap)
            tap("mixer_out", u)
            write(pre + "attention_connection.", u)
            if b["ffn"] != "none":
                fp = f"layers.{b['ffn_idx']}."
                h = rms(read(fp + "ffn_connection.reader."), self.w(fp + "ffn_norm.weight"), self.eps)
                tap("ffn_in", h)
                u = self.moe_ffn(fp, h, short, tap) if b["ffn"] == "moe" else self.dense(fp, h)
                tap("ffn_out", u)
                write(fp + "ffn_connection.", u)
            tap("streams", np.concatenate(S, axis=1))
        h = rms(read("wide_residual_readout."), self.w("norm.weight"), self.eps)
        taps["final"] = h
        self.pos += T
        return h, taps

    def logits(self, h):
        return h @ self.w("output.weight").T

    # built-in draft head (one block, applied recursively for depth 3) -----
    def mtp_step(self, token, h_prev, st):
        """One draft step from the newest token and the trunk (or previous draft) normed hidden [dim].
        `st` is the draft block's own sparse-attention cache and must cover every committed position.
        Returns (h_next [dim], logits). Wiring per llama.cpp PR 35028 build_mtp."""
        e = rms(self.c.rows("tok_embeddings.weight", [token]), self.w("mtp_norm_e.weight"), self.eps)
        h = rms(h_prev[None, :], self.w("mtp_norm_h.weight"), self.eps)
        x = np.concatenate([e, h], axis=1) @ self.w("mtp_linear.weight").T
        pre = "mtp_layers.0."
        cur = rms(x, self.w(pre + "attention_norm.weight"), self.eps)
        r = x + self.mqa(pre, cur, st, self.p["mtp"]["dsa"], pre + "attention.", lambda *a: None)
        cur = rms(r, self.w(pre + "ffn_norm.weight"), self.eps)
        short = rms(x, self.w(pre + "shortcut_moe_pre_norm.weight"), self.eps)
        r = r + self.moe_ffn(pre, cur, short, lambda *a: None)
        out = rms(r, self.w("mtp_norm.weight"), self.eps)
        return out[0], self.logits(out)[0]


# ---------------------------------------------------------------- CLI

def save_taps(out, steps):
    """One .npy per tap, rows = positions in order (prompt then generated)."""
    os.makedirs(out, exist_ok=True)
    names = steps[0].keys()
    for n in names:
        np.save(os.path.join(out, n + ".npy"), np.concatenate([s[n] for s in steps], axis=0))


def open_checkpoint(path, params=None):
    if path.endswith(".g" "guf"):
        from m5n_gguf import GgufCheckpoint
        ck = GgufCheckpoint(path, params)
        ck.check()
        return ck
    return Checkpoint(path, params)


def cmd_run(args):
    ck = open_checkpoint(args.ckpt, args.params)
    m = Model(ck, cache_gb=args.cache_gb, taps=bool(args.dump))
    m.int8_act = args.int8_act
    if args.dsa_topk:
        m.p["dsa"] = dict(m.p["dsa"], topk=args.dsa_topk)
    if args.layers:
        m.blocks = m.blocks[:args.layers]
    if args.tokens:
        ids = [int(t) for t in args.tokens.split(",")]
        tok = None
    else:
        from m5n_tok import Tekken
        tok = Tekken(args.tekken)
        ids = tok.encode_chat(args.prompt) if not args.raw else [tok.bos] + tok.encode(args.prompt)
    print("prompt_tokens", json.dumps(ids), flush=True)
    steps, gen, top = [], [], []
    feed = ids
    t0 = time.time()
    for i in range(args.n):
        h, taps = m.forward(feed)
        lg = m.logits(h[-1:])[0]
        order = np.argsort(-lg)[:8]
        nxt = int(order[0])
        top.append([[int(j), float(lg[j])] for j in order])
        gen.append(nxt)
        if args.dump:
            steps.append(taps)
        print(f"step {i} token {nxt} margin {lg[order[0]] - lg[order[1]]:.3f} t={time.time() - t0:.1f}s"
              + (f" text={tok.decode([nxt])!r}" if tok else ""), flush=True)
        feed = [nxt]
    print("generated", json.dumps(gen))
    if args.dump:
        save_taps(args.dump, steps)
        with open(os.path.join(args.dump, "run.json"), "w") as f:
            json.dump(dict(ckpt=args.ckpt, prompt_tokens=ids, generated=gen, top8=top), f)


def cmd_cmp(args):
    """Per tap: min cosine over positions and max relative L2. Exit 1 at the first tap below threshold."""
    order = ["embed"]
    taps = ["mixer_in", "gdp_conv", "gdp_state_out", "mixer_out", "ffn_in", "router_ids", "moe_latent_in",
            "moe_latent_sum", "ffn_out", "streams"]
    order += [f"b{b:02d}.{t}" for b in range(64) for t in taps] + ["final"]
    bad, seen = None, 0
    for name in order:
        a, b = os.path.join(args.ref, name + ".npy"), os.path.join(args.got, name + ".npy")
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        x, y = np.load(a).astype(np.float64), np.load(b).astype(np.float64)
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        if x.shape != y.shape:
            print(f"{name}: shape {x.shape} vs {y.shape}")
            sys.exit(1)
        seen += 1
        if name.endswith("router_ids"):
            score = min(len(set(r) & set(s)) / len(r) for r, s in zip(x, y))
            line, ok = f"{name:24s} min_overlap {score:.2f}", score >= args.min_overlap
        else:
            den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
            cos = float(np.min((x * y).sum(1) / np.maximum(den, 1e-30)))
            rel = float(np.max(np.linalg.norm(x - y, axis=1) / np.maximum(np.linalg.norm(x, axis=1), 1e-30)))
            line, ok = f"{name:24s} min_cos {cos:.6f} max_rel {rel:.2e}", cos >= args.min_cos
        if args.verbose or (not ok and bad is None):
            print(line + ("" if ok else "   <-- FAIL"))
        if not ok and bad is None:
            bad = name
    if not seen:
        print("no common taps")
        sys.exit(1)
    print(f"{seen} taps compared; first failure: {bad or 'none'}")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ckpt", required=True, help="official safetensors dir or the Q8_0-MXFP4 .GGUF")
    r.add_argument("--params")
    r.add_argument("--tekken", default=os.environ.get("VJ_NANO_TOKENIZER", "tekken.json"))
    r.add_argument("--prompt", default="The capital of France is")
    r.add_argument("--raw", action="store_true", help="BOS + text instead of the chat template")
    r.add_argument("--tokens", help="comma-separated ids instead of a prompt")
    r.add_argument("-n", type=int, default=8)
    r.add_argument("--dump")
    r.add_argument("--int8-act", action="store_true", help="emulate engine activation quantization")
    r.add_argument("--dsa-topk", type=int, default=0, help="test override of the sparse-attention top-k")
    r.add_argument("--layers", type=int, default=0, help="run only the first N blocks, then the final read")
    r.add_argument("--cache-gb", type=float, default=24.0)
    c = sub.add_parser("cmp")
    c.add_argument("--ref", required=True)
    c.add_argument("--got", required=True)
    c.add_argument("--min-cos", type=float, default=0.99)
    c.add_argument("--min-overlap", type=float, default=0.9)
    c.add_argument("-v", "--verbose", action="store_true")
    d = sub.add_parser("desc")
    d.add_argument("--params", default=os.environ.get("VJ_NANO_PARAMS", "params.json"))
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "cmp":
        cmd_cmp(args)
    else:
        with open(args.params) as f:
            for i, b in enumerate(describe(json.load(f))):
                print(i, json.dumps(b))


if __name__ == "__main__":
    main()
