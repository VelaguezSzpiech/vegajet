#!/usr/bin/env python3
"""Stdlib+numpy GGUF reader for the published NemoChonk Q8_0 + native-MXFP4 file, and the adapter that presents it
under the official safetensors names so that m5n_oracle reads either source. numpy only."""
import json
import os
import struct
import sys

import numpy as np

F32 = np.float32
# ggml_type id -> (name, block elements, block bytes); MXFP4 id is read from the file, never assumed.
_TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 30: ("BF16", 1, 2)}
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class GGUF:
    def __init__(self, path, mxfp4_type=None):
        self.path = path
        self.meta = {}
        self.tensors = {}
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF", "not GGUF"
            _, n_t, n_kv = struct.unpack("<IQQ", f.read(20))

            def u(fmt):
                return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

            def s():
                return f.read(u("Q")).decode("utf-8", "replace")

            def val(t):
                if t == 8:
                    return s()
                if t == 9:
                    et, n = u("I"), u("Q")
                    if et in _SCALAR:
                        fmt = _SCALAR[et]
                        return list(struct.unpack(f"<{n}{fmt}", f.read(n * struct.calcsize(fmt))))
                    return [val(et) for _ in range(n)]
                return u(_SCALAR[t])

            for _ in range(n_kv):
                k = s()
                self.meta[k] = val(u("I"))
            raw = []
            for _ in range(n_t):
                name = s()
                nd = u("I")
                ne = [u("Q") for _ in range(nd)]
                raw.append((name, ne, u("I"), u("Q")))
            align = self.meta.get("general.alignment", 32)
            base = (f.tell() + align - 1) // align * align
        for name, ne, t, off in raw:
            # ggml order is ne0 fastest; numpy shape is reversed.
            self.tensors[name] = (tuple(reversed(ne)), t, base + off)

    def type_info(self, t):
        if t in _TYPES:
            return _TYPES[t]
        return ("MXFP4", 32, 17)

    def nbytes(self, name):
        shape, t, _ = self.tensors[name]
        _, be, bb = self.type_info(t)
        return int(np.prod(shape, dtype=np.int64)) // be * bb

    def read(self, name, first=0, count=None):
        """f32 decode; `first`/`count` select slices of the outermost dimension."""
        shape, t, off = self.tensors[name]
        kind, be, bb = self.type_info(t)
        inner = int(np.prod(shape[1:], dtype=np.int64))
        count = shape[0] - first if count is None else count
        n = inner * count
        start = off + inner * first // be * bb
        if len(shape) == 1:
            start = off + first // be * bb
        nbytes = n // be * bb
        a = np.fromfile(self.path, np.uint8, nbytes, offset=start)
        if a.size != nbytes:
            raise SystemExit(f"{name}: short read (download incomplete?)")
        out_shape = (count,) + shape[1:]
        if kind == "F32":
            return a.view(F32).reshape(out_shape)
        if kind == "F16":
            return a.view(np.float16).astype(F32).reshape(out_shape)
        if kind == "BF16":
            return (a.view(np.uint16).astype(np.uint32) << 16).view(F32).reshape(out_shape)
        blk = a.reshape(-1, bb)
        if kind == "Q8_0":
            d = blk[:, :2].copy().view(np.float16).astype(F32)
            return (blk[:, 2:].view(np.int8).astype(F32) * d).reshape(out_shape)
        return decode_ggml_mxfp4(blk).reshape(out_shape)


_KV = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], F32)
_LO, _HI = _KV[np.arange(256) & 15], _KV[np.arange(256) >> 4]


def decode_ggml_mxfp4(blk):
    """ggml block_mxfp4 {u8 e; u8 qs[16]}: element j = low nibble of qs[j], element j+16 = high nibble.
    Values are {0,1,2,3,4,6,8,12} with d = 2^(e-128), i.e. half the OCP E2M1 grid times 2^(e-127)."""
    d = np.where(blk[:, 0] == 0, 0, np.ldexp(F32(1), blk[:, 0].astype(np.int32) - 128)).astype(F32)
    out = np.empty((blk.shape[0], 32), F32)
    out[:, :16] = _LO[blk[:, 1:]]
    out[:, 16:] = _HI[blk[:, 1:]]
    out *= d[:, None]
    return out


def _logit(p):
    return np.log(p / (F32(1) - p))


class GgufCheckpoint:
    """Presents the GGUF under official names, undoing the converter's transforms (llama.cpp PR 35028
    conversion/nemochonk.py): step-major k/v/beta rows, concatenated conv kernels, pre-applied residual sigmoids,
    A_log stored as -exp(A_log), experts stacked per layer."""

    def __init__(self, path, params=None):
        import m5n_oracle as O
        self.g = GGUF(path)
        with open(params or os.environ.get("VJ_NANO_PARAMS", "params.json")) as f:
            self.params = json.load(f)
        g_ = self.params["gdp"]
        self.H, self.R = g_["n_qk_heads"], g_["num_householder"]
        self.Dk, self.Dv = g_["qk_head_dim"], g_["v_head_dim"]
        self.max_forget = self.params["residual"]["wide_residual"]["retention"]["max_forget"]
        self.map, self.banks = {}, {}
        self._build(O.describe(self.params))

    def _build(self, blocks):
        H, R, Dk = self.H, self.R, self.Dk
        m = self.map

        def put(official, gg, fn=None):
            m[official] = (gg, fn)

        def head_major(a):                      # GGUF [r][h][d] rows -> official [h][r][d]
            tail = a.shape[1:]
            return a.reshape((R, H, -1) + tail).swapaxes(0, 1).reshape(a.shape)

        def conn(official, kind, b):
            put(official + "reader.read_logit", f"blk.{b}.hc_{kind}_read.weight", _logit)
            put(official + "writer.write_logit", f"blk.{b}.hc_{kind}_write.weight", lambda a: _logit(a / F32(2)))
            put(official + "writer.discount.retention_logit", f"blk.{b}.hc_{kind}_mix.weight",
                lambda a: -_logit((F32(1) - np.diagonal(a)) / F32(self.max_forget)))

        def linear(official, gg, fn=None):
            put(official + ".weight", gg + ".weight", fn)

        def mqa(pre, b, has_indexer):
            a = pre + "attention."
            for part, gg in (("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v"), ("wo", "attn_output")):
                linear(a + part, f"blk.{b}.{gg}")
            if has_indexer:
                for part, gg in (("wq_b", "attn_q_b"), ("wk", "attn_k"), ("weights_proj", "proj")):
                    linear(a + "indexer." + part, f"blk.{b}.indexer.{gg}")
                for part, gg in (("q_input_norm", "q_norm"), ("k_norm", "k_norm")):
                    put(a + f"indexer.{part}.weight", f"blk.{b}.indexer.{gg}.weight")
                    put(a + f"indexer.{part}.bias", f"blk.{b}.indexer.{gg}.bias")
            put(pre + "attention_norm.weight", f"blk.{b}.attn_norm.weight")

        def gdp(pre, b):
            a = pre + "attention."
            for part, gg, fn in (("wq", "attn_q", None), ("wk", "attn_k", head_major), ("wv", "attn_v", head_major),
                                 ("wo", "attn_output", None), ("wo_gate", "attn_gate", None),
                                 ("w_decay", "ssm_alpha", None), ("w_beta", "ssm_beta", head_major)):
                linear(a + part, f"blk.{b}.{gg}", fn)
            conv = f"blk.{b}.ssm_conv1d.weight"
            q, k = H * Dk, H * R * Dk
            put(a + "q_conv1d.weight", conv, lambda x: x[:q])
            put(a + "k_conv1d.weight", conv, lambda x: head_major(x[q:q + k]))
            put(a + "v_conv1d.weight", conv, lambda x: head_major(x[q + k:]))
            put(a + "o_norm.weight", f"blk.{b}.ssm_norm.weight")
            put(a + "decay.A_log", f"blk.{b}.ssm_a.weight", lambda x: np.log(-x))
            put(a + "decay.dt_bias", f"blk.{b}.ssm_dt.bias")
            put(pre + "attention_norm.weight", f"blk.{b}.attn_norm.weight")

        def moe(pre, b):
            put(pre + "ffn_norm.weight", f"blk.{b}.ffn_norm.weight")
            put(pre + "shortcut_moe_pre_norm.weight", f"blk.{b}.ffn_pre_exp_norm.weight")
            linear(pre + "gate", f"blk.{b}.ffn_gate_inp")
            put(pre + "router_biases", f"blk.{b}.exp_probs_b.bias")
            linear(pre + "routed_expert_down_proj", f"blk.{b}.ffn_latent_down")
            linear(pre + "routed_expert_up_proj", f"blk.{b}.ffn_latent_up")
            put(pre + "routed_expert_norm.weight", f"blk.{b}.ffn_routed_norm.weight")
            linear(pre + "shared_experts.w1", f"blk.{b}.ffn_up_shexp")
            linear(pre + "shared_experts.w2", f"blk.{b}.ffn_down_shexp")
            self.banks[pre] = (f"blk.{b}.ffn_up_exps.weight", f"blk.{b}.ffn_down_exps.weight")

        for b, blk in enumerate(blocks):
            pre = f"layers.{blk['mixer_idx']}."
            if blk["mixer"] == "gdp":
                gdp(pre, b)
            else:
                mqa(pre, b, blk["indexer"])
            conn(pre + "attention_connection.", "attn", b)
            if blk["ffn"] == "none":
                continue
            fp = f"layers.{blk['ffn_idx']}."
            conn(fp + "ffn_connection.", "ffn", b)
            if blk["ffn"] == "dense":
                put(fp + "ffn_norm.weight", f"blk.{b}.ffn_norm.weight")
                linear(fp + "ffn.ffn.w1", f"blk.{b}.ffn_up")
                linear(fp + "ffn.ffn.w2", f"blk.{b}.ffn_down")
            else:
                moe(fp, b)
                put(fp + "shortcut_moe_reader.read_logit", f"blk.{b}.hc_moe_read.weight", _logit)
        b = len(blocks)
        if f"blk.{b}.attn_q.weight" in self.g.tensors:          # MTP block
            pre = "mtp_layers.0."
            mqa(pre, b, True)
            moe(pre, b)
            linear("mtp_linear", f"blk.{b}.nextn.eh_proj")
            put("mtp_norm_e.weight", f"blk.{b}.nextn.enorm.weight")
            put("mtp_norm_h.weight", f"blk.{b}.nextn.hnorm.weight")
            put("mtp_norm.weight", f"blk.{b}.nextn.shared_head_norm.weight")
        put("norm.weight", "output_norm.weight")
        put("wide_residual_readout.read_logit", "hc_head_read.weight", _logit)
        put("tok_embeddings.weight", "token_embd.weight")
        put("output.weight", "output.weight")

    def check(self):
        """Every mapped tensor exists and every GGUF tensor is mapped."""
        want = {g for g, _ in self.map.values()} | {n for pair in self.banks.values() for n in pair}
        missing, extra = sorted(want - set(self.g.tensors)), sorted(set(self.g.tensors) - want)
        if missing or extra:
            raise SystemExit(f"GGUF mismatch: missing {missing[:8]} ({len(missing)}), "
                             f"unmapped {extra[:8]} ({len(extra)})")

    def f32(self, key):
        gg, fn = self.map[key]
        a = self.g.read(gg)
        return np.ascontiguousarray(fn(a) if fn else a, F32)

    def rows(self, key, ids):
        gg, fn = self.map[key]
        assert fn is None
        return np.concatenate([self.g.read(gg, int(i), 1) for i in ids], axis=0)

    def expert(self, prefix, e, which):
        return self.g.read(self.banks[prefix][0 if which == "w1" else 1], e, 1)[0]


def main():
    if len(sys.argv) > 2 and sys.argv[2] == "--check":
        GgufCheckpoint(sys.argv[1]).check()
        print("GGUF tensor map complete")
        return
    g = GGUF(sys.argv[1])
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 80 else f"[{len(v)}]") for k, v in g.meta.items()
                      if not k.startswith("tokenizer.chat")}, indent=1)[:6000])
    for n, (shape, t, _) in g.tensors.items():
        if n.startswith(("blk.0.", "blk.1.", "blk.3.", "blk.40.")) or not n.startswith("blk."):
            print(n, shape, g.type_info(t)[0], t)


if __name__ == "__main__":
    main()
