#!/usr/bin/env python3
"""Random tiny checkpoint with the official tensor names (40 blocks, small widths), plus the oracle's self-test.
  m5n_twin.py gen OUT_DIR
  m5n_twin.py selftest [WORK_DIR]"""
import json
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m5n_oracle as O  # noqa: E402

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
DIM, VOCAB, LAT, XH, NE = 96, 512, 64, 64, 16


def params():
    sharing = ",".join("full" if c == "*" else "off" for c in PATTERN)
    dsa = dict(topk=8, n_heads=2, head_dim=32, norm_eps=1e-6, sharing=sharing)
    return dict(
        dim=DIM, n_layers=len(PATTERN), head_dim=32, hidden_dim=128, n_heads=4, n_kv_heads=1, norm_eps=1e-5,
        vocab_size=VOCAB, hybrid_layer_pattern=PATTERN, squared_relu_tanh_clamp_scale=16.0, dsa=dsa,
        mtp=dict(n_layers=1, depth=3, dsa=dict(dsa, sharing=None)),
        moe=dict(num_experts=NE, num_experts_per_tok=4, routed_scale=3.16, expert_hidden_dim=XH,
                 expert_latent_dim=LAT, router_bias_space="score"),
        gdp=dict(n_qk_heads=3, n_v_heads=3, qk_head_dim=32, v_head_dim=16, conv_kernel_size=4, num_householder=3),
        residual=dict(wide_residual=dict(num_residuals=3, retention=dict(init=0.999, max_forget=0.1))))


def gen(out, seed=0):
    rng = np.random.default_rng(seed)
    p = params()
    T = {}

    def bf16(name, shape, scale):
        a = (rng.standard_normal(shape) * scale).astype(np.float32)
        T[name] = ("BF16", shape, (a.view(np.uint32) >> 16).astype(np.uint16))

    def lin(name, out_, in_, gain=1.0):
        bf16(name + ".weight", (out_, in_), gain / np.sqrt(in_))

    def norm(name, d, bias=False):
        T[name + ".weight"] = ("BF16", (d,), np.full(d, 0x3F80, np.uint16))
        if bias:
            T[name + ".bias"] = ("BF16", (d,), np.zeros(d, np.uint16))

    def conn(pre):
        for n in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            bf16(pre + n, (3,), 1.0)

    def expert_bank(pre):
        for e in range(NE):
            for w, (rows, cols) in (("w1", (XH, LAT)), ("w2", (LAT, XH))):
                T[f"{pre}experts.{e}.{w}.weight"] = ("U8", (rows, cols // 2),
                                                     rng.integers(0, 256, (rows, cols // 2), np.uint8))
                T[f"{pre}experts.{e}.{w}.weight_scale"] = ("U8", (rows, cols // 32),
                                                           np.full((rows, cols // 32), 122, np.uint8))

    def moe(pre):
        lin(pre + "gate", NE, DIM)
        T[pre + "router_biases"] = ("F32", (NE,), (rng.standard_normal(NE) * 0.1).astype(np.float32))
        lin(pre + "routed_expert_down_proj", LAT, DIM)
        lin(pre + "routed_expert_up_proj", DIM, LAT)
        norm(pre + "routed_expert_norm", LAT)
        lin(pre + "shared_experts.w1", XH, DIM)
        lin(pre + "shared_experts.w2", DIM, XH)
        norm(pre + "ffn_norm", DIM)
        norm(pre + "shortcut_moe_pre_norm", DIM)
        expert_bank(pre)

    def mqa(pre, indexer, dsa):
        a = pre + "attention."
        nh, d = p["n_heads"], p["head_dim"]
        lin(a + "wq", nh * d, DIM)
        lin(a + "wk", d, DIM)
        lin(a + "wv", d, DIM)
        lin(a + "wo", DIM, nh * d)
        if indexer:
            h, hd = dsa["n_heads"], dsa["head_dim"]
            lin(a + "indexer.wq_b", h * hd, DIM)
            lin(a + "indexer.wk", hd, DIM)
            lin(a + "indexer.weights_proj", h, DIM)
            norm(a + "indexer.q_input_norm", DIM, True)
            norm(a + "indexer.k_norm", hd, True)
        norm(pre + "attention_norm", DIM)

    def gdp(pre):
        g = p["gdp"]
        H, R, Dk, Dv = g["n_qk_heads"], g["num_householder"], g["qk_head_dim"], g["v_head_dim"]
        a = pre + "attention."
        for n, c in (("q", H * Dk), ("k", H * R * Dk), ("v", H * R * Dv)):
            lin(a + "w" + n, c, DIM)
            bf16(a + n + "_conv1d.weight", (c, g["conv_kernel_size"]), 0.6)
        lin(a + "w_beta", H * R, DIM)
        lin(a + "w_decay", H, DIM)
        lin(a + "wo_gate", H * Dv, DIM)
        lin(a + "wo", DIM, H * Dv)
        norm(a + "o_norm", H * Dv)
        bf16(a + "decay.A_log", (H,), 1.0)
        bf16(a + "decay.dt_bias", (H,), 1.0)
        norm(pre + "attention_norm", DIM)

    for b in O.describe(p):
        pre = f"layers.{b['mixer_idx']}."
        if b["mixer"] == "gdp":
            gdp(pre)
        else:
            mqa(pre, b["indexer"], p["dsa"])
        conn(pre + "attention_connection.")
        if b["ffn"] == "moe":
            moe(pre)
            conn(pre + "ffn_connection.")
            bf16(pre + "shortcut_moe_reader.read_logit", (3,), 1.0)
        elif b["ffn"] == "dense":
            fp = f"layers.{b['ffn_idx']}."
            lin(fp + "ffn.ffn.w1", p["hidden_dim"], DIM)
            lin(fp + "ffn.ffn.w2", DIM, p["hidden_dim"])
            norm(fp + "ffn_norm", DIM)
            conn(fp + "ffn_connection.")
    mqa("mtp_layers.0.", True, p["mtp"]["dsa"])
    moe("mtp_layers.0.")
    for n in ("mtp_norm", "mtp_norm_e", "mtp_norm_h", "norm"):
        norm(n, DIM)
    lin("mtp_linear", DIM, 2 * DIM)
    bf16("tok_embeddings.weight", (VOCAB, DIM), 0.2)
    lin("output", VOCAB, DIM)
    bf16("wide_residual_readout.read_logit", (3,), 1.0)

    os.makedirs(out, exist_ok=True)
    hdr, off = {}, 0
    for k, (dt, shape, a) in T.items():
        hdr[k] = dict(dtype=dt, shape=list(shape), data_offsets=[off, off + a.nbytes])
        off += a.nbytes
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(os.path.join(out, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for _, _, a in T.values():
            f.write(a.tobytes())
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump(p, f)


def to_gguf(ck_dir, out):
    """Re-express the twin as the converter would (llama.cpp PR 35028): the inverse of m5n_gguf.GgufCheckpoint."""
    import m5n_gguf as G
    ck = O.Checkpoint(ck_dir, os.path.join(ck_dir, "params.json"))
    adapter = G.GgufCheckpoint.__new__(G.GgufCheckpoint)
    p = ck.params
    adapter.H, adapter.R = p["gdp"]["n_qk_heads"], p["gdp"]["num_householder"]
    adapter.Dk, adapter.max_forget = p["gdp"]["qk_head_dim"], p["residual"]["wide_residual"]["retention"]["max_forget"]
    adapter.map, adapter.banks, adapter.g = {}, {}, type("Has", (), {"tensors": {f"blk.40.attn_q.weight": 0}})()
    adapter._build(O.describe(p))
    H, R = adapter.H, adapter.R
    step_major = lambda a: a.reshape((H, R, -1) + a.shape[1:]).swapaxes(0, 1).reshape(a.shape)
    sig = lambda a: O.sigmoid(a)
    T, conv = {}, {}
    for official, (gg, _) in adapter.map.items():
        a = np.array(ck.f32(official), np.float32)
        is_gdp = official.startswith("layers.") and f"{official.split('attention.')[0]}attention.w_beta.weight" in ck
        if official.endswith(("_conv1d.weight",)):
            conv.setdefault(gg, {})[official.split(".")[-2][0]] = a
            continue
        if is_gdp and official.endswith(("attention.wk.weight", "attention.wv.weight", "attention.w_beta.weight")):
            a = step_major(a)
        elif official.endswith("read_logit"):
            a = sig(a)
        elif official.endswith("write_logit"):
            a = 2 * sig(a)
        elif official.endswith("retention_logit"):
            a = np.diag(1 - adapter.max_forget * sig(-a)).astype(np.float32)
        elif official.endswith("A_log"):
            a = -np.exp(a)
        T[gg] = (a.shape, 0, np.ascontiguousarray(a, np.float32))
    for gg, c in conv.items():
        a = np.concatenate([c["q"], step_major(c["k"]), step_major(c["v"])], axis=0)
        T[gg] = (a.shape, 0, np.ascontiguousarray(a))
    for pre, names in adapter.banks.items():
        for gg, w in zip(names, ("w1", "w2")):
            bank = []
            for e in range(p["moe"]["num_experts"]):
                codes = ck.raw(f"{pre}experts.{e}.{w}.weight")[0]
                scales = ck.raw(f"{pre}experts.{e}.{w}.weight_scale")[0]
                rows = codes.shape[0]
                nib = np.stack([codes & 15, codes >> 4], axis=2).reshape(rows, -1, 32)
                qs = nib[..., :16] | (nib[..., 16:] << 4)
                blk = np.concatenate([scales.reshape(rows, -1, 1), qs], axis=2)
                bank.append(blk.astype(np.uint8))
            a = np.stack(bank)
            T[gg] = ((a.shape[0], a.shape[1], a.shape[2] * 32), 39, a)

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    head = b"GGUF" + struct.pack("<IQQ", 3, len(T), 1) + s("general.architecture") + struct.pack("<I", 8) + s("nemochonk")
    off, infos = 0, b""
    for name, (shape, typ, a) in T.items():
        infos += s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape))
        infos += struct.pack("<IQ", typ, off)
        off += (a.nbytes + 31) // 32 * 32
    head += infos
    head += b"\0" * (-len(head) % 32)
    with open(out, "wb") as f:
        f.write(head)
        for _, _, a in T.values():
            f.write(a.tobytes())
            f.write(b"\0" * (-a.nbytes % 32))


def ref_recurrence(q, k, v, g, beta, Dv):
    """Independent float64 form: S_t = g_t S_{t-1} prod_r (I - b k k^T) + the pushed-through b v k^T terms."""
    T, H, R, Dk = k.shape
    out = np.zeros((T, H, Dv))
    for h in range(H):
        S = np.zeros((Dv, Dk))
        for t in range(T):
            M = np.eye(Dk)
            add = np.zeros((Dv, Dk))
            for r in range(R):
                kk, vv, b = k[t, h, r].astype(float), v[t, h, r].astype(float), float(beta[t, h, r])
                P = np.eye(Dk) - b * np.outer(kk, kk)
                M = M @ P
                add = add @ P + b * np.outer(vv, kk)
            S = np.exp(float(g[t, h])) * S @ M + add
            out[t, h] = S @ q[t, h]
    return out


def selftest(work):
    ck_dir = os.path.join(work, "twin")
    gen(ck_dir)
    rng = np.random.default_rng(1)
    q = O.l2n(rng.standard_normal((5, 2, 32)).astype(np.float32))
    k = O.l2n(rng.standard_normal((5, 2, 3, 32)).astype(np.float32))
    v = rng.standard_normal((5, 2, 3, 16)).astype(np.float32)
    g = -rng.random((5, 2)).astype(np.float32)
    beta = rng.random((5, 2, 3)).astype(np.float32)
    got = O.gdp_recurrence(np.zeros((2, 16, 32), np.float32), q, k, v, g, beta)
    assert np.abs(got - ref_recurrence(q, k, v, g, beta, 16)).max() < 1e-5, "gdp recurrence"
    # low nibble is the first element: 0x21 -> (0.5, 1.0) x 2.0 for scale byte 128
    d = O.decode_mxfp4(np.array([[0x21] + [0x09] * 15], np.uint8), np.array([[128]], np.uint8))
    assert list(d[0, :4]) == [1.0, 2.0, -1.0, 0.0], d[0, :4]

    m = O.Model(O.Checkpoint(ck_dir, os.path.join(ck_dir, "params.json")))
    ids = [int(x) for x in rng.integers(0, VOCAB, 20)]       # longer than the 8-token indexer budget
    h_all, _ = m.forward(ids)
    m.reset()
    parts = [m.forward(ids[:7])[0]] + [m.forward([t])[0] for t in ids[7:]]
    h_step = np.concatenate(parts)
    assert np.isfinite(h_all).all()
    rel = np.linalg.norm(h_all - h_step) / np.linalg.norm(h_all)
    assert rel < 1e-4, f"chunked vs stepwise {rel}"
    st = {}
    for pos, t in enumerate(ids):
        h_mtp, lg = m.mtp_step(t, h_all[pos], st)
    assert np.isfinite(lg).all() and h_mtp.shape == (DIM,)
    gg = os.path.join(work, "twin.g" "guf")
    to_gguf(ck_dir, gg)
    mg = O.Model(O.open_checkpoint(gg, os.path.join(ck_dir, "params.json")))
    h_gg, _ = mg.forward(ids)
    rel_gg = np.linalg.norm(h_all - h_gg) / np.linalg.norm(h_all)
    assert rel_gg < 2e-3, f"gguf adapter {rel_gg}"
    count = lambda key, val: sum(b[key] == val for b in m.blocks)
    got = (len(m.blocks), count("mixer", "gdp"), count("ffn", "moe"), count("ffn", "dense"))
    assert got == (40, 32, 28, 4), got
    print(f"selftest OK: 40 blocks (32 gdp, 8 mqa, 28 moe, 4 dense), chunked vs stepwise rel {rel:.2e}, "
          f"gguf adapter rel {rel_gg:.2e}")


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2])
    else:
        selftest(sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp())
