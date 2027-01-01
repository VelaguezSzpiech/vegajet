#!/usr/bin/env python3
"""Generate tiny-ds41-1214-full: 2 layers + 1 DSpark stage with the real 1214 tensor names/dtypes.
Usage: python3 -I gen_tiny_ds41_full.py OUTDIR [--wo-a-bf16]"""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vjcodecs as C

CFG = dict(
    vocab_size=512, dim=256, moe_inter_dim=768, n_layers=2, n_mtp_layers=1, dspark_block_size=5,
    dspark_noise_token_id=500, dspark_target_layer_ids=[0, 1], dspark_markov_rank=32,
    dspark_n_routed_experts=4, dspark_n_activated_experts=3, n_heads=4, n_routed_experts=16,
    n_shared_experts=1, n_activated_experts=6, score_func="sqrtsoftplus", route_scale=1.5, swiglu_limit=10.0,
    q_lora_rank=1280, head_dim=256, rope_head_dim=64, norm_eps=1e-20, o_groups=2, o_lora_rank=32,
    window_size=8, kv_source_layers=[1], index_source_layers=[1], original_seq_len=64, rope_theta=10000,
    rope_factor=4, beta_fast=32, beta_slow=1, index_n_heads=4, index_head_dim=64, index_topk=4,
    candidate_source_layer=-1, candidate_topk_blocks=0, candidate_block_size=0, hc_mult=4,
    hc_sinkhorn_iters=20, hc_eps=1e-06, engram_layer_ids=[1], engram_vocab_size=200,
    engram_max_ngram_size=3, engram_n_heads=2, engram_head_dim=32, engram_pad_id=2,
    engram_compressed_vocab_size=448, compress_rope_theta=160000, compress_ratios=[0, 2, 0],
    dtype="fp8", expert_dtype="fp4", max_seq_len=64, norm_topk_prob=True,
    vision_n_layers=0, image_token_id=129264,
)

def is_prime(n):
    if n < 2: return False
    i = 2
    while i * i <= n:
        if n % i == 0: return False
        i += 1
    return True

def engram_primes(cfg):
    seen, per = set(), []
    for _ in cfg["engram_layer_ids"]:
        pn = []
        for _ in range(cfg["engram_max_ngram_size"] - 1):
            cur, sizes = cfg["engram_vocab_size"] - 1, []
            for _ in range(cfg["engram_n_heads"]):
                cur += 1
                while not is_prime(cur) or cur in seen: cur += 1
                seen.add(cur); sizes.append(cur)
            pn.append(sizes)
        per.append(pn)
    return per

def token_map(cfg):
    """Tiny stand-in for the tokenizer-derived compressed map: ids >= 448 fold onto id-64."""
    V, C_ = cfg["vocab_size"], cfg["engram_compressed_vocab_size"]
    m = [i if i < C_ else i - 64 for i in range(V)]
    assert max(m) + 1 == C_
    return m

class W:
    def __init__(s): s.t = {}
    def add(s, name, dtype, shape, raw): s.t[name] = (dtype, list(shape), raw)
    def bf16(s, n, a): a = np.asarray(a, np.float32); s.add(n, "BF16", a.shape, C.bf16_bits(a).tobytes())
    def f32(s, n, a): a = np.asarray(a, np.float32); s.add(n, "F32", a.shape, a.tobytes())
    def fp8(s, n, a, block=32):
        """Block-quantise a float [R,K] to E4M3 + E8M0 scale [R/b,K/b]; return the dequantised ground truth."""
        a = np.asarray(a, np.float32); R, K = a.shape
        z = a.reshape(R // block, block, K // block, block)
        amax = np.maximum(np.abs(z).max(axis=(1, 3)), 1e-30).astype(np.float32)
        e, sc = C.pow2_ceil_log2(amax / np.float32(448.0))
        q = C.e4m3_encode(np.clip(z / sc[:, None, :, None], -448, 448))
        s.add(n + ".weight", "F8_E4M3", (R, K), q.reshape(R, K).tobytes())
        s.add(n + ".scale", "F8_E8M0", (R // block, K // block), (e + 127).astype(np.uint8).tobytes())
    def fp4(s, n, a):
        a = np.asarray(a, np.float32); R, K = a.shape
        z = a.reshape(R, K // 32, 32)
        peak = np.abs(z).max(-1)
        _, e = np.frexp(np.maximum(peak, 1e-30).astype(np.float64) / 6.0)
        sc = np.ldexp(1.0, e).astype(np.float32)
        codes = C.e2m1_codes(z / sc[..., None]).reshape(R, K)
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
        s.add(n + ".weight", "I8", (R, K // 2), packed.tobytes())
        s.add(n + ".scale", "F8_E8M0", (R, K // 32), (e + 127).astype(np.uint8).tobytes())
    def write(s, out, nshards=3):
        names = sorted(s.t); per = [[] for _ in range(nshards)]
        tot = sum(len(s.t[n][2]) for n in names); cur = 0
        for n in names:
            per[min(nshards - 1, cur * nshards // max(tot, 1))].append(n); cur += len(s.t[n][2])
        wm = {}
        for i, ns in enumerate(per):
            fn = f"model-{i+1:05d}-of-{nshards:05d}.safetensors"; hdr = {"__metadata__": {"format": "pt"}}; off = 0
            for n in ns:
                d, sh, raw = s.t[n]; hdr[n] = {"dtype": d, "shape": sh, "data_offsets": [off, off + len(raw)]}; off += len(raw); wm[n] = fn
            h = json.dumps(hdr, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)
            with open(os.path.join(out, fn), "wb") as f:
                f.write(struct.pack("<Q", len(h))); f.write(h)
                for n in ns: f.write(s.t[n][2])
        json.dump({"metadata": {"total_size": tot}, "weight_map": wm}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)

def main():
    out = sys.argv[1]; wo_a_bf16 = "--wo-a-bf16" in sys.argv
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1214)
    cfg = CFG; D, V, Hd, NH = cfg["dim"], cfg["vocab_size"], cfg["head_dim"], cfg["n_heads"]
    inter, qr, G, OR = cfg["moe_inter_dim"], cfg["q_lora_rank"], cfg["o_groups"], cfg["o_lora_rank"]
    HC = cfg["hc_mult"]; w = W()
    N = lambda *s, std=1.0: (rng.standard_normal(s) * std).astype(np.float32)
    def nw(name, dim): w.bf16(name, 1.0 + 0.1 * N(dim))

    def attn(p, ratio, mtp=False):
        w.f32(p + ".attn.attn_sink", N(NH, std=0.5))
        nw(p + ".attn.q_norm.weight", qr); nw(p + ".attn.kv_norm.weight", Hd)
        w.fp8(p + ".attn.wq_a", N(qr, D, std=D ** -0.5))
        w.fp8(p + ".attn.wq_b", N(NH * Hd, qr, std=qr ** -0.5))
        w.fp8(p + ".attn.wkv", N(Hd, D, std=D ** -0.5))
        wo_a = N(G * OR, NH * Hd // G, std=(NH * Hd // G) ** -0.5)
        if wo_a_bf16: w.bf16(p + ".attn.wo_a.weight", wo_a)
        else: w.fp8(p + ".attn.wo_a", wo_a)
        w.fp8(p + ".attn.wo_b", N(D, G * OR, std=(G * OR) ** -0.5 * 2))
        if ratio:
            w.bf16(p + ".attn.compressor.wkv.weight", N(Hd, D, std=D ** -0.5))
            w.bf16(p + ".attn.compressor.wgate.weight", N(Hd, D, std=D ** -0.5 * 2))
            nw(p + ".attn.compressor.norm.weight", Hd)
            IH, ID = cfg["index_n_heads"], cfg["index_head_dim"]
            w.fp8(p + ".attn.indexer.wq_b", N(IH * ID, qr, std=qr ** -0.5))
            w.bf16(p + ".attn.indexer.weights_proj.weight", N(IH, D, std=D ** -0.5 * 2))
            w.bf16(p + ".attn.indexer.wk.weight", N(ID, Hd, std=Hd ** -0.5))
            nw(p + ".attn.indexer.k_norm.weight", ID)

    def hc(p):
        for k in ("attn", "ffn"):
            w.f32(f"{p}.hc_{k}_fn", N(24, HC * D, std=0.03))
            b = N(24, std=0.5); b[:4] += 0.0; b[8 + 0::5][:4] += 0  # keep random
            w.f32(f"{p}.hc_{k}_base", b)
            w.f32(f"{p}.hc_{k}_scale", np.array([0.5, 0.5, 0.5], np.float32))

    def moe(p, E):
        w.bf16(p + ".ffn.gate.weight", N(E, D, std=0.1))
        w.f32(p + ".ffn.gate.bias", N(E, std=0.1))
        for e in range(E):
            w.fp4(f"{p}.ffn.experts.{e}.w1", N(inter, D, std=D ** -0.5))
            w.fp4(f"{p}.ffn.experts.{e}.w3", N(inter, D, std=D ** -0.5))
            w.fp4(f"{p}.ffn.experts.{e}.w2", N(D, inter, std=inter ** -0.5))
        w.fp8(p + ".ffn.shared_experts.w1", N(inter, D, std=D ** -0.5))
        w.fp8(p + ".ffn.shared_experts.w3", N(inter, D, std=D ** -0.5))
        w.fp8(p + ".ffn.shared_experts.w2", N(D, inter, std=inter ** -0.5))
        nw(p + ".ffn_norm.weight", D); nw(p + ".attn_norm.weight", D)

    w.bf16("embed.weight", N(V, D)); w.bf16("head.weight", N(V, D, std=D ** -0.5 * 3)); nw("norm.weight", D)
    for L in range(cfg["n_layers"]):
        p = f"layers.{L}"; attn(p, cfg["compress_ratios"][L]); moe(p, cfg["n_routed_experts"]); hc(p)
    # engram (layer 1)
    pr = engram_primes(cfg)[0]; flat = [x for g in pr for x in g]; rows = sum(flat)
    cfg["engram_num_embeddings"] = [rows]
    EH, ED, NC = cfg["engram_n_heads"], cfg["engram_head_dim"], (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"]
    w.fp8("layers.1.engram.embed", N(rows, ED), block=1) if False else None
    ev = N(rows, ED)
    z = ev.reshape(rows, 1, 32); e_, sc = C.pow2_ceil_log2(np.maximum(np.abs(z).max(-1), 1e-30).astype(np.float32) / np.float32(448))
    w.add("layers.1.engram.embed.weight", "F8_E4M3", (rows, ED), C.e4m3_encode(np.clip(z / sc[..., None], -448, 448)).tobytes())
    w.add("layers.1.engram.embed.scale", "F8_E8M0", (rows, 1), (e_ + 127).astype(np.uint8).tobytes())
    w.fp8("layers.1.engram.wkv", N(D * (HC + 1), NC * ED, std=(NC * ED) ** -0.5))
    w.bf16("layers.1.engram.q_weight", 1.0 + 0.2 * N(HC, D)); w.bf16("layers.1.engram.k_weight", 1.0 + 0.2 * N(HC, D))
    # mtp.0 (DSpark stage)
    p = "mtp.0"; attn(p, 0, True); moe_E = cfg["dspark_n_routed_experts"]; moe(p, moe_E); hc(p)
    w.fp8(p + ".main_proj", N(D, D * len(cfg["dspark_target_layer_ids"]), std=(2 * D) ** -0.5))
    nw(p + ".main_norm.weight", D); nw(p + ".norm.weight", D)
    R = cfg["dspark_markov_rank"]
    w.bf16(p + ".markov_head.embed.weight", N(V, R)); w.bf16(p + ".markov_head.head.weight", N(V, R, std=R ** -0.5 * 0.5))
    w.bf16(p + ".confidence_head.proj.weight", N(1, D + R, std=0.1))
    w.write(out)
    full = json.load(open("$MNT/e/models-test/deepseek-v4.1-flash-1214/config.json"))
    t = full["text_config"]
    t.update(vocab_size=V, hidden_size=D, moe_intermediate_size=inter, num_hidden_layers=cfg["n_layers"], num_attention_heads=NH,
             head_dim=Hd, qk_rope_head_dim=64, q_lora_rank=qr, o_lora_rank=OR, o_groups=G, n_routed_experts=16,
             num_experts_per_tok=6, sliding_window=cfg["window_size"], compress_ratios=cfg["compress_ratios"])
    t["rope_scaling"].update(factor=cfg["rope_factor"], original_max_position_embeddings=cfg["original_seq_len"])
    t["max_position_embeddings"] = cfg["max_seq_len"]
    t.update(kv_source_layer_ids=cfg["kv_source_layers"], index_source_layer_ids=cfg["index_source_layers"],
             candidate_source_layer_id=-1, candidate_topk_blocks=0, candidate_block_size=0,
             index_n_heads=cfg["index_n_heads"], index_head_dim=cfg["index_head_dim"], index_topk=cfg["index_topk"],
             engram_layer_ids=cfg["engram_layer_ids"], engram_num_embeddings=cfg["engram_num_embeddings"],
             engram_max_ngram_size=3, engram_vocab_size=cfg["engram_vocab_size"], engram_n_heads=2, engram_head_dim=32,
             engram_pad_token_id=2, engram_compressed_vocab_size=448, num_nextn_predict_layers=1,
             dspark_block_size=5, dspark_noise_token_id=500, dspark_target_layer_ids=[0, 1], dspark_markov_rank=32,
             dspark_n_routed_experts=4, dspark_num_experts_per_tok=3, compress_rope_theta=160000, rope_theta=10000)
    full.update(vocab_size=V)
    full["tiny_model_args"] = cfg      # flat ModelArgs (inference/config.json key set) used by ref_model.py
    full["tiny_model_args"]["engram_primes"] = pr
    json.dump(full, open(os.path.join(out, "config.json"), "w"), indent=1)
    json.dump(cfg, open(os.path.join(out, "inference_config.json"), "w"), indent=1)
    json.dump(token_map(cfg), open(os.path.join(out, "engram_token_map.json"), "w"))
    print("wrote", out, len(w.t), "tensors; engram rows", rows)

if __name__ == "__main__":
    main()
