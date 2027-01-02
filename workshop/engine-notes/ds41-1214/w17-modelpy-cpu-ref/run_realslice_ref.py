#!/usr/bin/env python3
"""ds41-realslice reference forward: UNMODIFIED inference/model.py + kernel_cpu on REAL 1214 weights.

Slice = real `embed` + real layers 0, 2..9  ->  9 model layers (slice index 0..8):
    slice 0 = real L0 (sliding window only), slice 1..8 = real L2..L9 (compress_ratio 2)
    compress_ratios=[0,2,2,2,2,2,2,2,2]  kv_source=[1,7]  index_source=[1,7]  (real L2 and L8), engram off.
Input: calib_tokens.npy[:18]  -> prefill 16 tokens, then 2 teacher-forced decode steps (tokens 16, 17).
Not on disk (shard 43): head.weight / norm.weight -> logits are NOT produced; goldens end at the final
hc_pre (pre-final-norm) hidden. Routed experts are loaded lazily (only those the router selects).

Run:  /srv/dev/opt/venvs/ds41-ref/bin/python -I run_realslice_ref.py [--out realslice_golden.npz]
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch
from safetensors import safe_open

import ref_env

CKPT = ref_env.CKPT_DIR
TOKENS = "/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus/calib_tokens.npy"
REAL_LAYERS = [0, 2, 3, 4, 5, 6, 7, 8, 9]  # slice index i -> real layer REAL_LAYERS[i]
N_PREFILL, N_DECODE = 16, 2


def slice_args(M):
    return M.ModelArgs(
        max_batch_size=1, max_seq_len=256, temperature=0.0, dtype="fp8", expert_dtype="fp4",
        vocab_size=129280, dim=5120, moe_inter_dim=2304, n_layers=9, n_mtp_layers=0, n_heads=64,
        n_routed_experts=384, n_shared_experts=1, n_activated_experts=6, score_func="sqrtsoftplus",
        norm_topk_prob=True, route_scale=1.5, swiglu_limit=10.0, q_lora_rank=1280, head_dim=512,
        rope_head_dim=64, norm_eps=1e-20, o_groups=8, o_lora_rank=1024, window_size=128,
        compress_ratios=(0, 2, 2, 2, 2, 2, 2, 2, 2), kv_source_layers=(1, 7), index_source_layers=(1, 7),
        compress_rope_theta=160000.0, original_seq_len=65536, rope_theta=10000.0, rope_factor=16,
        beta_fast=32, beta_slow=1, index_n_heads=32, index_head_dim=128, index_topk=512,
        candidate_source_layer=-1, candidate_topk_blocks=0, candidate_block_size=0,
        hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
        engram_layer_ids=(), vision_n_layers=0, dspark_block_size=0,
    )


class Shards:
    """Lazy reader over the real shards (safetensors mmap)."""

    def __init__(self):
        self.wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
        self.h = {}

    def get(self, name):
        f = self.wm[name]
        if f not in self.h:
            self.h[f] = safe_open(os.path.join(CKPT, f), "pt")
        return self.h[f].get_tensor(name)


class LazyExperts(torch.nn.Module):
    """Stand-in for MoE.experts (a ModuleList of 384): builds expert i from the real shard on first use."""

    def __init__(self, M, shards, real_layer, n, dim, inter, swiglu_limit, log):
        super().__init__()
        self.M, self.sh, self.L, self.n = M, shards, real_layer, n
        self.dim, self.inter, self.lim, self.log = dim, inter, swiglu_limit, log
        self.cache = {}
        self.used = set()

    def __getitem__(self, i):
        self.used.add(i)
        if i not in self.cache:
            e = self.M.Expert(self.dim, self.inter, dtype=torch.float4_e2m1fn_x2, swiglu_limit=self.lim)
            for w in ("w1", "w2", "w3"):
                lin = getattr(e, w)
                wt = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.weight")
                assert wt.dtype == torch.int8
                lin.weight.data = wt.view(torch.float4_e2m1fn_x2)  # [out, in//2]
                sc = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.scale")
                assert sc.dtype == torch.float8_e8m0fnu
                lin.scale.data = sc
            self.cache[i] = e
        return self.cache[i]


def build_model(M, args, shards, log):
    torch.set_default_dtype(torch.bfloat16)
    real_expert = M.Expert

    class _Placeholder(torch.nn.Module):  # routed experts are replaced by LazyExperts below
        pass

    def expert_factory(dim, inter, dtype=None, swiglu_limit=0.0):
        return _Placeholder() if dtype == torch.float4_e2m1fn_x2 else real_expert(dim, inter, dtype, swiglu_limit)

    M.Expert = expert_factory
    try:
        model = M.Transformer(args)
    finally:
        M.Expert = real_expert

    # ---- non-expert weights
    sd = dict(model.named_parameters())
    loaded, skipped = set(), []

    def put(dst_name, src_name):
        p = sd[dst_name]
        t = shards.get(src_name)
        if dst_name.endswith("wo_a.weight"):  # convert.py: dequantise the fp8 block-scaled wo_a to bf16
            sc = shards.get(src_name.replace(".weight", ".scale"))
            ob, ib = t.size(0) // sc.size(0), t.size(1) // sc.size(1)
            assert (ob, ib) in ((32, 32), (128, 128))
            t = (t.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * sc[:, None, :, None].float())
            t = t.flatten(2, 3).flatten(0, 1).bfloat16()
        assert p.shape == t.shape, (dst_name, p.shape, t.shape)
        p.data.copy_(t)
        loaded.add(dst_name)

    put("embed.weight", "embed.weight")
    for i, L in enumerate(REAL_LAYERS):
        pre_d, pre_s = f"layers.{i}.", f"layers.{L}."
        for dst in list(sd):
            if not dst.startswith(pre_d):
                continue
            rel = dst[len(pre_d):]
            if ".experts." in rel and ".shared_experts." not in rel:
                continue
            put(dst, pre_s + rel)
            # fp8/fp4 `.scale` parameters are separate named_parameters entries: handled by the same loop
        moe = model.layers[i].ffn
        moe.experts = LazyExperts(M, shards, L, args.n_routed_experts, args.dim, args.moe_inter_dim, args.swiglu_limit, log)
    # head.weight / norm.weight are not on disk (shard 43): make them benign
    model.head.weight.data.zero_()
    missing = [n for n in sd if n not in loaded and ".experts." not in n]
    log(f"loaded {len(loaded)} tensors; model params not loaded: {missing}")
    return model, loaded, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "realslice_golden.npz"))
    ap.add_argument("--n-prefill", type=int, default=N_PREFILL)
    ap.add_argument("--n-decode", type=int, default=N_DECODE)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()

    def log(*s):
        print(f"[{time.time() - t0:8.1f}s]", *s, flush=True)

    M = ref_env.load_model()
    args = slice_args(M)
    shards = Shards()
    model, loaded, missing = build_model(M, args, shards, log)
    model.eval()
    toks_all = np.load(TOKENS, mmap_mode="r")
    toks = np.array(toks_all[: a.n_prefill + a.n_decode], dtype=np.int64)
    log("tokens", toks.tolist())

    golden = {}
    cur = {}

    def hook_block(i):
        def f(mod, inp, out):
            cur[f"L{i}.out"] = out[0].detach().float().clone()
            cur[f"L{i}.ffn_pre"] = out[1].detach().float().clone()
        return f

    def hook_attn(i):
        def f(mod, inp, out):
            cur[f"L{i}.attn_in"] = inp[0].detach().float().clone()
            cur[f"L{i}.attn_out"] = out.detach().float().clone()
        return f

    def hook_ffn(i):
        def f(mod, inp, out):
            cur[f"L{i}.ffn_in"] = inp[0].detach().float().clone()
            cur[f"L{i}.ffn_out"] = out.detach().float().clone()
        return f

    def hook_gate(i):
        def f(mod, inp, out):
            cur[f"L{i}.gate_w"] = out[0].detach().float().clone()
            cur[f"L{i}.gate_idx"] = out[1].detach().to(torch.int32).clone()
        return f

    for i, layer in enumerate(model.layers):
        layer.register_forward_hook(hook_block(i))
        layer.attn.register_forward_hook(hook_attn(i))
        layer.ffn.register_forward_hook(hook_ffn(i))
        layer.ffn.gate.register_forward_hook(hook_gate(i))
    model.embed.register_forward_hook(lambda m, i_, o: cur.__setitem__("embed", o.detach().float().clone()))
    model.norm.register_forward_pre_hook(lambda m, i_: cur.__setitem__("final_hc_pre", i_[0].detach().float().clone()))

    steps = [("prefill", 0, toks[None, : a.n_prefill])]
    for d in range(a.n_decode):
        pos = a.n_prefill + d
        steps.append((f"decode{d}", pos, toks[None, pos : pos + 1]))
    for name, start, ids in steps:
        cur.clear()
        log(f"step {name} start_pos={start} ids={ids.tolist()}")
        with torch.inference_mode():
            model(torch.from_numpy(ids), start)
        for k, v in cur.items():
            golden[f"{name}.{k}"] = v.numpy()
        log(f"step {name} done; experts used so far:",
            [len(l.ffn.experts.used) for l in model.layers])
        # write incrementally so a crash keeps partial goldens
        np.savez(a.out.replace(".npz", "_partial.npz"), **golden)

    golden["tokens"] = toks
    golden["real_layers"] = np.array(REAL_LAYERS)
    np.savez(a.out, **golden)
    part = a.out.replace(".npz", "_partial.npz")
    if os.path.exists(part):
        os.remove(part)
    meta = {
        "tokens": toks.tolist(), "real_layers": REAL_LAYERS, "steps": [(n, s) for n, s, _ in steps],
        "experts_used": {f"slice{i}/real{REAL_LAYERS[i]}": sorted(l.ffn.experts.used) for i, l in enumerate(model.layers)},
        "params_not_loaded": missing, "n_loaded_tensors": len(loaded),
        "norms": {k: float(np.linalg.norm(v.astype(np.float64))) for k, v in golden.items() if v.dtype.kind == "f"},
        "sha256": {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in golden.items()},
        "wall_s": time.time() - t0,
    }
    json.dump(meta, open(a.out.replace(".npz", "_meta.json"), "w"), indent=1)
    log("wrote", a.out)


if __name__ == "__main__":
    main()
