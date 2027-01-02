"""CPU-only probe: load one real 1214 layer with lazy routed experts and run model.Block."""
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
torch = __import__("torch")
import numpy as np
from safetensors import safe_open

BASE = Path("$MNT/e/models-test/deepseek-v4.1-flash-1214")
INFERENCE = BASE / "inference"
KERNEL_CPU = Path("/srv/dev-bulk/builds/vj-ds41-1214/w17-modelpy-cpu-ref/kernel_cpu.py")
CORPUS = Path("/srv/dev-bulk/builds/vj-ds41-1214/w7-calib-corpus")


def stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m


stub("image_processor", IMAGE=0, IMAGE_END=1, IMAGE_NEW_LINE=2, IMAGE_START=3)
stub("engram", EngramLayout=type("EngramLayout", (), {}), NgramHashState=type("NgramHashState", (), {}))
stub("vision", Aligner=type("Aligner", (), {}), ViT=type("ViT", (), {}))
spec = importlib.util.spec_from_file_location("kernel", KERNEL_CPU)
kernel = importlib.util.module_from_spec(spec)
sys.modules["kernel"] = kernel
spec.loader.exec_module(kernel)
sys.path.insert(0, str(INFERENCE))
import model  # noqa: E402  exact unmodified inference/model.py


class Shards:
    def __init__(self):
        self.wm = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
        self.h = {}

    def get(self, name):
        shard = self.wm[name]
        if shard not in self.h:
            self.h[shard] = safe_open(str(BASE / shard), framework="pt", device="cpu")
        return self.h[shard].get_tensor(name)


class LazyExperts(torch.nn.Module):
    def __init__(self, M, shards, layer, n, dim, inter, lim):
        super().__init__()
        self.M, self.sh, self.L, self.n = M, shards, layer, n
        self.dim, self.inter, self.lim = dim, inter, lim
        self.cache = {}
        self.used = set()

    def __getitem__(self, i):
        self.used.add(i)
        if i not in self.cache:
            e = self.M.Expert(self.dim, self.inter, dtype=torch.float4_e2m1fn_x2, swiglu_limit=self.lim)
            for w in ("w1", "w2", "w3"):
                lin = getattr(e, w)
                wt = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.weight")
                lin.weight.data = wt.view(torch.float4_e2m1fn_x2)
                lin.scale.data = self.sh.get(f"layers.{self.L}.ffn.experts.{i}.{w}.scale")
            self.cache[i] = e
        return self.cache[i]


def load_block(M, args, shards, layer_id):
    real_expert = M.Expert

    class Placeholder(torch.nn.Module):
        pass

    def factory(dim, inter, dtype=None, swiglu_limit=0.0):
        return Placeholder() if dtype == torch.float4_e2m1fn_x2 else real_expert(dim, inter, dtype, swiglu_limit)

    M.Expert = factory
    try:
        block = M.Block(layer_id, args)
    finally:
        M.Expert = real_expert
    sd = dict(block.named_parameters())
    state = {}
    for pname, p in sd.items():
        if ".experts." in pname and ".shared_experts." not in pname:
            continue
        key = f"layers.{layer_id}.{pname}"
        t = shards.get(key)
        if pname.endswith("wo_a.weight"):
            sc = shards.get(key.replace("weight", "scale"))
            ob, ib = t.shape[0] // sc.shape[0], t.shape[1] // sc.shape[1]
            t = (t.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * sc[:, None, :, None].float())
            t = t.flatten(2, 3).flatten(0, 1).bfloat16()
        elif t.dtype != p.dtype and p.dtype != torch.float4_e2m1fn_x2:
            t = t.to(p.dtype)
        state[pname] = t
    block.load_state_dict(state, strict=False)
    block.ffn.experts = LazyExperts(M, shards, layer_id, args.n_routed_experts, args.dim, args.moe_inter_dim, args.swiglu_limit)
    return block


def main():
    torch.set_num_threads(12)
    cfg = json.loads((INFERENCE / "config.json").read_text())
    args = model.ModelArgs(**cfg)
    args.max_seq_len = 128
    model.world_size = 1
    model.rank = 0
    model.default_dtype = torch.float8_e4m3fn
    torch.set_default_dtype(torch.bfloat16)
    shards = Shards()
    t0 = time.monotonic()
    block = load_block(model, args, shards, 2)
    print("load", round(time.monotonic() - t0, 1), "s", flush=True)

    tokens = np.load(CORPUS / "calib_tokens.npy", mmap_mode="r")
    ids = torch.tensor([int(tokens[i]) for i in range(16)], dtype=torch.long)
    emb = shards.get("embed.weight")[ids.numpy()].contiguous()
    print("embed", emb.shape, emb.dtype)
    x = emb.unsqueeze(0).unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
    print("x", x.shape)
    pre = model.make_identity_pre_mix(x, args.hc_mult)
    model.shared_attn = model.SharedAttentionRuntime()
    orig = block.hc_mixes

    def traced(z, *a, **kw):
        print("hc_mixes input", z.shape, "flatten2", z.flatten(2).shape, flush=True)
        return orig(z, *a, **kw)

    block.hc_mixes = traced
    with torch.inference_mode():
        t1 = time.monotonic()
        out, next_pre = block(x, 0, pre, None)
        print("forward", tuple(out.shape), out.dtype, "elapsed", round(time.monotonic() - t1, 1), "s")
        print("norm", out.float().norm().item(), "finite", torch.isfinite(out).all().item())
        print("experts used", sorted(block.ffn.experts.used)[:30], "n", len(block.ffn.experts.used), flush=True)


if __name__ == "__main__":
    main()
