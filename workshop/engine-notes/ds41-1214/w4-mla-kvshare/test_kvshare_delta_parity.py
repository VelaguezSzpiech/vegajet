#!/usr/bin/env python3
"""CPU parity for the cross-layer-KV-share / grouped-o-lora / sliding-window delta against the REAL reference
(`inference/model.py` of the checkpoint), plus exact KV byte accounting.  No GPU, no /dev/kfd.

Run (needs torch; the CPU-only venv is fine):
    $HOME/venvs/hfconvert/bin/python -I test_kvshare_delta_parity.py [--quick]

What is real and what is stubbed
  * `model.py` (Attention / Compressor / Indexer / get_window_topk_idxs / select_candidate_blocks) is imported unmodified.
  * `kernel.py` needs tilelang (CUDA), so its six ops are replaced by CPU torch transcriptions (act_quant, fp4_act_quant,
    sparse_attn ...), each citing the kernel.py logic it mirrors. Reference and delta path share the SAME stubs, so any
    difference is produced only by the delta kernels. Hardware cast tie-breaking of tilelang is not verified here.
  * The delta kernels are the real vj_mla_olora_sliding_delta.hip source, compiled for the host with emu_shim.h
    (blocks serial, the 256 threads of a block are real threads so __syncthreads / wave64 shuffles behave).
"""
import ctypes, json, math, os, struct, subprocess, sys, time, types
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.environ.get("DS41_REF", "$MNT/e/models-test/deepseek-v4.1-flash-1214")
BUILD = os.path.join(HERE, "build")
QUICK = "--quick" in sys.argv
import torch
import torch.nn.functional as F

TOL = 1e-4
RESULTS = {}


def rel_l2(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float((a - b).norm() / max(float(b.norm()), 1e-30))


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    RESULTS.setdefault("checks", []).append({"name": name, "ok": bool(ok), "detail": detail})
    if not ok:
        RESULTS["failed"] = True


# ============================================================================================================
# CPU stand-ins for kernel.py (tilelang). Each mirrors the cited kernel.
# ============================================================================================================
QUANT_LOG = []   # (pre-quant tensor clone, block, scale dtype) of every fp4_act_quant call


def _pow2_ceil_scale(x):  # kernel.fast_round_scale: 2^ceil(log2(x)) via exponent bits
    b = x.contiguous().view(torch.int32)
    ce = ((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0).to(torch.int32)
    return ((ce + 127) << 23).view(torch.float32), ce + 127


def act_quant_codes(x, block):
    """kernel.act_quant_kernel(round_scale=True, inplace) -> (dequant float32, e4m3 code bytes, e8m0 scale bytes)"""
    z = x.float().reshape(*x.shape[:-1], x.shape[-1] // block, block)
    amax = z.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s, sb = _pow2_ceil_scale(amax * (1.0 / 448.0))
    q = (z / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * s).reshape(x.shape), q.view(torch.uint8).reshape(x.shape), sb.squeeze(-1).to(torch.uint8)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    assert inplace and scale_fmt is not None, "reference only uses the in-place ue8m0 form with bf16 weights"
    x.copy_(act_quant_codes(x, block_size)[0].to(x.dtype))
    return x


_E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])


def e2m1_quant(t):
    """nearest e2m1 value, ties to the even code. returns (4-bit codes incl. sign bit, value)"""
    a = t.abs()
    # code boundaries (inclusive/exclusive chosen by tie-to-even code): 0|.5 at .25 (tie->0), .5|1 at .75 (tie->1.0) ...
    code = torch.zeros_like(a, dtype=torch.int64)
    for thr, c, incl in ((0.25, 1, False), (0.75, 2, True), (1.25, 3, False), (1.75, 4, True), (2.5, 5, False), (3.5, 6, True), (5.0, 7, False)):
        code = torch.where((a >= thr) if incl else (a > thr), torch.full_like(code, c), code)
    val = _E2M1[code]
    return (code | ((t < 0) & (code > 0)).long() * 8).to(torch.uint8), torch.where(t < 0, -val, val)


def fp4_quant_core(x, block, scale_dtype):
    """kernel.fp4_quant_kernel: returns (dequant float32, codes u8 [..,N], scale bytes u8 [..,N/block])"""
    z = x.float().reshape(*x.shape[:-1], x.shape[-1] // block, block)
    amax = z.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp_min(6 * 2 ** -9)
        s8 = (amax / 6.0).to(torch.float8_e4m3fn)
        s, sb = s8.float(), s8.view(torch.uint8)
    else:
        amax = amax.clamp_min(6 * 2 ** -126)
        s, sb = _pow2_ceil_scale(amax * (1.0 / 6.0))
        sb = sb.to(torch.uint8)
    codes, val = e2m1_quant((z / s).clamp(-6.0, 6.0))
    return (val * s).reshape(x.shape), codes.reshape(x.shape), sb.squeeze(-1)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace
    QUANT_LOG.append((x.detach().clone(), block_size, scale_dtype))
    x.copy_(fp4_quant_core(x, block_size, scale_dtype)[0].to(x.dtype))
    return x


def attn_from_gathered(q, g, valid, sink, scale):
    """kernel.sparse_attn_kernel on already gathered rows. q [b,s,h,d] g [b,s,t,d] valid [b,s,t]"""
    sc = torch.einsum("bshd,bstd->bsht", q.float(), g.float()) * scale
    sc = sc.masked_fill(~valid.unsqueeze(2), -torch.inf)
    mx = sc.amax(-1).clamp_min(-1e30)
    p = torch.exp(sc - mx.unsqueeze(-1))
    den = p.sum(-1) + torch.exp(sink.float().view(1, 1, -1) - mx)
    o = torch.einsum("bsht,bstd->bshd", p.to(torch.bfloat16).float(), g.float()) / den.unsqueeze(-1)
    return o.to(q.dtype)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    idx = topk_idxs.long()
    valid = idx >= 0
    g = kv[torch.zeros_like(idx[..., :1]).expand_as(idx), idx.clamp_min(0)] * valid.unsqueeze(-1)
    return attn_from_gathered(q, g, valid, attn_sink, softmax_scale)


def import_reference():
    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    def nope(*a, **k):
        raise RuntimeError("op not needed with bf16 weights")
    stub("kernel", act_quant=act_quant, fp4_act_quant=fp4_act_quant, sparse_attn=sparse_attn, fp4_gemm=nope, fp8_gemm=nope,
         hc_split_sinkhorn=nope)
    stub("image_processor", IMAGE=0, IMAGE_END=1, IMAGE_NEW_LINE=2, IMAGE_START=3)   # PIL is not installed; VL path unused
    stub("vision", Aligner=object, ViT=object)
    sys.path.insert(0, os.path.join(REF, "inference"))
    import model as M
    M.world_size, M.rank, M.default_dtype = 1, 0, torch.bfloat16
    return M


# ============================================================================================================
# the delta kernels, compiled for the host
# ============================================================================================================
def build_emu():
    os.makedirs(BUILD, exist_ok=True)
    so = os.path.join(BUILD, "vj_delta_emu.so")
    src = os.path.join(HERE, "vj_mla_olora_sliding_delta.hip")
    if not os.path.exists(so) or os.path.getmtime(so) < max(os.path.getmtime(src), os.path.getmtime(os.path.join(HERE, "emu_shim.h"))):
        subprocess.run(["g++", "-std=c++20", "-O2", "-pthread", "-shared", "-fPIC", "-DVJ_CPU_EMU", "-include",
                        os.path.join(HERE, "emu_shim.h"), "-x", "c++", src, "-o", so], check=True)
    lib = ctypes.CDLL(so)
    P, U = ctypes.c_void_p, ctypes.c_uint32
    lib.vj_olora_wo_a_launch.argtypes = [P, P, P] + [U] * 7 + [P]
    lib.vj_window_ring_write_launch.argtypes = [P, P] + [U] * 5 + [P]
    lib.vj_attn_idx_build_launch.argtypes = [P, P] + [U] * 5 + [P]
    lib.vj_kv_gather_launch.argtypes = [P, P, P, P] + [U] * 6 + [P]
    for f in ("vj_olora_wo_a_launch", "vj_window_ring_write_launch", "vj_attn_idx_build_launch", "vj_kv_gather_launch"):
        getattr(lib, f).restype = ctypes.c_int
    return lib


def ptr(t):
    assert t is None or t.is_contiguous()
    return ctypes.c_void_p(0 if t is None else t.data_ptr())


FMT_BF16, FMT_FP8, FMT_FP4 = 0, 1, 2
FLAG_QUANT, FLAG_F32 = 1, 2


def k_olora(lib, o, wo_a, m, groups, R, dg, o_stride, out_stride, out, flags=FLAG_QUANT):
    rc = lib.vj_olora_wo_a_launch(ptr(o), ptr(wo_a), ptr(out), m, groups, R, dg, o_stride, out_stride, flags, None)
    assert rc == 0, rc


def split_groups(G, bw):  # python twin of ops::split_o_groups (largest remainder); checked against the C++ in the probe
    tot = sum(bw)
    n = [int(G * b / tot) for b in bw]
    rem = [G * b / tot - x for b, x in zip(bw, n)]
    for _ in range(G - sum(n)):
        i = max(range(len(bw)), key=lambda j: (rem[j] + 1e-12 * (len(bw) - j)))
        n[i] += 1
        rem[i] = -1
    return n


def olora_ranked(lib, o, wo_a, G, R, dg, bw, flags=FLAG_QUANT, out_dtype=torch.bfloat16):
    """grouped wo_a over a TP split: every rank runs only its groups on its slice of the heads (union == full op)"""
    m = o.shape[0]
    out = torch.zeros(m, G * R, dtype=out_dtype)
    g0 = 0
    for n in split_groups(G, bw):
        if n:
            sub_o = o[:, g0 * dg:(g0 + n) * dg].contiguous()          # this rank's local heads
            sub_w = wo_a[g0 * R:(g0 + n) * R].contiguous()            # this rank's wo_a shard
            sub_out = torch.zeros(m, n * R, dtype=out_dtype)
            k_olora(lib, sub_o, sub_w, m, n, R, dg, n * dg, n * R, sub_out, flags)
            out[:, g0 * R:(g0 + n) * R] = sub_out
        g0 += n
    return out


# ---------------------------------------------------------------------------------------------------------------
# packers (independent of the kernel decoders) -> exact byte layouts claimed in the spec
# ---------------------------------------------------------------------------------------------------------------
def pack_ring_rows(x):          # [n,D] -> [n, D + D/32] uint8   (e4m3 payload ++ e8m0 scales)
    _, codes, sb = act_quant_codes(x, 32)
    return torch.cat([codes, sb], dim=-1)


def pack_cmp_rows(x):           # [n,D] -> [n, D/2 + D/16] uint8 (2 x e2m1 per byte, low nibble first ++ e4m3 scales)
    _, codes, sb = fp4_quant_core(x, 16, torch.float8_e4m3fn)
    pk = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    return torch.cat([pk, sb], dim=-1)


def pack_index_rows(x):         # [n,Di] -> [n, Di/2 + Di/32] (2 x e2m1, e8m0 scale per 32)
    _, codes, sb = fp4_quant_core(x, 32, torch.float8_e8m0fnu)
    pk = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    return torch.cat([pk, sb], dim=-1)


def unpack_ring_rows(b, D):
    return b[..., :D].contiguous().view(torch.float8_e4m3fn).float().reshape(*b.shape[:-1], D // 32, 32) * \
        b[..., D:].contiguous().view(torch.float8_e8m0fnu).float().unsqueeze(-1)


def unpack_cmp_rows(b, D):
    pk = b[..., :D // 2].long()
    codes = torch.stack([pk & 15, pk >> 4], dim=-1).reshape(*b.shape[:-1], D)
    val = torch.where(codes >= 8, -_E2M1[codes & 7], _E2M1[codes & 7])
    sc = b[..., D // 2:].contiguous().view(torch.float8_e4m3fn).float()
    return val.reshape(*b.shape[:-1], D // 16, 16) * sc.unsqueeze(-1)


# ============================================================================================================
# derived layer tables (python twin of ops::assign_shared_sources)
# ============================================================================================================
def assign_sources(sources, ratio):
    out, cur = [-1] * len(ratio), -1
    for L, r in enumerate(ratio):
        if L in sources:
            assert r > 0
            cur = L
        if r:
            assert cur >= 0 and ratio[cur] == r
            out[L] = cur
    return out


# ============================================================================================================
# T1/T2: grouped o_lora projection at the REAL geometry, uneven TP split
# ============================================================================================================
def test_olora_real_geometry(lib, M):
    print("T1 grouped o_lora output projection, real geometry (G=8, R=1024, dg=4096), kernel vs reference einsum")
    G, R, dg = 8, 1024, 4096
    torch.manual_seed(1)
    wo_a = (torch.randn(G * R, dg) / math.sqrt(dg)).to(torch.bfloat16)
    for m in ([1, 5] if QUICK else [1, 3, 9]):
        o = (torch.randn(m, G * dg) * 3).to(torch.bfloat16)
        o[:, 7] = 40.0  # an outlier inside one quant block
        ref_in = o.clone().view(1, m, G, dg)
        M.act_quant(ref_in, M.fp8_block_size, M.scale_fmt, M.scale_dtype, True)       # reference: quantise then einsum
        ref = torch.einsum("bsgd,grd->bsgr", ref_in, wo_a.view(G, R, dg)).reshape(m, G * R)
        for name, bw in (("1 rank", [1.0]), ("TP=3 equal (3/3/2)", [1, 1, 1]), ("TP=3 weighted", [1.0, 1.2, 0.8])):
            t0 = time.time()
            got = olora_ranked(lib, o, wo_a, G, R, dg, bw)
            e = rel_l2(got, ref)
            check(f"o_lora m={m:<2} {name:20s} groups={split_groups(G, bw)}", e < TOL, f"relL2={e:.2e} ({time.time()-t0:.1f}s)")
            RESULTS.setdefault("olora_relL2", []).append(e)
        got32 = olora_ranked(lib, o, wo_a, G, R, dg, [1, 1, 1], out_dtype=torch.float32)
        e32 = rel_l2(got32, torch.einsum("bsgd,grd->bsgr", ref_in.float(), wo_a.float().view(G, R, dg)).reshape(m, G * R))
        check(f"o_lora m={m:<2} fp32 output vs fp32 einsum", e32 < 1e-6, f"relL2={e32:.2e}")
    # quantisation off path (flag 0) == plain block-diagonal GEMV
    o = (torch.randn(2, G * dg)).to(torch.bfloat16)
    got = olora_ranked(lib, o, wo_a, G, R, dg, [1.0], flags=0)
    ref = torch.einsum("bsgd,grd->bsgr", o.view(1, 2, G, dg), wo_a.view(G, R, dg)).reshape(2, G * R)
    check("o_lora quant disabled", rel_l2(got, ref) < TOL, f"relL2={rel_l2(got, ref):.2e}")


# ============================================================================================================
# T3: window index builder vs model.get_window_topk_idxs
# ============================================================================================================
def test_idx_builder(lib, M):
    print("T3 attention index list (sliding window ++ shared compressed list), W=128, vs get_window_topk_idxs")
    W = 128
    cases = [(m, 0) for m in (1, 5, 127, 128, 129, 300)] + [(1, p) for p in (1, 5, 126, 127, 128, 129, 255, 256, 300, 1000)]
    bad = 0
    g = torch.Generator().manual_seed(3)
    for m, sp in cases:
        cmp_w = 0 if (sp == 0 and m == 1) else 7
        cmp_idx = torch.randint(-1, 90, (m, max(cmp_w, 1)), generator=g, dtype=torch.int32)[:, :cmp_w].contiguous()
        base = m if sp == 0 else W                                       # model.py: offset = kv.size(1)
        ref_win = M.get_window_topk_idxs(W, 1, m, sp)[0]
        ref = torch.cat([ref_win, torch.where(cmp_idx >= 0, cmp_idx + base, cmp_idx)], dim=-1)
        out = torch.empty(m, ref.shape[1], dtype=torch.int32)
        rc = lib.vj_attn_idx_build_launch(ptr(out), ptr(cmp_idx) if cmp_w else None, m, sp, W, cmp_w, base, None)
        bad += int(rc != 0 or not torch.equal(out, ref))
    check(f"idx lists identical for {len(cases)} (m,start_pos) cases incl. fill / wrap boundaries", bad == 0, f"mismatching cases={bad}")


# ============================================================================================================
# T4: packed storage bytes (exact row sizes) + decode, bit-exact vs the reference container values
# ============================================================================================================
def test_packed_formats(lib):
    print("T4 packed cache rows: byte sizes and kernel decode vs independent python decoder (bit exact)")
    D = 512
    torch.manual_seed(4)
    x = (torch.randn(37, D) * torch.rand(37, 1) * 20).to(torch.bfloat16)
    x[3] = 0                                   # all-zero row (scale floor path)
    ring, cmp = pack_ring_rows(x), pack_cmp_rows(x)
    check("ring row bytes = D + D/32 = 528", ring.shape[1] == D + D // 32 == 528, f"{ring.shape[1]}")
    check("compressed row bytes = D/2 + D/16 = 288", cmp.shape[1] == D // 2 + D // 16 == 288, f"{cmp.shape[1]}")
    check("index row bytes (Di=128) = Di/2 + Di/32 = 68", pack_index_rows(x[:, :128]).shape[1] == 68)
    idx = torch.arange(0, 37, dtype=torch.int32).view(1, -1)
    for fmt, packed, ref_vals in ((FMT_FP8, ring, unpack_ring_rows(ring, D).reshape(37, D)),
                                  (FMT_FP4, cmp, unpack_cmp_rows(cmp, D).reshape(37, D))):
        out = torch.zeros(1, 37, D, dtype=torch.bfloat16)
        # win = packed rows (fmt) for ring test, cmp = packed rows for compressed test; cmp_base=1000 selects which table
        if fmt == FMT_FP8:
            lib.vj_kv_gather_launch(ptr(packed), None, ptr(idx), ptr(out), 1, 37, D, 1000, FMT_FP8, FMT_FP4, None)
        else:
            idx2 = idx + 1000
            lib.vj_kv_gather_launch(None, ptr(packed), ptr(idx2), ptr(out), 1, 37, D, 1000, FMT_FP8, FMT_FP4, None)
        check(f"gather decode fmt={'fp8/e8m0-32' if fmt == FMT_FP8 else 'fp4/e4m3-16'} bit exact", torch.equal(out[0].float(), ref_vals.to(torch.bfloat16).float()))
    # kernel-side ring write == python packer
    dst = torch.zeros(37, 528, dtype=torch.uint8)
    x = x.contiguous()
    lib.vj_window_ring_write_launch(ptr(x), ptr(dst), 37, D, 0, 0, FMT_FP8, None)
    check("window_ring_write fp8 bytes == python packer", torch.equal(dst, ring))
    dstb = torch.zeros(37, D, dtype=torch.bfloat16)
    lib.vj_window_ring_write_launch(ptr(x), ptr(dstb), 37, D, 0, 0, FMT_BF16, None)
    ref = act_quant_codes(x, 32)[0].to(torch.bfloat16)
    check("window_ring_write bf16 container == act_quant(inplace)", torch.equal(dstb, ref))
    # ring semantics: slot = pos % W, only last W positions of a step survive
    W = 16
    xs = torch.randn(40, D).to(torch.bfloat16)
    rg = torch.zeros(W, D, dtype=torch.bfloat16)
    lib.vj_window_ring_write_launch(ptr(xs), ptr(rg), 40, D, 5, W, FMT_BF16, None)       # positions 5..44
    exp = torch.zeros(W, D, dtype=torch.bfloat16)
    q = act_quant_codes(xs, 32)[0].to(torch.bfloat16)
    for t in range(40):
        if 5 + t >= 45 - W: exp[(5 + t) % W] = q[t]
    check("ring write keeps last W positions at pos % W", torch.equal(rg, exp))


# ============================================================================================================
# T5: full stack parity: real Attention vs delta path (kv sharing, ring, gather, grouped o_lora)
# ============================================================================================================
def make_args(M):
    ratios = (0, 0, 2, 2, 2, 1, 1, 1, 1, 1)      # DS41 shape: two window-only layers, a ratio-2 family, a ratio-1 family
    return M.ModelArgs(max_batch_size=1, max_seq_len=512, dim=128, n_layers=10, n_mtp_layers=0, n_heads=16, q_lora_rank=64,
                       head_dim=64, rope_head_dim=16, o_groups=8, o_lora_rank=32, window_size=128, compress_ratios=ratios,
                       kv_source_layers=(2, 5), index_source_layers=(2, 5, 7, 9), compress_rope_theta=160000.0,
                       original_seq_len=64, rope_theta=10000.0, rope_factor=16, index_n_heads=8, index_head_dim=32, index_topk=16,
                       candidate_source_layer=5, candidate_topk_blocks=4, candidate_block_size=4, norm_eps=1e-20)


def init_params(mod, seed):
    g = torch.Generator().manual_seed(seed)
    for n, p in mod.named_parameters():
        if p.dim() >= 2:
            p.data = (torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1])).to(p.dtype)
        elif "sink" in n:
            p.data = torch.randn(p.shape, generator=g).to(p.dtype)
        else:
            p.data = (1.0 + 0.1 * torch.randn(p.shape, generator=g)).to(p.dtype)


class Env:
    pass


def make_delta_cls(M):
    class Delta(M.Attention):
        """Reference Attention with the delta pieces swapped in: ring write + index list + KV-source indirection + o_lora."""

        def forward(self, x, start_pos):
            env = self.env
            lib, D, W, G = env.lib, self.head_dim, self.window_size, self.n_groups
            bsz, s, _ = x.size()
            assert bsz == 1
            freqs = self.freqs_cis[start_pos:start_pos + s]
            rd = self.rope_head_dim
            qr = self.q_norm(self.wq_a(x))
            q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, D))
            M.apply_rotary_emb(q[..., -rd:], freqs)
            # --- window KV: norm + rope here (base path), quantise + store in OUR kernels ---------------------------
            kv = self.kv_norm(self.wkv(x))
            M.apply_rotary_emb(kv[..., -rd:], freqs)
            src = kv[0].contiguous()
            if start_pos == 0:   # prefill attends over the fresh (quantised) chunk and seeds the ring for decode
                chunk = torch.empty(s, D, dtype=torch.bfloat16)
                lib.vj_window_ring_write_launch(ptr(src), ptr(chunk), s, D, 0, 0, FMT_BF16, None)
                win, win_fmt, cmp_base = chunk, FMT_BF16, s
            ring = self.ring_fp8 if env.packed else self.ring_bf16
            rfmt = FMT_FP8 if env.packed else FMT_BF16
            lib.vj_window_ring_write_launch(ptr(src), ptr(ring), s, D, start_pos, W, rfmt, None)
            if start_pos > 0:
                win, win_fmt, cmp_base = ring, rfmt, W
            # --- compressed part: base path computes/caches (source layers) and the index list; raw positions (offset 0)
            cmp_idx, cmp_w, cmp_cache, cmp_fmt = None, 0, None, FMT_BF16
            if self.compress_ratio:
                QUANT_LOG.clear()
                _kv, idxs = self._compress_kv(x, qr, start_pos, 0)
                if self.is_kv_source and env.packed:        # mirror the freshly written entries into the packed cache
                    lat = [t for (t, bs, sd) in QUANT_LOG if bs == 16 and sd == torch.float8_e4m3fn]
                    if lat:
                        j0 = start_pos // self.compress_ratio
                        env.cmp_packed[self.layer_id][j0:j0 + lat[0].shape[1]] = pack_cmp_rows(lat[0][0].to(torch.bfloat16))
                cmp_idx = idxs[0].contiguous()
                cmp_w = cmp_idx.shape[1]
                # >>> KV-source indirection: the cache comes from the SOURCE layer's table entry, not from this layer
                srcL = env.kv_src[self.layer_id]
                cmp_cache = env.cmp_packed[srcL] if env.packed else env.cmp_bf16[srcL]
                cmp_fmt = FMT_FP4 if env.packed else FMT_BF16
                if env.poison_table:
                    srcL = env.poison_table[self.layer_id]
                    cmp_cache = env.cmp_packed[srcL] if env.packed else env.cmp_bf16[srcL]
            win_w = min(s, W) if start_pos == 0 else W
            idx = torch.empty(s, win_w + cmp_w, dtype=torch.int32)
            assert lib.vj_attn_idx_build_launch(ptr(idx), ptr(cmp_idx) if cmp_w else None, s, start_pos, W, cmp_w, cmp_base, None) == 0
            g = torch.empty(s, win_w + cmp_w, D, dtype=torch.bfloat16)
            assert lib.vj_kv_gather_launch(ptr(win), ptr(cmp_cache), ptr(idx), ptr(g), s, win_w + cmp_w, D, cmp_base, win_fmt, cmp_fmt, None) == 0
            o = attn_from_gathered(q, g.unsqueeze(0), (idx >= 0).unsqueeze(0), self.attn_sink, self.softmax_scale)
            M.apply_rotary_emb(o[..., -rd:], freqs, True)
            # --- grouped low-rank output projection on a TP=3 style split of the groups ---------------------------------
            R = self.o_lora_rank
            oo = olora_ranked(lib, o.reshape(s, -1).contiguous(), self.wo_a.weight.data, G, R, self.n_heads * D // G, env.bw)
            return self.wo_b(oo.unsqueeze(0))

    return Delta


def run_stack(M, lib, prefill, steps, packed, label, poison=None, seed=11):
    args = make_args(M)
    ref = [M.Attention(i, args) for i in range(args.n_layers)]
    for i, a in enumerate(ref): init_params(a, 100 + i)
    Delta = make_delta_cls(M)
    dl = [Delta(i, args) for i in range(args.n_layers)]
    for i, a in enumerate(dl):
        a.load_state_dict(ref[i].state_dict())
        a.freqs_cis = ref[i].freqs_cis
    env = Env()
    env.lib, env.packed, env.bw = lib, packed, [1.0, 1.0, 1.0]
    env.kv_src = assign_sources(set(args.kv_source_layers), list(args.compress_ratios))
    env.poison_table = poison
    env.cmp_bf16 = {L: dl[L].compress_kv_cache[0] for L in args.kv_source_layers}
    env.cmp_packed = {L: torch.zeros(args.max_seq_len // args.compress_ratios[L], 288, dtype=torch.uint8) for L in args.kv_source_layers}
    for a in dl:
        a.env = env
        a.ring_bf16 = torch.zeros(args.window_size, args.head_dim, dtype=torch.bfloat16)
        a.ring_fp8 = torch.zeros(args.window_size, args.head_dim + args.head_dim // 32, dtype=torch.uint8)
    g = torch.Generator().manual_seed(seed)
    worst, worst_at, ring_bad, n_cmp = 0.0, None, 0, 0
    t0 = time.time()
    pos = 0
    for step, m in enumerate([prefill] + [1] * steps):
        xs = [(torch.randn(1, m, args.dim, generator=g)).to(torch.bfloat16) for _ in range(args.n_layers)]
        outs_ref = [ref[i](xs[i], pos) for i in range(args.n_layers)]        # reference stack (writes shared_attn as it goes)
        outs_dl = [dl[i](xs[i], pos) for i in range(args.n_layers)]
        for i in range(args.n_layers):
            e = rel_l2(outs_dl[i], outs_ref[i])
            if e > worst: worst, worst_at = e, (step, i)
        pos += m
        # cache contents: ring (decoded) must equal the reference's ring bit for bit
        for i in range(args.n_layers):
            r = ref[i].window_kv_cache[0].float()
            d = unpack_ring_rows(dl[i].ring_fp8, args.head_dim).reshape(args.window_size, -1) if packed else dl[i].ring_bf16.float()
            ring_bad += int(not torch.equal(r, d.to(torch.bfloat16).float()))
        if packed:
            for L in args.kv_source_layers:
                n = pos // args.compress_ratios[L]
                dec = unpack_cmp_rows(env.cmp_packed[L][:n], args.head_dim).reshape(n, -1)
                n_cmp += int(not torch.equal(dec.to(torch.bfloat16).float(), ref[L].compress_kv_cache[0, :n].float()))
    return dict(label=label, worst=worst, worst_at=worst_at, ring_bad=ring_bad, cmp_bad=n_cmp, secs=time.time() - t0, tokens=pos)


def test_stack(M, lib):
    print("T5 stack parity vs real Attention (10 layers: kv sources 2,5; index sources 2,5,7,9; candidates from 5; o_groups=8 on a 3/3/2 split)")
    scenarios = [("prefill 150 (>W) + 6 decode, bf16 container caches", 150, 6, False),
                 ("prefill 150 (>W) + 6 decode, PACKED fp8 ring / fp4 compressed caches", 150, 6, True)]
    if not QUICK:
        scenarios.append(("prefill 40 (<W) + 100 decode (ring fills then wraps), bf16", 40, 100, False))
    for label, pf, st, packed in scenarios:
        r = run_stack(M, lib, pf, st, packed, label)
        RESULTS.setdefault("stack", []).append(r)
        check(f"{label}", r["worst"] < TOL and r["ring_bad"] == 0 and r["cmp_bad"] == 0,
              f"worst relL2={r['worst']:.2e} at (step,layer)={r['worst_at']}, ring mismatches={r['ring_bad']}, packed-cache mismatches={r['cmp_bad']}, {r['secs']:.0f}s")
    # negative control: a consumer that reads the WRONG source layer's cache must be detected
    wrong = {L: (5 if L < 5 else 2) for L in range(10)}      # swap the two source families
    r = run_stack(M, lib, 150, 1, False, "poisoned kv_source table", poison=wrong)
    check("negative control: wrong kv_source table is detected (relL2 >> tol)", r["worst"] > 1e-2, f"worst relL2={r['worst']:.2e}")


# ============================================================================================================
# T6: candidate selection ABI (two-level top-k) -- block list <-> bool mask
# ============================================================================================================
def test_candidates(M):
    print("T6 candidate blocks: reference mask == mask rebuilt from the compact (block ids) form the indexer kernel should publish")
    g = torch.Generator().manual_seed(6)
    bad = 0
    for width, bs, topk, clen in ((100, 8, 9, 100), (257, 8, 2048, 257), (64, 8, 5, 31), (1000, 8, 40, 777)):
        logits = torch.randn(3, width, generator=g)
        logits[:, clen:] = -torch.inf
        cl = torch.full((3, 1), clen)
        mask = M.select_candidate_blocks(logits, cl, topk, bs)
        nb = -(-width // bs)
        blk = F.pad(logits, (0, -width % bs), value=-torch.inf).unflatten(-1, (-1, bs)).amax(-1)
        last = (clen - 1) // bs
        blk[:, last] = torch.inf
        top = blk.topk(min(topk, nb), dim=-1)
        ids = [sorted(i.tolist() for i, v in zip(top.indices[r], top.values[r]) if v > -torch.inf) for r in range(3)]
        rebuilt = torch.zeros(3, nb, dtype=torch.bool)
        for r in range(3):
            rebuilt[r, [x for x in (top.indices[r][top.values[r] > -torch.inf]).tolist()]] = True
        rebuilt = rebuilt.repeat_interleave(bs, -1)[..., :width]
        bad += int(not torch.equal(rebuilt, mask))
    check("candidate mask == block-id list expansion (4 shapes, pinned newest block)", bad == 0)


# ============================================================================================================
# T7: C++ IR helpers + from_safetensors on the real tensor names (probe output produced by run_probe.sh)
# ============================================================================================================
def test_ir_probe(real_cfg):
    print("T7 patched IR (ops::assign_shared_sources / split_o_groups / from_safetensors) vs python derivation")
    pj = os.path.join(BUILD, "probe_patched.json")
    if not os.path.exists(pj):
        check("probe_patched.json present (run run_probe.sh)", False)
        return
    p = json.load(open(pj))
    ratio = real_cfg["compress_ratios"][:real_cfg["num_hidden_layers"]]
    kv = assign_sources(set(real_cfg["kv_source_layer_ids"]), ratio)
    ix = assign_sources(set(real_cfg["index_source_layer_ids"]), ratio)
    check("C++ attn_kv_source_layer_id == python", p["kv_source"] == kv)
    check("C++ attn_index_source_layer_id == python", p["index_source"] == ix)
    check("C++ compress ratios == config", p["compress_ratio"] == ratio)
    check("C++ scalar fields", (p["o_groups"], p["o_lora_rank"], p["sliding_window"], p["compress_rope_theta"], p["candidate_source_layer_id"],
                                p["candidate_topk_blocks"], p["candidate_block_size"]) ==
          (real_cfg["o_groups"], real_cfg["o_lora_rank"], real_cfg["sliding_window"], real_cfg["compress_rope_theta"],
           real_cfg["candidate_source_layer_id"], real_cfg["candidate_topk_blocks"], real_cfg["candidate_block_size"]))
    exp_mixer = [2 if L in real_cfg["kv_source_layer_ids"] else 3 for L in range(real_cfg["num_hidden_layers"])]
    check("C++ mixer kinds: Hca at kv sources, Mla elsewhere (40/40 latent)", p["mixer"] == exp_mixer)
    b = json.load(open(os.path.join(BUILD, "probe_base.json")))
    RESULTS["baseline_latent_layers"] = sum(m in (2, 3) for m in b["mixer"])
    RESULTS["patched_latent_layers"] = sum(m in (2, 3) for m in p["mixer"])


# ============================================================================================================
# T8: KV bytes / token and context budget
# ============================================================================================================
GIB = 1024 ** 3


def kv_accounting(c, M):
    n, W, D, Di = c["num_hidden_layers"], c["sliding_window"], c["head_dim"], c["index_head_dim"]
    ratio = c["compress_ratios"][:n]
    srcs = c["kv_source_layer_ids"]
    # row sizes are MEASURED from the packers on a real-width row, not typed in
    z = torch.randn(1, D).to(torch.bfloat16)
    ring_row, cmp_row = pack_ring_rows(z).shape[1], pack_cmp_rows(z).shape[1]
    idx_row = pack_index_rows(torch.randn(1, Di).to(torch.bfloat16)).shape[1]
    out = {"ring_row_B": ring_row, "cmp_row_B": cmp_row, "idx_row_B": idx_row}
    fmts = {"packed (fp8 ring, fp4 compressed, fp4 index)": (ring_row, cmp_row, idx_row),
            "bf16 containers (what model.py allocates)": (2 * D, 2 * D, 2 * Di)}
    out["formats"] = {}
    for name, (rr, cr, ir) in fmts.items():
        per_tok_shared = sum(cr / ratio[L] + ir / ratio[L] for L in srcs)                  # owners only
        per_tok_unshared = sum(cr / ratio[L] + ir / ratio[L] for L in range(n) if ratio[L])  # every compressed layer owns a cache
        win = n * W * rr                                                                    # every layer keeps a ring (never shared)
        state = sum(2 * ratio[L] * D * 4 for L in srcs if ratio[L] > 1)                    # compressor kv_state+score_state fp32
        out["formats"][name] = dict(per_token_shared=per_tok_shared, per_token_unshared=per_tok_unshared,
                                    cmp_only_shared=sum(cr / ratio[L] for L in srcs), idx_only_shared=sum(ir / ratio[L] for L in srcs),
                                    window_fixed=win, compressor_state_fixed=state, fixed=win + state,
                                    reduction=per_tok_unshared / per_tok_shared)
    return out


def context_budget(acc, c, budget_bytes, fixed_copies):
    """tokens that fit: (budget - fixed_copies * fixed) / per-token bytes. `fixed` (the 40 window rings + compressor state)
    is replicated on every GPU that runs attention; the per-token compressed/index cache exists once in total when it is
    sequence-sharded, or once per GPU when replicated (then budget is per GPU and fixed_copies = 1)."""
    return {name: dict(by_memory=int((budget_bytes - fixed_copies * f["fixed"]) // f["per_token_shared"]), model_max=c["max_position_embeddings"])
            for name, f in acc["formats"].items()}


def test_bytes(M, real_cfg):
    print("T8 KV bytes/token (exact) + cross-check against the allocations model.py makes at the real config")
    c = real_cfg
    acc = kv_accounting(c, M)
    RESULTS["kv"] = acc
    pk = acc["formats"]["packed (fp8 ring, fp4 compressed, fp4 index)"]
    bf = acc["formats"]["bf16 containers (what model.py allocates)"]
    check("packed: compressed KV = 3x144 + 288 = 720 B/token", pk["cmp_only_shared"] == 720, f"{pk['cmp_only_shared']}")
    check("packed: index K = 3x34 + 68 = 170 B/token", pk["idx_only_shared"] == 170, f"{pk['idx_only_shared']}")
    check("packed total 890 B/token", pk["per_token_shared"] == 890)
    check("packed fixed: 40 rings x 128 x 528 + 3 compressor states = 2,727,936 B", pk["fixed"] == 40 * 128 * 528 + 3 * 8192, f"{pk['fixed']}")
    # cross-check vs the reference allocations (meta device: shapes only, no memory)
    try:
        ks = json.load(open(os.path.join(REF, "inference", "config.json")))
        names = set(M.ModelArgs.__dataclass_fields__)
        args = M.ModelArgs(**{k: v for k, v in ks.items() if k in names})
        args.max_batch_size, args.max_seq_len = 1, 65536
        with torch.device("meta"):
            layers = [M.Attention(i, args) for i in range(args.n_layers)]
        tok = lambda b: b.numel() / args.max_seq_len
        cmp_e = sum(l.compress_kv_cache.numel() for l in layers if l.is_kv_source) / args.max_seq_len
        idx_e = sum(l.indexer.k_cache.numel() for l in layers if l.indexer is not None and l.indexer.owns_k) / args.max_seq_len
        win_e = sum(l.window_kv_cache.numel() for l in layers)
        n_alloc_cmp = sum(1 for l in layers if hasattr(l, "compress_kv_cache"))
        check("model.py allocates compressed KV only on kv_source layers", n_alloc_cmp == 4, f"{n_alloc_cmp} layers")
        check("model.py compressed-KV elems/token == formula (1280)", cmp_e == pk["cmp_only_shared"] / (pk["cmp_only_shared"] / 1280) and cmp_e == 1280, f"{cmp_e}")
        check("model.py index-K elems/token == 320", idx_e == 320, f"{idx_e}")
        check("model.py window elems == 40 x 128 x 512", win_e == 40 * 128 * 512, f"{win_e}")
        RESULTS["kv"]["reference_alloc_elems_per_token"] = dict(compressed=cmp_e, index=idx_e, window_fixed=win_e)
    except Exception as e:  # pragma: no cover
        check("meta-device cross-check of model.py allocations", False, repr(e))
    bud = {}
    for label, B, rep in (("A: 9.4 GiB TOTAL, cache sequence-sharded over 3 GPUs", 9.4 * GIB, 3),
                          ("B: 9.4 GiB PER GPU, full cache copy on each (head-TP)", 9.4 * GIB, 1),
                          ("C: 9.4 GiB PER GPU, cache sequence-sharded (28.2 GiB)", 28.2 * GIB, 3)):
        bud[label] = context_budget(acc, c, B, rep)
    RESULTS["budget"] = bud
    mx = c["max_position_embeddings"]
    at_max = {k: (v["per_token_shared"] * mx + v["fixed"]) / GIB for k, v in acc["formats"].items()}
    RESULTS["gib_at_model_max"] = at_max
    for label, r in bud.items():
        for fmt, v in r.items():
            print(f"      {label:58s} | {fmt[:22]:22s} -> {v['by_memory']:>12,} tokens by memory (model max {v['model_max']:,})")
    check("full 1,048,576-token context fits the 9.4 GiB budget in every layout", all(v["by_memory"] >= mx for r in bud.values() for v in r.values()))
    for k, g in at_max.items():
        print(f"      KV at 1,048,576 tokens, {k[:30]:30s}: {g:.3f} GiB (replicated copy)")


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    torch.set_default_dtype(torch.bfloat16)
    M = import_reference()
    real_cfg = json.load(open(os.path.join(REF, "config.json")))["text_config"]
    lib = build_emu()
    test_idx_builder(lib, M)
    test_packed_formats(lib)
    test_olora_real_geometry(lib, M)
    test_candidates(M)
    test_ir_probe(real_cfg)
    test_bytes(M, real_cfg)
    test_stack(M, lib)
    RESULTS["tolerance_relL2"] = TOL
    RESULTS["seconds"] = time.time() - t0
    json.dump(RESULTS, open(os.path.join(BUILD, "parity_results.json"), "w"), indent=1, default=str)
    n = len(RESULTS["checks"]); nf = sum(not c["ok"] for c in RESULTS["checks"])
    print(f"\n{n - nf}/{n} checks passed in {time.time() - t0:.0f}s   (results: build/parity_results.json)")
    sys.exit(1 if RESULTS.get("failed") else 0)


if __name__ == "__main__":
    main()
