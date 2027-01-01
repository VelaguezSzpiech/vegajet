#!/usr/bin/env python3
"""Equivalence + speed test: w23's per-block VJ GEMM cores vs a chunked-bmm rewrite.

The rewrite keeps w23's exact accumulation order (block j is added as
  acc += s*asc*(dot_j - z*sx)  for sub4, resp.  acc += dot_j*asc*s  for q4)
and only batches the independent 32-wide block dot products through bmm,
the same structure kernel_cpu._blocked_gemm uses. Equality must be exact.
"""
import sys
import time

sys.path.insert(0, "/srv/dev-bulk/builds/vj-ds41-1214/w23-real-w4-kl-ablation")
sys.dont_write_bytecode = True

import importlib.util

import torch

spec = importlib.util.spec_from_file_location(
    "w23ref", "/srv/dev-bulk/builds/vj-ds41-1214/w23-real-w4-kl-ablation/run_real_w4_ablation.py")
w23 = importlib.util.module_from_spec(spec)
sys.modules["w23ref"] = w23
spec.loader.exec_module(w23)


def q4_gemm_fast(x, codes, scales, chunk=16):
    m, k = x.shape
    n = codes.shape[0]
    nb = k // 32
    ac, asc = w23.act_q4(x)
    a3 = ac.transpose(0, 1).contiguous().float()
    w3 = codes.view(n, nb, 32).permute(1, 2, 0)
    acc = torch.zeros(m, n, dtype=torch.float32)
    for k0 in range(0, nb, chunk):
        part = torch.bmm(a3[k0:k0 + chunk], w3[k0:k0 + chunk].float())
        for j in range(part.size(0)):
            b = k0 + j
            acc += part[j] * asc[:, b, None] * scales[:, b].float()[None, :]
    return acc.to(torch.bfloat16)


def sub4_gemm_fast(x, codes, scale, zero, bits, group=64, chunk=16):
    m, k = x.shape
    n = codes.shape[0]
    nb = k // 32
    ac, asc = w23.act_q4(x)
    a3 = ac.transpose(0, 1).contiguous().float()
    w3 = codes.view(n, nb, 32).permute(1, 2, 0)
    sx = ac.sum(-1).float().transpose(0, 1).contiguous()  # [nb, m]
    acc = torch.zeros(m, n, dtype=torch.float32)
    for k0 in range(0, nb, chunk):
        part = torch.bmm(a3[k0:k0 + chunk], w3[k0:k0 + chunk].float())
        for j in range(part.size(0)):
            b = k0 + j
            gi = b // 2
            s = scale[:, gi].float()[None, :]
            z = zero[:, gi].float()[None, :]
            acc += s * asc[:, b, None] * (part[j] - z * sx[b][:, None])
    return acc.to(torch.bfloat16)


def q4_gemm_fast2(x, codes, scales, chunk=16):
    m, k = x.shape
    n = codes.shape[0]
    nb = k // 32
    ac, asc = w23.act_q4(x)
    a3 = ac.transpose(0, 1).contiguous().float()
    w3 = codes.view(n, nb, 32).permute(1, 2, 0).contiguous()  # one upfront strided copy
    acc = torch.zeros(m, n, dtype=torch.float32)
    for k0 in range(0, nb, chunk):
        part = torch.bmm(a3[k0:k0 + chunk], w3[k0:k0 + chunk].float())
        for j in range(part.size(0)):
            b = k0 + j
            acc += part[j] * asc[:, b, None] * scales[:, b].float()[None, :]
    return acc.to(torch.bfloat16)


def sub4_gemm_fast2(x, codes, scale, zero, bits, group=64, chunk=16):
    m, k = x.shape
    n = codes.shape[0]
    nb = k // 32
    ac, asc = w23.act_q4(x)
    a3 = ac.transpose(0, 1).contiguous().float()
    w3 = codes.view(n, nb, 32).permute(1, 2, 0).contiguous()
    sx = ac.sum(-1).float().transpose(0, 1).contiguous()
    acc = torch.zeros(m, n, dtype=torch.float32)
    for k0 in range(0, nb, chunk):
        part = torch.bmm(a3[k0:k0 + chunk], w3[k0:k0 + chunk].float())
        for j in range(part.size(0)):
            b = k0 + j
            gi = b // 2
            s = scale[:, gi].float()[None, :]
            z = zero[:, gi].float()[None, :]
            acc += s * asc[:, b, None] * (part[j] - z * sx[b][:, None])
    return acc.to(torch.bfloat16)


def bench(fn, *args, n=2):
    fn(*args)
    t = time.monotonic()
    for _ in range(n):
        out = fn(*args)
    return out, (time.monotonic() - t) / n


def main():
    torch.set_num_threads(8)
    torch.manual_seed(0)
    print("== equality + speed: expert-shaped GEMMs (m=16 / m=1) ==")
    for k, n, m in [(5120, 2304, 16), (2304, 5120, 16), (5120, 2304, 1), (2304, 5120, 1)]:
        x = torch.randn(m, k) * 3
        for bits in (2, 3):
            codes, sc, z = w23.pack_sub4(torch.randn(n, k) * 0.05, bits, 64)
            ref, t_ref = bench(w23.sub4_gemm_core, x, codes, sc, z, bits, 64, n=1)
            got, t_got = bench(sub4_gemm_fast, x, codes, sc, z, bits, 64, n=1)
            same = torch.equal(ref, got)
            d = (ref.float() - got.float()).abs().max().item() if not same else 0.0
            got2, t_got2 = bench(sub4_gemm_fast2, x, codes, sc, z, bits, 64, n=1)
            print(f"  sub4 bits={bits} k={k} n={n} m={m}: equal={same}/{torch.equal(ref, got2)} "
                  f"maxdiff={d:.3e} w23={t_ref*1e3:8.1f}ms fast={t_got*1e3:8.1f}ms fast2={t_got2*1e3:8.1f}ms "
                  f"speedup={t_ref/max(t_got,1e-9):5.2f}x/{t_ref/max(t_got2,1e-9):5.2f}x")
    for k, n, m in [(1280, 32768, 16), (8192, 5120, 16), (1280, 32768, 1), (5120, 2304, 16)]:
        x = torch.randn(m, k) * 3
        codes, sc = w23.pack_q4(torch.randn(n, k) * 0.05)
        ref, t_ref = bench(w23.q4_gemm_core, x, codes, sc, n=1)
        got, t_got = bench(q4_gemm_fast, x, codes, sc, n=1)
        same = torch.equal(ref, got)
        d = (ref.float() - got.float()).abs().max().item() if not same else 0.0
        got2, t_got2 = bench(q4_gemm_fast2, x, codes, sc, n=1)
        print(f"  q4    k={k} n={n} m={m}: equal={same}/{torch.equal(ref, got2)} maxdiff={d:.3e} "
              f"w23={t_ref*1e3:8.1f}ms fast={t_got*1e3:8.1f}ms fast2={t_got2*1e3:8.1f}ms "
              f"speedup={t_ref/max(t_got,1e-9):5.2f}x/{t_ref/max(t_got2,1e-9):5.2f}x")


if __name__ == "__main__":
    main()
