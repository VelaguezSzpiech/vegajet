#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""C5 numerical audit + C6 GPU kernel profiler on MI50 (card 0 inside gpuq).

Compares vegajet-vllm-plugin directly against stock gfx906-vllm `_fused_moe_gguf`
(and its individual sub-ops) on exact Qwen4-35B-A3B TP=2 shapes (D=2048, inter=256,
top_k=8) across all 3 real quant pairs (Q4_K+Q6_K, Q5_K+Q5_K, Q4_K+Q5_K).
"""
from __future__ import annotations

import ctypes
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from vegajet_vllm_plugin.native import (
    HSACO_PATH,
    _get_lib,
    _get_workspace,
    ensure_hip_module_loaded,
    hip_launch_moe,
)

# GGML block byte sizes (256 weights per superblock)
BLK_BYTES = {12: 144, 13: 176, 14: 210}
QUANT_NAMES = {12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}


def make_valid_kquant_weights(
    num_experts: int, rows: int, cols: int, qtype: int, seed: int
) -> torch.Tensor:
    """Create realistic valid GGML K-quant weight tensors (finite small FP16 scales)."""
    rng = np.random.default_rng(seed)
    nblk = cols // 256
    bb = BLK_BYTES[qtype]
    raw = rng.integers(0, 256, size=(num_experts, rows, nblk, bb), dtype=np.uint8)
    # Set realistic small positive FP16 scales (0.0002..0.001) matching real GGUF weights so outputs are O(1)
    scales_f16 = rng.uniform(0.0002, 0.001, size=(num_experts, rows, nblk, 2)).astype(np.float16)
    scales_u8 = scales_f16.view(np.uint8).reshape(num_experts, rows, nblk, 4)
    if qtype in (12, 13):  # Q4_K / Q5_K: d at 0..1, dmin at 2..3
        raw[:, :, :, 0:4] = scales_u8
    elif qtype == 14:  # Q6_K: d at 208..209
        raw[:, :, :, 208:210] = scales_u8[:, :, :, 0:2]
    arr = raw.reshape(num_experts, rows, nblk * bb)
    return torch.from_numpy(arr).cuda()


def time_fn_hip_events(fn, warmup: int = 20, iters: int = 100) -> dict:
    keep = None
    for _ in range(warmup):
        keep = fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    t0 = time.perf_counter()
    for i in range(iters):
        starts[i].record()
        keep = fn()
        ends[i].record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    del keep
    ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    ms.sort()
    return {
        "median_us": round(statistics.median(ms) * 1000.0, 2),
        "mean_us": round(statistics.mean(ms) * 1000.0, 2),
        "p95_us": round(ms[int(0.95 * iters)] * 1000.0, 2),
        "min_us": round(ms[0] * 1000.0, 2),
        "wall_per_iter_us": round((t1 - t0) * 1e6 / iters, 2),
    }


def time_graphed(fn, warmup: int = 10, iters: int = 200) -> dict:
    # Warmup outside capture
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    t0 = time.perf_counter()
    for i in range(iters):
        starts[i].record()
        g.replay()
        ends[i].record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    ms.sort()
    return {
        "median_us": round(statistics.median(ms) * 1000.0, 2),
        "p95_us": round(ms[int(0.95 * iters)] * 1000.0, 2),
        "min_us": round(ms[0] * 1000.0, 2),
        "wall_per_iter_us": round((t1 - t0) * 1e6 / iters, 2),
    }


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    af = a.float()
    bf = b.float()
    d = (af - bf).abs()
    denom = bf.norm().item() + 1e-12
    rel_l2 = (af - bf).norm().item() / denom
    cos = torch.nn.functional.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item()
    # FP16 ULP check
    a_u16 = a.to(torch.float16).view(torch.int16).int()
    b_u16 = b.to(torch.float16).view(torch.int16).int()
    ulp_diff = (a_u16 - b_u16).abs()
    return {
        "max_abs": round(d.max().item(), 6),
        "mean_abs": round(d.mean().item(), 6),
        "p99_abs": round(torch.quantile(d.flatten(), 0.99).item(), 6),
        "rel_l2": round(rel_l2, 6),
        "cosine_sim": round(cos, 8),
        "exact_fp16_pct": round((ulp_diff == 0).float().mean().item() * 100.0, 2),
        "within_1ulp_pct": round((ulp_diff <= 1).float().mean().item() * 100.0, 2),
        "max_ulp_fp16": int(ulp_diff.max().item()),
    }


def main() -> None:
    os.environ["VEGAJET_OP"] = "0"  # ensure we can call stock directly
    from vllm.model_executor.layers.quantization.gguf import _fused_moe_gguf as stock_moe

    device = torch.device("cuda:0")
    ensure_hip_module_loaded(0)
    print(f"Device: {torch.cuda.get_device_name(0)}", flush=True)

    D = 2048
    inter = 256
    num_experts = 64  # realistic subset (fits easily in VRAM; full Qwen4 has 256 experts)
    top_k = 8

    quant_pairs = [(12, 14), (13, 13), (12, 13)]
    report = {
        "device": torch.cuda.get_device_name(0),
        "shape": {"D": D, "inter": inter, "num_experts": num_experts, "top_k": top_k},
        "numerical_audit": [],
        "profile": [],
    }

    for w13_t, w2_t in quant_pairs:
        label = f"{QUANT_NAMES[w13_t]}+{QUANT_NAMES[w2_t]}"
        w1 = make_valid_kquant_weights(num_experts, 2 * inter, D, w13_t, seed=100 + w13_t)
        w2 = make_valid_kquant_weights(num_experts, D, inter, w2_t, seed=200 + w2_t)

        # ---- C5 Numerical Audit (M=1, 4) ----
        for M in (1, 4):
            torch.manual_seed(42 + M)
            x = torch.randn((M, D), dtype=torch.float16, device=device) * 0.5
            topk_ids = torch.randint(0, num_experts, (M, top_k), dtype=torch.int32, device=device)
            topk_weights = torch.softmax(torch.randn((M, top_k), dtype=torch.float32, device=device), dim=-1)

            meta = {
                "M": M, "D": D, "inter": inter, "num_experts": num_experts,
                "top_k": top_k, "w13_type": w13_t, "w2_type": w2_t, "dtype_code": 1,
            }

            s1 = stock_moe(x, w1, w2, topk_weights, topk_ids, w13_t, w2_t, "silu")
            s2 = stock_moe(x, w1, w2, topk_weights, topk_ids, w13_t, w2_t, "silu")
            v1, _ = hip_launch_moe(torch, x, w1, w2, topk_ids, topk_weights, meta, max_tokens=16)
            v2, _ = hip_launch_moe(torch, x, w1, w2, topk_ids, topk_weights, meta, max_tokens=16)
            torch.cuda.synchronize()

            entry = {
                "pair": label,
                "M": M,
                "stock_vs_stock": diff_stats(s1, s2),
                "vj_vs_vj": diff_stats(v1, v2),
                "vj_vs_stock": diff_stats(v1, s1),
            }
            report["numerical_audit"].append(entry)
            print(
                f"[C5 {label} M={M}] stock_rep={entry['stock_vs_stock']['max_abs']} "
                f"vj_rep={entry['vj_vs_vj']['max_abs']} "
                f"vj_vs_stock: max_abs={entry['vj_vs_stock']['max_abs']} "
                f"rel_l2={entry['vj_vs_stock']['rel_l2']} "
                f"exact_fp16={entry['vj_vs_stock']['exact_fp16_pct']}% "
                f"<=1ulp={entry['vj_vs_stock']['within_1ulp_pct']}%",
                flush=True,
            )

        # ---- C6 Profile (M=1, 2, 4, 8, 16) ----
        for M in (1, 2, 4, 8, 16):
            torch.manual_seed(77 + M)
            x = torch.randn((M, D), dtype=torch.float16, device=device) * 0.5
            topk_ids = torch.randint(0, num_experts, (M, top_k), dtype=torch.int32, device=device)
            topk_weights = torch.softmax(torch.randn((M, top_k), dtype=torch.float32, device=device), dim=-1)
            meta = {
                "M": M, "D": D, "inter": inter, "num_experts": num_experts,
                "top_k": top_k, "w13_type": w13_t, "w2_type": w2_t, "dtype_code": 1,
            }

            stock_eager = time_fn_hip_events(
                lambda: stock_moe(x, w1, w2, topk_weights, topk_ids, w13_t, w2_t, "silu"),
                warmup=15, iters=60,
            )
            vj_eager = time_fn_hip_events(
                lambda: hip_launch_moe(torch, x, w1, w2, topk_ids, topk_weights, meta, max_tokens=16),
                warmup=15, iters=60,
            )
            stock_graph = None
            vj_graph = None
            if M <= 8:
                try:
                    stock_graph = time_graphed(
                        lambda: stock_moe(x, w1, w2, topk_weights, topk_ids, w13_t, w2_t, "silu"),
                        warmup=10, iters=120,
                    )
                except Exception as exc:
                    stock_graph = {"error": str(exc)}
                vj_graph = time_graphed(
                    lambda: hip_launch_moe(torch, x, w1, w2, topk_ids, topk_weights, meta, max_tokens=16),
                    warmup=10, iters=120,
                )

            # Theoretical weight bytes touched (upper bound assuming unique experts per token)
            w1_bytes = M * top_k * (2 * inter) * (D // 256) * BLK_BYTES[w13_t]
            w2_bytes = M * top_k * D * (inter // 256) * BLK_BYTES[w2_t]
            total_w_bytes = w1_bytes + w2_bytes
            vj_us = vj_graph["median_us"] if isinstance(vj_graph, dict) and "median_us" in vj_graph else vj_eager["median_us"]
            st_us = stock_graph["median_us"] if isinstance(stock_graph, dict) and "median_us" in stock_graph else stock_eager["median_us"]
            bw_vj_gbs = round(total_w_bytes / (vj_us * 1e-6) / 1e9, 1)
            bw_st_gbs = round(total_w_bytes / (st_us * 1e-6) / 1e9, 1)
            speedup_graph = round(st_us / vj_us, 3)

            row = {
                "pair": label,
                "M": M,
                "weight_bytes": total_w_bytes,
                "stock_eager": stock_eager,
                "vj_eager": vj_eager,
                "stock_graph": stock_graph,
                "vj_graph": vj_graph,
                "eff_bw_stock_gbs": bw_st_gbs,
                "eff_bw_vj_gbs": bw_vj_gbs,
                "graph_speedup_x": speedup_graph,
            }
            report["profile"].append(row)
            print(
                f"[C6 {label} M={M:2d}] stock_graph={st_us:7.1f}us ({bw_st_gbs:5.1f} GB/s) "
                f"vj_graph={vj_us:7.1f}us ({bw_vj_gbs:5.1f} GB/s) "
                f"ratio={speedup_graph:.3f}x | eager: st={stock_eager['median_us']}us vj={vj_eager['median_us']}us",
                flush=True,
            )

    out_path = Path("/srv/dev-bulk/builds/vj-product-8h-20261213-1125Z/evidence/diag-c5-c6-baseline.json")
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
