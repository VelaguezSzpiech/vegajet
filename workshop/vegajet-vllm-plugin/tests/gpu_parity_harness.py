#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Fast standalone GPU parity & HIP graph-replay harness for vegajet-vllm-plugin.

Run ONLY under exclusive gpuq + tools/rig_queue.sh supervision!
Tests:
  1. All 4 real Qwen4-35B-A3B quant mixes (Q4_K/Q5_K, Q4_K/Q6_K, Q5_K/Q5_K, Q5_K/Q6_K)
     at exact TP=2 local shape (D=2048, inter=256, top_k=8) for M=1 and M=4 vs CPU oracle.
  2. Non-default HIP stream execution.
  3. HIP graph capture & replay with changing inputs at stable device addresses (exact match vs eager).
  4. Out-of-range expert ID guard (-1, num_experts+5 -> zeroed safely).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import vegajet_vllm_plugin as vj
from vegajet_vllm_plugin.native import hip_launch_moe
from vegajet_vllm_plugin.validator import validate_moe_call


def _make_valid_kquant(rng: np.random.Generator, shape_er: tuple[int, int], cols: int, qtype: int) -> np.ndarray:
    blk = {12: 144, 13: 176, 14: 210}[qtype]
    nsbk = cols // 256
    arr = rng.integers(0, 256, size=(shape_er[0], shape_er[1], nsbk, blk), dtype=np.uint8)
    scales = rng.uniform(0.0005, 0.003, size=(shape_er[0], shape_er[1], nsbk)).astype(np.float16).view(np.uint8)
    if qtype in (12, 13):
        arr[..., 0:2] = scales.reshape(shape_er[0], shape_er[1], nsbk, 2)
        arr[..., 2:4] = scales.reshape(shape_er[0], shape_er[1], nsbk, 2)
    else:
        arr[..., 208:210] = scales.reshape(shape_er[0], shape_er[1], nsbk, 2)
    return arr.reshape(shape_er[0], shape_er[1], nsbk * blk)


def main() -> None:
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "No ROCm/HIP device available"
    dev = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)
    print(f"GPU Parity Harness on {dev_name} ({dev})")

    rng = np.random.default_rng(20261213)
    E, D, inter, top_k = 16, 2048, 256, 8
    results = []

    # 1. Parity across all 4 Qwen4-35B-A3B quant mixes & M=1,4
    for w13_type, w2_type in [(12, 13), (12, 14), (13, 13), (13, 14)]:
        w13_np = _make_valid_kquant(rng, (E, 2 * inter), D, w13_type)
        w2_np = _make_valid_kquant(rng, (E, D), inter, w2_type)
        w13_g = torch.from_numpy(w13_np).to(dev)
        w2_g = torch.from_numpy(w2_np).to(dev)

        for M in (1, 4):
            x_np = rng.standard_normal((M, D)).astype(np.float32) * 0.2
            ids_np = rng.integers(0, E, size=(M, top_k), dtype=np.int32)
            wts_np = rng.uniform(0.05, 0.3, size=(M, top_k)).astype(np.float32)

            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                x_g = torch.from_numpy(x_np).to(dev, dtype=dtype)
                ref = vj.cpu_moe_oracle(
                    x_g.float().cpu().numpy(), w13_np, w2_np, ids_np, wts_np, w13_type, w2_type
                )
                ref_cast = torch.from_numpy(ref).to(dtype=dtype).float().numpy()
                ids_g = torch.from_numpy(ids_np).to(dev)
                wts_g = torch.from_numpy(wts_np).to(dev)
                ok, reason, meta = validate_moe_call(
                    x_g, w13_g, w2_g, wts_g, ids_g, w13_type, w2_type, "silu", False, False, 4
                )
                assert ok, f"validator rejected valid input: {reason}"
                out_g, sha = hip_launch_moe(torch, x_g, w13_g, w2_g, ids_g, wts_g, meta, 4)
                torch.cuda.synchronize()
                got = out_g.float().cpu().numpy()
                assert np.all(np.isfinite(got)), f"non-finite output for {w13_type}/{w2_type} M={M} {dtype}"
                max_abs = float(np.max(np.abs(got - ref_cast)))
                denom = float(np.max(np.abs(ref_cast))) + 1e-6
                norm_rel = max_abs / denom
                tol = 5e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2e-2)
                assert norm_rel < tol, f"parity fail {w13_type}/{w2_type} M={M} {dtype}: max_abs={max_abs} norm_rel={norm_rel}"
                results.append({
                    "w13_type": w13_type, "w2_type": w2_type, "M": M, "dtype": str(dtype),
                    "max_abs": round(max_abs, 6), "norm_rel": round(norm_rel, 6), "hsaco_sha256": sha,
                })

    # 2. Non-default stream + HIP graph capture & replay with changing inputs at stable addresses
    stream = torch.cuda.Stream(device=dev)
    w13_np = _make_valid_kquant(rng, (E, 2 * inter), D, 12)
    w2_np = _make_valid_kquant(rng, (E, D), inter, 14)
    w13_g = torch.from_numpy(w13_np).to(dev)
    w2_g = torch.from_numpy(w2_np).to(dev)
    x_buf = torch.randn((1, D), device=dev, dtype=torch.float16) * 0.2
    ids_buf = torch.randint(0, E, (1, top_k), device=dev, dtype=torch.int32)
    wts_buf = torch.full((1, top_k), 1.0 / top_k, device=dev, dtype=torch.float32)

    ok, _, meta = validate_moe_call(x_buf, w13_g, w2_g, wts_buf, ids_buf, 12, 14, "silu", False, False, 4)
    assert ok
    # Warmup outside capture (ensures HSACO module & workspace preallocated)
    with torch.cuda.stream(stream):
        warm_out, _ = hip_launch_moe(torch, x_buf, w13_g, w2_g, ids_buf, wts_buf, meta, 4)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        cap_out, _ = hip_launch_moe(torch, x_buf, w13_g, w2_g, ids_buf, wts_buf, meta, 4)
    torch.cuda.synchronize()

    # Mutate inputs in-place at stable device addresses and replay graph
    x_buf.copy_(torch.randn((1, D), device=dev, dtype=torch.float16) * 0.2)
    ids_buf.copy_(torch.randint(0, E, (1, top_k), device=dev, dtype=torch.int32))
    g.replay()
    torch.cuda.synchronize()
    replay_bytes = cap_out.cpu().numpy().tobytes()

    # Eager on the exact same mutated inputs must be bit-identical
    eager_out, _ = hip_launch_moe(torch, x_buf, w13_g, w2_g, ids_buf, wts_buf, meta, 4)
    torch.cuda.synchronize()
    eager_bytes = eager_out.cpu().numpy().tobytes()
    assert replay_bytes == eager_bytes, "HIP graph replay bytes differed from eager!"

    # 3. Out-of-range expert ID guard
    bad_ids = torch.tensor([[-1, E + 5, -99, E, -1, E + 1, -2, E + 2]], device=dev, dtype=torch.int32)
    bad_out, _ = hip_launch_moe(torch, x_buf, w13_g, w2_g, bad_ids, wts_buf, meta, 4)
    torch.cuda.synchronize()
    assert torch.all(bad_out == 0), "Out-of-range expert IDs did not produce zero output!"

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "status": "PASS",
        "device": dev_name,
        "elapsed_s": elapsed,
        "parity_cases": len(results),
        "graph_replay_bit_exact": True,
        "oob_expert_guard_zero": True,
        "hsaco_sha256": results[0]["hsaco_sha256"],
        "samples": results[:6],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
