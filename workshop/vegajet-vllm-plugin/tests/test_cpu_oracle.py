# SPDX-License-Identifier: AGPL-3.0-only
"""CPU oracle tests: independent GGML Q4_K/Q5_K/Q6_K reference vs compiled C++ VegaJet math."""
from __future__ import annotations

import numpy as np
import pytest

import vegajet_vllm_plugin as vj


def _quant_q8_ref(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, K = x.shape
    nb = K // 32
    x_blk = x.reshape(rows, nb, 32)
    amax = np.max(np.abs(x_blk), axis=-1)
    dd = amax / 127.0
    inv = np.where(dd != 0.0, 1.0 / dd, 0.0)
    q = np.clip(np.round(x_blk * inv[..., None]), -127, 127).astype(np.int8).reshape(rows, K)
    d = dd.astype(np.float16).astype(np.float32)
    return q, d


def _dequant_q4k_row(row_bytes: np.ndarray, cols: int) -> np.ndarray:
    out = np.zeros(cols, dtype=np.float32)
    nsbk = cols // 256
    for sbk in range(nsbk):
        b = row_bytes[sbk * 144 : (sbk + 1) * 144]
        d = float(b[0:2].view(np.float16)[0])
        dmin = float(b[2:4].view(np.float16)[0])
        sc_raw = b[4:16]
        qs = b[16:144]
        for sub in range(8):
            if sub < 4:
                sc = int(sc_raw[sub] & 63)
                m = int(sc_raw[sub + 4] & 63)
            else:
                sc = int((sc_raw[sub + 4] & 0xF) | ((sc_raw[sub - 4] >> 6) << 4))
                m = int((sc_raw[sub + 4] >> 4) | ((sc_raw[sub] >> 6) << 4))
            q_slice = qs[32 * (sub // 2) : 32 * (sub // 2) + 32]
            vals = ((q_slice >> (4 * (sub & 1))) & 0xF).astype(np.float32)
            out[sbk * 256 + sub * 32 : sbk * 256 + (sub + 1) * 32] = d * sc * vals - dmin * m
    return out


def _dequant_q5k_row(row_bytes: np.ndarray, cols: int) -> np.ndarray:
    out = np.zeros(cols, dtype=np.float32)
    nsbk = cols // 256
    for sbk in range(nsbk):
        b = row_bytes[sbk * 176 : (sbk + 1) * 176]
        d = float(b[0:2].view(np.float16)[0])
        dmin = float(b[2:4].view(np.float16)[0])
        sc_raw = b[4:16]
        qh = b[16:48]
        qs = b[48:176]
        for sub in range(8):
            if sub < 4:
                sc = int(sc_raw[sub] & 63)
                m = int(sc_raw[sub + 4] & 63)
            else:
                sc = int((sc_raw[sub + 4] & 0xF) | ((sc_raw[sub - 4] >> 6) << 4))
                m = int((sc_raw[sub + 4] >> 4) | ((sc_raw[sub] >> 6) << 4))
            q_slice = qs[32 * (sub // 2) : 32 * (sub // 2) + 32]
            lo = (q_slice >> (4 * (sub & 1))) & 0xF
            hi = ((qh >> sub) & 1) << 4
            vals = (lo | hi).astype(np.float32)
            out[sbk * 256 + sub * 32 : sbk * 256 + (sub + 1) * 32] = d * sc * vals - dmin * m
    return out


def _dequant_q6k_row(row_bytes: np.ndarray, cols: int) -> np.ndarray:
    out = np.zeros(cols, dtype=np.float32)
    nsbk = cols // 256
    for sbk in range(nsbk):
        b = row_bytes[sbk * 210 : (sbk + 1) * 210]
        d = float(b[208:210].view(np.float16)[0])
        for sub in range(8):
            h = sub >> 2
            kk = sub & 3
            ql = b[64 * h + (kk & 1) * 32 : 64 * h + (kk & 1) * 32 + 32]
            qh = b[128 + 32 * h : 128 + 32 * h + 32]
            nsh = 4 if kk >= 2 else 0
            hsh = 2 * kk
            sc0 = int(np.int8(b[192 + 8 * h + 2 * kk]))
            sc1 = int(np.int8(b[192 + 8 * h + 2 * kk + 1]))
            q0 = (((ql[:16] >> nsh) & 0xF) | (((qh[:16] >> hsh) & 0x3) << 4)).astype(np.int32) - 32
            q1 = (((ql[16:] >> nsh) & 0xF) | (((qh[16:] >> hsh) & 0x3) << 4)).astype(np.int32) - 32
            base = sbk * 256 + sub * 32
            out[base : base + 16] = d * sc0 * q0.astype(np.float32)
            out[base + 16 : base + 32] = d * sc1 * q1.astype(np.float32)
    return out


def _dequant_matrix(w_u8: np.ndarray, cols: int, qtype: int) -> np.ndarray:
    fn = {12: _dequant_q4k_row, 13: _dequant_q5k_row, 14: _dequant_q6k_row}[qtype]
    rows = w_u8.shape[0]
    out = np.empty((rows, cols), dtype=np.float32)
    for r in range(rows):
        out[r] = fn(w_u8[r], cols)
    return out


def _make_valid_kquant(rng: np.random.Generator, shape_er: tuple[int, int], cols: int, qtype: int) -> np.ndarray:
    blk = {12: 144, 13: 176, 14: 210}[qtype]
    nsbk = cols // 256
    arr = rng.integers(0, 256, size=(shape_er[0], shape_er[1], nsbk, blk), dtype=np.uint8)
    # Set bounded realistic LLM fp16 scales so gate/up activations stay in normal range
    scales = rng.uniform(0.0005, 0.003, size=(shape_er[0], shape_er[1], nsbk)).astype(np.float16).view(np.uint8)
    if qtype in (12, 13):
        arr[..., 0:2] = scales.reshape(shape_er[0], shape_er[1], nsbk, 2)
        arr[..., 2:4] = scales.reshape(shape_er[0], shape_er[1], nsbk, 2)
    else:
        arr[..., 208:210] = scales.reshape(shape_er[0], shape_er[1], nsbk, 2)
    return arr.reshape(shape_er[0], shape_er[1], nsbk * blk)


def _py_ref_moe(x, w13, w2, topk_ids, topk_weights, w13_type, w2_type) -> np.ndarray:
    M, D = x.shape
    E, two_inter, _ = w13.shape
    inter = two_inter // 2
    top_k = topk_ids.shape[1]

    xq, xd = _quant_q8_ref(x)
    x_deq = (xq.reshape(M, D // 32, 32).astype(np.float32) * xd[..., None]).reshape(M, D)

    out = np.zeros((M, D), dtype=np.float32)
    for m in range(M):
        for k in range(top_k):
            eid = int(topk_ids[m, k])
            if eid < 0 or eid >= E:
                continue
            W13 = _dequant_matrix(w13[eid], D, w13_type)
            gu = W13 @ x_deq[m]
            g = gu[:inter]
            u = gu[inter:]
            mid = (g / (1.0 + np.exp(-g))) * u
            mq, md = _quant_q8_ref(mid[None, :])
            mid_deq = (mq.reshape(inter // 32, 32).astype(np.float32) * md[0, :, None]).reshape(inter)
            W2 = _dequant_matrix(w2[eid], inter, w2_type)
            out[m] += (W2 @ mid_deq) * float(topk_weights[m, k])
    return out


@pytest.mark.parametrize("w13_type,w2_type", [(12, 13), (12, 14), (13, 13), (13, 14)])
@pytest.mark.parametrize("M", [1, 4])
def test_qwen4_all_four_quant_mixes_match_reference(w13_type: int, w2_type: int, M: int) -> None:
    """Verify compiled C++ VegaJet math against independent GGML reference on all 4 Qwen4 quant mixes."""
    rng = np.random.default_rng(100 + w13_type * 10 + w2_type + M)
    E, D, inter, top_k = 6, 512, 256, 4
    x = rng.standard_normal((M, D)).astype(np.float32) * 0.25
    w13 = _make_valid_kquant(rng, (E, 2 * inter), D, w13_type)
    w2 = _make_valid_kquant(rng, (E, D), inter, w2_type)
    topk_ids = rng.integers(0, E, size=(M, top_k), dtype=np.int32)
    topk_weights = rng.uniform(0.05, 0.4, size=(M, top_k)).astype(np.float32)

    got = vj.cpu_moe_oracle(x, w13, w2, topk_ids, topk_weights, w13_type, w2_type)
    ref = _py_ref_moe(x, w13, w2, topk_ids, topk_weights, w13_type, w2_type)

    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, ref, rtol=5e-4, atol=1e-3)


def test_qwen4_exact_tp2_shape_d2048_inter256_topk8() -> None:
    """Exercise the exact Qwen4-35B-A3B TP=2 local shape (D=2048, inter=256, top_k=8)."""
    rng = np.random.default_rng(42)
    M, E, D, inter, top_k = 1, 10, 2048, 256, 8
    x = rng.standard_normal((M, D)).astype(np.float32) * 0.1
    w13 = _make_valid_kquant(rng, (E, 2 * inter), D, 12)  # Q4_K
    w2 = _make_valid_kquant(rng, (E, D), inter, 14)       # Q6_K
    topk_ids = np.arange(top_k, dtype=np.int32).reshape(1, top_k)
    topk_weights = np.full((1, top_k), 1.0 / top_k, dtype=np.float32)

    got = vj.cpu_moe_oracle(x, w13, w2, topk_ids, topk_weights, 12, 14)
    ref = _py_ref_moe(x, w13, w2, topk_ids, topk_weights, 12, 14)
    np.testing.assert_allclose(got, ref, rtol=5e-4, atol=1e-3)


def test_negative_controls_bad_expert_id_and_invalid_args() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 256)).astype(np.float32)
    w13 = _make_valid_kquant(rng, (2, 512), 256, 12)
    w2 = _make_valid_kquant(rng, (2, 256), 256, 14)
    # Out-of-range expert IDs must contribute exact 0 without OOB memory access
    bad_ids = np.array([[-1, 99]], dtype=np.int32)
    wts = np.array([[0.5, 0.5]], dtype=np.float32)
    out = vj.cpu_moe_oracle(x, w13, w2, bad_ids, wts, 12, 14)
    np.testing.assert_array_equal(out, np.zeros((1, 256), dtype=np.float32))

    # Unsupported quant type must raise
    with pytest.raises(RuntimeError, match="Unsupported quant type"):
        vj.cpu_moe_oracle(x, w13, w2, np.array([[0, 1]], dtype=np.int32), wts, 17, 14)
