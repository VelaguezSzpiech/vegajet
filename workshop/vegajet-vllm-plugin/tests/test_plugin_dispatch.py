# SPDX-License-Identifier: AGPL-3.0-only
"""Plugin entry-point, version/signature guard, dispatch, fallback, and fail-closed tests."""
from __future__ import annotations

import importlib.metadata
import json
import types
from pathlib import Path

import numpy as np
import pytest

import vegajet_vllm_plugin as vj
from vegajet_vllm_plugin.config import PINNED_HOST_WHEEL_PREFIX


class FakeTensor:
    """Minimal CPU tensor stand-in (avoids importing ROCm torch on GPU HOLD)."""

    def __init__(self, arr: np.ndarray, *, contiguous: bool = True, device: str = "cuda:0", dtype_str: str | None = None):
        self.arr = arr
        self.shape = arr.shape
        self.ndim = arr.ndim
        self._contiguous = contiguous
        self.device = device
        self.dtype = dtype_str or f"torch.{arr.dtype.name}"

    def is_contiguous(self) -> bool:
        return self._contiguous


def _make_fake_gguf_module(bad_sig: bool = False):
    mod = types.ModuleType("fake_gguf")
    calls = []

    if bad_sig:
        def _fused_moe_gguf(x, w1, w2):  # wrong signature!
            calls.append("stock")
            return x
    else:
        def _fused_moe_gguf(
            x, w1, w2, topk_weights, topk_ids,
            qweight_type, qweight_type2, activation,
            w1_offloaded=False, w2_offloaded=False,
            expert_cache_default=False, expert_cache_decode_tokens=1,
            expert_cache_auto_staging=False,
        ):
            calls.append(("stock", qweight_type, qweight_type2, x.shape[0]))
            return ("stock_out", x.shape)

    class GGUFMoEMethod:
        pass

    mod._fused_moe_gguf = _fused_moe_gguf
    mod.GGUFMoEMethod = GGUFMoEMethod
    mod.calls = calls
    return mod


def _sample_inputs(M=1, D=2048, inter=256, E=4, top_k=8, w13_type=12, w2_type=14, contiguous=True):
    blk = {12: 144, 13: 176, 14: 210}
    x = FakeTensor(np.zeros((M, D), dtype=np.float16), contiguous=contiguous)
    w1 = FakeTensor(np.zeros((E, 2 * inter, (D // 256) * blk[w13_type]), dtype=np.uint8), contiguous=contiguous)
    w2 = FakeTensor(np.zeros((E, D, (inter // 256) * blk[w2_type]), dtype=np.uint8), contiguous=contiguous)
    topk_ids = FakeTensor(np.zeros((M, top_k), dtype=np.int32), contiguous=contiguous)
    topk_weights = FakeTensor(np.full((M, top_k), 1.0 / top_k, dtype=np.float32), contiguous=contiguous)
    return x, w1, w2, topk_weights, topk_ids


def test_entrypoint_and_hsaco_manifest_valid() -> None:
    eps = importlib.metadata.entry_points(group="vllm.general_plugins")
    assert "vegajet" in [ep.name for ep in eps]
    sha = vj.verify_hsaco_integrity()
    manifest = vj.load_manifest()
    assert len(sha) == 64
    assert manifest["violations"] == []
    assert manifest["lds_direct_hits"] == 0


def test_version_and_signature_guards_decline_cleanly() -> None:
    vj.reset_for_testing()
    mod = _make_fake_gguf_module(bad_sig=False)
    orig = mod._fused_moe_gguf
    ok, reason = vj.install_gguf_moe_wrapper(vllm_version="0.99.0+wrong", gguf_mod=mod)
    assert not ok
    assert "vllm_version_mismatch" in reason
    assert mod._fused_moe_gguf is orig

    vj.reset_for_testing()
    bad_mod = _make_fake_gguf_module(bad_sig=True)
    ok, reason = vj.install_gguf_moe_wrapper(
        vllm_version=PINNED_HOST_WHEEL_PREFIX + ".rocm102.gfx906",
        gguf_mod=bad_mod,
    )
    assert not ok
    assert "signature_mismatch" in reason


def test_stock_disabled_vs_enabled_and_proof_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    vj.reset_for_testing()
    mod = _make_fake_gguf_module()
    proof_log = tmp_path / "proof.jsonl"
    monkeypatch.setenv("VEGAJET_PROOF_LOG", str(proof_log))

    def fake_gpu_exec(x, w1, w2, topk_ids, topk_weights, meta, max_tokens):
        return ("vegajet_out", vj.verify_hsaco_integrity())

    ok, reason = vj.install_gguf_moe_wrapper(
        vllm_version=PINNED_HOST_WHEEL_PREFIX + ".rocm102.gfx906",
        gguf_mod=mod,
        gpu_executor=fake_gpu_exec,
    )
    assert ok and reason == "installed"
    # Idempotent second registration
    ok2, reason2 = vj.install_gguf_moe_wrapper(
        vllm_version=PINNED_HOST_WHEEL_PREFIX + ".rocm102.gfx906",
        gguf_mod=mod,
        gpu_executor=fake_gpu_exec,
    )
    assert ok2 and reason2 == "already_installed"

    x, w1, w2, tw, ti = _sample_inputs(M=1, w13_type=12, w2_type=14)

    # 1. VEGAJET_OP=0 -> pristine stock, zero VegaJet hits
    monkeypatch.setenv("VEGAJET_OP", "0")
    out0 = mod._fused_moe_gguf(x, w1, w2, tw, ti, 12, 14, "silu")
    assert out0[0] == "stock_out"
    assert vj.get_status()["stats"]["vegajet_hits"] == 0
    assert vj.get_status()["stats"]["stock_passthrough"] == 1

    # 2. VEGAJET_OP=1 -> VegaJet executes + proof logged without user content
    monkeypatch.setenv("VEGAJET_OP", "1")
    out1 = mod._fused_moe_gguf(x, w1, w2, tw, ti, 12, 14, "silu")
    assert out1 == "vegajet_out"
    st = vj.get_status()["stats"]
    assert st["vegajet_hits"] == 1
    assert st["last_symbol"] == "vj_q4x_gemv_q4k+vj_q4x_gemv_q6k"
    lines = [json.loads(l) for l in proof_log.read_text().splitlines()]
    dispatch_events = [e for e in lines if e["event"] == "vegajet_dispatch"]
    assert len(dispatch_events) == 1
    assert dispatch_events[0]["hsaco_sha256"] == vj.verify_hsaco_integrity()
    assert "prompt" not in dispatch_events[0] and "content" not in dispatch_events[0]


def test_unsupported_fallbacks_and_fail_closed_latch(monkeypatch: pytest.MonkeyPatch) -> None:
    vj.reset_for_testing()
    mod = _make_fake_gguf_module()
    monkeypatch.setenv("VEGAJET_OP", "1")

    def boom_exec(*args, **kwargs):
        raise RuntimeError("simulated HIP launch failure")

    ok, _ = vj.install_gguf_moe_wrapper(
        vllm_version=PINNED_HOST_WHEEL_PREFIX + ".rocm102.gfx906",
        gguf_mod=mod,
        gpu_executor=boom_exec,
    )
    assert ok

    # Pre-enqueue unsupported fallbacks (must NOT increment launch_errors)
    x_big, w1, w2, tw_big, ti_big = _sample_inputs(M=32)
    assert mod._fused_moe_gguf(x_big, w1, w2, tw_big, ti_big, 12, 14, "silu")[0] == "stock_out"

    x, w1, w2, tw, ti = _sample_inputs(M=1)
    # Unsupported quant type (IQ2_XS = 17)
    assert mod._fused_moe_gguf(x, w1, w2, tw, ti, 17, 14, "silu")[0] == "stock_out"
    # Offloaded weights
    assert mod._fused_moe_gguf(x, w1, w2, tw, ti, 12, 14, "silu", w1_offloaded=True)[0] == "stock_out"
    # Non-contiguous tensor
    x_nc, w1_nc, w2_nc, tw_nc, ti_nc = _sample_inputs(M=1, contiguous=False)
    assert mod._fused_moe_gguf(x_nc, w1_nc, w2_nc, tw_nc, ti_nc, 12, 14, "silu")[0] == "stock_out"
    # Wrong row bytes (mixed-quant / bad-stride counterexample: claiming Q5_K on Q4_K buffer)
    assert mod._fused_moe_gguf(x, w1, w2, tw, ti, 13, 14, "silu")[0] == "stock_out"

    st = vj.get_status()["stats"]
    assert st["unsupported_fallback"] == 5
    assert st["launch_errors"] == 0

    # Eligible call triggers simulated GPU error -> fail-closed latch trips
    assert mod._fused_moe_gguf(x, w1, w2, tw, ti, 12, 14, "silu")[0] == "stock_out"
    status = vj.get_status()
    assert status["failed_closed"] is True
    assert status["stats"]["launch_errors"] == 1

    # Subsequent eligible call stays on stock without calling boom_exec again
    assert mod._fused_moe_gguf(x, w1, w2, tw, ti, 12, 14, "silu")[0] == "stock_out"
    assert vj.get_status()["stats"]["launch_errors"] == 1
