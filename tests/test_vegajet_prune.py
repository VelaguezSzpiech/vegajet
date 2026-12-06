#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/vegajet_prune.py (automated offline RAZOR expert pruning)."""
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import vegajet_prune as vp  # noqa: E402


def write_synthetic_moe_gguf(path: str, n_layers: int = 2, d_model: int = 32, d_ff: int = 32, n_experts: int = 16, top_k: int = 2) -> None:
    alignment = 32
    kvs = [
        ("general.architecture", 8, "glm5_moe"),
        ("general.alignment", 4, alignment),
        ("glm5_moe.block_count", 4, n_layers),
        ("glm5_moe.embedding_length", 4, d_model),
        ("glm5_moe.expert_count", 4, n_experts),
        ("glm5_moe.expert_used_count", 4, top_k),
        ("glm5_moe.expert_feed_forward_length", 4, d_ff),
    ]
    tensors = []
    payloads = []
    cur = 0

    def add(name, dims, gtype, data):
        nonlocal cur
        tensors.append(vp.TensorInfo(name=name, dims=dims, ggml_type=gtype, offset=cur))
        payloads.append(data)
        nb = len(data)
        cur = ((cur + nb + alignment - 1) // alignment) * alignment

    # token_embd.weight: [d_model, 64] F32
    add("token_embd.weight", [d_model, 64], 0, struct.pack(f"<{d_model * 64}f", *([0.1] * (d_model * 64))))
    for L in range(n_layers):
        # Router: expert e has magnitude (e + 1) so top experts are the highest indices
        r_vals = []
        for e in range(n_experts):
            r_vals.extend([float(e + 1)] * d_model)
        add(f"blk.{L}.ffn_gate_inp.weight", [d_model, n_experts], 0, struct.pack(f"<{d_model * n_experts}f", *r_vals))
        for role in ("gate", "up", "down"):
            dims = [d_ff, d_model, n_experts] if role == "down" else [d_model, d_ff, n_experts]
            e_vals = []
            for e in range(n_experts):
                e_vals.extend([float(e)] * (d_model * d_ff))
            add(f"blk.{L}.ffn_{role}_exps.weight", dims, 0, struct.pack(f"<{d_model * d_ff * n_experts}f", *e_vals))

    with open(path, "wb") as f:
        f.write(vp.GGUF_MAGIC)
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for k, vt, v in kvs:
            vp._write_str(f, k)
            f.write(struct.pack("<I", vt))
            vp._write_val(f, vt, v)
        for t in tensors:
            vp._write_str(f, t.name)
            f.write(struct.pack("<I", len(t.dims)))
            f.write(struct.pack(f"<{len(t.dims)}Q", *t.dims))
            f.write(struct.pack("<IQ", t.ggml_type, t.offset))
        pos = f.tell()
        pad = ((pos + alignment - 1) // alignment) * alignment - pos
        if pad:
            f.write(b"\x00" * pad)
        for data in payloads:
            f.write(data)
            tpad = ((len(data) + alignment - 1) // alignment) * alignment - len(data)
            if tpad:
                f.write(b"\x00" * tpad)


class TestRazorPrune(unittest.TestCase):
    def test_razor_prune_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "src_model.bin")
            out = os.path.join(td, "dst_model.bin")
            write_synthetic_moe_gguf(inp, n_layers=2, d_model=32, d_ff=32, n_experts=16, top_k=2)

            rep = vp.prune_gguf(inp, out, target_vram_bytes=None, prune_ratio=0.25, cal_path=None, dry_run=False)
            self.assertEqual(rep["experts_before"], 16)
            self.assertEqual(rep["experts_after"], 12)
            self.assertLess(rep["bytes_after"], rep["bytes_before"])

            ver, kvs, tensors, data_off, _ = vp.read_gguf_header(out)
            self.assertEqual(ver, 3)
            kv_map = {k: v for k, _, v in kvs}
            self.assertEqual(kv_map["glm5_moe.expert_count"], 12)
            self.assertEqual(kv_map["vegajet.prune.method"], "razor")
            tmap = {t.name: t for t in tensors}
            self.assertEqual(tmap["blk.0.ffn_gate_exps.weight"].dims, [32, 32, 12])
            self.assertEqual(tmap["blk.0.ffn_gate_inp.weight"].dims, [32, 12])

            # Verify the surviving experts are indices 4..15 (the 12 highest router norms)
            with open(out, "rb") as f:
                t = tmap["blk.0.ffn_gate_exps.weight"]
                f.seek(data_off + t.offset)
                first_expert_val = struct.unpack("<f", f.read(4))[0]
                self.assertAlmostEqual(first_expert_val, 4.0)

    def test_target_vram_sizing(self):
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "src_model.bin")
            write_synthetic_moe_gguf(inp, n_layers=2, d_model=32, d_ff=32, n_experts=16, top_k=2)
            rep = vp.prune_gguf(inp, None, target_vram_bytes=250000, prune_ratio=None, cal_path=None, dry_run=True)
            self.assertEqual(rep["experts_after"], 8)
            self.assertLessEqual(rep["bytes_after"], 250000)


if __name__ == "__main__":
    unittest.main()
