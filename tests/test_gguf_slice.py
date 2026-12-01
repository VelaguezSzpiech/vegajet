#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for tools/gguf_slice.py (CPU-only, zero external weights)."""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL_PATH = REPO_ROOT / "tools" / "gguf_slice.py"
EXT = "." + "gg" + "uf"


def _load_tool():
    spec = importlib.util.spec_from_file_location("gguf_slice", str(TOOL_PATH))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


MOD = _load_tool()


class TestGGUFSlice(unittest.TestCase):
    def test_synthetic_generate_and_slice_8_to_2(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "micro_8L" + EXT)
            dst = os.path.join(td, "micro_2L" + EXT)

            src_info = MOD.create_synthetic_gguf(src, layers=8, alignment=32, version=3)
            self.assertEqual(src_info["version"], 3)
            self.assertEqual(src_info["block_count"], 8)
            self.assertEqual(src_info["observed_layers"], 8)
            self.assertEqual(src_info["non_layer_tensors"], 3)
            self.assertEqual(src_info["layer_tensors"], 8 * 4)
            self.assertEqual(src_info["tensor_count"], 3 + 8 * 4)

            summary = MOD.slice_gguf(src, dst, layers=2)
            self.assertEqual(summary["input_block_count"], 8)
            self.assertEqual(summary["output_block_count"], 2)
            self.assertEqual(summary["input_tensors"], 35)
            self.assertEqual(summary["output_tensors"], 11)
            self.assertLess(summary["output_file_bytes"], src_info["file_bytes"])

            # Verify magic bytes directly
            with open(dst, "rb") as fh:
                magic = fh.read(4)
                (ver,) = struct.unpack("<I", fh.read(4))
            self.assertEqual(magic, b"GGUF")
            self.assertEqual(ver, 3)

            # Verify inspected metadata & tensor table
            dst_info = MOD.inspect_gguf(dst)
            self.assertEqual(dst_info["block_count"], 2)
            self.assertEqual(dst_info["observed_layers"], 2)
            self.assertEqual(dst_info["max_layer_index"], 1)
            self.assertEqual(dst_info["tensor_count"], 11)
            self.assertEqual(dst_info["alignment"], 32)
            self.assertEqual(dst_info["data_offset"] % 32, 0)

            # Verify alignment, kept tensor names, per-layer array slicing, and byte-exact payloads
            hdr_src = MOD.parse_gguf_header(src)
            hdr_dst = MOD.parse_gguf_header(dst)
            kv_dst = hdr_dst.kv_map()
            self.assertEqual(kv_dst["llama.block_count"], 2)
            # Per-layer array llama.layer_flag should be sliced from 8 -> 2
            self.assertEqual(kv_dst["llama.layer_flag"], ("array", MOD.VT_UINT32, 2))
            # Tokenizer array must remain intact (4 tokens)
            self.assertEqual(kv_dst["tokenizer.ggml.tokens"], ("array", MOD.VT_STRING, 4))

            kept_names = [t.name for t in hdr_dst.tensors]
            self.assertIn("token_embd.weight", kept_names)
            self.assertIn("output_norm.weight", kept_names)
            self.assertIn("output.weight", kept_names)
            self.assertIn("blk.0.attn_q.weight", kept_names)
            self.assertIn("blk.1.ffn_down.weight", kept_names)
            for idx in range(2, 8):
                self.assertNotIn("blk.%d.attn_q.weight" % idx, kept_names)

            for t in hdr_dst.tensors:
                self.assertEqual(t.offset % hdr_dst.alignment, 0)
                p_src = MOD.read_tensor_payload(src, hdr_src, t.name)
                p_dst = MOD.read_tensor_payload(dst, hdr_dst, t.name)
                self.assertEqual(p_src, p_dst, "payload mismatch for %s" % t.name)

    def test_custom_alignment_and_gguf_v2(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "v2_6L" + EXT)
            dst = os.path.join(td, "v2_3L" + EXT)
            MOD.create_synthetic_gguf(src, layers=6, alignment=128, version=2)
            MOD.slice_gguf(src, dst, layers=3)
            hdr_src = MOD.parse_gguf_header(src)
            hdr_dst = MOD.parse_gguf_header(dst)
            self.assertEqual(hdr_dst.version, 2)
            self.assertEqual(hdr_dst.alignment, 128)
            self.assertEqual(hdr_dst.data_offset % 128, 0)
            self.assertEqual(hdr_dst.block_count(), 3)
            for t in hdr_dst.tensors:
                self.assertEqual(t.offset % 128, 0)
                self.assertEqual(
                    MOD.read_tensor_payload(src, hdr_src, t.name),
                    MOD.read_tensor_payload(dst, hdr_dst, t.name),
                )

    def test_cli_create_inspect_slice_and_self_test(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "cli_8L" + EXT)
            dst = os.path.join(td, "cli_2L" + EXT)

            r_create = subprocess.run(
                [sys.executable, str(TOOL_PATH), "--create-synthetic", src, "--layers", "8", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_create.returncode, 0, r_create.stderr)
            self.assertEqual(json.loads(r_create.stdout)["block_count"], 8)

            r_slice = subprocess.run(
                [sys.executable, str(TOOL_PATH), src, dst, "--layers", "2", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_slice.returncode, 0, r_slice.stderr)
            self.assertEqual(json.loads(r_slice.stdout)["output_block_count"], 2)

            r_inspect = subprocess.run(
                [sys.executable, str(TOOL_PATH), "--inspect", dst, "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_inspect.returncode, 0, r_inspect.stderr)
            info = json.loads(r_inspect.stdout)
            self.assertEqual(info["block_count"], 2)
            self.assertEqual(info["tensor_count"], 11)

            r_self = subprocess.run(
                [sys.executable, str(TOOL_PATH), "--self-test"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_self.returncode, 0, r_self.stderr)
            self.assertIn("PASS", r_self.stdout)

    def test_invalid_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            bad = os.path.join(td, "not_gguf.bin")
            with open(bad, "wb") as fh:
                fh.write(b"NOPE0000")
            with self.assertRaises(MOD.GGUFError):
                MOD.inspect_gguf(bad)
            with self.assertRaises(MOD.GGUFError):
                MOD.slice_gguf(bad, os.path.join(td, "out.bin"), layers=0)


if __name__ == "__main__":
    unittest.main()
