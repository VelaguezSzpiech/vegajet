#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Unit tests for the mechanical strict-gate upgrades in tools/vj_strict_gate.py.

Every new gate has an explicit red-then-green control:
  * s_bfe_i64 == 0 (MI50 page-fault instruction) with clean vs offending disassembly;
  * AMDHSA `.kernarg_segment_size` / `hidden_block_count_x` offset vs host kernarg_bytes,
    via synthetic metadata, a JSON/text kernarg map and C++ ABI header extraction;
  * existing bans (VGPR, spill, text size, flat, v_mul_lo_u32, inline-asm buffer_load_/
    global_load_/vmcnt) still catch their negative controls and pass clean inputs.
Standard library only; writes only inside a temporary directory; no device access.
"""
import argparse
import os
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.dont_write_bytecode = True

import vj_strict_gate as gate  # noqa: E402


CLEAN_DISASM = """\
0000000000001000 <kfd_memcpy_u32>:
    1000: cd cd cd cd  s_nop 0
    1004: 04 00 00 00  buffer_load_dword v0, v1, s[2:3], off
    1008: 00 00 00 00  s_waitcnt vmcnt(0)
    100c: 00 00 00 00  v_mul_lo_u32 v2, v3, v4
    1010: 00 00 00 00  s_endpgm
"""

BFE64_DISASM = """\
0000000000001000 <bad_kernel>:
    1000: cd cd cd cd  s_bfe_i64 s[0:1], s[2:3], 0x20
    1004: 00 00 00 00  v_mula_lo_u32 v2, v3, v4, v5
"""

FIXTURE_METADATA = """\
Displaying notes found in: .note
  Owner                Data size \tDescription
  AMDGPU               0x00000100\tNT_AMDGPU_METADATA (AMDGPU Metadata)
    AMDGPU Metadata:
        ---
amdhsa.kernels:
  - .args:
      - .actual_access:  write_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .offset:         16
        .size:           8
        .value_kind:     by_value
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         28
        .size:           4
        .value_kind:     hidden_block_count_y
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .max_flat_workgroup_size: 256
    .name:           kfd_memcpy_u32
    .private_segment_fixed_size: 0
    .sgpr_count:     11
    .sgpr_spill_count: 0
    .vgpr_count:     4
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target: 'amdgcn-amd-amdhsa--gfx906'
...
"""

DIRECT_METADATA = """\
amdhsa.kernels:
  - .args:
      - .offset:         0
        .size:           8
        .value_kind:     by_value
      - .offset:         8
        .size:           8
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_size: 16
    .name:           vj_direct_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     8
    .sgpr_spill_count: 0
    .vgpr_count:     20
    .vgpr_spill_count: 0
    .wavefront_size: 64
...
"""


def default_args():
    return argparse.Namespace(max_vgpr=48, target_vgpr=40, allow_flat=False, allow_mul_u32=False)


class DisasmGate(unittest.TestCase):
    def test_clean_input_passes(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)
        k = {"name": "kfd_memcpy_u32", "vgpr": 4, "sgpr": 11, "lds": 0, "scratch": 0,
             "sgpr_spill": 0, "vgpr_spill": 0, "text": 1024}
        self.assertEqual(dis["kfd_memcpy_u32"], {"flat": 0, "mul_u32": 1, "s_bfe_i64": 0,
                                               "barriers": 0, "atomics": 0, "global_atomics": 0,
                                               "endpgm": 1, "ins": 5, "bad_decode": 0, "deny": []})
        self.assertEqual(gate.evaluate_kernel_errors(k, dis["kfd_memcpy_u32"], default_args()), [])

    def test_negative_control_s_bfe_i64(self):
        dis = gate.parse_disasm_text(BFE64_DISASM)
        k = {"name": "bad_kernel", "vgpr": 20, "sgpr": 10, "lds": 0, "scratch": 0,
             "sgpr_spill": 0, "vgpr_spill": 0, "text": 1024}
        self.assertEqual(dis["bad_kernel"]["s_bfe_i64"], 1)
        errs = gate.evaluate_kernel_errors(k, dis["bad_kernel"], default_args())
        self.assertTrue(any(e.startswith("s_bfe_i64=") for e in errs), errs)

    def test_existing_bans_still_red(self):
        k = {"name": "kq_mul", "vgpr": 49, "sgpr": 10, "lds": 0, "scratch": 8,
             "sgpr_spill": 1, "vgpr_spill": 0, "text": 24576}
        dis = {"flat": 2, "mul_u32": 9, "s_bfe_i64": 0}
        errs = gate.evaluate_kernel_errors(k, dis, default_args())
        joined = ",".join(errs)
        for needle in ("vgpr=49>48", "scratch=8", "sgpr_spill=1", "text=24576>=24576",
                       "flat_ops=2", "v_mul_lo_u32=9"):
            self.assertIn(needle, joined)

    def test_inline_asm_banned_controls(self):
        with tempfile.TemporaryDirectory(prefix="vj-gate-src-") as td:
            clean = os.path.join(td, "clean.hip")
            with open(clean, "w") as f:
                f.write("__builtin_amdgcn_raw_buffer_load_b128(a, b, c);\n")
            self.assertEqual(gate.scan_source_for_banned_asm([clean]), [])
            bad = os.path.join(td, "bad.hip")
            with open(bad, "w") as f:
                f.write(textwrap.dedent("""\
                    asm volatile("buffer_load_dword v0, v1, s[2:3], off" ::: "memory");
                    asm volatile("global_load_dword v0, v1, off" ::: "memory");
                    asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
                """))
            hits = gate.scan_source_for_banned_asm([bad])
            self.assertEqual(len(hits), 3, hits)
            self.assertTrue(any("buffer_load_" in h for h in hits))
            self.assertTrue(any("global_load_" in h for h in hits))
            self.assertTrue(any("vmcnt(>0)" in h for h in hits))


class KernargAbiGate(unittest.TestCase):
    def test_metadata_parser_reads_args_and_segment_size(self):
        ks = gate.parse_amdhsa_metadata_text(FIXTURE_METADATA)
        self.assertEqual(len(ks), 1)
        k = ks[0]
        self.assertEqual(k["name"], "kfd_memcpy_u32")
        self.assertEqual(k["kernarg_segment_size"], 280)
        self.assertEqual(k["vgpr"], 4)
        self.assertEqual(k["sgpr"], 11)
        hidden = next(a for a in k["args"] if a["value_kind"] == "hidden_block_count_x")
        self.assertEqual(hidden["offset"], 24)
        self.assertEqual(hidden["size"], 4)

    def test_green_host_kernarg_bytes_matches_hidden_offset(self):
        k = gate.parse_amdhsa_metadata_text(FIXTURE_METADATA)[0]
        self.assertEqual(gate.check_kernarg_abi(k, 24), [])
        # 8-byte aligned host prefix: a 20-byte explicit segment (args ending at 20) has its
        # implicit block at align_up(20, 8) = 24, matching hidden_block_count_x offset 24.
        k20 = dict(k, args=[dict(a) for a in k["args"]])
        for a in k20["args"]:
            if a["value_kind"] == "by_value":
                a["size"] = 4
        self.assertEqual(gate.check_kernarg_abi(k20, 20), [])

    def test_red_hidden_block_count_x_offset_mismatch(self):
        k = gate.parse_amdhsa_metadata_text(FIXTURE_METADATA)[0]
        # Host passes 32 B instead of 24: hidden block would land at 32, ELF says 24.
        errs = gate.check_kernarg_abi(k, 32)
        self.assertTrue(any("hidden_block_count_x offset 24 != align_up(kernarg_bytes=32,8)=32" in e for e in errs), errs)
        # Host passes 16 B: ELF explicit args extend past the host prefix.
        errs = gate.check_kernarg_abi(k, 16)
        self.assertTrue(any("explicit arg" in e for e in errs), errs)

    def test_red_direct_kernel_segment_size_mismatch(self):
        k = gate.parse_amdhsa_metadata_text(DIRECT_METADATA)[0]
        self.assertEqual(gate.check_kernarg_abi(k, 16), [])
        errs = gate.check_kernarg_abi(k, 24)
        self.assertTrue(any(".kernarg_segment_size 16 != host kernarg_bytes 24" in e for e in errs), errs)

    def test_red_host_kernarg_larger_than_segment(self):
        k = gate.parse_amdhsa_metadata_text(DIRECT_METADATA)[0]
        errs = gate.check_kernarg_abi(k, 32)
        self.assertTrue(any("host kernarg_bytes 32 > .kernarg_segment_size 16" in e for e in errs), errs)

    def test_kernarg_map_formats_and_bad_input(self):
        with tempfile.TemporaryDirectory(prefix="vj-gate-map-") as td:
            j = os.path.join(td, "map.json")
            with open(j, "w") as f:
                f.write('{"kfd_memcpy_u32": 24, "*": 8}\n')
            self.assertEqual(gate.load_kernarg_map(j), {"kfd_memcpy_u32": 24, "*": 8})
            t = os.path.join(td, "map.txt")
            with open(t, "w") as f:
                f.write("# comment\nkfd_memcpy_u32=24\ndirect 16\n")
            self.assertEqual(gate.load_kernarg_map(t), {"kfd_memcpy_u32": 24, "direct": 16})
            bad = os.path.join(td, "bad.txt")
            with open(bad, "w") as f:
                f.write("garbage line\n")
            with self.assertRaises(ValueError):
                gate.load_kernarg_map(bad)
            empty = os.path.join(td, "empty.txt")
            with open(empty, "w") as f:
                f.write("\n")
            with self.assertRaises(ValueError):
                gate.load_kernarg_map(empty)

    def test_abi_header_extracts_symbol_and_bytes(self):
        with tempfile.TemporaryDirectory(prefix="vj-gate-hdr-") as td:
            hdr = os.path.join(td, "launch.hpp")
            with open(hdr, "w") as f:
                f.write(textwrap.dedent("""\
                    inline constexpr uint32_t kDispatchKernargBytes = 88;
                    inline constexpr uint32_t kRefillKernargBytes = 44;
                    constexpr const char* kDispatchKernel = "vj_moe_gu_dot8_lru_kernel";
                    constexpr const char* kRefillKernel = "vj_repack_iq2s_to_dot8_gu_kernel";
                """))
            got = gate.parse_abi_header(hdr)
            self.assertEqual(got, {
                "vj_moe_gu_dot8_lru_kernel": 88,
                "vj_repack_iq2s_to_dot8_gu_kernel": 44,
            })

    def test_evaluate_kernel_errors_integrates_kernarg_check(self):
        k = gate.parse_amdhsa_metadata_text(FIXTURE_METADATA)[0]
        k.update({"text": 2048})
        dis = gate.parse_disasm_text(CLEAN_DISASM)["kfd_memcpy_u32"]
        self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args(), 24), [])
        errs = gate.evaluate_kernel_errors(k, dis, default_args(), 32)
        self.assertTrue(any("hidden_block_count_x offset" in e for e in errs), errs)


REAL_SAMPLE = os.path.join(os.environ.get("VEGAJET_HSACO_DIR") or
                           os.path.join(ROOT, "build", "gpu-gfx906", "hsaco"), "vj_kfd_base.hsaco")


@unittest.skipUnless(os.path.exists(REAL_SAMPLE), "offline sample .hsaco not present")
class RealCodeObjectSmoke(unittest.TestCase):
    def test_real_metadata_and_kernarg_offset(self):
        kernels = gate.parse_amdhsa_notes(REAL_SAMPLE)
        self.assertGreater(len(kernels), 0)
        memcpy = next((k for k in kernels if k["name"] == "kfd_memcpy_u32"), None)
        self.assertIsNotNone(memcpy)
        self.assertEqual(gate.check_kernarg_abi(memcpy, 24), [])
        self.assertTrue(any("hidden_block_count_x offset" in e for e in gate.check_kernarg_abi(memcpy, 32)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
