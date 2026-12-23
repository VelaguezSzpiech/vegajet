#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Red-then-green hardening tests for tools/vj_strict_gate.py.

Covers the strict-gate additions from the plasm/amda audits:
  * non-empty kernel disassembly with an s_endpgm terminator and clean decoding;
  * ELF metadata `.wavefront_size == 64`;
  * gfx906 disassembly deny-list (vscnt, split wait counters, MFMA/WMMA, permlane,
    v_add_co_ci_b32) with legal gfx906 instructions as green controls;
  * widened inline-asm scan (`asm(`, `__asm__ volatile`, macro continuations);
  * every hidden_* kernarg offset sits at/after align_up8(host_kernarg_bytes).

Standard library only; no device access or repository-external paths required.
"""
import argparse
import glob
import os
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.dont_write_bytecode = True

import vj_strict_gate as gate  # noqa: E402


def default_args():
    return argparse.Namespace(max_vgpr=48, target_vgpr=40, allow_flat=False, allow_mul_u32=False)


def clean_kernel(name="vj_hardened_kernel", **overrides):
    kernel = {
        "name": name, "vgpr": 16, "sgpr": 8, "lds": 0, "scratch": 0,
        "sgpr_spill": 0, "vgpr_spill": 0, "text": 1024, "wavefront": 64,
    }
    kernel.update(overrides)
    return kernel


CLEAN_DISASM = """\
0000000000001000 <vj_hardened_kernel>:
    1000: 00 00 00 00  s_nop 0                                  // 000000001000: BF800000
    1004: 00 00 00 00  s_waitcnt vmcnt(0) lgkmcnt(0)            // 000000001004: BF8CC07F
    1008: 00 00 00 00  v_add_co_u32 v0, vcc, v1, v2             // 000000001008: D7000002
    100c: 00 00 00 00  v_dot4_i32_i8 v0, v1, v2, v0             // 00000000100C: D0000000
    1010: 00 00 00 00  ds_bpermute_b32 v0, v1, v2               // 000000001010: BE800000
    1014: 00 00 00 00  s_endpgm                                 // 000000001014: BF810000
"""


def disasm_with(instructions):
    body = "".join(f"    1000: 00 00 00 00  {ins}\n" for ins in instructions)
    return f"0000000000001000 <vj_hardened_kernel>:\n{body}"


METADATA_TEMPLATE = """\
amdhsa.kernels:
  - .args:
      - .actual_access:  write_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .offset:         8
        .size:           8
        .value_kind:     by_value
      - .offset:         16
        .size:           8
        .value_kind:     by_value
      - .offset:         24
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         28
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         32
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         36
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         38
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         40
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         42
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         44
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         46
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         64
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         72
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         80
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         88
        .size:           2
        .value_kind:     hidden_grid_dims
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 280
    .name:           vj_hardened_kernel
    .private_segment_fixed_size: 0
    .sgpr_count:     11
    .sgpr_spill_count: 0
    .vgpr_count:     4
    .vgpr_spill_count: 0
{wavefront_line}
...
"""


def metadata_with_wavefront(line="    .wavefront_size: 64"):
    return METADATA_TEMPLATE.format(wavefront_line=line)


class DenseV2Limits(unittest.TestCase):
    def test_per_width_limits_in_one_object(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)["vj_hardened_kernel"]
        m4 = clean_kernel("vj_verify_dense_v2_m4_w4a4", vgpr=40, lds=12288, kernarg_segment_size=288)
        m6 = clean_kernel("vj_verify_dense_v2_m6_q8", vgpr=48, lds=16099, kernarg_segment_size=288)
        for k in (m4, m6):
            self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args()), [])
            bad = dict(k, vgpr=k['vgpr'] + 1, lds=k['lds'] + 1, vgpr_spill=1, kernarg_segment_size=289)
            errs = gate.evaluate_kernel_errors(bad, dis, default_args())
            self.assertEqual(len(errs), 4, errs)

    def test_v5_status_or_only(self):
        args = default_args()
        args.only_global_atomic_or = True
        k = clean_kernel('vj_ds41_verify_ar_post_v5_i8')
        def check(ops, kernel=k):
            dis = gate.parse_disasm_text(disasm_with(ops + ['s_endpgm']))
            return gate.evaluate_kernel_errors(kernel, dis['vj_hardened_kernel'], args)
        status = ['global_atomic_or v0, v1, s[0:1]']
        self.assertFalse(check(status))
        self.assertTrue(check([]))
        self.assertTrue(check(status, clean_kernel()))
        for op in ('global_atomic_add', 'ds_or_b32', 'flat_atomic_or'):
            self.assertTrue(check(status + [op + ' v0, v1']))
        args.no_atomics = True
        self.assertTrue(check(status))

    def test_atomic_rejected(self):
        dis = gate.parse_disasm_text(disasm_with(['buffer_atomic_add v0, off, s[0:3], 0', 's_endpgm']))
        k = clean_kernel("vj_verify_dense_v2_m4_q8", kernarg_segment_size=72)
        self.assertIn('atomics=1', gate.evaluate_kernel_errors(k, dis['vj_hardened_kernel'], default_args()))


class DenseV3Limits(unittest.TestCase):
    def test_requires_mapped_abi_and_enforces_per_width_limits(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)['vj_hardened_kernel']
        for width, vgpr, lds in ((4, 40, 12288), (6, 40, 16099)):
            k = clean_kernel(f'vj_verify_dense_v3_m{width}_q8', vgpr=vgpr, lds=lds, kernarg_segment_size=72)
            self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args(), 72), [])
            self.assertTrue(any('ABI mapping' in e for e in gate.evaluate_kernel_errors(k, dis, default_args())))
            bad = dict(k, vgpr=vgpr+1, lds=lds+1, kernarg_segment_size=289)
            errs = gate.evaluate_kernel_errors(bad, {**dis, 'atomics': 1}, default_args(), 72)
            for want in ('vgpr=', 'lds=', 'kernarg=', 'atomics='):
                self.assertTrue(any(e.startswith(want) for e in errs), errs)


    def test_dual_ratchets(self):
        k = clean_kernel('vj_verify_dense_v3_m6_dual', vgpr=40, lds=3456, kernarg_segment_size=104)
        dis = dict(gate.parse_disasm_text(CLEAN_DISASM)['vj_hardened_kernel'], mul_u32=2, x4_per_wait=2.0)
        self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args(), 104), [])
        self.assertTrue(any('104-byte' in e for e in gate.evaluate_kernel_errors(k, dis, default_args(), 72)))
        errs = gate.evaluate_kernel_errors(k, dict(dis, mul_u32=3, x4_per_wait=1.75), default_args(), 104)
        self.assertIn('v_mul_lo_u32=3>2', errs)
        self.assertIn('x4/wait=1.75<2.0', errs)

    def test_dense_v4_limits(self):
        dis = dict(gate.parse_disasm_text(CLEAN_DISASM)['vj_hardened_kernel'], mul_u32=2, x4_per_wait=2.5)
        for m, limit in [(4, 40), (6, 48)]:
            k = clean_kernel(f'vj_verify_dense_v4_m{m}_dual', vgpr=limit, lds=3456, kernarg_segment_size=360)
            self.assertIn('missing hidden_block_count_x at 104', gate.evaluate_kernel_errors(k, dis, default_args(), 104))
            k['args'] = [{'value_kind': 'hidden_block_count_x', 'offset': 104, 'size': 4}]
            self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args(), 104), [])
            errs = gate.evaluate_kernel_errors(dict(k, vgpr=limit+1), dict(dis, x4_per_wait=2.4), default_args(), 72)
            for want in ('104-byte', 'vgpr=', 'x4/wait=2.40<2.5'):
                self.assertTrue(any(want in e for e in errs), errs)

    def test_ar_post_v3_ratchets(self):
        k = clean_kernel('vj_ds41_verify_ar_post_m_v3', vgpr=32, kernarg_segment_size=128)
        dis = gate.parse_disasm_text(CLEAN_DISASM)['vj_hardened_kernel']
        self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args(), 128), [])
        errs = gate.evaluate_kernel_errors(dict(k, vgpr=33), dict(dis, mul_u32=1), default_args(), 128)
        self.assertIn('vgpr=33>32', errs)
        self.assertIn('v_mul_lo_u32=1!=0', errs)


class VerifyGuV5Limits(unittest.TestCase):
    def test_strict_resources_one_barrier_and_all_hidden_grid_offsets(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)['vj_hardened_kernel']
        abi = [{'value_kind': 'by_value', 'offset': 0, 'size': 192}]
        abi += [{'value_kind': f'hidden_block_count_{axis}', 'offset': 192 + 4*i, 'size': 4}
                for i, axis in enumerate('xyz')]
        for width, lds in ((4, 1024), (6, 1536)):
            with self.subTest(width=width):
                k = clean_kernel(f'vj_verify_gu_m{width}_v5', vgpr=40, lds=lds, args=abi, kernarg_segment_size=448)
                self.assertEqual(gate.evaluate_kernel_errors(k, dict(dis, barriers=1), default_args(), 192), [])
                self.assertTrue(any('ABI mapping' in e for e in gate.evaluate_kernel_errors(k, dis, default_args())))
                bad = dict(k, vgpr=41, lds=lds+4, scratch=4, sgpr_spill=1, vgpr_spill=1, text=24576, args=abi[:-1])
                errs = gate.evaluate_kernel_errors(bad, dict(dis, barriers=2, atomics=1, s_bfe_i64=1), default_args(), 192)
                for want in ('vgpr=', 'gu_v5_lds=', 'gu_v5_barriers=', 'scratch=', 'sgpr_spill=', 'vgpr_spill=',
                             'text=', 'atomics=', 's_bfe_i64=', 'hidden_block_count_z offset'):
                    self.assertTrue(any(e.startswith(want) for e in errs), errs)


class VerifyDownV3Limits(unittest.TestCase):
    def test_width_limits_and_hidden_grid_abi(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)["vj_hardened_kernel"]
        atomic = dict(dis, atomics=1)
        offsets = [{'value_kind': f'hidden_block_count_{axis}', 'offset': 104 + 4*i, 'size': 4}
                   for i, axis in enumerate('xyz')]
        for width, vgpr, lds in [(4, 40, 12288), (6, 48, 16099)]:
            k = clean_kernel(f'vj_verify_down_gemv_v3_m{width}', vgpr=vgpr, lds=lds,
                             args=offsets, kernarg_segment_size=360)
            self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args(), 104), [])
            self.assertIn('atomics=1', gate.evaluate_kernel_errors(k, atomic, default_args(), 104))
            self.assertIn(f'vgpr={vgpr+1}>{vgpr}',
                          gate.evaluate_kernel_errors(dict(k, vgpr=vgpr+1), dis, default_args(), 104))
            self.assertIn(f'lds={lds+1}>{lds}',
                          gate.evaluate_kernel_errors(dict(k, lds=lds+1), dis, default_args(), 104))
            self.assertIn('hidden_block_count_x offset 104 != 112',
                          gate.evaluate_kernel_errors(k, dis, default_args(), 112))
            self.assertTrue(gate.evaluate_kernel_errors(k, dis, default_args()))


class VerifyDownV4Limits(unittest.TestCase):
    def test_burst_and_split_abi(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)['vj_hardened_kernel']
        abi = [{'value_kind': f'hidden_block_count_{axis}', 'offset': 112 + 4*i, 'size': 4}
               for i, axis in enumerate('xyz')]
        k = clean_kernel('vj_verify_down_gemv_v4_m4', vgpr=40, lds=12288, args=abi, kernarg_segment_size=368)
        self.assertEqual(gate.evaluate_kernel_errors(k, dict(dis, x4_per_wait=2.0), default_args(), 112), [])
        errors = gate.evaluate_kernel_errors(k, dict(dis, x4_per_wait=1.99, mul_u32=1), default_args(), 104)
        for expected in ('x4/wait=1.99<2.0', 'v_mul_lo_u32=1', 'hidden_block_count_x offset 112 != 104'):
            self.assertIn(expected, errors)
        self.assertTrue(any('112-byte' in e for e in errors))


class DisasmTermination(unittest.TestCase):
    def test_green_non_empty_disasm_with_endpgm(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)["vj_hardened_kernel"]
        self.assertEqual(dis["ins"], 6)
        self.assertEqual(dis["endpgm"], 1)
        self.assertEqual(dis["bad_decode"], 0)
        self.assertEqual(dis["deny"], [])
        self.assertEqual(gate.evaluate_kernel_errors(clean_kernel(), dis, default_args()), [])

    def test_red_missing_s_endpgm(self):
        text = disasm_with(["s_nop 0", "s_waitcnt lgkmcnt(0)"])
        dis = gate.parse_disasm_text(text)["vj_hardened_kernel"]
        self.assertEqual(dis["ins"], 2)
        self.assertEqual(dis["endpgm"], 0)
        errs = gate.evaluate_kernel_errors(clean_kernel(), dis, default_args())
        self.assertIn("missing s_endpgm", errs)

    def test_red_empty_kernel_disasm(self):
        dis = gate.parse_disasm_text("0000000000001000 <vj_hardened_kernel>:\n")["vj_hardened_kernel"]
        self.assertEqual(dis["ins"], 0)
        errs = gate.evaluate_kernel_errors(clean_kernel(), dis, default_args())
        self.assertTrue(any("empty kernel disasm" in e for e in errs), errs)
        self.assertIn("missing s_endpgm", errs)

    def test_red_undecodable_lines(self):
        for token in ("<unknown>", "invalid opcode", "code_end"):
            with self.subTest(token=token):
                disasm = disasm_with([f"{token} 0", "s_endpgm"])
                dis = gate.parse_disasm_text(disasm)["vj_hardened_kernel"]
                self.assertGreater(dis["bad_decode"], 0)
                errs = gate.evaluate_kernel_errors(clean_kernel(), dis, default_args())
                self.assertTrue(any(e.startswith("bad_decode=") for e in errs), errs)

    def test_missing_kernel_symbol_from_disasm_fails(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)
        dis.pop("vj_hardened_kernel")
        fallback = {"flat": 0, "mul_u32": 0, "s_bfe_i64": 0,
                    "endpgm": 0, "ins": 0, "bad_decode": 0, "deny": []}
        errs = gate.evaluate_kernel_errors(clean_kernel(), fallback, default_args())
        self.assertIn("empty kernel disasm", errs)
        self.assertIn("missing s_endpgm", errs)
        self.assertEqual(dis, {})


class SpillMetadata(unittest.TestCase):
    def test_vgpr_spill_fails_even_without_scratch_bytes(self):
        text = metadata_with_wavefront().replace('.vgpr_spill_count: 0', '.vgpr_spill_count: 1')
        k = gate.parse_amdhsa_metadata_text(text)[0]
        dis = gate.parse_disasm_text(CLEAN_DISASM)['vj_hardened_kernel']
        self.assertEqual(k['scratch'], 0)
        self.assertIn('vgpr_spill=1', gate.evaluate_kernel_errors(k, dis, default_args()))


class K7V3Limits(unittest.TestCase):
    def test_exact_lds_limits_and_no_atomics(self):
        for name, limit in (("vj_ds41_k7_gu_v3", 12288), ("vj_ds41_k7_down_v3", 8192)):
            with self.subTest(name=name):
                k = dict(clean_kernel(), name=name, lds=limit)
                dis = gate.parse_disasm_text(CLEAN_DISASM)["vj_hardened_kernel"]
                self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args()), [])
                k["lds"] += 1
                dis = gate.parse_disasm_text(disasm_with(["global_atomic_add v[0:1], v2, off", "s_endpgm"]))["vj_hardened_kernel"]
                self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args()),
                                 [f"k7_v3_lds={limit + 1}>{limit}", "k7_v3_atomics=1"])


class VerifyRouterV2Limits(unittest.TestCase):
    def test_logits_accepts_barrier_but_rejects_atomics_and_excess_lds(self):
        kernel = clean_kernel("vj_ds41_verify_router_logits_v2", vgpr=40, lds=256, kernarg_segment_size=40)
        stats = {"flat": 0, "mul_u32": 0, "barriers": 1}
        self.assertEqual(gate.evaluate_kernel_errors(kernel, stats, default_args(), 40), [])
        self.assertTrue(gate.evaluate_kernel_errors(kernel, dict(stats, atomics=1), default_args(), 40))
        self.assertTrue(gate.evaluate_kernel_errors(dict(kernel, lds=257), stats, default_args(), 40))
        self.assertTrue(gate.evaluate_kernel_errors(kernel, stats, default_args(), 32))

    def test_top6_requires_wave_local_and_has_32_vgpr_limit(self):
        kernel = clean_kernel("vj_ds41_verify_router_top6_v2", vgpr=32, kernarg_segment_size=64)
        stats = {"flat": 0, "mul_u32": 0}
        self.assertEqual(gate.evaluate_kernel_errors(kernel, stats, default_args(), 64), [])
        self.assertTrue(gate.evaluate_kernel_errors(kernel, dict(stats, barriers=1), default_args(), 64))
        self.assertTrue(gate.evaluate_kernel_errors(dict(kernel, vgpr=33), stats, default_args(), 64))
        self.assertTrue(gate.evaluate_kernel_errors(dict(kernel, lds=4), stats, default_args(), 64))


class VerifyRouterV3Limits(unittest.TestCase):
    def test_exact_abi_and_enforced_isa(self):
        abi = gate.parse_abi_header(os.path.join(ROOT, 'ops', 'kernels', 'vj_ds41_verify_router_v3.hpp'))
        for stage, kb, lds in (('logits', 40, 10336), ('top6', 72, 0)):
            name = f'vj_ds41_verify_router_{stage}_v3'
            with self.subTest(stage=stage):
                self.assertEqual(abi[name], kb)
                k = clean_kernel(name, vgpr=40, lds=lds, kernarg_segment_size=kb)
                dis = {'flat': 0, 'mul_u32': 0}
                self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args(), kb), [])
                self.assertTrue(gate.evaluate_kernel_errors(k, dis, default_args(), kb + 8))
                self.assertTrue(gate.evaluate_kernel_errors(k, dict(dis, mul_u32=1), default_args(), kb))
                self.assertTrue(gate.evaluate_kernel_errors(k, dict(dis, atomics=1), default_args(), kb))
                self.assertTrue(gate.evaluate_kernel_errors(dict(k, lds=lds+1), dis, default_args(), kb))
                if stage == 'top6':
                    self.assertTrue(gate.evaluate_kernel_errors(k, dict(dis, barriers=1), default_args(), kb))


class VerifyGuV4Limits(unittest.TestCase):
    def test_exact_vgpr_lds_atomic_and_explicit_abi(self):
        abi = os.path.join(ROOT, 'ops', 'kernels', 'vj_ds41_verify_gu_v4.hpp')
        clean = gate.parse_disasm_text(CLEAN_DISASM)['vj_hardened_kernel']
        for m, vgpr, lds in ((4, 40, 12288), (6, 48, 16099)):
            for prep in ('', 'prep_'):
                name = f'vj_verify_gu_{prep}m{m}_v4'
                with self.subTest(name=name):
                    kb = gate.parse_abi_header(abi)[name]
                    self.assertEqual(kb, 192)
                    k = clean_kernel(name, vgpr=vgpr, lds=lds, kernarg_segment_size=448,
                                     args=[{'value_kind': 'hidden_block_count_x', 'offset': kb, 'size': 4}])
                    self.assertEqual(gate.evaluate_kernel_errors(k, clean, default_args(), kb), [])
                    k.update(vgpr=vgpr + 1, lds=lds + 1)
                    dis = dict(clean, atomics=1, s_bfe_i64=1)
                    errs = gate.evaluate_kernel_errors(k, dis, default_args())
                    for err in (f'vgpr={vgpr + 1}>{vgpr}', f'gu_v4_lds={lds + 1}>{lds}', 'atomics=1', 's_bfe_i64=1'):
                        self.assertIn(err, errs)
                    self.assertTrue(any('explicit kernarg ABI mapping' in err for err in errs))


class AtomicsAndSpills(unittest.TestCase):
    def test_no_atomics_still_allows_wg_barriers(self):
        args = default_args()
        args.no_atomics = True
        for op in ("s_barrier", "global_atomic_or v0, v1, off", "s_buffer_atomic_add s0, s[4:7], 0",
                   "ds_add_rtn_u32 v0, v1, v2"):
            with self.subTest(op=op):
                dis = gate.parse_disasm_text(disasm_with([op, "s_endpgm"]))["vj_hardened_kernel"]
                self.assertEqual(gate.evaluate_kernel_errors(clean_kernel(), dis, args),
                                 [] if op == "s_barrier" else ["atomics=1"])

    def test_vgpr_spill_is_rejected(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)["vj_hardened_kernel"]
        self.assertIn("vgpr_spill=1", gate.evaluate_kernel_errors(clean_kernel(vgpr_spill=1), dis, default_args()))


class WavefrontSizeMetadata(unittest.TestCase):
    def test_green_wavefront_64(self):
        k = gate.parse_amdhsa_metadata_text(metadata_with_wavefront())[0]
        self.assertEqual(k["wavefront"], 64)
        # First arg offset 0 must survive the .actual_access indentation form.
        self.assertEqual(k["args"][0]["offset"], 0)
        dis = gate.parse_disasm_text(CLEAN_DISASM)["vj_hardened_kernel"]
        self.assertEqual(gate.evaluate_kernel_errors(k, dis, default_args()), [])

    def test_red_wavefront_32(self):
        k = gate.parse_amdhsa_metadata_text(metadata_with_wavefront("    .wavefront_size: 32"))[0]
        k["text"] = 1024
        self.assertEqual(k["wavefront"], 32)
        dis = gate.parse_disasm_text(CLEAN_DISASM)["vj_hardened_kernel"]
        errs = gate.evaluate_kernel_errors(k, dis, default_args())
        self.assertIn("wavefront_size=32!=64", errs)

    def test_red_missing_wavefront_metadata(self):
        k = gate.parse_amdhsa_metadata_text(metadata_with_wavefront(""))[0]
        k["text"] = 1024
        self.assertIsNone(k["wavefront"])
        dis = gate.parse_disasm_text(CLEAN_DISASM)["vj_hardened_kernel"]
        errs = gate.evaluate_kernel_errors(k, dis, default_args())
        self.assertIn("wavefront_size=None!=64", errs)


class Gfx906DisasmDenyList(unittest.TestCase):
    BAD_INSTRUCTIONS = {
        "vscnt": "s_waitcnt vmcnt(0) vscnt(0)",
        "s_wait_loadcnt": "s_wait_loadcnt 0",
        "s_wait_storecnt": "s_wait_storecnt 0",
        "s_wait_dscnt": "s_wait_dscnt 0",
        "s_wait_kmcnt": "s_wait_kmcnt 0",
        "s_wait_tensorcnt": "s_wait_tensorcnt 0",
        "mfma": "v_mfma_f32_32x32x1f32 v[0:31], v0, v1, v[0:31]",
        "smfmac": "v_smfmac_i32_16x16x64_i8 v0, v1, v2, v3, v4",
        "wmma": "v_wmma_f32_16x16x16_f16 v[0:7], v0, v1, v2",
        "permlane": "v_permlane16_b32 v0, v1, v2, v3",
        "permlane_swap": "v_permlane32_swap_b32 v0, v1",
        "add_co_ci_b32": "v_add_co_ci_b32 v0, v1, v2",
    }

    def test_green_legal_gfx906_instructions(self):
        dis = gate.parse_disasm_text(CLEAN_DISASM)["vj_hardened_kernel"]
        self.assertEqual(dis["deny"], [])
        self.assertEqual(gate.evaluate_kernel_errors(clean_kernel(), dis, default_args()), [])

    def test_red_each_denied_instruction(self):
        for label, instruction in self.BAD_INSTRUCTIONS.items():
            with self.subTest(label=label):
                disasm = disasm_with([instruction, "s_endpgm"])
                dis = gate.parse_disasm_text(disasm)["vj_hardened_kernel"]
                self.assertTrue(dis["deny"], f"{instruction!r} was not denied")
                errs = gate.evaluate_kernel_errors(clean_kernel(), dis, default_args())
                self.assertTrue(any(e.startswith("deny_isa=") for e in errs), errs)

    def test_legacy_disasm_dict_without_new_keys_still_passes(self):
        dis = {"flat": 0, "mul_u32": 0, "s_bfe_i64": 0}
        self.assertEqual(gate.evaluate_kernel_errors(clean_kernel(), dis, default_args()), [])


class InlineAsmSourceScan(unittest.TestCase):
    def scan_text(self, text):
        with tempfile.TemporaryDirectory(prefix="vj-gate-hardening-") as td:
            path = os.path.join(td, "kernel.hip")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            return gate.scan_source_for_banned_asm([path])

    def test_green_builtin_and_legal_zero_wait_asm(self):
        src = textwrap.dedent("""\
            __builtin_amdgcn_raw_buffer_load_b128(a, b, c);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        """)
        self.assertEqual(self.scan_text(src), [])

    def test_red_nonvolatile_asm_and_asm_builtin_spelling(self):
        cases = {
            "nonvolatile_buffer": 'asm("buffer_load_dword v0, v1, s[2:3], off");\n',
            "dunder_asm_volatile_global": '__asm__ volatile("global_load_dword v0, v1, off");\n',
            "dunder_volatile_vmcnt": '__asm__ __volatile__("s_waitcnt vmcnt(2)");\n',
            "dunder_asm_nonvolatile_vscnt": '__asm__("vscnt");\n',
            "split_wait_loadcnt": 'asm("s_wait_loadcnt 0");\n',
        }
        for name, src in cases.items():
            with self.subTest(name=name):
                hits = self.scan_text(src)
                self.assertEqual(len(hits), 1, hits)
                self.assertIn("BANNED", hits[0])

    def test_red_macro_continuation_and_line_number(self):
        # Line 1-2 are macro definition continuations; line 4 holds the asm call.
        src = (
            "#define VJ_BAD_LOAD \\\n"
            "    asm volatile( \\\n"
            '        "buffer_load_dword v0, v1, s[2:3], off")\n'
            "inline void f() { VJ_BAD_LOAD; }\n"
        )
        hits = self.scan_text(src)
        self.assertEqual(len(hits), 1, hits)
        self.assertIn(":2:", hits[0])
        self.assertIn("buffer_load_", hits[0])

    def test_red_macro_continuation_splits_instruction_token(self):
        src = (
            "#define VJ_SPLIT \\\n"
            '    asm volatile("buffer_\\\n'
            'load_dword v0, v1, s[2:3], off")\n'
        )
        hits = self.scan_text(src)
        self.assertEqual(len(hits), 1, hits)
        self.assertIn("buffer_load_", hits[0])


class HiddenKernargCompleteness(unittest.TestCase):
    def parsed_kernel(self):
        k = gate.parse_amdhsa_metadata_text(metadata_with_wavefront())[0]
        k["text"] = 1024
        return k

    def test_required_abi_set_across_objects(self):
        # An old object may still have one matching sibling and a valid ABI.
        names = ('sibling', 'commit_m12', 'select_m12')
        for groups, rc in [([names[:2], names[2:]], 0),
                           ([names[:1], names[2:]], 1),
                           ([names[:2], names[1:]], 1),
                           ([names[:2], names[2:] + ('legacy',)], 1)]:
            kernels = [[dict(self.parsed_kernel(), name=n) for n in group] for group in groups]
            with self.subTest(groups=groups), mock.patch.object(gate, 'EXP', '/nonexistent'), \
                    mock.patch.object(gate, 'load_kernarg_maps', return_value=dict.fromkeys(names, 24)), \
                    mock.patch.object(gate, 'parse_amdhsa_notes', side_effect=kernels), \
                    mock.patch.object(gate, 'scan_disasm', return_value={}), \
                    mock.patch.object(gate, 'evaluate_kernel_errors', return_value=[]), \
                    mock.patch('builtins.print'), self.assertRaises(SystemExit) as result:
                gate.main(['--require-abi-set', '--kernarg-map', 'abi', 'a.hsaco', 'b.hsaco'])
            self.assertEqual(result.exception.code, rc)

    def test_green_all_hidden_offsets_at_or_after_implicit_base(self):
        k = self.parsed_kernel()
        self.assertEqual(gate.check_kernarg_abi(k, 24), [])
        hid = {a["value_kind"]: a["offset"] for a in k["args"] if a["value_kind"].startswith("hidden_")}
        self.assertEqual(hid["hidden_block_count_x"], 24)
        self.assertEqual(hid["hidden_grid_dims"], 88)

    def test_red_non_block_hidden_arg_before_implicit_base(self):
        k = self.parsed_kernel()
        for a in k["args"]:
            if a.get("value_kind") == "hidden_global_offset_x":
                a["offset"] = 16
        errs = gate.check_kernarg_abi(k, 24)
        self.assertIn("hidden_global_offset_x offset 16 < align_up(kernarg_bytes=24,8)=24", errs)

    def test_red_hidden_arg_missing_offset(self):
        k = self.parsed_kernel()
        for a in k["args"]:
            if a.get("value_kind") == "hidden_grid_dims":
                a.pop("offset", None)
        errs = gate.check_kernarg_abi(k, 24)
        self.assertIn("hidden_grid_dims has no .offset metadata", errs)

    def test_red_hidden_arg_missing_size(self):
        k = self.parsed_kernel()
        for a in k["args"]:
            if a.get("value_kind") == "hidden_grid_dims":
                a.pop("size", None)
        errs = gate.check_kernarg_abi(k, 24)
        self.assertIn("hidden_grid_dims has no .size metadata", errs)

    def test_red_hidden_args_overlap(self):
        k = self.parsed_kernel()
        for a in k["args"]:
            if a.get("value_kind") == "hidden_group_size_y":
                a["offset"] = 37  # overlaps hidden_group_size_x at [36,38)
        errs = gate.check_kernarg_abi(k, 24)
        self.assertTrue(any("hidden args overlap" in e for e in errs), errs)

    def test_red_hidden_arg_outside_segment(self):
        k = self.parsed_kernel()
        for a in k["args"]:
            if a.get("value_kind") == "hidden_grid_dims":
                a["offset"] = 279
                a["size"] = 4
        errs = gate.check_kernarg_abi(k, 24)
        self.assertTrue(any("hidden_grid_dims ends at 283 > .kernarg_segment_size 280" in e
                            for e in errs), errs)


@unittest.skipUnless(os.environ.get("VJ_HSACO_CORPUS_DIR"), "set VJ_HSACO_CORPUS_DIR to scan a corpus")
class OptionalCorpusZeroFalsePositive(unittest.TestCase):
    def test_corpus_new_checks_have_no_false_positives(self):
        files = sorted(glob.glob(os.path.join(os.environ["VJ_HSACO_CORPUS_DIR"], "*.hsaco")))
        self.assertTrue(files, "corpus directory has no .hsaco files")
        for path in files:
            kernels = gate.parse_amdhsa_notes(path)
            dis = gate.scan_disasm(path)
            for k in kernels:
                d = dis.get(k["name"], {"flat": 0, "mul_u32": 0, "s_bfe_i64": 0,
                                        "endpgm": 0, "ins": 0, "bad_decode": 0, "deny": []})
                errs = []
                if k.get("wavefront", 64) != 64:
                    errs.append(f"wavefront_size={k.get('wavefront')}!=64")
                if d["ins"] <= 0:
                    errs.append("empty kernel disasm")
                if d["endpgm"] <= 0:
                    errs.append("missing s_endpgm")
                if d["bad_decode"] > 0:
                    errs.append(f"bad_decode={d['bad_decode']}")
                if d["deny"]:
                    errs.append("deny_isa=" + ",".join(sorted(set(d["deny"]))))
                self.assertEqual(errs, [], f"{path}:{k['name']}: {errs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
