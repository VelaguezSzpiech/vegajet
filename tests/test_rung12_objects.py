#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Rung 1/2a code-object budget (stdlib ELF reader, no LLVM tools needed).

Every new kernel must keep its .text symbol <= 16 KiB (one gfx906 L1I: zero overflow term in
the Iron Rule), a zero private segment (no scratch), <= 40 VGPRs (6 waves/SIMD) and the exact
by-value kernarg size the host packs. VJ_HSACO_DIR selects the object directory
(default build-gpu/hsaco); the test skips when the objects are not built (CPU-only trees).
"""
import os
import pathlib
import struct
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HSACO = pathlib.Path(os.environ.get('VJ_HSACO_DIR', ROOT / 'build-gpu' / 'hsaco'))
L1I = 16384
# object -> {symbol: explicit kernarg bytes}
OBJECTS = {
    'vj_ds41_fitq_dynk_gu.hsaco': {'vj_ds41_fitq_t3_gu_dynk': 112},
    'vj_ds41_fitq_dynk_bridge.hsaco': {'vj_ds41_fitq_gu_bridge_dynk': 80},
    'vj_ds41_fitq_dynk_down.hsaco': {'vj_ds41_fitq_down_h128_dynk': 96},
    'vj_ds41_fitq_dynk_raw_down.hsaco': {'vj_ds41_fitq_raw_down_h128_dynk': 96},
    'vj_ds41_q2_dp4a_streamer.hsaco': {'vj_ds41_q2_dp4a_streamer': 48, 'vj_ds41_q2_stream_only': 48},
    'vj_moonshot_g1_streamer.hsaco': {'vj_moonshot_g1_streamer': 40},
    # Production VJ_Q2G64 routed FFN (VJ_DS41_Q2_ROUTED_OVERLAY / VJ_DS41_Q2_REPACK_AT_LOAD).
    'vj_ds41_q2_gu.hsaco': {'vj_ds41_q2_gu_raw': 56},
    'vj_ds41_q2_down.hsaco': {'vj_ds41_q2_down_raw': 48},
}


def elf_symbols(raw):
    """{name: (value, size, section_index)} from .symtab of a little-endian ELF64 object."""
    if raw[:4] != b'\x7fELF' or raw[4] != 2 or raw[5] != 1:
        raise ValueError('not an ELF64 LE object')
    shoff, = struct.unpack_from('<Q', raw, 0x28)
    shentsize, shnum = struct.unpack_from('<HH', raw, 0x3A)
    sections = [struct.unpack_from('<IIQQQQIIQQ', raw, shoff + i * shentsize) for i in range(shnum)]
    out = {}
    for sh in sections:
        if sh[1] != 2:  # SHT_SYMTAB
            continue
        strtab = sections[sh[6]]
        for off in range(sh[4], sh[4] + sh[5], sh[9]):
            name, info, other, shndx, value, size = struct.unpack_from('<IBBHQQ', raw, off)
            end = raw.index(b'\0', strtab[4] + name)
            out[raw[strtab[4] + name:end].decode()] = (value, size, shndx, sections[shndx] if shndx < shnum else None)
    return out


def kernel_descriptor(raw, sym):
    """amdhsa kernel descriptor (64 B) located through its section's file offset."""
    value, size, _, sec = sym
    if size != 64 or sec is None:
        raise ValueError('bad kernel descriptor symbol')
    off = sec[4] + (value - sec[3])  # sh_offset + (st_value - sh_addr)
    return raw[off:off + 64]


@unittest.skipUnless(all((HSACO / o).is_file() for o in OBJECTS), f'objects not built in {HSACO}')
class Rung12Objects(unittest.TestCase):
    def test_budgets(self):
        for obj, kernels in OBJECTS.items():
            raw = (HSACO / obj).read_bytes()
            syms = elf_symbols(raw)
            for name, kernarg in kernels.items():
                with self.subTest(kernel=name):
                    self.assertIn(name, syms)
                    self.assertLessEqual(syms[name][1], L1I, f'{name}: .text {syms[name][1]} B > 16 KiB')
                    kd = kernel_descriptor(raw, syms[name + '.kd'])
                    group, private, kernarg_size = struct.unpack_from('<III', kd, 0)
                    rsrc1, = struct.unpack_from('<I', kd, 48)
                    vgprs = ((rsrc1 & 0x3F) + 1) * 4
                    self.assertEqual(private, 0, f'{name}: scratch {private} B')
                    self.assertLessEqual(vgprs, 40, f'{name}: {vgprs} VGPRs > 40 (below 6 waves/SIMD)')
                    self.assertLessEqual(group, 10240, f'{name}: LDS {group} B')
                    # Explicit args, then the 256 B implicit block (v5 ABI) only if the kernel reads it.
                    self.assertIn(kernarg_size, (kernarg, kernarg + 256), f'{name}: kernarg segment {kernarg_size}')


if __name__ == '__main__':
    unittest.main()
