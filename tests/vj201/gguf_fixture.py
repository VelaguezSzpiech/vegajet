#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic Ornith-shaped GGUF for the VJ-201 pack tests (deterministic, tiny, no real weights).

Layout: 2 blocks, both GDN blocks (ssm.state_size/group_count/time_step_rank present). Shapes are chosen so
every quantizer sees a real distribution and every writer group is exercisable:

  token_embd.weight        Q8_0  [D, 64]      (head: q8 table)
  output.weight            Q8_0  [D, 64]      (head: q8 lm head)
  blk.N.attn_qkv.weight    Q4_K  [D, 192]     (trunk: gdn qkv rows)
  blk.N.attn_gate.weight   Q4_K  [D, 32]
  blk.N.ssm_alpha.weight   Q4_K  [D, 32]
  blk.N.ssm_beta.weight    Q4_K  [D, 32]
  blk.N.ssm_out.weight     Q4_K  [D, 64]      (trunk: column-indexed)
  blk.N.ffn_gate_shexp     Q4_K  [D, 32]
  blk.N.ffn_up_shexp       Q4_K  [D, 32]
  blk.N.ffn_down_shexp     Q4_K  [D, 32]      (trunk: column window)
  blk.N.*_norm, ssm_a/dt/conv1d, ffn_gate_inp*  F32 (source-side, never packed)
  blk.N.ffn_{gate,up}_exps Q4_K  [k=64, D, 4] (experts: IQ split of a 2-D-per-expert stack is not shaped)
"""
import os
import struct
import sys

D = 256
BLOCKS = 2

TYPES = {"F32": 0, "Q8_0": 8, "Q4_K": 12}
BLOCK = {"F32": (1, 4), "Q8_0": (32, 34), "Q4_K": (256, 144)}


def f32_to_fp16(x):
    b = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    sign = (b >> 31) & 1
    exp = (b >> 23) & 0xFF
    man = b & 0x7FFFFF
    if exp == 0xFF:
        return (sign << 15) | 0x7C00 | (0x200 if man else 0)
    e = exp - 127 + 15
    if e >= 0x1F:
        return (sign << 15) | 0x7C00
    if e <= 0:
        if e < -10:
            return sign << 15
        man |= 0x800000
        shift = 14 - e
        half = man >> shift
        rem = man & ((1 << shift) - 1)
        halfway = 1 << (shift - 1)
        if rem > halfway or (rem == halfway and (half & 1)):
            half += 1
        return (sign << 15) | half
    half = ((e & 0x1F) << 10) | (man >> 13)
    rem = man & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (half & 1)):
        half += 1
    return (sign << 15) | half


def payload_q8_0(cols, rows, seed):
    out = bytearray()
    for r in range(rows):
        for b in range(cols // 32):
            d = 0.02 + 0.002 * float((r + b + seed) % 9)
            out += struct.pack("<H", f32_to_fp16(d))
            for i in range(32):
                out.append(((r * 5 + b * 11 + seed * 7 + i * 3) % 200 - 100) & 0xFF)
    return bytes(out)


def payload_q4_k(n_elems, rows, seed):
    assert n_elems % 256 == 0, n_elems

    # A real Q4_K block: d/dmin fp16, 12 packed scale/min bytes, 128 nibbles. Values are deterministic
    # filler; the pack's bytes come from the same decoder, so only determinism and block shape matter.
    out = bytearray()
    for b in range(n_elems // 256):
        d = 0.01 + 0.001 * float((b + seed) % 7)
        dmin = 0.004 + 0.0005 * float((seed + b) % 5)
        out += struct.pack("<HH", f32_to_fp16(d), f32_to_fp16(dmin))
        for i in range(12):
            out.append((b * 3 + seed * 5 + i * 11) % 63)
        for i in range(128):
            out.append((b * 7 + seed * 3 + i * 5) & 0xFF)
    return bytes(out)


def payload_f32(cols, rows, seed):
    out = bytearray()
    for r in range(rows):
        for c in range(cols):
            v = 0.5 - 0.01 * float((r * 3 + c * 7 + seed) % 100)
            out += struct.pack("<f", v)
    return bytes(out)


def build():
    tensors = []

    def add(name, ty, ne, seed):
        be, bb = BLOCK[ty]
        rows = 1
        for d in ne[1:]:
            rows *= d
        # A 3-D stack's payload is ne[1] * ne[2] rows of ne[0] (one matrix per expert), like a 2-D tensor
        # of ne[0] x (ne[1] * ne[2]).
        if len(ne) > 2:
            rows = ne[1] * ne[2]
        n = 1
        for d in ne:
            n *= d
        # The runtime requires block-aligned rows; whole blocks are the only layout the decoder accepts.
        assert ne[0] % 32 == 0 and n % 32 == 0, (name, ne)  # rows are 32-elem blocks; stacks add whole blocks
        if ty == "Q8_0":
            data = payload_q8_0(ne[0], rows, seed)
        elif ty == "Q4_K":
            # Block count follows the total element count; n_bytes() must agree exactly.
            data = payload_q4_k(n, rows, seed)
            assert len(data) == n // 256 * 144, (name, ne, len(data), n // 256 * 144)
        else:
            data = payload_f32(ne[0], rows, seed)
        tensors.append((name, ty, ne, data))

    add("token_embd.weight", "Q8_0", [D, 64], 1)
    add("output.weight", "Q8_0", [D, 64], 2)
    for il in range(BLOCKS):
        p = "blk.%d." % il
        add(p + "attn_norm.weight", "F32", [D], il + 3)
        add(p + "post_attention_norm.weight", "F32", [D], il + 4)
        add(p + "attn_qkv.weight", "Q4_K", [D, 192], il + 5)
        add(p + "attn_gate.weight", "Q4_K", [D, 32], il + 6)
        add(p + "ssm_alpha.weight", "Q4_K", [D, 32], il + 7)
        add(p + "ssm_beta.weight", "Q4_K", [D, 32], il + 8)
        add(p + "ssm_out.weight", "Q4_K", [D, 64], il + 9)
        add(p + "ssm_conv1d.weight", "F32", [D, 1], il + 10)
        add(p + "ssm_a", "F32", [D], il + 11)
        add(p + "ssm_dt.bias", "F32", [32], il + 12)
        add(p + "ssm_norm.weight", "F32", [D], il + 13)
        add(p + "ffn_gate_inp.weight", "F32", [D, 2], il + 14)
        add(p + "ffn_gate_inp_shexp.weight", "F32", [D], il + 15)
        add(p + "ffn_gate_shexp.weight", "Q4_K", [D, 32], il + 16)
        add(p + "ffn_up_shexp.weight", "Q4_K", [D, 32], il + 17)
        add(p + "ffn_down_shexp.weight", "Q4_K", [D, 32], il + 18)
        add(p + "ffn_gate_exps.weight", "Q4_K", [32, D, 8], il + 19)
        add(p + "ffn_up_exps.weight", "Q4_K", [32, D, 8], il + 21)
        add(p + "ffn_down_exps.weight", "Q4_K", [D, 32, 8], il + 23)

    kvs = [
        ("general.architecture", 8, "qwen35moe"),
        ("qwen35moe.block_count", 4, BLOCKS),
        ("qwen35moe.embedding_length", 4, D),
        ("qwen35moe.attention.head_count", 4, 4),
        ("qwen35moe.attention.head_count_kv", 4, 2),
        ("qwen35moe.ssm.state_size", 4, 8),
        ("qwen35moe.ssm.group_count", 4, 2),
        ("qwen35moe.ssm.time_step_rank", 4, 4),
        ("qwen35moe.expert_count", 4, 8),
        ("qwen35moe.expert_used_count", 4, 1),
    ]

    def s(b):
        return struct.pack("<Q", len(b)) + b

    kv = b""
    for key, ty, val in kvs:
        kv += s(key.encode()) + struct.pack("<I", ty)
        if ty == 8:
            kv += s(val.encode())
        elif ty == 4:
            kv += struct.pack("<I", val)
        else:
            raise SystemExit("KV type not supported by the fixture")

    heads = b""
    off = 0
    for name, ty, ne, data in tensors:
        heads += s(name.encode()) + struct.pack("<I", len(ne))
        heads += struct.pack("<" + "Q" * len(ne), *ne)
        heads += struct.pack("<I", TYPES[ty]) + struct.pack("<Q", off)
        off += (len(data) + 31) // 32 * 32
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(kvs)) + kv + heads
    while len(out) % 32:
        out += b"\0"
    for name, ty, ne, data in tensors:
        out += data
        while len(out) % 32:
            out += b"\0"
    return out


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--list":
        blob = build()
        print(len(blob))
    elif len(sys.argv) == 2:
        with open(sys.argv[1], "wb") as f:
            f.write(build())
    else:
        sys.stdout.buffer.write(build())
