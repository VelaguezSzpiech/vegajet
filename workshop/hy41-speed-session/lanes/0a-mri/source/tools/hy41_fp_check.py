#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_fp_check.py NEW.hsaco:KERNEL REFERENCE.hsaco:KERNEL
A kernel that must repeat another one bit for bit may use only the kinds of rounding instructions that the reference uses in the BUILT code, and must
run in the same floating-point mode. Same source is no proof: the compiler may join a product and a conversion (v_fma_mixlo_f16), a product and
a sum (v_mad, v_fma), or take a native approximation. Exit 1 on a kind of instruction the reference does not have or on another mode."""
import re, struct, subprocess, sys
T = '/opt/rocm-6.4.1/llvm/bin/'
ROUND = re.compile(r'v_(pk_)?(add|sub|subrev|mul|mad|mac|madak|madmk|macak|fma|fmac|fmaak|fmamk|div|rcp|rsq|sqrt|exp|log|sin|cos|ldexp|cvt|rndne|trunc|ceil|floor|fract|frexp|dot)\w*(f16|f32|f64)')
# Named exceptions, only for these kernels (coordinator, 2026-12-26). v_cvt_f32_f16 rounds nothing: every FP16 number is an FP32 number. The reference converts the same cache values inside v_fma_mix_f32.
EXACT = {'vj_hy41_pre_vals_wparts': {'v_cvt_f32_f16'}, 'vj_hy41_pre_vals_sparse': {'v_cvt_f32_f16'}}
run = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True).stdout
def kinds(path, kernel):
    on = False; out = {}
    for l in run(T+'llvm-objdump', '-d', '--no-show-raw-insn', path).splitlines():
        m = re.match(r'[0-9a-f]+ <(\S+)>:', l)
        if m: on = m[1] == kernel; continue
        if on and l.split():
            n = re.sub(r'_(e32|e64|sdwa|dpp)$', '', l.split()[0])
            n = {'v_subrev_f32': 'v_sub_f32'}.get(n, n)
            if ROUND.match(n): out[n] = out.get(n, 0)+1
    return out
def mode(path, kernel):
    s = next(l.replace('[ ', '[').split() for l in run(T+'llvm-readelf', '-SW', path).splitlines() if ' .rodata ' in l); d = open(path, 'rb').read()
    a = next(int(l.split()[1], 16) for l in run(T+'llvm-readelf', '-sW', path).splitlines() if l.split() and l.split()[-1] == kernel+'.kd')
    r = struct.unpack_from('<I', d, a-int(s[3], 16)+int(s[4], 16)+48)[0]
    return r >> 12 & 0xff, r >> 21 & 1, r >> 23 & 1            # round and denormal modes, dx10_clamp, ieee
new, ref = (x.rsplit(':', 1) for x in sys.argv[1:3])
a, b = kinds(*new), kinds(*ref); let = (set(a)-set(b)) & EXACT.get(new[1], set()); extra = sorted(set(a)-set(b)-let); same = mode(*new) == mode(*ref)
print(f'{new[1]} {a}\n{ref[1]} {b}')
bad = extra or not same or not a or not b
if let: print('named exception, exact conversion:', ', '.join(sorted(let)))
print('FP check', 'FAIL: '+(', '.join(extra) or 'mode or no code') if bad else 'PASS: no rounding instruction that the reference does not use, same mode'); sys.exit(bool(bad))
