#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Run real EQ2 GFX906 instructions on analytical nonzero inputs; report simulated time, not tokens/s."""
import argparse
import os
from pathlib import Path
import struct
import sys
import numpy as np

P = argparse.ArgumentParser(description=__doc__)
P.add_argument('object', type=Path)
P.add_argument('--kernel', choices=['gu4', 'gu3', 'down'], required=True)
P.add_argument('--tokens', choices=[1, 2, 4, 8], type=int, default=4)
P.add_argument('--model-width', type=int, default=512)
P.add_argument('--routed-experts', choices=[1, 2], type=int, default=1)
P.add_argument('--ff-width', choices=[32, 160, 192, 512], type=int, default=160)
P.add_argument('--objdump', help='AMDGPU llvm-objdump if ROCm is not installed')
opt = P.parse_args()
os.environ.setdefault('SIM_NOPAUSE', '1')
if opt.objdump:
    os.environ['IRONGATE_OBJDUMP'] = opt.objdump
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'irongate'))
import card
import isa
if opt.objdump and hasattr(isa, 'OBJDUMP'):
    isa.OBJDUMP = opt.objdump  # older IronGate copies; same disassembler in both arms
code = isa.Code(str(opt.object))
k = {'gu4': 'vj_moe_eq2_gu_dot8_kernel', 'gu3': 'vj_moe_eq2_gu_q3_kernel',
     'down': 'vj_moe_eq2_down_dot8_kernel'}[opt.kernel]
M, D, F = opt.tokens, opt.model_width, opt.ff_width
if D % 32 or not 32 <= D <= 16384:
    P.error('model width must be a multiple of 32 between 32 and 16384')
# Every token selects E=1 or E=2 experts. The planned slots are expert-major,
# but top_w below is token-major. The second expert uses a distinct scale.
E = opt.routed_experts
plan = np.zeros(648, '<u4')
plan[:8] = (M, E, E, E, M*E, 0, 1, E*int(M == 1))
for e in range(E):
    plan[8+8*e:16+8*e] = (e, M, M*e, M, 0, int(M > 1), 0, 0)
    q = 520+2*M*e
    plan[q:q+2*M:2] = np.arange(M)
    plan[q+1:q+2*M:2] = e
down = opt.kernel == 'down'
q3 = opt.kernel == 'gu3'
rows, cols = (D, F) if down else (F, D)
cb = cols//32 * (12 if q3 else 16)
cs, sb = (cb+15)//16*16, cols//32*2
ss = (sb+15)//16*16
lay = struct.pack('<12I', q3, rows, cols, cb, cs, sb, ss, (cs+255)//256, 0, 1, 0, 0)
weights = np.zeros((E*rows, cs), np.uint8)
if q3:
    weights[:, :cb].reshape(E*rows, -1, 12)[:, :, :8] = 0x55
else:
    weights[:, :cb] = 0x11
scales = np.zeros((E*rows, ss//2), '<f2')
for e in range(E):
    scales[e*rows:(e+1)*rows, :cols//32] = (e+1)/16
# Introduce a change across the 512-column chunk boundary; a stale chunk cannot pass the oracle.
act = (1 + np.arange(M, dtype='i1')[:, None] + (np.arange(cols)//512 % 2).astype('i1')[None, :])
if down:
    act = np.vstack([act + e for e in range(E)])
scale = np.full((M*E if down else M, cols//32), 1/32, '<f4')
route = np.ones((M,E), '<f4')
if E == 2:
    route[:, 0], route[:, 1] = 0.25, 0.75

segs = []
def ptr(a):
    va = (1 << 44) + len(segs) * (1 << 26)
    segs.append((va, a.reshape(-1).view(np.uint8)))
    return struct.pack('<Q', va)

if down:
    out = np.full((M, D), np.nan, '<f4')
    args = [ptr(plan), ptr(weights), ptr(scales), lay, ptr(route), ptr(act), ptr(scale), ptr(out)]
    groups = D//16
else:
    out = np.full((M*E, F), -88, 'i1')
    oscale = np.full((M*E, F//32), np.nan, '<f4')
    args = [ptr(plan), ptr(weights), ptr(scales), lay, ptr(weights.copy()), ptr(scales.copy()), lay,
            ptr(act), ptr(scale), ptr(out), ptr(oscale)]
    groups = F//32
args += [struct.pack('<I', D), struct.pack('<I', F)]
meta = [v for v in code.meta()[k] if not v['.value_kind'].startswith('hidden')]
if len(meta) != len(args):
    raise ValueError('EQ2 ABI argument count changed')
ka = bytearray(max(x['.offset'] + x['.size'] for x in meta))
for x, val in zip(meta, args):
    if len(val) != x['.size']:
        raise ValueError('EQ2 ABI argument size changed')
    ka[x['.offset']:x['.offset']+len(val)] = val
r = card.launch(code, k, bytes(ka), (groups*256, 1 if down else E, 1), (256, 1, 1), segs, dry=False, threads=2)
dot = act.astype('<f4').sum(axis=1)/512
if down:
    gold = sum(route[:,e] * (e+1) * dot[e*M:(e+1)*M] for e in range(E))
    ok = np.array_equal(out, np.broadcast_to(gold[:, None], out.shape))
else:
    dot = np.concatenate([(e+1)*dot for e in range(E)])
    gold = (dot*dot/(1+np.exp(-dot)))/127
    ok = (out == 127).all() and np.allclose(oscale, gold[:, None], rtol=2e-5, atol=1e-8)
soft = sum(card.soft.last)
print(f'SIMULATED {opt.kernel} M={M} E={E} d={D} ff={F}: {r["us"]:.3f} us, {r["groups"]} groups, '
      f'VGPR allocation={r["vgpr"]}, LDS={r["lds_size"]} B, soft bounds={soft}, oracle={"PASS" if ok else "FAIL"}')
if not ok or soft:
    sys.exit(1)
