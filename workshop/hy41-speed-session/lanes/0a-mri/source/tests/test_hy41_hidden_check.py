#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""test_hy41_hidden_check.py MODULE.hsaco [DIR]   Plants faults into a good object, one at a time; tools/hy41_hidden_check.py has to refuse every one of them."""
import os, re, struct, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import hy41_hidden_check as H
src = sys.argv[1]; raw = open(src, 'rb').read(); tmp = tempfile.mkdtemp(dir=sys.argv[2] if len(sys.argv) > 2 else None)
sect = subprocess.run([H.LLVM+'/llvm-readelf', '-SW', src], capture_output=True, text=True, check=True).stdout
m = re.search(r'\.text\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)', sect); shift = int(m[2], 16)-int(m[1], 16)
(name, ins), = ((n, i) for n, i in H.load(src).items() if 'down_rt' in n)
def run(edits):
    b = bytearray(raw)
    for at, data in edits: b[at:at+len(data)] = data
    f = os.path.join(tmp, 'x.hsaco'); open(f, 'wb').write(b); r = subprocess.run([sys.executable, '-B', H.__file__, f], capture_output=True, text=True); os.unlink(f); return r
word = lambda i, k=0: struct.unpack_from('<I', raw, ins[i][0]+shift+4*k)[0]
put = lambda i, w, k=0: (ins[i][0]+shift+4*k, struct.pack('<I', w))
loads = [i for i, x in enumerate(ins) if x[1].startswith('s_load_dwordx16')]; waits = [i for i, x in enumerate(ins) if x[1] == 's_waitcnt lgkmcnt(0)']
reads = [i for i, x in enumerate(ins) if x[1].startswith('v_dot2_f32_f16')]; NOP = 0xbf800000
assert run([]).returncode == 0, 'the good object is refused'
bad = 0
def must(what, edits, say):
    global bad
    r = run(edits); ok = r.returncode == 1 and say in r.stdout; bad += not ok; print(('ok    ' if ok else 'MISSED'), what, '' if ok else r.stdout[-300:])
def between(a, b): return [w for w in waits if a < w < b]
i = loads[len(loads)//2]; r = next(x for x in reads if x > i and H.regs(ins[x][1].split(',')[2])[0][0]-H.LO >= 0 and (H.regs(ins[x][1].split(',')[2])[0][0]-H.LO)//16 == (H.regs(ins[i][1].split(',')[0].split()[1])[0][0]-H.LO)//16)
must('waits between a load and its first read removed', [put(w, NOP) for w in between(i, r)], 'under way')
must('last wait before the end removed', [put(waits[-1], NOP)], 'ends with a load')
must('load into the block that is in use (two loads into one block)', [put(i, (word(i) & ~(0x7f << 6)) | (word(loads[len(loads)//2+1]) & (0x7f << 6)))], 'block')
must('a dot product reads the block of another step', [put(r, (word(r, 1) & ~(0x1ff << 9)) | (((word(r, 1) >> 9 & 0x1ff)+32 if (word(r, 1) >> 9 & 0x1ff) < 68 else (word(r, 1) >> 9 & 0x1ff)-32) << 9), 1)], 'block')
must('a dot product dropped', [put(r, NOP), put(r, NOP, 1)], 'not been read to its end')
must('load dropped', [put(i, NOP), put(i, NOP, 1)], 'read')
must('base of a load is another register pair', [put(i, (word(i) & ~0x3f) | ((word(i)+2) & 0x3f))], 'base')
j = next(x for x in range(i, len(ins)) if ins[x][1].startswith('s_mov_b32') or ins[x][1].startswith('s_add_u32'))
must('compiler writes s40', [put(j, (word(j) & ~(0x7f << 16)) | 40 << 16)], 'uses s36..s99')
must('compiler reads s40', [put(j, (word(j) & ~0xff) | 40)], 'uses s36..s99')
ka = next(x for x in range(len(ins)) if ins[x][1].startswith('s_load_dword') and x < loads[0] and ('0x10' in ins[x][1] or '0x0' in ins[x][1]))
v = next(int(x.split()[1], 16) for x in subprocess.run([H.LLVM+'/llvm-readelf', '-sW', src], capture_output=True, text=True).stdout.splitlines() if x.split() and x.split()[-1] == name+'.kd')
ro = re.search(r'\.rodata\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)', sect); o = v-int(ro[1], 16)+int(ro[2], 16)+48; r1 = struct.unpack_from('<I', raw, o)[0]
must('descriptor with 40 scalar registers', [(o, struct.pack('<I', (r1 & ~(15 << 6)) | 4 << 6))], 'descriptor')
os.rmdir(tmp); print('test_hy41_hidden_check:', 'FAIL' if bad else 'PASS'); sys.exit(bad != 0)
