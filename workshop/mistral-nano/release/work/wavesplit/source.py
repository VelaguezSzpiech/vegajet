from pathlib import Path
src=Path('../../src')
p=src/'ops/kernels/m5n/vj_m5n_wave_split.hip'
q=Path('quad.hip').read_text()
s=Path('single.hip').read_text()
def branch(s):return s[s.index(' __shared__ uint4'):s.index('    unsigned h=0;')]
q=q.replace(branch(q),'''// Stage four adjacent dot16 vectors per output for coalesced reads.
#if COALESCED
'''+branch(q)+'#else\n'+branch(s)+'#endif\n')
q=q.replace('    unsigned h=0;', '''    // A bit carry merges a completed pair of subtrees. Each lane owns its
    // stack in dynamic LDS. Preserve the reference XOR 1,2,4,8,16,32 tree.
    unsigned h=0;''')
q=q.replace('ENTRY(merge64)', '''// Finish the high bits of the same tree before the activation and Q8 epilogue.
ENTRY(merge64)''')
q=q.replace('ENTRY(norm64)', '''// Head normalization as in seg512_wg, once per batch row.
ENTRY(norm64)''')
q=q.replace('    unsigned nw=blockDim.x/64;', '')
q=q.replace('unsigned nw=blockDim.x/64;', '')
pure=Path('pure.hip').read_text()
p.write_text('''// SPDX-License-Identifier: AGPL-3.0-only
// Only single-product, gate-free sets. The unused GDP addresses carry temporary
// buffers (proj for partial sums, or proj/rec for normalized Q8 inputs/scales).
// The wave-M kernel uses one group per output with five rows per wave.
#ifdef PURE_M
#define AUX 3
#define XC 0
'''+pure+'\n#else\n'+q+'\n#endif\n')
