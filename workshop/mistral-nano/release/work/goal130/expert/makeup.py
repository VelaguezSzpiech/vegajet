from pathlib import Path
import os
s=(Path(os.environ['S'])/'ops/kernels/m5n/vj_m5n_compact.hip').read_text()
s=s.replace('#define BLOCK 256','#define BLOCK 256\n#ifndef TILES\n#define TILES 2\n#endif')
s=s.replace('const unsigned tiles = UP ? (arg.hs + BLOCK / 4 - 1) / (BLOCK / 4) : (768 / (BLOCK / 4));','const unsigned tiles = (arg.hs + TILES * 64 - 1) / (TILES * 64);')
s=s.replace('constexpr unsigned R = BLOCK / 4;','constexpr unsigned R = TILES * 64;')
s=s.replace('    __shared__ union {','    __shared__ struct {')
s=s.replace('    float acc[M5N_GROUP] = {};\n    if (row < rows) {','''    // Every output block reuses the same immutable activation tile.
#pragma unroll 1
    for (unsigned sub = 0; sub < TILES && tile * R + sub * 64 < rows; ++sub) {
    float acc[M5N_GROUP] = {};
    if (row + sub*64 < rows) {''')
s=s.replace('rec, rows, row, cols, L.x, acc','rec, rows, row + sub*64, cols, L.x, acc')
s=s.replace('''#if UP
    __syncthreads();
#pragma unroll
    for (unsigned t = 0; t < M5N_GROUP; t++)
        if (!(tid & 3) && t < nt) L.v[t][r] = acc[t];
    __syncthreads();''','''#if UP
#pragma unroll
    for (unsigned t = 0; t < M5N_GROUP; t++)
        if (!(tid & 3) && t < nt) L.v[t][r+sub*64] = acc[t];
    }
    __syncthreads();''')
s=s.replace('const unsigned item = work / tiles, tile = work % tiles;', '''const unsigned item = work / tiles, tile = work % tiles;''')
assert 'r+sub*64' in s
Path('reuse.hip').write_text(s)
