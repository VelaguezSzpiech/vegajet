#!/usr/bin/env python3
from pathlib import Path
import sys
v=sys.argv[1]; d=Path('/srv/dev-bulk/builds/hy41/astra2')/v;src=Path('../src/ops/kernels');s=(src/'vj_hy41_beside.hip').read_text();target=d/'ops/kernels';target.mkdir(parents=True,exist_ok=True)
def rep(a,b):
 global s
 assert s.count(a)==1,a;s=s.replace(a,b)
bar='        __builtin_amdgcn_sched_barrier(0);\n'
for p in v.split('-')[1:]:
 if p=='base':label='replay gate32 reference query alone'
 elif p.startswith('pack'):
  n=int(p[4:]);assert n in (2,4,8)
  # Each wave reads n adjacent elements per lane. Dimension count 576 is
  # divisible by all n; predicate the final partial wave before any access.
  a=s.index('            UN for (uint32_t d = 0; d < 9u; ++d) {\n                const uint32_t i = d * 64u + lane;');b=s.index('\n        }\n        __syncthreads();',a)
  s=s[:a]+'''            UN for (uint32_t d = 0; d < 9u; d += NNu) {
                const uint32_t i = d * 64u + lane * NNu;
                if (i < kKvRow) {
                    uint16_t rec[4][NN];
                    UN for (uint32_t r = 0; r < 4u; ++r)
                        __builtin_memcpy(rec[r], gp<const uint16_t>(at[r]) + i, 2u * NNu);
                    UN for (uint32_t j = 0; j < NNu; ++j)
                        four[wave * kKvRow + i + j] = Four{uint32_t(rec[0][j]) | uint32_t(rec[1][j]) << 16, uint32_t(rec[2][j]) | uint32_t(rec[3][j]) << 16};
                }
            }'''.replace('NN',str(n))+s[b:];label=f'load {n} contiguous cache halves'
 elif p.startswith('perm'):
  n=int(p[4:]);assert n in (2,4,8)
  a=s.index('            UN for (uint32_t d = 0; d < 9u; ++d) {\n                const uint32_t i = d * 64u + lane;');b=s.index('\n        }\n        __syncthreads();',a)
  s=s[:a]+'''            UN for (uint32_t d = 0; d < 9u; d += NNu) {
                const uint32_t i = d * 64u + lane * NNu;
                if (i < kKvRow) {
                    uint32_t rec[4][NN/2];
                    UN for (uint32_t r = 0; r < 4u; ++r)
                        __builtin_memcpy(rec[r], gp<const uint16_t>(at[r]) + i, 2u * NNu);
                    UN for (uint32_t j = 0; j < NNu; ++j) {
                        const uint32_t mask = (j & 1u) ? 0x07060302u : 0x05040100u;
                        four[wave * kKvRow + i + j] = Four{__builtin_amdgcn_perm(rec[1][j/2], rec[0][j/2], mask), __builtin_amdgcn_perm(rec[3][j/2], rec[2][j/2], mask)};
                    }
                }
            }'''.replace('NN',str(n))+s[b:];label=f'permute {n} halves between rows'
 elif p=='cachefirst':
  a=s.index('    if (mine) {\n        const uint64_t qb');b=s.index('\n#endif',a);query=s[a:b];s=s[:a]+s[b:]
  rep('        __syncthreads();\n        if (!mine) continue;',query.replace('if (mine)', 'if (mine && k == from)')+'\n        __syncthreads();\n        if (!mine) continue;');label='issue cache rows before query'
 elif p.startswith('burst'):
  n=int(p[5:]);assert n in (1,2,3,4,6,9)
  a=s.index('        UN for (uint32_t d = 0; d < 8u; ++d) qv[d] = p[d]');b=s.index('    float s[8]',a)
  s=s[:a]+'''    }
#endif
'''+s[b:];rep('    float qv[9];','    float qv[9], p[25];');rep('        float p[25];\n','');rep('        if (a.sparse) {','''        if (a.sparse) {
            if (k == from && mine) {
                UN for (uint32_t d = 0; d < 8u; ++d) qv[d] = p[d] + p[8u + d] + p[16u + d];
                qv[8] = p[24];
            }''');rep('            uint32_t p = start / 4u;', '            uint32_t p = start / 4u;')
  # Move fold after first n window cache loads. No additional cache traffic.
  rep('                four[wave * kKvRow + i] = Four{h0',f'''                if (d == {n-1}u && k == from && mine) {{
                    __builtin_amdgcn_sched_barrier(0);
                    UN for (uint32_t j = 0; j < 8u; ++j) qv[j] = p[j] + p[8u + j] + p[16u + j];
                    qv[8] = p[24];
                }}
                four[wave * kKvRow + i] = Four{{h0''');label=f'fold query after {n} chunks'
 elif p=='overlap':
  a=s.index('        UN for (uint32_t d = 0; d < 8u; ++d) qv[d] = p[d]');b=s.index('    float s[8]',a)
  s=s[:a]+'''    }
#endif
'''+s[b:];rep('    float qv[9];','    float qv[9], p[25];');rep('        float p[25];\n','');rep('        __syncthreads();\n        if (!mine) continue;', '''        if (k == from && mine) {
            UN for (uint32_t j = 0; j < 8u; ++j) qv[j] = p[j] + p[8u + j] + p[16u + j];
            qv[8] = p[24];
        }
        __syncthreads();
        if (!mine) continue;''');label='fold query after cache issue'
 elif p.startswith('tail'):
  n=int(p[4:]);assert n in (2,3,4,5,6)
  rep('kBesideAhead = 4u;',f'kBesideAhead = {n}u;')
  a=s.index('#pragma nounroll\n    for (; r < a.rows; ++r)');b=s.index('\n#else',a)
  s=s[:a]+'''    if (r < a.rows) {
        float v[kBesideAhead-1u][8];
        UN for (uint32_t j = 0; j + 1u < kBesideAhead; ++j) {
            uint32_t src = r+j < a.rows ? r+j : r;
            UN for (uint32_t d = 0; d < 8u; ++d) v[j][d] = beside_at(from_va + uint64_t(src) * (kBesideStride * 4u), lane, d * 64u);
        }
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t j = 0; j + 1u < kBesideAhead; ++j) {
            if (r+j < a.rows) {
                float w = lane_of(f, r+j);
                UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w, v[j][d], s[d]);
            }
        }
    }'''+s[b:];label=f'batch residual after {n} rows'
 elif p=='once':
  rep('const float keep = simd::expf1(m - mn);','const float keep = k == from ? 0.f : simd::expf1(m - mn);');label='skip first empty state exponential'
 elif p=='before':
  rep('    const bool mine = h < a.nh;', '    const bool mine = h < a.nh;\n    const float prior = q8s::cp(a.sinks)[mine ? h : 0u];\n    __builtin_amdgcn_sched_barrier(0);');s=s.replace('const float sink = q8s::cp(a.sinks)[h]', 'const float sink = prior');label='request sink with initial query'
 elif p.startswith('gate'):
  n=int(p[4:]);assert n in (1,2,3)
  rep('first = wave * 12u;',f'first = ((wave + t * {n}u) & 3u) * 12u;');rep('part[wave * 64u + lane] = v;',f'part[((wave + t * {n}u) & 3u) * 64u + lane] = v;');label=f'rotate gate waves by {n}'
 else:raise ValueError(p)
(target/'vj_hy41_beside.hip').write_text(s);(d/'change').write_text(label)
