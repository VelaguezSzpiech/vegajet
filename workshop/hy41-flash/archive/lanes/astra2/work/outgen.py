#!/usr/bin/env python3
import sys,shutil
from pathlib import Path
v=sys.argv[1]; root=Path('/srv/dev-bulk/builds/hy41/astra2'); d=root/v; d.mkdir(exist_ok=True)
shutil.copyfile(root/'rev/mod/vj_hy41_trips2.hsaco',d/'vj_hy41_trips2.hsaco')
src=Path('../src/ops/kernels');name='vj_hy41_q8s_attn.hip';s=(src/name).read_text()
a=s.index('    const uint32_t g',s.index('void q8s_one_impl')); b=s.index('// ----',a); body=s[a:b]
labels=[]
for p in v.split('-')[1:]:
 if p=='base':labels.append('rebuild output with rotary first');continue
 if p.startswith('xor') or p.startswith('rot') or p=='flip':
  x='q8s::uniform(threadIdx.x >> 6)'
  if p=='flip': y='(WAVES - 1u - '+x+')';labels.append('reverse output wave assignment order')
  else:
   op='^' if p.startswith('xor') else '+';k=int(p[3:]);y=f'(({x} {op} (t * {k}u)) & (WAVES - 1u))';labels.append(f'{p[:3]} wave by {k} tiles')
  body=body.replace('const uint32_t wave = '+x+';',f'const uint32_t wave = (WAVES >= 8u && SPLIT == 1u && !FLAT) ? {y} : {x};')
 elif p.startswith('step'):
  k=int(p[4:]); assert k%2 and k%3
  body=body.replace('const uint32_t t = g / SPLIT,',f'const uint32_t t = (SPLIT == 1u && !FLAT && WAVES >= 8u && a.rows == 3072u && g < 48u) ? g * {k}u % 48u : g / SPLIT,');labels.append(f'output group stride {k} tiles')
 elif p.startswith('lds'):
  k=int(p[3:]); assert k in [1,2,4,8,16,32]
  body=body.replace('WAVES * 64u','WAVES * STRIDE').replace('wave * 64u','wave * STRIDE').replace('j * 64u','j * STRIDE').replace('__shared__ float part',f'constexpr uint32_t STRIDE = (WAVES >= 8u && SPLIT == 1u && !FLAT) ? {64+k}u : 64u;\n    __shared__ float part');labels.append(f'pad LDS row by {k}')
 elif p.startswith('pipe'):
  # For 5/6 records issue all loads of each pipeline stage at the
  # chosen point, without ever touching a record beyond this wave.
  mode=p[4:]; assert mode in ('step','batch','half','early','last')
  pre='''namespace vegajet::hy41::q8s {
__device__ __forceinline__ float five_six(uint64_t w, uint64_t x, uint32_t n) {
    C<float> xp = cp(x);
    X32 xs = load_x32(xp);
    __builtin_amdgcn_sched_barrier(0);
    Rec r[2] = {load_rec(w), load_rec(w + kQ8sRec)};
    __builtin_amdgcn_sched_barrier(0);
    float v = 0.f;
#pragma unroll
    for (uint32_t j = 0; j < 6u; ++j) {
        if (j == 5u && n == 5u) break;
        auto& next = r[j & 1u];
        const uint64_t address = w + uint64_t(j+2u) * kQ8sRec;
        v = record(next, xs, xp + j * 64u, j + 1u < n, v, [&](uint32_t z) {
            if (j + 2u < n) { REFILL }
        });
    }
    return v;
}
}
'''
  refill={'step':'refill(next, address, z);','batch':'if (z == 4u) next = load_rec(address);','half':'if (z == 1u || z == 3u) { refill(next, address, z-1u); refill(next, address, z); } else if (z == 4u) next.s = load_s(address);','early':'if (z < 4u) { refill(next, address, z); if (z == 0u) next.s = load_s(address); }','last':'if (z < 2u) refill(next, address, z); else if (z == 4u) { refill(next, address, 2u); refill(next, address, 3u); next.s=load_s(address); }'}[mode]
  pre=pre.replace('REFILL',refill);s=s[:s.index('namespace {')]+pre+s[s.index('namespace {'):];a+=len(pre);b+=len(pre)
  body=body.replace('        v = q8s::rows64(w, x, n);','''        if constexpr (WAVES >= 8u && SPLIT == 1u) {
            if (n == 5u || n == 6u) v = q8s::five_six(w, x, n);
            else v = q8s::rows64(w, x, n);
        } else v = q8s::rows64(w, x, n);''');labels.append(f'unroll five-six record refill {mode}')
 elif p.startswith('vec'):
  n=int(p[3:]);assert n in (2,4,8,16)
  body=body.replace('    part[wave * 64u + lane] = v;',f'''    if constexpr (WAVES >= {n}u && SPLIT == 1u && !FLAT) {{
        if (a.mode == kQ8sStore) {{
            part[wave / {n}u * {64*n}u + lane * {n}u + wave % {n}u] = v;
            __syncthreads();
            if (wave != 0u) return;
            float y = part[lane * {n}u];
#pragma unroll
            for (uint32_t j = 1u; j < WAVES; ++j) y += part[j / {n}u * {64*n}u + lane * {n}u + j % {n}u];
            simd::gp<float>(a.y)[t * 64u + lane] = y;
            return;
        }}
    }}
    part[wave * 64u + lane] = v;''');labels.append(f'transpose LDS by {n} waves')
 elif p=='split':
  # Each wave writes its own values into an LDS row, one output segment per wave.
  body=body.replace('    if (wave != 0u) return;', '''    if constexpr (WAVES >= 8u && SPLIT == 1u && !FLAT) {
        if (a.mode == 0u) {
            if (lane >= 64u / WAVES) return;
            const uint32_t row = wave * (64u / WAVES) + lane;
            float y = part[row];
#pragma unroll
            for (uint32_t j = 1u; j < WAVES; ++j) y += part[j * 64u + row];
            simd::gp<float>(a.y)[t * 64u + row] = y;
            return;
        }
    }
    if (wave != 0u) return;''');labels.append('divide reduction over all waves')
 else:raise ValueError(p)
(d/name).write_text(s[:a]+body+s[b:]);(d/'change').write_text(labels[-1])
