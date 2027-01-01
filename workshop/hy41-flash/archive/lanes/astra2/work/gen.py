from pathlib import Path
import sys, subprocess
v=sys.argv[1]; out=Path('/srv/dev-bulk/builds/hy41/astra2')/v; out.mkdir(exist_ok=True)
src=Path('../src/ops/kernels');s=(src/'vj_hy41_beside.hip').read_text();loop=(src/'vj_hy41_q8s_loop.hiph').read_text()
def sub(a,b):
 global s
 assert s.count(a)==1,a;s=s.replace(a,b)
if v.startswith(('qk','val')):
 qk=v.startswith('qk');name='vj_hy41_trips2.hip' if qk else 'vj_hy41_trips.hip';s=subprocess.check_output(['git','-C','../src','show','f92e6d97:ops/kernels/'+name],text=True)
 for p in v.split('-'):
  if p=='valone':sub('const float gate = lane_load(a.gate + uint64_t(g) * 256u);','const float gate = wave == 0u ? lane_load(a.gate + uint64_t(g) * 256u) : 0.f;')
  elif p=='vallate':
   sub('    const float gate = lane_load(a.gate + uint64_t(g) * 256u);','');sub('    const float s = part[lane] + part[64u + lane]', '    const float gate = lane_load(a.gate + uint64_t(g) * 256u);\n    const float s = part[lane] + part[64u + lane]')
  elif p=='valfree':sub('    __builtin_amdgcn_sched_barrier(0);\n    part[wave * 64u + lane] = q8s::rows64_flat<2u>', '    part[wave * 64u + lane] = q8s::rows64_flat<2u>')
  elif p=='rowfirst':
   sub('const uint32_t g = q8s::uniform(blockIdx.x);','const uint32_t raw = q8s::uniform(blockIdx.x);\n    const uint32_t g = raw ? raw - 1u : a.nh * 4u;')
  elif p=='rowmid':
   sub('const uint32_t g = q8s::uniform(blockIdx.x);','const uint32_t raw = q8s::uniform(blockIdx.x);\n    const uint32_t g = raw < a.nh ? raw : raw == a.nh ? a.nh * 4u : raw - 1u;')
  elif p=='rev':sub('lin_product(a, (g - a.nh) / 3u, (g - a.nh) % 3u, part);','lin_product(a, (4u * a.nh - 1u - g) / 3u, (4u * a.nh - 1u - g) % 3u, part);')
  elif p.startswith('qkfirst'):
   old=s[s.index('    if (g < 3u * a.nh)'):s.rindex('}')]
   sub(old,'''    if (g < a.nh) lin_last_quarter(a, g, part);
    else if (g < 4u * a.nh) lin_product(a, (g - a.nh) / 3u, (g - a.nh) % 3u, part);
    else if (g == 4u * a.nh) lin_row(a, part);
''')
   if 'seq' in p:
    sub('    else if (g < 4u * a.nh) lin_product', '    __builtin_amdgcn_sched_barrier(0);\n    if (g - a.nh < 3u * a.nh) lin_product')
    sub('    else if (g == 4u * a.nh) lin_row', '    __builtin_amdgcn_sched_barrier(0);\n    if (g == 4u * a.nh) lin_row')
   if 'join' in p:s=s[:s.rindex('}')]+'    asm volatile("" ::: "memory");\n}\n'
   if 'fix' in p:
    d=out/'ops/kernels';d.mkdir(parents=True,exist_ok=True)
    ls=(src/'vj_hy41_lin.hip').read_text(); ls=ls.replace('UN for (uint32_t i = t; i < kQRank; i += 512u) gp<float>(a.qr)[i] = gp<const float>(a.qa)[i] * s * gp<const float>(a.qa_norm)[i];','UN for (uint32_t j = 0; j < kQRank / 512u; ++j) { const uint32_t i = t + j * 512u; gp<float>(a.qr)[i] = gp<const float>(a.qa)[i] * s * gp<const float>(a.qa_norm)[i]; }')
    if 'wave' in p:ls=ls.replace('if (t >= kRot) return;', 'static_assert(kRot == 64u); if (q8s::uniform(wave) != 0u) return;')
    (d/'vj_hy41_lin.hip').write_text(ls)
  elif p.startswith('qkuni'):
   # Same sequence of Q rows for all tiles; do not make a separate copy of the Q loop.
   d=out/'ops/kernels';d.mkdir(parents=True,exist_ok=True)
   ls=(src/'vj_hy41_lin.hip').read_text()
   if 'skip' in p:ls=ls.replace('q8s::refill(r0, kw, p);','if (t != 3u) q8s::refill(r0, kw, p);')
   (d/'vj_hy41_lin.hip').write_text(ls)
   old=s[s.index('    if (g < 3u * a.nh)'):s.rindex('}')]
   sub(old,'''    if (g == 4u * a.nh) lin_row(a, part);
    else lin_product(a, g / 4u, g % 4u, part);
''')
  elif p.startswith('qkshift'):
   # Rotate where the short quarter is issued within each head.
   j=int(p[7:]);assert 0<=j<4
   sub('const uint32_t g = q8s::uniform(blockIdx.x);',f'''const uint32_t raw = q8s::uniform(blockIdx.x), h = raw / 4u, col = raw % 4u;
    const uint32_t g = raw == a.nh * 4u ? raw : (col == {j}u ? 3u*a.nh+h : h*3u+col-(col>{j}u));''')
  elif p=='qkmajor':sub('lin_product(a, g / 3u, g % 3u, part);','lin_product(a, g % a.nh, g / a.nh, part);')
  elif p.startswith('qkload'):
   # Front-load just part of the K record while both Q records are live.
   z=int(p[6:]); assert 1<=z<=4
   d=out/'ops/kernels';d.mkdir(parents=True,exist_ok=True)
   ls=(src/'vj_hy41_lin.hip').read_text(); anchor='    const float s = lin_scale(a.qd);              // while the weights are on their way'
   assert ls.count(anchor)==1
   ls=ls.replace(anchor, '    q8s::Rec rk;\n    UN for (uint32_t j=0; j<'+str(z)+'u; ++j) q8s::refill(rk, kw, j);\n    __builtin_amdgcn_sched_barrier(0);\n'+anchor)
   ls=ls.replace('q8s::refill(r0, kw, p);','if (p >= '+str(z)+'u) q8s::refill(rk, kw, p);').replace('r0.q[p]', 'rk.q[p]').replace('q8s::scaled(d, r0.s','q8s::scaled(d, rk.s')
   (d/'vj_hy41_lin.hip').write_text(ls)
  elif p=='qkzip':sub('const uint32_t g = q8s::uniform(blockIdx.x);','const uint32_t raw = q8s::uniform(blockIdx.x);\n    const uint32_t g = raw == a.nh * 4u ? raw : (raw % 4u == 3u ? 3u * a.nh + raw / 4u : raw - raw / 4u);')
  elif p.startswith('qkrot'):
   n=int(p[5:]);sub('const uint32_t g = q8s::uniform(blockIdx.x);',f'''const uint32_t raw = q8s::uniform(blockIdx.x), shift = a.nh < {n}u ? a.nh : {n}u;
    const uint32_t g = raw == a.nh * 4u ? raw : (raw < shift ? 4u * a.nh + raw - shift : raw - shift);''')
  else:raise ValueError(p)
 (out/name).write_text(s); sys.exit(0)
for p in v.split('-'):
 if p=='stock':continue
 if p.startswith('rot'):
  n=int(p[3:]);sub('const uint32_t g = q8s::uniform(blockIdx.x);',f'''const uint32_t raw = q8s::uniform(blockIdx.x), count = a.core + a.store + a.gate_tiles;
    const uint32_t shift = a.gate_tiles < {n}u ? a.gate_tiles : {n}u;
    const uint32_t g = raw < shift ? raw + (count - shift) : raw - shift;''')
 elif p.startswith('stripe'):
  n=int(p[6:]);sub('const uint32_t g = q8s::uniform(blockIdx.x);',f'''const uint32_t raw = q8s::uniform(blockIdx.x), k = a.core + a.store;
    const uint32_t rows = a.gate_tiles / {n}u < k ? a.gate_tiles / {n}u : k;
    const uint32_t r = raw / {n+1}u, col = raw % {n+1}u;
    const uint32_t g = r < rows ? (col == 0 ? r : k + raw - r - 1u) : (raw < k + rows * {n}u ? raw - rows * {n}u : raw);''')
 elif p.startswith('ahead'):sub('kBesideAhead = 4u','kBesideAhead = '+p[5:]+'u')
 elif p=='fold':sub('const uint32_t c = g % a.chunks, row = g / a.chunks','const uint32_t c = g / a.rows, row = g % a.rows')
 elif p=='freeq':sub('qv[8] = p[24];\n        __builtin_amdgcn_sched_barrier(0);','qv[8] = p[24];')
 elif p=='freev':sub('s[d] = v;\n            __builtin_amdgcn_sched_barrier(0);','s[d] = v;')
 elif p=='freef':sub('        __builtin_amdgcn_sched_barrier(0);\n        UN for (uint32_t i = 0; i < kBesideAhead;', '        UN for (uint32_t i = 0; i < kBesideAhead;')
 elif p=='triple':
  sub('q8s::rows64(a.gate_w','q8s::gate_three(a.gate_w');loop=loop.replace('}  // namespace vegajet::hy41::q8s','''__device__ __forceinline__ float gate_three(uint64_t w, uint64_t x, uint32_t) {
    C<float> xp = cp(x);
    X32 xs = load_x32(xp);
    __builtin_amdgcn_sched_barrier(0);
    Rec a = load_rec(w), b = load_rec(w + kQ8sRec), c = load_rec(w + 2u * kQ8sRec);
    __builtin_amdgcn_sched_barrier(0);
    float v = 0.f;
#pragma nounroll
    for (uint32_t i = 0; i < 3u; ++i) {
        v = record(a, xs, xp, true, v, [&](uint32_t p) { refill(a, w + 3u * kQ8sRec, p); });
        v = record(b, xs, xp + 64, true, v, [&](uint32_t p) { refill(b, w + 4u * kQ8sRec, p); });
        v = record(c, xs, xp + 128, true, v, [&](uint32_t p) { refill(c, w + 5u * kQ8sRec, p); });
        w += 3u * kQ8sRec;
        xp += 192;
    }
    v = record(a, xs, xp, true, v, [](uint32_t) {});
    v = record(b, xs, xp + 64, true, v, [](uint32_t) {});
    return record(c, xs, xp + 128, false, v, [](uint32_t) {});
}
}  // namespace vegajet::hy41::q8s''')
 else:raise ValueError(p)
d=out/'ops/kernels';d.mkdir(parents=True,exist_ok=True);(d/'vj_hy41_beside.hip').write_text(s);(d/'vj_hy41_q8s_loop.hiph').write_text(loop)
