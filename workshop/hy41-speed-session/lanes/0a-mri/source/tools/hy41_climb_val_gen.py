# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import sys
v=sys.argv[1];k=int(v[1]); mode,b=divmod(int(v[2:]),16)
s=Path('ops/kernels/vj_hy41_rmi.hip').read_text().split('// One row: arguments')[0]
entry=f'RM_K(vj_hy41_rmi_val_k{k}, 512, 40, RmValKA) '
if mode==3:
 # Flatten both row pairs, then issue neighboring pairs for each group of tiles.
 assert k>2
 tile=1<<(b%3)
 s=s.replace('void rmi_val(const RmValKA& k, float* part, uint32_t from = 0u)', 'void rmi_val(const RmValKA& k, float* part, uint32_t from, uint32_t tile)')
 s=s.replace('g = q8s::uniform(blockIdx.x), h = g >> 2','g = q8s::uniform(tile), h = g >> 2')
 idx=s.index('void rmi_val_pairs')
 s=s[:idx]+s[idx:].replace('const uint32_t y = q8s::uniform(blockIdx.y),',f'const uint32_t id = blockIdx.x + blockIdx.y * args.a.nh * 4u, tile = (id / {2*tile}u) * {tile}u + (id % {tile}u), y = q8s::uniform((id / {tile}u) & 1u),').replace('rmi_val<2u, 8u>(k, part, from);','rmi_val<2u, 8u>(k, part, from, tile);')
 s+=entry+'{ rmi_val_pairs<'+str(k)+'u>(args); }\n'
 b=(b//3)%2+8*(b//6)
elif mode==0:
 assert k>2
 s+=entry+'{ if (q8s::uniform(blockIdx.y)) return; __shared__ float part['+str(k)+'u * kParts * 64u]; rmi_val<'+str(k)+'u, 8u>(args, part); }\n'
elif mode==1:
 s+=entry+'{ rmi_val_pairs<'+str(k)+'u>(args); }\n'
elif mode==2:
 s+=entry+'''{
    __shared__ float part[512];
    const uint32_t wave=q8s::uniform(threadIdx.x >> 6), lane=threadIdx.x & 63u, p=wave%4u, team=wave/4u;
    const uint32_t g=blockIdx.x, h=g/4u, y=q8s::uniform(blockIdx.y);
    const uint32_t row=ROW;
    const auto& a=args.a;
    const float gate=lane_f(a.gate+uint64_t(args.gate)*row*64u+uint64_t(g)*256u);
    __builtin_amdgcn_sched_barrier(0);
    chained<1u,kRmLatRow,1u,2u,2u>(a.v_b+uint64_t(g)*8u*kQ8sRec,a.lat+uint64_t(args.lat)*row*64u+uint64_t(h)*2048u,lane,p,part+team*256u);
    if(p==0u && STORE) gp<float>(a.o+uint64_t(args.o)*row*64u)[g*64u+lane]=total(part,team,lane)*(1.0f/(1.0f+simd::expf1(-gate)));
}\n'''.replace('ROW','y+team' if k==3 else 'y*2u+team').replace('STORE','team>=y' if k==3 else 'true')
else: raise ValueError(mode)
if b&1:
 x='    xs.b[0] = ask<K, C, STEP>(xp);\n';s=s.replace(x,'').replace('    UN for (uint32_t i = 0; i < R; ++i) {',x+'    __builtin_amdgcn_sched_barrier(0);\n    UN for (uint32_t i = 0; i < R; ++i) {',1)
if b&2:s=s.replace('K <= 2u ? 16u : 8u','K <= 2u ? 8u : 4u')
if b&4:
 start=s.index('    const float gate',s.index('RM_K(') if mode==2 else s.index('void rmi_val('));end=s.index('    chained<',start);gate=s[start:end];s=s[:start]+s[end:];end=s.index('\n',start)+1;s=s[:end]+gate+s[end:]
if b&8:
 if mode==2:s=s.replace('p=wave%4u, team=wave/4u','p=wave/2u, team=wave%2u')
 else:s=s.replace('wave = q8s::uniform(threadIdx.x >> 6);\n    if (h', 'wave = q8s::uniform(((threadIdx.x >> 6) + g * 2u) & 7u);\n    if (h')
Path(sys.argv[2]).write_text(s)
