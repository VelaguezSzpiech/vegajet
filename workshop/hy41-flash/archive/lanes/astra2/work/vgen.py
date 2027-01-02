#!/usr/bin/env python3
import sys
from pathlib import Path
v=sys.argv[1]; root=Path('/srv/dev-bulk/builds/hy41/astra2'); d=root/v; d.mkdir(exist_ok=True)
s=Path('../src/ops/kernels/vj_hy41_trips.hip').read_text();s=s[:s.index('TRIPS_K(256, 48) vj_hy41_lin_in4_t')]
bar='    __builtin_amdgcn_sched_barrier(0);\n'
start=s.index('    const float gate ='); end=s.index('    __syncthreads();',start)
gate=s[start:s.index('\n',start)+1]; body=s[start:end]; finish=s[end:]
finish_mode='';mode='stock';when=0;layout=1;order='plain';label='rebuild original values kernel alone';stage=1;lead=1;wide=16
for p in v.split('-')[1:]:
 if p=='base':continue
 if p.startswith('pre'):mode='pipeline';lead=int(p[3:]);label=f'pipeline depth {lead} scalar loads'
 elif p.startswith('lane'):
  mode='lane';wide=int(p[4:]);label=f'broadcast activations in {wide} columns'
 elif p.startswith('at'):when=int(p[2:]);label=f'issue gate after stage {when}'
 elif p.startswith('w'):mode='pipeline';wide=int(p[1:]);label=f'activation buffer width {wide} floats'
 elif p.startswith('step'):mode='pipeline';stage=int(p[4:]);label=f'group weight loads into {stage}'
 elif p.startswith('sig') or p in ('local','pull','pullreg'):
  finish_mode=p;label=f'{p} schedule for final sum'
 elif p.startswith('lds'):layout=int(p[3:]);label=f'pack {layout} partials per lane'
 elif p in ['reverse','swizzle','column','half','zigzag','pair','last','distributed','exp']:
  order=p;label=f'{p} order for value tiles'
 else:raise ValueError(p)
if mode=='pipeline':
 assert wide in (16,32) and 1<=lead<=3
 body='''    const uint64_t w = a.v_b + (uint64_t(g) * 8u + wave * 2u) * kQ8sRec;
    const auto xp = q8s::cp(a.lat + (uint64_t(h) * 512u + wave * 128u) * 4u);
    q8s::Rec r[2];
    float sum = 0.f;
'''
 def load(i):return f'    const auto x{i} = q8s::load_x(xp + {16*i}u);\n'
 def weights(j):
  if stage==1:return f'    r[{j}] = q8s::load_rec(w + {j}u * kQ8sRec);\n'
  return f'    r[{j}].s = q8s::load_s(w + {j}u * kQ8sRec);\n'+''.join(f'    r[{j}].q[{p}] = q8s::load_q(w + {j}u * kQ8sRec, {p}u);\n'+(bar if (p+1)%stage==0 else '') for p in range(4))
 if when==0:body+=gate+bar
 for j in range(lead*wide//16):body+=load(j)
 body+=bar
 if when==1:body+=gate+bar
 body+=weights(0)
 if when==2:body+=bar+gate+bar
 body+=weights(1)+bar
 if when==3:body+=gate+bar
 for i in range(8):
  if i%2==0:body+=f'    float d{i//2} = 0.f;\n'
  body+=f'    d{i//2} = q8s::dot16(r[{i//4}].q[{i%4}], x{i}, d{i//2});\n'
  if i%2:body+=f'    sum = q8s::scaled(d{i//2}, r[{i//4}].s, {i//2%2}u, sum);\n'
  body+=bar
  if i% (wide//16)==0:
   for j in range(wide//16):
    k=i+lead*wide//16+j
    if k<8:body+=load(k)
  if when==i+4:body+=gate
  body+=bar
 body+='    part[wave * 64u + lane] = sum;\n'
if mode=='lane':
 assert wide in (4,8,16,32,64)
 body='''    const uint64_t w = a.v_b + (uint64_t(g) * 8u + wave * 2u) * kQ8sRec;
    const uint64_t xp = a.lat + (uint64_t(h) * 512u + wave * 128u) * 4u;
    const float x[2] = {lane_load(xp), lane_load(xp + 256u)};
'''+gate+bar+'''    const q8s::Rec r[2] = {q8s::load_rec(w), q8s::load_rec(w + kQ8sRec)};
    float sum = 0.f;
'''+bar
 for j in range(4):
  body+=f'    float d{j} = 0.f;\n'
  for i in range(8):
   x=j*32+i*4;z=x//16%4;c='xyzw'[i%4]
   if x%wide==0:
    body+=''.join(f'    const float a{y} = lane_of(x[{y//64}], {y%64}u);\n' for y in range(x,x+wide))+bar
   body+=f'    d{j} = q8s::dot4s(r[{j//2}].q[{z}].{c}, a{x}, a{x+1}, a{x+2}, a{x+3}, d{j});\n'
  body+=f'    sum = q8s::scaled(d{j}, r[{j//2}].s, {j%2}u, sum);\n'
 body+='    part[wave * 64u + lane] = sum;\n'
s=s[:start]+body+finish
if layout!=1:
 assert layout in (2,4)
 def at(i):return f'part[({i}) / {layout}u * {64*layout}u + lane * {layout}u + ({i}) % {layout}u]'
 s=s.replace('part[wave * 64u + lane]',at('wave')).replace('part[lane] + part[64u + lane] + part[128u + lane] + part[192u + lane]',' + '.join(at(str(i)+'u') for i in range(4)))
if order in ('reverse','swizzle','column','half','zigzag','pair'):
 e={'reverse':'a.nh * 4u - 1u - t','swizzle':'t ^ ((t >> 2) & 3u)','column':'(t % a.nh) * 4u + t / a.nh','half':'((t >> 1) + (t & 1u) * a.nh * 2u)','zigzag':'(t & 1u) ? a.nh * 4u - 1u - t / 2u : t / 2u','pair':'t ^ 1u'}[order]
 s=s.replace('const uint32_t g = q8s::uniform(blockIdx.x), h = g >> 2;\n    if (h >= a.nh) return;',f'const uint32_t t = q8s::uniform(blockIdx.x);\n    if (t / 4u >= a.nh) return;\n    const uint32_t g = {e}, h = g >> 2;')
if order=='column':
 s=s.replace('const uint32_t g = (t % a.nh) * 4u + t / a.nh, h = g >> 2;', 'const uint32_t col = (t >= a.nh) + (t >= a.nh * 2u) + (t >= a.nh * 3u);\n    const uint32_t g = (t - col * a.nh) * 4u + col, h = g >> 2;')
if order=='last':s=s.replace('wave != 0u','wave != 3u')
if order=='distributed':s=s.replace('if (wave != 0u) return;', 'if (wave != lane / 16u) return;')
if order=='exp':s=s.replace(gate,gate+'    const float scale = 1.0f / (1.0f + simd::expf1(-gate));\n'+bar).replace('s * (1.0f / (1.0f + simd::expf1(-gate)))','s * scale')
if finish_mode in ('local','pullreg'):
 assert layout==1
 s=s.replace('part[wave * 64u + lane] = ', 'const float local = ').replace('    __syncthreads();','    if (wave != 0u) part[wave * 64u + lane] = local;\n    __syncthreads();').replace('float s = part[lane] +','float s = local +')
if finish_mode in ('pull','pullreg'):
 s=s.replace('    const float s = ', '    const float v1 = part[64u + lane], v2 = part[128u + lane], v3 = part[192u + lane];\n'+bar+'    const float s = ').replace(' + part[64u + lane] + part[128u + lane] + part[192u + lane];',' + v1 + v2 + v3;')
if finish_mode.startswith('sig'):
 i=int(finish_mode[3:]);assert mode=='pipeline' and when==0
 anchor=f'    d{i//2} = q8s::dot16(r[{i//4}].q[{i%4}], x{i}, d{i//2});'
 assert s.count(anchor)==1
 s=s.replace(anchor,anchor+'\n    const float sigmoid = 1.0f / (1.0f + simd::expf1(-gate));\n    asm volatile("" : : "v"(sigmoid));').replace('s * (1.0f / (1.0f + simd::expf1(-gate)))','s * sigmoid')
(d/'vj_hy41_trips.hip').write_text(s);(d/'change').write_text(label)
