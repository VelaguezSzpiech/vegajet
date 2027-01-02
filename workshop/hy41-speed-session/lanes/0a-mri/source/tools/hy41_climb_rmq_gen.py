# SPDX-License-Identifier: AGPL-3.0-only
import sys
from pathlib import Path
v=sys.argv[1]; k=int(v[1]); opt=int(v[2:]); s=Path('ops/kernels/vj_hy41_rmq.hip').read_text().split('\nRMQ_K(2)')[0]+f'\nRMQ_K({k})\n'
bar='    __builtin_amdgcn_sched_barrier(0);\n'
s=s.replace('if (split && g >= 60u && g < 60u + 2u * split)', 'if (q8s::uniform(uint32_t(g - 60u < 2u * split)))')
if 96<=opt<112:
 # Change scalar input double-buffer width, no change to 32-element dots.
 width=(4,8,16,8)[(opt-96)//4]; short=4 if opt>=108 else 8
 s=s.replace('K <= 2u ? 16u : 8u',f'K <= 2u ? {width}u : {short}u')
 opt=(opt%4)*8
if opt>=64:
 # Keep group count and all reduction indices. Permute the issue order only.
 mode,shift=divmod(opt-64,8)
 if mode==0:
  s=s.replace('wave = q8s::uniform(threadIdx.x >> 6)',f'wave = q8s::uniform(((threadIdx.x >> 6) + h * {shift}u) & 7u)')
 elif mode==1:
  s=s.replace('wave = q8s::uniform(threadIdx.x >> 6)',f'wave = q8s::uniform(((threadIdx.x >> 6) + t * {shift}u) & 7u)')
 elif mode==2:
  assert k<4
  s=s.replace('g = q8s::uniform(blockIdx.x), nh = rm_k.a.nh, heavy = 3u * nh;',f'nh = rm_k.a.nh, heavy = 3u * nh, u = q8s::uniform(blockIdx.x), g = u < heavy ? (u / 3u + (u % 3u) * nh + {shift}u >= heavy ? u / 3u + (u % 3u) * nh + {shift}u - heavy : u / 3u + (u % 3u) * nh + {shift}u) : u;')
 elif mode==3:
  # Only specialize fixed K=4 entry: the overflow pairs remain on K=2.
  assert k==4
  s=s.replace('g = q8s::uniform(blockIdx.x), nh = rm_k.a.nh, heavy = 3u * nh;',f'nh = rm_k.a.nh, heavy = 3u * nh, u = q8s::uniform(blockIdx.x), g = (u + {shift+1}u >= 4u*nh + 4u + (heavy>60u ? heavy-60u : 0u) ? u + {shift+1}u - (4u*nh + 4u + (heavy>60u ? heavy-60u : 0u)) : u + {shift+1}u);')
 opt=0
if opt%8:
 scale='lin_scale(a.qd + uint64_t(rm_k.qd) * wave * 64u)'
 marker=['','    Two<K, C> xs;', '    q8s::Rec r0', '    rmq_record<K, C>(r0, xs, xp, 0u', '    rmq_record<K, C>(r0, xs, xp, 64u','    UN for (uint32_t r = 0; r < K; ++r) part[','    __syncthreads();','    float* const q_lds'][opt%8]
 s=s.replace(scale,'early_scale').replace(marker,'    const float early_scale = '+scale.replace('* wave *','* (wave < K ? wave : 0u) *')+';\n'+bar+marker,1)
if opt&8:
 x='    xs.b[0] = ask_ptrs<K, C>(xp, 0u);\n'; w='    q8s::Rec r0 = q8s::load_rec(w0);\n';s=s.replace(x+bar+w,w+bar+x)
if opt&16:
 s=s.replace('if (end == 64u) next(4u);','if (end == 16u) next(4u);')
if opt&32:
 a,b=s.split('    // k_b * q:'); b=b.replace('            '+bar,'');s=a+'    // k_b * q:'+b
Path(sys.argv[2]).write_text(s)
