import sys
src,dst,ahead=sys.argv[1],sys.argv[2],int(sys.argv[3])
s=open(src).read()
a=s.index('        float x0[8], x1[8];'); b=s.index('        float d0, d1;',a)
s=s[:a]+'''        const float* x0 = X[t]; const float* x1 = X[t] + 8;
        if (t + AH < 16u) { getx(t + AH); __builtin_amdgcn_sched_barrier(0); }
'''.replace('AH',f'{ahead}u')+s[b:]
l='    float q[8]; __builtin_memcpy'
s=s.replace(l,'''    float X[16][16];
    auto getx = [&](uint32_t t) __attribute__((always_inline)) {      // 16 activations of sum t, ahead of their use
        const uint32_t i0 = ((t >> 2) << 6) + ((t & 3u) << 3);
        __builtin_memcpy(X[t], xs + i0, 32); __builtin_memcpy(X[t] + 8, xs + i0 + 32, 32);
    };
    #pragma unroll
    for (uint32_t t = 0; t < %du; ++t) getx(t);
'''%ahead+l,1)
s=s.replace(', i0 = (g << 6) + ((t & 3u) << 3);',';')
open(dst,'w').write(s)
