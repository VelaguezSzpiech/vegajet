import sys
s=open(sys.argv[1]).read()
a=s.index('    uint32_t old = 0;'); b=s.index('    ((G<float>)a.y)[rs')
s=s[:a]+'''    uint32_t old = 0;
    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    asm volatile("s_waitcnt vmcnt(0)");
    if (tid == 0u) old = __atomic_fetch_add((G<uint32_t>)(a.cnt + rs * 64ull), 1u, __ATOMIC_RELAXED);
    if (__builtin_amdgcn_readfirstlane(old) != nblk - 1u) return;
    if (tid == 0u) *(G<uint32_t>)(a.cnt + rs * 64ull) = 0u;           // all have arrived: ready for the next launch
    float r = 0.f;
    uint32_t p[20];
    #pragma unroll
    for (uint32_t b = 0; b < 20u; ++b) p[b] = __atomic_load_n((G<uint32_t>)part + (b < nblk ? b : 0u) * 64u + tid, __ATOMIC_RELAXED);
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (uint32_t b = 0; b < 20u; ++b) if (b < nblk) r += __builtin_bit_cast(float, p[b]);
'''+s[b:]
open(sys.argv[2],'w').write(s)
