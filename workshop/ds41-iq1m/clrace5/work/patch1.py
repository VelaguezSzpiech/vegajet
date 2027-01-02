S='/srv/dev/projects/ds41-iq1m/clrace5/src/'
def sub(f,a,b,n=1):
    t=open(S+f).read(); assert t.count(a)==n,(f,a[:60],t.count(a)); open(S+f,'w').write(t.replace(a,b))
# ---- ABI
sub('ops/kernels/vj_ds41_iq1m_m6_abi.hpp','inline constexpr uint32_t kIqDownRow1PartBytes','''// Switch dnpub: the same Down, which also writes its rows to the mailbox of card 0 and signals them (no gtt_pub launch behind it).
struct alignas(8) IqDownRow1PubArgs {
    IqDownRow1Args d;
    uint64_t mail;            // float[5248] in the coherent mailbox: the rows, then the 128 status words of y_out
    uint64_t flag_va;         // 0 on card 0 itself: the next launch of its own queue reads the mailbox
    uint64_t arrive_va;       // counter of the 80 finished strips, resets itself; needed with flag_va
    uint64_t win_src, win_dst; // card 0: 528 bytes of new_win to the host; 0 = nothing
    uint32_t epoch, pad1;
};
static_assert(sizeof(IqDownRow1PubArgs) == 96, "IqDownRow1PubArgs ABI mismatch");
inline constexpr uint32_t kIqDownRow1Strips = 80u;
inline constexpr uint32_t kIqDownRow1PartBytes''')
f='ops/kernels/vj_ds41_iq1m_down_row1.hip'
t=open(S+f).read()
t=t.replace('''#if VJ_IQ_TYPE == 19
#define VJ_NAME vj_ds41_iq1m_down_row1_f32_iq1s
#elif VJ_IQ_TYPE == 29
#define VJ_NAME vj_ds41_iq1m_down_row1_f32_iq1m
#elif VJ_IQ_TYPE == 17
#define VJ_NAME vj_ds41_iq1m_down_row1_f32_iq2xs
''','''#ifdef VJ_DOWN_PUB
#define VJ_BASE(t) vj_ds41_iq1m_down_row1_pub_f32_##t
#else
#define VJ_BASE(t) vj_ds41_iq1m_down_row1_f32_##t
#endif
#if VJ_IQ_TYPE == 19
#define VJ_NAME VJ_BASE(iq1s)
#elif VJ_IQ_TYPE == 29
#define VJ_NAME VJ_BASE(iq1m)
#elif VJ_IQ_TYPE == 17
#define VJ_NAME VJ_BASE(iq2xs)
''')
t=t.replace('void VJ_NAME(IqDownRow1Args a) {\n','''#ifdef VJ_DOWN_PUB
void VJ_NAME(IqDownRow1PubArgs p) {
    const IqDownRow1Args& a = p.d;
#else
void VJ_NAME(IqDownRow1Args a) {
#endif
''')
t=t.replace('''    *y = a.add_to_out ? *y + sum : sum;
}''','''#ifdef VJ_DOWN_PUB
    sum = a.add_to_out ? *y + sum : sum;
    *y = sum;
    typedef uint32_t GLOBAL* Words;
    reinterpret_cast<float GLOBAL*>(p.mail)[base + lane] = sum;
    if (base == 0u) {                                    // one wave: the status words behind the rows, and new_win for the host
        const unsigned at = 5120u + 2u * lane;
        const uint2 s = *reinterpret_cast<const uint2 GLOBAL*>(reinterpret_cast<const uint32_t GLOBAL*>(a.y_out) + at);
        *reinterpret_cast<uint2 GLOBAL*>(reinterpret_cast<Words>(p.mail) + at) = s;
        if (p.win_dst && lane < 33u) reinterpret_cast<uint4 GLOBAL*>(p.win_dst)[lane] = reinterpret_cast<const uint4 GLOBAL*>(p.win_src)[lane];
    }
    if (p.flag_va) {                                     // as gtt_pub_m6: own stores done, count, the last strip sets the flag
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __threadfence_system();
        if (lane == 0u) {
            auto* arrive = reinterpret_cast<uint32_t GLOBAL*>(p.arrive_va);
            if (__hip_atomic_fetch_add(arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == kIqDownRow1Strips - 1u) {
                __hip_atomic_store(arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __builtin_nontemporal_store(p.epoch, reinterpret_cast<uint32_t GLOBAL*>(p.flag_va));
            }
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
    *y = a.add_to_out ? *y + sum : sum;
#endif
}''')
assert t.count('VJ_DOWN_PUB')==3
open(S+f,'w').write(t)
