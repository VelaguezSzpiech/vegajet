// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, the site between two halves of a layer on several groups: the same operation as vj_hy41_hc_site with mixes 8 (take the
// partials of the peers, sandwich norm, add to the streams, pre-mix, norm). The plain kernel is one group that reads 393 KB of hc_*_fn
// alone and has three norms in a row. Here each of kSiteGroups groups loads its part of fn while it waits for the peers, and the groups meet
// once: with yg = y * post_norm and x' = x + (inv * post) yg everything follows from sums over x and yg:
//   fn_k . x' = A_k + inv B_k,   |x'|^2 = sum_c G_cc + 2 a_c X_c + a_c^2 Y,   |sum_c pre_c x'_c|^2 = sum_cd pre_c pre_d <x'_c, x'_d>.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#ifdef HY41_EMU
#include "tests/hy41_emu_amd.hpp"
#define GP(T, v) reinterpret_cast<T*>(v)
#else
#include "ops/kernels/vj_global_ptr.hiph"
#define GP(T, v) VJ_GLOBAL_PTR(T, v)
#endif
#include "core/hy41_ffn_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
#ifdef VJ_HY_SITE_AHEAD
#include "ops/kernels/hy41/vj_hy41_ahead_role.hiph"
#endif
using namespace vegajet::hy41;
// A value that all threads of the group share decides about later barriers: take it from the first lane, or the compiler may keep lanes apart
// and leave some behind at a barrier (flow's roles_b hung on this).
// The first thread's word decides for a whole wave. Read per thread, a wave could split at a branch that skips a later barrier, and the group would hang.
#ifdef HY41_EMU
#define HY_SAME(v) (v)
#else
#define HY_SAME(v) __builtin_amdgcn_readfirstlane(v)
#endif
#ifdef VJ_HY_SITE_LINES       // with VJ_HY_SITE_SEND: 64-byte lines instead of 16-byte cells between the cards, 13 KB instead of 16
#include "ops/kernels/hy41/vj_hy41_lines.hiph"
#endif
#ifdef VJ_HY_SITE_SEND
#define VJ_HY_TEAMS 2u          // two teams of 128 threads load half of the matrices each: two rounds of loads instead of four
#else
#define VJ_HY_TEAMS 1u
#endif
#ifdef VJ_HY_SITE_ROWS
#ifndef VJ_HY_SITE_SEND
#error several rows are a form of the sending site
#endif
#define SITE_WHO site_who
#define SITE_ROW(bytes) + uint64_t(site_row * uint32_t(bytes))      // where this row begins, as site_row_args of core/hy41_ffn_abi.hpp says
#define SITE_LINE_AT kSiteRowsLineAt
#elif defined(VJ_HY_NO_ENTRY)   // in vj_hy41_rk.hip: row = grid x, group = grid y
#define SITE_WHO blockIdx.x
#define SITE_ROW(bytes) + uint64_t(rk_who() * uint32_t(bytes))
#define SITE_LINE_AT kSiteLineAt
#else
#define SITE_WHO blockIdx.x
#define SITE_ROW(bytes)
#define SITE_LINE_AT kSiteLineAt
#endif
#ifdef VJ_HY_SITE_LOG
#ifdef HY41_EMU
#define SITE_NOW() 1ull
#define SITE_ALL(v) (v)
#define SITE_SETTLE()
#else
#define SITE_NOW() __builtin_amdgcn_s_memrealtime()
#define SITE_ALL(v) (__builtin_amdgcn_ballot_w64(!(v)) == 0ull)
#define SITE_SETTLE() asm volatile("s_waitcnt vmcnt(0)" : : : "memory")
#endif
#define SITE_LOG(i) do { const uint64_t now_ = SITE_NOW(); if (threadIdx.x == 0u) GP(uint64_t, site_log)[i] = now_; } while (0)
// take_cells for a whole wave, which notes when all its cells of each peer are there. A lane may read a cell again that it has already seen: same bytes.
static __device__ __forceinline__ bool take_cells_log(uint64_t ra, uint64_t rb, uint32_t tag, U4& u, U4& v, uint64_t site_log) {
    const uint32_t wave = threadIdx.x >> 6, lane = threadIdx.x & 63u;
    uint64_t t0 = 0, t1 = 0; const uint64_t start = SITE_NOW(); uint32_t polls = 0; bool ok;
    for (;;) {
#ifdef HY41_EMU
        u = *reinterpret_cast<const U4*>(ra); v = *reinterpret_cast<const U4*>(rb);
#else
        asm volatile("global_load_dwordx4 %0, %2, off glc slc\n\tglobal_load_dwordx4 %1, %3, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(u), "=&v"(v) : "v"(ra), "v"(rb) : "memory");
#endif
        const uint64_t now = SITE_NOW();
        const bool a = SITE_ALL(cell_valid(u, tag)), b = SITE_ALL(cell_valid(v, tag));
        if (!polls++ && threadIdx.x == 0u) GP(uint64_t, site_log)[5] = now;
        if (a && !t0) t0 = now;
        if (b && !t1) t1 = now;
        ok = a && b;
#ifdef HY41_EMU
        break;
#else
        if (ok || now - start > 5000000ull) break;
#endif
    }
    if (lane == 0u) GP(uint64_t, site_log)[6u + 2u * wave] = t0, GP(uint64_t, site_log)[7u + 2u * wave] = t1;
    if (threadIdx.x == 0u) GP(uint64_t, site_log)[14] = polls;
    return ok;
}
#else
#define SITE_LOG(i)
#endif
// The value of one lane of this wave, for all its lanes.
#ifdef HY41_EMU
static __device__ __forceinline__ float from_lane(float v, uint32_t lane) { return __shfl_xor(v, (threadIdx.x & 63u) ^ lane, 64); }
#else
static __device__ __forceinline__ float from_lane(float v, uint32_t lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), int(lane))); }
#endif
// x waits in group memory while the groups meet: fewer registers at the end. Numbers unchanged. (The measuring sender needs the room for its clocks.)
#if defined(VJ_HY_QUARTET) || defined(VJ_HY_PREFOLDED) || defined(VJ_HY_Q8S_SITE) || (defined(VJ_HY_SITE_SEND) && defined(VJ_HY_SITE_LOG))
#define VJ_HY_PARK_X
#endif
static __device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

#ifdef VJ_HY_OUT_SITE
#ifdef VJ_HY_Q8S_SITE
extern "C" __global__ __launch_bounds__(VJ_HY_Q8S_SITE*64,1) __attribute__((amdgpu_num_vgpr(64))) void VJ_HY_NAME(const Q8sSiteKA args) {
    __shared__ float part[kSiteThreads][kSiteSums + 1u];     // first the sums of the product's waves, then those of the site
    __shared__ float fold[12][kSiteThreads];  // park streams across the rendezvous
    if (!q8s_site_publish(args,&part[0][0])) return;
    const unsigned site_group=q8s::uniform(blockIdx.x)/kQ8sSiteTile;
#else
extern "C" __global__ __launch_bounds__(kSiteThreads) void vj_hy41_ffn_out_site(const OutSiteKA args) {
    __shared__ float partials[24*8];
    if (!out_site_publish(args,blockIdx.x,partials)) return;
    const unsigned site_group=blockIdx.x/kOutSiteTile;
#endif
    const SiteKA& k=args.site;
#elif defined(VJ_HY_PREFOLDED)
#ifndef VJ_HY_SITE4
#error Prefolded sites require the peer site4 path
#endif
extern "C" __global__ __launch_bounds__(kSiteThreads) void vj_hy41_site_prefolded(const SiteKA k) {
#elif defined(VJ_HY_QUARTET)
#ifndef VJ_HY_SITE4
#error Quartet requires packed site4 weights
#endif
#ifndef HY41_EMU
#define VJ_QUARTET_WAVES __attribute__((amdgpu_waves_per_eu(4,4)))
#else
#define VJ_QUARTET_WAVES
#endif
extern "C" __global__ __launch_bounds__(4*kSiteThreads) VJ_QUARTET_WAVES void vj_hy41_site_quartet(const SiteKA k) {
#elif defined(VJ_HY_SITE_LOG)
#ifndef VJ_HY_SITE4
#error the measuring copy is one of site4
#endif
#ifndef HY41_EMU
#define VJ_SITE_LOG_REGS __attribute__((amdgpu_num_vgpr(64)))
#else
#define VJ_SITE_LOG_REGS
#endif
#ifdef VJ_HY_SITE_SEND
#define VJ_SITE_LOG_NAME vj_hy41_site4_send_log
#else
#define VJ_SITE_LOG_NAME vj_hy41_site4_log
#endif
extern "C" __global__ __launch_bounds__(VJ_HY_TEAMS*kSiteThreads) VJ_SITE_LOG_REGS void VJ_SITE_LOG_NAME(const SiteLogKA ka) {
    const SiteKA& k = ka.a;
    const uint64_t site_log = ka.log + uint64_t(blockIdx.x % kSiteGroups) * kSiteLogWords * 8u;
#ifdef VJ_HY_SITE_SEND
    if (blockIdx.x < kSiteGroups) SITE_LOG(0);
#else
    SITE_LOG(0);
#endif
#elif defined(VJ_HY_SITE_SEND)
#ifndef VJ_HY_SITE4
#error the separate senders are a form of site4
#endif
#ifdef VJ_HY_SITE_AHEAD       // the first products of the next half in the same launch (core/hy41_ahead.hpp)
extern "C" __global__ __launch_bounds__(VJ_HY_TEAMS*kSiteThreads, 1) __attribute__((amdgpu_num_vgpr(64))) void vj_hy41_site4_ahead(const SiteAheadKA ka) {
    const SiteKA& k = ka.site;
#else
extern "C" __global__ __launch_bounds__(VJ_HY_TEAMS*kSiteThreads) void
#ifdef VJ_HY_SITE_ROWS
#ifdef VJ_HY_SITE_LINES
vj_hy41_site4_rows64
#else
vj_hy41_site4_rows
#endif
(const SiteKA k) {
    // Several rows in one launch: row r is the work of the groups r * kSiteSendGroups.., on its own part of every buffer. Nothing else differs from one row,
    // so each row gets the bits of a launch of its own. The rows meet only in the caches: groups of the same columns read the same weights at the same time.
    const uint32_t site_row = blockIdx.x / kSiteSendGroups, site_who = blockIdx.x % kSiteSendGroups;
#else
#ifdef VJ_HY_SITE_LINES
vj_hy41_site4_send64
#else
vj_hy41_site4_send
#endif
(const SiteKA k) {
#endif
#endif
#elif defined(VJ_HY_SITE4)
extern "C" __global__ __launch_bounds__(kSiteThreads) void vj_hy41_site4(const SiteKA k) {
#else
#ifdef VJ_HY_NO_ENTRY        // body for ops/kernels/vj_hy41_rk.hip
static __device__ __forceinline__ void vj_hy41_site(const SiteKA& k) {
#else
extern "C" __global__ __launch_bounds__(kSiteThreads) void vj_hy41_site(const SiteKA k) {
#endif
#endif
#ifndef VJ_HY_Q8S_SITE
    __shared__ float part[kSiteThreads][kSiteSums + 1u];
#endif
    __shared__ float sum[4][kSiteSums + 1u], all[kSiteGroups][kSiteCells * 3u], tot[kSiteSums];
#ifndef VJ_HY_OUT_SITE
#ifdef VJ_HY_SITE_AHEAD
    if (HY_SAME(blockIdx.x) >= kSiteSendGroups) { ahead::products<1u>(k.s, ka.a, blockIdx.x - kSiteSendGroups, &part[0][0]); return; }
#endif
#ifdef VJ_HY_SITE_SEND
    // s_waitcnt vmcnt counts loads and stores together and they come back in order: a wave that has sent cells to the peers gets its next own values only
    // after both peers have confirmed (MEASURED 2.7 us, 4.5 behind the x8 slot). So groups kSiteGroups.. do nothing but send, the others never store to a peer
    // and find their values while the cells travel.
    if (SITE_WHO >= kSiteGroups) {
        const ExchangeKA& e = k.s.ex;
        const uint32_t from = (SITE_WHO - kSiteGroups) * VJ_HY_TEAMS * kSiteThreads, q0 = e.card == 0u ? 1u : 0u, q1 = e.card == 2u ? 1u : 2u;
#ifdef VJ_HY_SITE_LINES
        const uint32_t lane = threadIdx.x & 63u, column = from + (threadIdx.x & ~63u), quarter = lane & 3u, n = (lane >> 2) * 3u + quarter;
        const bool sends = lane < kSiteLineLanes, more = sends && quarter < 3u && n < kSiteLineRest;
        float v[4];
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) v[i] = tp<const float>(k.s.partial SITE_ROW(kDim * 4u) + (i * kCells + column) * 4ull)[lane];
        v[3] = tp<const float>(k.s.partial SITE_ROW(kDim * 4u))[more ? n % 3u * kCells + column + kSiteLineLanes + n / 3u : 0u];
        const U4 mine = make_quarter(quarter, v[0], v[1], v[2], more ? v[3] : 0.0f, e.tag);
        if (sends) {
            const uint64_t at = SITE_LINE_AT + uint64_t(column / 64u * kSiteWaveLines) * kLineBytes + lane * 16ull;
            put_cell(e.tx[q0] SITE_ROW(kCells * sizeof(Cell)) + at, mine);
            put_cell(e.tx[q1] SITE_ROW(kCells * sizeof(Cell)) + at, mine);
        }
        return;
#else
        float mine[3];
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) mine[i] = tp<const float>(k.s.partial SITE_ROW(kDim * 4u) + (i * kCells + from) * 4ull)[threadIdx.x];
        const U4 cell = make_cell(mine[0], mine[1], mine[2], e.tag);
        put_cell(e.tx[q0] SITE_ROW(kCells * sizeof(Cell)) + (from + threadIdx.x) * 16ull, cell);
        put_cell(e.tx[q1] SITE_ROW(kCells * sizeof(Cell)) + (from + threadIdx.x) * 16ull, cell);
#ifdef VJ_HY_SITE_LOG
        const uint64_t now = SITE_NOW();       // for each of the mixing groups whose tile this is
        if (!(threadIdx.x % kSiteThreads)) GP(uint64_t, ka.log)[(from + threadIdx.x) / kSiteThreads * kSiteLogWords + 1u] = now;
#endif
        return;
#endif
    }
#endif
    const unsigned site_group=SITE_WHO;
    __shared__ float fold[24][kSiteThreads];     // sum_s post[s] fn_m[s][i]: 24 values per thread instead of 96 while it waits
#endif
    __shared__ float ng[3][kSiteThreads];        // next_norm
    __shared__ float set[10];                    // scale[2], base[8]: read early, needed last
    __shared__ uint32_t failed;
#ifdef VJ_HY_SITE_SEND
    __shared__ float mix[4];                     // post, for reading by lane
#endif
    const HcSiteKA& a = k.s;
#if defined(VJ_HY_QUARTET) || defined(VJ_HY_Q8S_SITE) || defined(VJ_HY_SITE_SEND)
    const uint32_t t = threadIdx.x % kSiteThreads;
#ifdef HY41_EMU
    const uint32_t team = threadIdx.x / kSiteThreads;
#else
    const uint32_t team = __builtin_amdgcn_readfirstlane(threadIdx.x / kSiteThreads);
#endif
#else
    constexpr uint32_t team = 0;
    const uint32_t t = threadIdx.x;
#endif
    const uint32_t first = site_group * kSiteThreads, c = first + t, tag = a.ex.tag;
    const uint32_t me = a.ex.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
#ifdef VJ_HY_SITE4
    // Only selected by site4_plan on peer-ending sites, local partial in place.
    constexpr bool ends = true, peers = true, boxed = false;
#else
    const bool ends = a.partial != 0u, peers = ends && a.ex.tx[p0] != 0u, boxed = peers && a.ex.rx[me] != 0u;   // boxed: this card's part comes as cells too
#endif
    float y[3] = {0.0f, 0.0f, 0.0f};
    if (ends && team == 0) {
        if (!boxed)
#pragma unroll
            for (uint32_t i = 0; i < 3u; ++i) y[i] = tp<const float>(a.partial SITE_ROW(kDim * 4u) + (i * kCells + first) * 4ull)[t];
#ifdef VJ_HY_SITE_SEND
        if (false) {
#else
        if (peers && !a.sent) {
#endif
            const U4 cell = make_cell(y[0], y[1], y[2], tag);
            put_cell(a.ex.tx[p0] SITE_ROW(kCells * sizeof(Cell)) + c * 16ull, cell);
            put_cell(a.ex.tx[p1] SITE_ROW(kCells * sizeof(Cell)) + c * 16ull, cell);
            SITE_LOG(1);
        }
    }
    // Everything else of this thread is on its way while the partials of the peers arrive.
    // Addresses: a part that is the same for the group (scalar registers) + the thread.
    float x[4][3], g[3], post[4];
#ifdef VJ_HY_SITE_LOG
    uint64_t first_here = 0;
#endif
    float* own = part[t];
#ifdef VJ_HY_Q8S_SITE
    // Extra projection waves must enter the same barriers but cannot own any
    // of the 128 HC columns, nor read the streams during the final stores.
    if(team==0){
#endif
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint64_t j = (i * kCells + first) * 4ull;
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) x[s][i] = tp<const float>(a.streams SITE_ROW(kWide * 4u) + s * kDim * 4ull + j)[t];
    }
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) post[s] = ends ? GP(const float, a.post SITE_ROW(16u))[s] : 0.0f;
#ifdef VJ_HY_PREFOLDED
#pragma unroll 4
    for(unsigned m=0;m<8;++m){
        const auto v=tp<const simd::WideQ>(a.fn)[m*kCells+c];
        own[m]=simd::flt(v.x);
        fold[m*3][t]=simd::flt(v.y);
        fold[m*3+1][t]=simd::flt(v.z);
        fold[m*3+2][t]=simd::flt(v.w);
    }
#else
#ifdef VJ_HY_QUARTET
    constexpr uint32_t batch = 1;
#pragma nounroll
    for (uint32_t m=team*2u; m<team*2u+2u; ++m) {
#else
    constexpr uint32_t batch = 2;
#pragma nounroll
    for (uint32_t m = team * (8u / VJ_HY_TEAMS), end = m + 8u / VJ_HY_TEAMS; m < end; m += 2u) {      // 24 loads on their way at a time
#endif
        float v[batch][4][3];
#ifdef VJ_HY_SITE4
        const auto f = tp<const simd::WideQ>(a.fn + (m * kDim + first) * 16ull);
#pragma unroll
        for (uint32_t r = 0; r < batch; ++r)
#pragma unroll
            for (uint32_t i = 0; i < 3; ++i) {
                const auto packed = f[r*kDim + i*kCells + t];
                v[r][0][i] = simd::flt(packed.x);
                v[r][1][i] = simd::flt(packed.y);
                v[r][2][i] = simd::flt(packed.z);
                v[r][3][i] = simd::flt(packed.w);
            }
#else
        const uint64_t f = a.fn + (m * kWide + first) * 4ull;
#pragma unroll
        for (uint32_t r = 0; r < 2u; ++r)
#pragma unroll
            for (uint32_t s = 0; s < 4u; ++s)
#pragma unroll
                for (uint32_t i = 0; i < 3u; ++i) v[r][s][i] = tp<const float>(f + (r * kWide + s * kDim + i * kCells) * 4ull)[t];
#endif
#pragma unroll
        for (uint32_t r = 0; r < batch; ++r) {
            float sa = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < 3u; ++i) {
                float q = 0.0f;
#pragma unroll
                for (uint32_t s = 0; s < 4u; ++s) sa += v[r][s][i] * x[s][i], q += v[r][s][i] * post[s];
#ifdef VJ_HY_OUT_SITE
                own[8u + (m + r) * 3u + i] = q;
#else
                fold[(m + r) * 3u + i][t] = q;
#endif
            }
            own[m + r] = sa;
        }
#ifdef VJ_HY_SITE_LOG
        if (!first_here) first_here = SITE_NOW();        // stored after the loop, where registers are free
#endif
    }
#endif
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {          // after the loop: fewer registers at its peak
        if (team != 0) continue;
        const uint64_t j = (i * kCells + first) * 4ull;
        g[i] = ends ? tp<const float>(a.post_norm + j)[t] : 0.0f;
        ng[i][t] = tp<const float>(a.next_norm + j)[t];
    }
#ifdef VJ_HY_SITE_SEND
    if (team == 0) {                             // these sums need nothing from the peers: made while the cells travel
        uint32_t n = 16u;
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s)
#pragma unroll
            for (uint32_t d = s; d < 4u; ++d) own[n++] = x[s][0] * x[d][0] + x[s][1] * x[d][1] + x[s][2] * x[d][2];
        if (t < 4u) mix[t] = post[t & 3u];
    }
#endif
    if (team == 0 && t < 10u) set[t] = *tp<const float>(t < 2u ? a.scale + t * 4ull : a.base + (t - 2u) * 4ull);
#ifdef VJ_HY_Q8S_SITE
    }
#endif
    if (threadIdx.x == 0u) failed = a.ex.status ? *tp<const volatile uint32_t>(a.ex.status) : 0u;
    SITE_LOG(3);
#ifdef VJ_HY_SITE_LOG
    if (threadIdx.x == 0u) GP(uint64_t, site_log)[2] = first_here;
#endif
    __syncthreads();
    if (HY_SAME(failed)) return;                          // an earlier exchange failed: do not wait again
    __syncthreads();
    if (team == 0) {
    SITE_LOG(4);
    if (peers) {
        U4 u, v;
        if (boxed) {
            if (!take_cells(a.ex.rx[me] SITE_ROW(kCells * sizeof(Cell)) + c * 16ull, a.ex.rx[me] SITE_ROW(kCells * sizeof(Cell)) + c * 16ull, tag, u, v)) failed = 1u;
            y[0] = cell_float(u.x), y[1] = cell_float(u.y), y[2] = cell_float(u.z);
        }
#ifdef VJ_HY_SITE_LINES
        const uint32_t lane = t & 63u, quarter = lane & 3u;
        const bool want = lane < kSiteLineLanes;
        const uint64_t line = SITE_LINE_AT + uint64_t(first / 64u + (t >> 6)) * (kSiteWaveLines * kLineBytes) + lane % kSiteLineLanes * 16ull;
        static_assert(4u * kSiteLineRest <= kSiteGroups * kSiteCells * 3u);
        if (!take_lines(a.ex.rx[p0] SITE_ROW(kCells * sizeof(Cell)) + line, a.ex.rx[p1] SITE_ROW(kCells * sizeof(Cell)) + line, quarter, tag, want, u, v)) failed = 1u;
#elif defined(VJ_HY_SITE_LOG)
        if (!take_cells_log(a.ex.rx[p0] SITE_ROW(kCells * sizeof(Cell)) + c * 16ull, a.ex.rx[p1] SITE_ROW(kCells * sizeof(Cell)) + c * 16ull, tag, u, v, site_log)) failed = 1u;
#else
        if (!take_cells(a.ex.rx[p0] SITE_ROW(kCells * sizeof(Cell)) + c * 16ull, a.ex.rx[p1] SITE_ROW(kCells * sizeof(Cell)) + c * 16ull, tag, u, v)) failed = 1u;
#endif
        float o0[3] = {cell_float(u.x), cell_float(u.y), cell_float(u.z)}, o1[3] = {cell_float(v.x), cell_float(v.y), cell_float(v.z)};
#ifdef VJ_HY_SITE_LINES
        // The last twelve columns of the wave came as fourth words of other lanes. They change over in group memory that is free until the sums of the groups.
        const uint32_t e = (lane >> 2) * 3u + quarter;
        float* rest = &all[0][0] + (t >> 6) * 2u * kSiteLineRest;
        if (want && quarter < 3u && e < kSiteLineRest) rest[e] = cell_float(u.w), rest[kSiteLineRest + e] = cell_float(v.w);
        wave_wrote();
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) if (!want) o0[i] = rest[(lane - kSiteLineLanes) * 3u + i], o1[i] = rest[kSiteLineRest + (lane - kSiteLineLanes) * 3u + i];
#endif
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i)        // card order, so all cards get the same bits
            y[i] = me == 0u ? (y[i] + o0[i]) + o1[i] : me == 1u ? (o0[i] + y[i]) + o1[i] : (o0[i] + o1[i]) + y[i];
    }
    // Sums of this thread: A[8], B[8], G[10] (c <= d), X[4], Y, y^2.
    float yg[3];
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) yg[i] = y[i] * g[i];
#pragma unroll
    for (uint32_t m = 0; m < 8u; ++m) {
#ifdef VJ_HY_OUT_SITE
        // The destination is at or below this triple, never in the next one.
        const auto* f = own+8u+m*3u;
        own[8u+m] = f[0]*yg[0]+f[1]*yg[1]+f[2]*yg[2];
#else
        own[8u + m] = fold[m * 3u][t] * yg[0] + fold[m * 3u + 1u][t] * yg[1] + fold[m * 3u + 2u][t] * yg[2];
#endif
    }
    uint32_t n = 16u;
#ifdef VJ_HY_SITE_SEND
    n = 26u;
#else
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s)
#pragma unroll
        for (uint32_t d = s; d < 4u; ++d) own[n++] = x[s][0] * x[d][0] + x[s][1] * x[d][1] + x[s][2] * x[d][2];
#endif
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) own[n++] = x[s][0] * yg[0] + x[s][1] * yg[1] + x[s][2] * yg[2];
    own[30] = yg[0] * yg[0] + yg[1] * yg[1] + yg[2] * yg[2];
    own[31] = y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
#ifdef VJ_HY_PARK_X
    // B consumed the folded planes. Park x here across the rendezvous;
    // each owner is the only reader and writer of its own column.
#pragma unroll
    for (unsigned s=0;s<4;++s)
#pragma unroll
        for (unsigned i=0;i<3;++i) fold[3*s+i][t]=x[s][i];
#endif
    }
    __syncthreads();
    if (HY_SAME(failed)) { if (threadIdx.x == 0u) *GP(uint32_t, a.ex.status) = 1u; return; }
    if (team == 0) {   // over the threads of the group: 4 x 32 threads, each one sum over 32 threads
        const uint32_t v = t & 31u, q = t >> 5;
        float s = 0.0f;
#pragma unroll 8
        for (uint32_t i = 0; i < 32u; ++i) s += part[q * 32u + i][v];
        sum[q][v] = s;
    }
    if (threadIdx.x < 4u) sum[t][32] = 0.0f;
    __syncthreads();
    if (threadIdx.x < kSiteCells) {
        float s[3];
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) s[i] = ((sum[0][t * 3u + i] + sum[1][t * 3u + i]) + sum[2][t * 3u + i]) + sum[3][t * 3u + i];
        put_cell(k.sync SITE_ROW(kSiteSyncBytes) + (uint64_t(site_group) * kSiteCells + t) * 16u, make_cell(s[0], s[1], s[2], k.tag));
    }
    SITE_LOG(10);
    // over the groups
    if (threadIdx.x < kSiteGroups * kSiteCells) {
        U4 u, v;
        const uint64_t at = k.sync SITE_ROW(kSiteSyncBytes) + t * 16ull;
        if (!take_cells(at, at, k.tag, u, v)) failed = 1u;
        float* o = &all[0][0] + t * 3u;
        o[0] = cell_float(u.x), o[1] = cell_float(u.y), o[2] = cell_float(u.z);
    }
    SITE_LOG(11);
    __syncthreads();
    if (HY_SAME(failed)) { if (threadIdx.x == 0u && a.ex.status) *GP(uint32_t, a.ex.status) = 1u; return; }
    if (threadIdx.x < kSiteSums) {
        float s = 0.0f;
#pragma unroll
        for (uint32_t q = 0; q < kSiteGroups; ++q) s += all[q][t];
        tot[t] = s;
    }
    __syncthreads();
    if (team != 0) return;
    uint32_t n;
    const float *scale = set, *base = set + 2;
    const float inv = ends ? rsqrtf(tot[31] / float(kDim) + kRmsEps) : 0.0f, Y = tot[30];
    float w[4], G[4][4], pre[4], ss = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) w[s] = inv * post[s];
#ifdef VJ_HY_SITE_SEND
    // The ten products and the eight sigmoids each in a lane of its own instead of one after the other; same expressions, same order of sums.
    // Lane 0..9: (s, d) = 00 01 02 03 11 12 13 22 23 33, others repeat them. Lane 0..3: pre, 4..7: post of the next site.
    {
        const uint32_t lane = t & 63u, p = lane & 15u, s = p < 10u ? 0x3221110000ull >> (4u * p) & 3u : 0u, d = p < 10u ? 0x3323213210ull >> (4u * p) & 3u : 0u;
        const float ws = inv * mix[s], wd = inv * mix[d];
        const float one = tot[16u + (p < 10u ? p : 0u)] + (wd * tot[26u + s] + ws * tot[26u + d]) + ws * wd * Y;
        n = 0u;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i)
#pragma unroll
            for (uint32_t j = i; j < 4u; ++j) G[i][j] = from_lane(one, n++);
    }
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) ss += G[s][s];
    const float ninv = rsqrtf(ss / float(kWide) + kRmsEps);
    ss = 0.0f;
    {
        const uint32_t q = t & 7u, k = q >> 2;
        const float sg = sigm((tot[q] + inv * tot[8u + q]) * ninv * scale[k] + base[q]);
        if (site_group == 0u && t >= 4u && t < 8u) tp<float>(a.post SITE_ROW(16u))[t - 4u] = sg * kHcMagnitude + kHcEps;
        const float one = sg + kHcEps;
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) pre[s] = from_lane(one, s);
    }
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s)
#pragma unroll
        for (uint32_t d = s; d < 4u; ++d) ss += (d == s ? 1.0f : 2.0f) * pre[s] * pre[d] * G[s][d];
#else
    n = 16u;
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s)
#pragma unroll
        for (uint32_t d = s; d < 4u; ++d) G[s][d] = tot[n++] + (w[d] * tot[26u + s] + w[s] * tot[26u + d]) + w[s] * w[d] * Y;
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) ss += G[s][s];
    const float ninv = rsqrtf(ss / float(kWide) + kRmsEps);
    ss = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) pre[s] = sigm((tot[s] + inv * tot[8u + s]) * ninv * scale[0] + base[s]) + kHcEps;
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s)
#pragma unroll
        for (uint32_t d = s; d < 4u; ++d) ss += (d == s ? 1.0f : 2.0f) * pre[s] * pre[d] * G[s][d];
#endif
    const float inv2 = rsqrtf(ss / float(kDim) + kRmsEps);
#ifdef VJ_HY_SITE_AHEAD
    if (site_group == 0u && t < kAheadScalars) {
        const float into = inv * (((pre[0] * post[0] + pre[1] * post[1]) + pre[2] * post[2]) + pre[3] * post[3]);
        tp<float>(ka.a.streams2 + kWide * 4ull)[t] = t < 4u ? pre[t & 3u] : t == 4u ? into : t == 5u ? inv2 : 0.0f;
    }
#endif
#ifndef VJ_HY_SITE_SEND
    if (site_group == 0u && t < 4u) tp<float>(a.post SITE_ROW(16u))[t] = sigm((tot[4u + t] + inv * tot[12u + t]) * ninv * scale[1] + base[4u + t]) * kHcMagnitude + kHcEps;
#endif
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint64_t j = (i * kCells + first) * 4ull;
        const float z = y[i] * inv * g[i];
        float cur = 0.0f;
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
#ifdef VJ_HY_PARK_X
            const float v = fold[3*s+i][t] + z * post[s];
#else
            const float v = x[s][i] + z * post[s];
#endif
            #ifdef VJ_HY_SITE_AHEAD
            tp<float>(ka.a.streams2 + s * kDim * 4ull + j)[t] = v;
#else
            if (ends) tp<float>(a.streams SITE_ROW(kWide * 4u) + s * kDim * 4ull + j)[t] = v;
#endif
            cur += v * pre[s];
        }
        tp<float>(a.out SITE_ROW(kDim * 4u) + j)[t] = cur * inv2 * ng[i][t];
        __builtin_amdgcn_sched_barrier(0);       // store one third before the next one is computed: fewer registers
    }
#ifdef VJ_HY_SITE_LOG
    SITE_LOG(12);
    SITE_SETTLE();
    SITE_LOG(13);
#endif
}
