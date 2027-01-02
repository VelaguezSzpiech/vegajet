// SPDX-License-Identifier: AGPL-3.0-only
// The mixing site vj_hy41_site4_send64 (vj_hy41_site.hip), bit for bit, with the work behind the arrival of the peers' lines on all four waves of a group.
// There one half of the waves loads weights and is idle afterwards, and all 32 sums are formed after the arrival: 880 instructions in series, 4.1 of 13.5 us.
// Here: 1. Both teams take the lines and keep the 128 columns of the group in registers; team 0 has the matrices 0..3, team 1 4..7. All own loads are asked for at once.
// 2. Only 14 sums depend on the peers (B[8] = fold . yg, X[4] = x . yg, Y = yg^2, y^2). The 18 others (A[8] = fn . x, G[10] = x . x) lie in group memory before.
// 3. Behind barrier 1 wave 0 adds up the 14, waves 1 and 2 the 18; each value is one sum over 32 columns per lane, in the order of site4. Wave 0 then takes the
//    sums of all groups and forms the scalars, one per lane. Within a wave group memory is written and read in order, so no barrier is needed there.
// 4. Behind barrier 2 team 0 writes the input of the next half, team 1 the streams.
// No wave ever leaves before the last barrier: a failure is a word per wave that all of them look at behind a barrier.
// VJ_HY_DUO_ROWS: vj_hy41_site4_rows64_duo, 1 to 4 rows as in vj_hy41_site4_rows64: row r is the work of the groups r * kSiteSendGroups.. on its part of every buffer.
// VJ_HY_DUO_RELAY: vj_hy41_site4_rows64_relay, the same with half the bytes on the slow link of card 1. Every 64 columns have a card that adds them up (site_hub: card 0
// the first half, card 2 the second). The others send it their part only; it adds the three in card order, as everybody does today, and sends the SUM to both.
// Card 1 so sends and gets one row of lines per row and site instead of two. A line of a sum lies where the part of its card would lie, which nobody sends any more,
// and its check carries site_sum_tag: a part can never be taken for a sum. The waves that send and the ones that add are the four groups that only send today.
// VJ_HY_DUO_MIX: vj_hy41_site4_send64_mix, ONE row, the relay for a part of the columns only (site_mix_hub: 2 of 16 waves of columns on card 0, 2 on card 2); all other
// columns go directly, as in send64. On the link of card 1 that is 1.75 rows of lines each way instead of 2. The second trip of a sum hides behind the direct lines only if
// the relayed parts leave card 1 first, so its direct senders let them go ahead by kMixHold ticks. Nobody waits for a direct line before it has sent its own.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "ops/kernels/vj_global_ptr.hiph"
#include "core/hy41_ffn_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
#include "ops/kernels/hy41/vj_hy41_lines.hiph"
#define GP(T, v) VJ_GLOBAL_PTR(T, v)
#define ALL _Pragma("unroll")
using namespace vegajet::hy41;
#if defined(VJ_HY_SITE_NEXT)
#define DUO_NAME vj_hy41_site_in4            // the exchange of vj_hy41_site4_send64_mix, unchanged
constexpr bool kRelay = true, kMix = true;
#elif defined(VJ_HY_DUO_RELAY)
#define VJ_HY_DUO_ROWS
#define DUO_NAME vj_hy41_site4_rows64_relay
constexpr bool kRelay = true, kMix = false;
#elif defined(VJ_HY_DUO_MIX)
#ifdef VJ_HY_POLL1                                         // the same site, but a round of polling asks only for lines that are missing (take_missing_lines)
#define DUO_NAME vj_hy41_site4_send64_mix_poll1
#else
#define DUO_NAME vj_hy41_site4_send64_mix
#endif
constexpr bool kRelay = true, kMix = true;
#elif defined(VJ_HY_DUO_ROWS)
#define DUO_NAME vj_hy41_site4_rows64_duo
constexpr bool kRelay = false, kMix = false;
#else
#define DUO_NAME vj_hy41_site4_send64_duo
constexpr bool kRelay = false, kMix = false;
#endif
#ifdef VJ_HY_DUO_ROWS
constexpr uint64_t kDuoLineAt = kSiteRowsLineAt;
#else
constexpr uint64_t kDuoLineAt = kSiteLineAt;
#endif
constexpr uint32_t kMixHold = 4u;                         // 0.16 us of the 25 MHz clock: the link needs 0.49 us for the relayed parts
__device__ __forceinline__ uint32_t hub_of(uint32_t wave) { return kMix ? site_mix_hub(wave) : site_hub(wave); }
constexpr uint32_t kSwap = kSiteLineRest + 4u;          // the last places take what nobody needs, so that no lane has to branch
constexpr uint32_t kLate = 14u, kLateCells = 5u, kFirm = 9u, kFirmCells = 6u;      // sums with the peers; sums without them per team, cells of both teams
static_assert((kLateCells + kFirmCells) * kSiteGroups * 16u == kSiteSyncBytes);
__device__ __forceinline__ float from_lane(float v, uint32_t lane) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), int(lane))); }
__device__ __forceinline__ uint32_t same(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
// Where something lies in group memory, worked out here and not later: the compiler would do it behind the wait for the peers, on the critical path.
using LP = __attribute__((address_space(3))) float*;
__device__ __forceinline__ LP here(const float* q) { LP l = (LP) const_cast<float*>(q); asm volatile("" : "+v"(l)); return l; }
template <class T> __device__ __forceinline__ T now(T v) { asm volatile("" : "+v"(v)); return v; }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float pick(float v0, float v1, float v2, float v3, uint32_t i) { const float a = i & 1u ? v1 : v0, b = i & 1u ? v3 : v2; return i & 2u ? b : a; }

// v / N, correctly rounded as the long division of the compiler (Markstein: R is 1 / N correctly rounded), in 3 instructions; for normal quotients.
// tests/test_hy41_div_const.cpp compares it with the division for every mantissa.
template <uint32_t N> __device__ __forceinline__ float over(float v) {
    constexpr float R = 1.0f / float(N);
    const float q = v * R;
    return fmaf(fmaf(-q, float(N), v), R, q);
}
// All arguments with one round trip.
__device__ __forceinline__ SiteKA site_args() {
    typedef uint32_t S16 __attribute__((ext_vector_type(16)));
    typedef uint32_t S8 __attribute__((ext_vector_type(8)));
    static_assert(sizeof(SiteKA) == 168u);
    struct { S16 a, b; S8 c; uint64_t d; } v;
    asm volatile("s_load_dwordx16 %0, %4, 0x0\n\ts_load_dwordx16 %1, %4, 0x40\n\ts_load_dwordx8 %2, %4, 0x80\n\ts_load_dwordx2 %3, %4, 0xa0\n\ts_waitcnt lgkmcnt(0)"
                 : "=&s"(v.a), "=&s"(v.b), "=&s"(v.c), "=&s"(v.d) : "s"(__builtin_amdgcn_kernarg_segment_ptr()));
    SiteKA k;
    __builtin_memcpy(&k, &v, sizeof k);
    return k;
}

#ifdef VJ_HY_SITE_NEXT
#include "ops/kernels/hy41/vj_hy41_site_next.hiph"
extern "C" __global__ __launch_bounds__(2 * kSiteThreads, 1) __attribute__((amdgpu_num_vgpr(256))) void DUO_NAME(const SiteIn4KA) {
    if (same(blockIdx.x) >= kSiteSendGroups) { next_in4(); leave_group(); return; }
#else
extern "C" __global__ __launch_bounds__(2 * kSiteThreads, 1) __attribute__((amdgpu_num_vgpr(128))) void DUO_NAME(const SiteKA) {
#endif
#ifdef VJ_HY_DUO_ROWS
    const uint32_t block = same(blockIdx.x), who = block % kSiteSendGroups;
    const SiteKA k = site_row_args(site_args(), block / kSiteSendGroups);
#else
    const SiteKA k = site_args();
    const uint32_t who = same(blockIdx.x);
#endif
    __shared__ float late[2 * kSiteThreads + 8u][kFirm], firm[2 * kSiteThreads + 8u][kFirm], swap_[4][2u * kSwap];
    __shared__ float part[3][64], all[kLateCells * 3u + kFirmCells * 3u][kSiteGroups], tot[33], last[6];
    __shared__ uint32_t bad[5];
    const HcSiteKA& a = k.s;
    const ExchangeKA& e = a.ex;
    const uint32_t me = e.card, lane = threadIdx.x & 63u, quarter = lane & 3u;
    const bool want = lane < kSiteLineLanes;
    // The peers' boxes, picked field by field: an index into the arguments would put them on the stack.
    const uint64_t tx0 = me == 0u ? e.tx[1] : e.tx[0], tx1 = me == 2u ? e.tx[1] : e.tx[2], rx0 = me == 0u ? e.rx[1] : e.rx[0], rx1 = me == 2u ? e.rx[1] : e.rx[2];
    if (who >= kSiteGroups) {                    // groups that only send, as in vj_hy41_site.hip
        const uint32_t column = (who - kSiteGroups) * 2u * kSiteThreads + (threadIdx.x & ~63u), n = (lane >> 2) * 3u + quarter;
        const bool more = want && quarter < 3u && n < kSiteLineRest;
        float v[4];
        ALL for (uint32_t i = 0; i < 3u; ++i) v[i] = tp<const float>(a.partial + (i * kCells + column) * 4ull)[lane];
        v[3] = tp<const float>(a.partial)[more ? n % 3u * kCells + column + kSiteLineLanes + n / 3u : 0u];
        const uint64_t at = kDuoLineAt + uint64_t(column / 64u * kSiteWaveLines) * kLineBytes + lane % kSiteLineLanes * 16ull;
        if constexpr (kRelay) {
            const uint32_t hub = same(hub_of(column / 64u));
            if (hub != me && hub != kSiteNoHub) {                     // this card's part, for the one that adds
                const U4 mine = make_quarter(quarter, v[0], v[1], v[2], more ? v[3] : 0.0f, e.tag);
                if (want) put_cell((hub == 0u ? e.tx[0] : e.tx[2]) + at, mine);
                return;
            }
            if (hub == kSiteNoHub) {             // this card's part, for both others
                const U4 mine = make_quarter(quarter, v[0], v[1], v[2], more ? v[3] : 0.0f, e.tag);
                if (me == 1u) {
                    asm volatile("s_waitcnt vmcnt(0)" : : "v"(mine.w) : "memory");
                    const uint64_t from = __builtin_amdgcn_s_memrealtime();
                    while (__builtin_amdgcn_s_memrealtime() - from < kMixHold) {}
                }
                if (want) { put_cell(tx0 + at, mine); put_cell(tx1 + at, mine); }
                return;
            }
            // This wave adds. Word for word in the places of the line, so no value changes its lane. Nothing is sent before both parts are complete.
            U4 u, v2;
            if (same(*tp<const volatile uint32_t>(e.status))) return;
#ifdef VJ_HY_POLL1
            if (!take_missing_lines(rx0 + at, rx1 + at, true, quarter, e.tag, want, u, v2)) {
#else
            if (!take_lines(rx0 + at, rx1 + at, quarter, e.tag, want, u, v2)) {
#endif
                if (lane == 0u) *tp<uint32_t>(e.status) = 1u; return; }
            const float a4[4] = {cell_float(u.x), cell_float(u.y), cell_float(u.z), cell_float(u.w)}, b4[4] = {cell_float(v2.x), cell_float(v2.y), cell_float(v2.z), cell_float(v2.w)};
            ALL for (uint32_t i = 0; i < 4u; ++i) {                          // operand order as in the mixing groups below, so a NaN keeps the same bits too
                const float one = me == 2u ? b4[i] : v[i], two = me == 2u ? v[i] : b4[i];
                v[i] = (one + a4[i]) + two;
            }
            const U4 total = make_quarter(quarter, v[0], v[1], v[2], more ? v[3] : 0.0f, site_sum_tag(e.tag));
            if (want) { put_cell(tx0 + at, total); put_cell(tx1 + at, total); }
            return;
        }
        const U4 mine = make_quarter(quarter, v[0], v[1], v[2], more ? v[3] : 0.0f, e.tag);
        if (want) {
            put_cell(tx0 + at, mine);
            put_cell(tx1 + at, mine);
        }
        return;
    }
    // Rows of late and firm: one is left out behind every 32, so that the 64 lanes that add up four times 32 rows ask different banks of the group memory.
    const uint32_t place = threadIdx.x + (threadIdx.x >> 5);
    const uint32_t wave = same(threadIdx.x >> 6), team = wave >> 1, t = threadIdx.x & 127u, first = who * kSiteThreads;
    // Everything of the card itself, asked for at once.
    float y[3], x[4][3], g[3], ng[3], post[4], scale = 0.0f, base = 0.0f;
    simd::WideQ f[4][3];
    ALL for (uint32_t s = 0; s < 4u; ++s) post[s] = GP(const float, a.post)[s];
    ALL for (uint32_t i = 0; i < 3u; ++i) {
        const uint64_t j = (i * kCells + first) * 4ull;
        y[i] = tp<const float>(a.partial + j)[t];
        ALL for (uint32_t s = 0; s < 4u; ++s) x[s][i] = tp<const float>(a.streams + s * kDim * 4ull + j)[t];
        g[i] = tp<const float>(a.post_norm + j)[t];
        ng[i] = tp<const float>(a.next_norm + j)[t];
    }
    const uint64_t fn = a.fn + (team * 4u * kDim + first) * 16ull;
    ALL for (uint32_t m = 0; m < 4u; ++m) ALL for (uint32_t i = 0; i < 3u; ++i) f[m][i] = tp<const simd::WideQ>(fn + (m * kDim + i * kCells) * 16ull)[t];
    const uint32_t before = *tp<const volatile uint32_t>(e.status);        // an earlier exchange failed: do not wait again
    if (wave == 0u) { scale = tp<const float>(a.scale)[(lane & 7u) >> 2]; base = tp<const float>(a.base)[lane & 7u]; }
    __builtin_amdgcn_sched_barrier(0);
    float fold[4][3];
    ALL for (uint32_t m = 0; m < 4u; ++m) {
        float sa = 0.0f;
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            const float v[4] = {simd::flt(f[m][i].x), simd::flt(f[m][i].y), simd::flt(f[m][i].z), simd::flt(f[m][i].w)};
            float q = 0.0f;
            ALL for (uint32_t s = 0; s < 4u; ++s) sa += v[s] * x[s][i], q += v[s] * post[s];
            fold[m][i] = q;
        }
        firm[place][m] = sa;
    }
    const auto xx = [&](uint32_t s, uint32_t d) { return x[s][0] * x[d][0] + x[s][1] * x[d][1] + x[s][2] * x[d][2]; };
    float* const own = firm[place];
    if (team == 0u) own[4] = xx(0, 0), own[5] = xx(0, 1), own[6] = xx(0, 2), own[7] = xx(0, 3), own[8] = xx(1, 1);
    else own[4] = xx(1, 2), own[5] = xx(1, 3), own[6] = xx(2, 2), own[7] = xx(2, 3), own[8] = xx(3, 3);
    // The compiler would move these products behind the wait for the peers, onto the critical path.
    ALL for (uint32_t m = 0; m < 4u; ++m) ALL for (uint32_t i = 0; i < 3u; ++i) asm volatile("" : "+v"(fold[m][i]));
    const uint32_t hub = kRelay ? hub_of(who * 2u) : me; const bool parts = hub == me || hub == kSiteNoHub; const uint32_t tag = parts ? e.tag : site_sum_tag(e.tag);      // all columns of a group have the same adding card
    // Places and factors of the serial part, per lane.
    const uint32_t nth = (lane >> 2) * 3u + quarter;
    const LP l_put = here(&swap_[wave][want && quarter < 3u && nth < kSiteLineRest ? nth : kSiteLineRest]), l_get = here(&swap_[wave][want ? kSiteLineRest : (lane - kSiteLineLanes) * 3u]);
    const LP l_late = here(late[place]), l_mine = here(&part[wave < 3u ? wave : 0u][lane]);
    const uint32_t row = (lane >> 4) * 33u;
    const LP l_sum = here(wave == 0u ? &late[row + (lane >> 3 & 1u) * 132u][lane & 7u] : &firm[row + ((wave - 1u) & 1u) * 132u][(lane & 15u) < kFirm ? lane & 15u : 0u]);
    const uint32_t cells = wave == 0u ? kLateCells : kFirmCells / 2u, cell = lane < cells ? lane : 0u;
    LP l_four[3];                                // value n of the group, its four quarters 16 apart; value 14 of the late 15 is not used
    ALL for (uint32_t i = 0; i < 3u; ++i) { const uint32_t n = cell * 3u + i; l_four[i] = here(&part[wave < 3u ? wave : 0u][(wave == 0u && n >= 6u ? n + 2u : n) & 15u]); }
    const uint64_t cell_at = now(k.sync + ((wave == 0u ? cell : kLateCells + ((wave - 1u) & 1u) * 3u + cell) * kSiteGroups + who) * 16ull);
    const uint32_t ca = lane < 40u ? lane : 39u, cb = lane < 48u ? lane : 47u, total = lane < 33u ? lane : 32u;
    static_assert(kLateCells * kSiteGroups == 40u && kFirmCells * kSiteGroups == 48u);
    const uint64_t late_at = now(k.sync + ca * 16ull), firm_at = now(k.sync + (40u + cb) * 16ull);
    const LP l_a = here(&all[(ca >> 3) * 3u][ca & 7u]), l_b = here(&all[15u + (cb >> 3) * 3u][cb & 7u]), l_all = here(all[total]), l_tot = here(&tot[total]);
    // tot: 0..3 B0..3, 4 Y, 5 y^2, 6..9 B4..7, 10..13 X, 14 nothing, 15..18 A0..3, 19..23 G 00 01 02 03 11, 24..27 A4..7, 28..32 G 12 13 22 23 33
    const uint32_t p = lane & 15u, si = p < 10u ? 0x3221110000ull >> (4u * p) & 3u : 0u, sd = p < 10u ? 0x3323213210ull >> (4u * p) & 3u : 0u, m8 = lane & 7u;
    const LP l_G = here(&tot[p < 5u ? 19u + p : p < 10u ? 23u + p : 19u]), l_Xi = here(&tot[10u + si]), l_Xd = here(&tot[10u + sd]), l_A = here(&tot[m8 < 4u ? 15u + m8 : 20u + m8]), l_B = here(&tot[m8 < 4u ? m8 : 2u + m8]);
    const float pi = now(pick(post[0], post[1], post[2], post[3], si)), pd = now(pick(post[0], post[1], post[2], post[3], sd)), twice = now(sd == si ? 1.0f : 2.0f);
    uint32_t wrong = same(before);
    // The peers.
    U4 u, v;
    const uint64_t line = kDuoLineAt + uint64_t(first / 64u + (wave & 1u)) * (kSiteWaveLines * kLineBytes) + lane % kSiteLineLanes * 16ull;
    u.x = u.y = u.z = u.w = v.x = v.y = v.z = v.w = 0u;
    const uint64_t total_at = hub == 0u ? e.rx[0] : e.rx[2], from0 = parts ? rx0 : total_at, from1 = parts ? rx1 : total_at;      // a sum is read twice
#ifdef VJ_HY_POLL1
    if (!wrong && !take_missing_lines(from0 + line, from1 + line, parts, quarter, tag, want, u, v)) wrong = 1u;       // of a sum only u is used
#else
    if (!wrong && !take_lines(from0 + line, from1 + line, quarter, tag, want, u, v)) wrong = 1u;
#endif
    {
        float o0[3] = {cell_float(u.x), cell_float(u.y), cell_float(u.z)}, o1[3] = {cell_float(v.x), cell_float(v.y), cell_float(v.z)};
        l_put[0] = cell_float(u.w), l_put[kSwap] = cell_float(v.w);
        wave_wrote();
        float a0[3], a1[3];
        ALL for (uint32_t i = 0; i < 3u; ++i) a0[i] = l_get[i], a1[i] = l_get[kSwap + i];
        __builtin_amdgcn_sched_barrier(0);
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            const float r0 = a0[i], r1 = a1[i];
            o0[i] = want ? o0[i] : r0, o1[i] = want ? o1[i] : r1;
        }
        const bool late_card = me == 2u;         // card order, so all cards get the same bits: (0 + 1) + 2, and a + b = b + a
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            const float one = late_card ? o1[i] : y[i], two = late_card ? y[i] : o1[i];
            y[i] = !kRelay || parts ? (one + o0[i]) + two : o0[i];
        }
    }
    {
        float yg[3];
        ALL for (uint32_t i = 0; i < 3u; ++i) yg[i] = y[i] * g[i];
        const LP o = l_late;
        ALL for (uint32_t m = 0; m < 4u; ++m) o[m] = fold[m][0] * yg[0] + fold[m][1] * yg[1] + fold[m][2] * yg[2];
        if (team == 0u) o[4] = yg[0] * yg[0] + yg[1] * yg[1] + yg[2] * yg[2], o[5] = y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
        else ALL for (uint32_t s = 0; s < 4u; ++s) o[4u + s] = x[s][0] * yg[0] + x[s][1] * yg[1] + x[s][2] * yg[2];
    }
    if (lane == 0u) bad[wave] = wrong;
    __syncthreads();
    float w[32];                                 // asked for before the look at the failures; wave 3 reads for nothing
    ALL for (uint32_t i = 0; i < 32u; ++i) w[i] = l_sum[i * kFirm];              // one step for both tables, so that every address is a constant
    wrong = same(bad[0] | bad[1] | bad[2] | bad[3]);
    if (wave < 3u && !wrong) {
        // This group: lane = value + 16 * quarter of the columns, one sum over 32 columns; then the four quarters.
        float s = 0.0f;
        ALL for (uint32_t i = 0; i < 32u; ++i) s += w[i];
        l_mine[0] = s;
        wave_wrote();
        float o[3];
        ALL for (uint32_t i = 0; i < 3u; ++i) o[i] = ((l_four[i][0] + l_four[i][16]) + l_four[i][32]) + l_four[i][48];
        const U4 mine = make_cell(o[0], o[1], o[2], k.tag);
        if (lane < cells) put_cell(cell_at, mine);
    }
    if (wave == 0u && !wrong) {
        // All groups.
        if (!take_cells(late_at, firm_at, k.tag, u, v)) wrong = 1u;
        wrong = __builtin_amdgcn_ballot_w64(wrong != 0u) != 0ull;
        l_a[0] = cell_float(u.x), l_a[8] = cell_float(u.y), l_a[16] = cell_float(u.z);
        l_b[0] = cell_float(v.x), l_b[8] = cell_float(v.y), l_b[16] = cell_float(v.z);
        wave_wrote();
        float s = 0.0f;
        ALL for (uint32_t i = 0; i < kSiteGroups; ++i) s += l_all[i];
        l_tot[0] = s;
        wave_wrote();
        const float Y = tot[4], yy = tot[5], G = l_G[0], Xi = l_Xi[0], Xd = l_Xd[0], A = l_A[0], B = l_B[0];
        const float inv = rsqrtf(over<kDim>(yy) + kRmsEps);
        const float wi = inv * pi, wd = inv * pd;
        const float one = G + (wd * Xi + wi * Xd) + wi * wd * Y;
        float ss = 0.0f;
        ss += from_lane(one, 0u); ss += from_lane(one, 4u); ss += from_lane(one, 7u); ss += from_lane(one, 9u);
        const float ninv = rsqrtf(over<kWide>(ss) + kRmsEps);
        const float sg = sigm((A + inv * B) * ninv * scale + base);
        if (who == 0u && lane >= 4u && lane < 8u && !wrong) tp<float>(a.post)[lane - 4u] = sg * kHcMagnitude + kHcEps;
        const float se = sg + kHcEps;
        float pre[4];
        ALL for (uint32_t z = 0; z < 4u; ++z) pre[z] = from_lane(se, z);
        const float both = twice * pick(pre[0], pre[1], pre[2], pre[3], si) * pick(pre[0], pre[1], pre[2], pre[3], sd);
        ss = 0.0f;
        ALL for (uint32_t z = 0; z < 10u; ++z) ss = fmaf(from_lane(both, z), from_lane(one, z), ss);       // one rounding per term, as in site4: the factors come from the lane, not the product
        const float inv2 = rsqrtf(over<kDim>(ss) + kRmsEps);
        if (lane == 0u) { ALL for (uint32_t z = 0; z < 4u; ++z) last[z] = pre[z]; last[4] = inv; last[5] = inv2; }
    }
    if (lane == 0u && wave == 0u) bad[4] = wrong;
    __syncthreads();
    if (same(bad[4])) {
        if (threadIdx.x == 0u) *GP(uint32_t, e.status) = 1u;
#ifdef VJ_HY_SITE_NEXT
        say_ready(k, who * 2u + (wave & 1u), team == 0u, k.tag | 0x80000000u);      // nobody has to wait for the limit
#endif
        return;
    }
    const float pre[4] = {last[0], last[1], last[2], last[3]}, inv = last[4], inv2 = last[5];
    if (team == 0u) {
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            const float z = y[i] * inv * g[i];
            float cur = 0.0f;
            ALL for (uint32_t s = 0; s < 4u; ++s) cur += (x[s][i] + z * post[s]) * pre[s];
            tp<float>(a.out + (i * kCells + first) * 4ull)[t] = cur * inv2 * ng[i];
        }
#ifdef VJ_HY_SITE_NEXT
        say_ready(k, who * 2u + wave, true, k.tag);
#endif
    } else {
        ALL for (uint32_t i = 0; i < 3u; ++i) {
            const float z = y[i] * inv * g[i];
            ALL for (uint32_t s = 0; s < 4u; ++s) tp<float>(a.streams + s * kDim * 4ull + (i * kCells + first) * 4ull)[t] = x[s][i] + z * post[s];
        }
    }
}
