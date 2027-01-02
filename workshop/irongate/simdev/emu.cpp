// gfx906 card in software: executes a launch (all groups, real results) and plays its instructions through 60 compute units with
// their SIMDs, local memory, caches and the shared card memory. isa.py decodes, this file runs.
// Build: g++ -O3 -march=native -fno-math-errno -shared -fPIC -std=c++20 -o emu.so emu.cpp -lpthread
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <array>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <immintrin.h>
#include <mutex>
#include <queue>
#include <string>
#include <sys/uio.h>
#include <thread>
#include <unordered_map>
#include <vector>
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t; using i32 = int32_t; using i64 = int64_t;
struct Src { u8 kind, neg, abs, sext; i32 idx; u32 lo, hi; };            // kind 1, 2: lo = number of registers. kind 0 none, 1 scalar, 2 vector, 3 constant, 4 scc, 5 vccz, 6 execz
struct Op {
    i32 code, pc, size, target, na, unit, nbytes, bits;                  // unit: see U_*
    Src a[6];
    i32 offset, offset0, offset1, glc, idxen, offen, clamp, dst_sel, dst_keep, sel[2], dpp, opsel, opsel_hi, vm, lgkm, stride64, two, isfloat;
};
enum { U_SALU, U_VALU, U_LDS, U_LOAD, U_STORE, U_ATOMIC, U_SMEM, U_WAIT, U_BRANCH, U_BARRIER, U_END, U_NOP };
#define LIST(X) \
 X(s_mov_b32) X(s_mov_b64) X(s_movk_i32) X(s_cselect_b32) X(s_cselect_b64) X(s_cmov_b32) X(s_getpc_b64) X(s_mul_i32) X(s_mulk_i32) X(s_mul_hi_u32) X(s_mul_hi_i32) \
 X(s_addk_i32) X(s_add_u32) X(s_addc_u32) X(s_sub_u32) X(s_subb_u32) X(s_add_i32) X(s_sub_i32) X(s_min_u32) X(s_max_u32) X(s_min_i32) X(s_max_i32) \
 X(s_bfe_u32) X(s_bfe_i32) X(s_abs_i32) X(s_lshl1_add_u32) X(s_lshl2_add_u32) X(s_lshl3_add_u32) X(s_lshl4_add_u32) X(s_bfm_b32) X(s_bfm_b64) X(s_ff1_i32_b32) X(s_ff1_i32_b64) \
 X(s_flbit_i32_b32) X(s_bcnt1_i32_b32) X(s_bcnt1_i32_b64) X(s_sext_i32_i16) X(s_sext_i32_i8) X(s_brev_b32) X(s_pack_ll_b32_b16) X(s_pack_lh_b32_b16) X(s_pack_hh_b32_b16) \
 X(s_and_b32) X(s_or_b32) X(s_xor_b32) X(s_andn2_b32) X(s_orn2_b32) X(s_nand_b32) X(s_nor_b32) X(s_xnor_b32) X(s_not_b32) X(s_lshl_b32) X(s_lshr_b32) X(s_ashr_i32) \
 X(s_and_b64) X(s_or_b64) X(s_xor_b64) X(s_andn2_b64) X(s_orn2_b64) X(s_nand_b64) X(s_nor_b64) X(s_xnor_b64) X(s_not_b64) X(s_lshl_b64) X(s_lshr_b64) X(s_ashr_i64) \
 X(s_and_saveexec_b64) X(s_or_saveexec_b64) X(s_xor_saveexec_b64) X(s_andn2_saveexec_b64) X(s_orn2_saveexec_b64) X(s_bitcmp1_b32) X(s_bitcmp0_b32) \
 X(s_cmp_eq_u32) X(s_cmp_lg_u32) X(s_cmp_gt_u32) X(s_cmp_ge_u32) X(s_cmp_lt_u32) X(s_cmp_le_u32) X(s_cmp_eq_i32) X(s_cmp_lg_i32) X(s_cmp_gt_i32) X(s_cmp_ge_i32) X(s_cmp_lt_i32) X(s_cmp_le_i32) X(s_cmp_eq_u64) X(s_cmp_lg_u64) \
 X(s_cmpk_eq_u32) X(s_cmpk_lg_u32) X(s_cmpk_gt_u32) X(s_cmpk_ge_u32) X(s_cmpk_lt_u32) X(s_cmpk_le_u32) X(s_cmpk_eq_i32) X(s_cmpk_lg_i32) X(s_cmpk_gt_i32) X(s_cmpk_ge_i32) X(s_cmpk_lt_i32) X(s_cmpk_le_i32) \
 X(s_branch) X(s_cbranch_scc0) X(s_cbranch_scc1) X(s_cbranch_vccz) X(s_cbranch_vccnz) X(s_cbranch_execz) X(s_cbranch_execnz) X(s_waitcnt) X(s_barrier) X(s_endpgm) X(s_nop) X(s_load) \
 X(v_nop) X(v_readfirstlane_b32) X(v_readlane_b32) X(v_writelane_b32) X(v_cndmask_b32) X(v_add_co_u32) X(v_sub_co_u32) X(v_subrev_co_u32) X(v_addc_co_u32) X(v_subb_co_u32) X(v_lshlrev_b64) X(v_lshrrev_b64) X(v_mad_u64_u32) X(v_div_scale_f32) X(v_cmp) X(v_cmpx) \
 X(v_mov_b32) X(v_not_b32) X(v_add_u32) X(v_sub_u32) X(v_subrev_u32) X(v_mul_lo_u32) X(v_mul_hi_u32) X(v_mul_u32_u24) X(v_mul_i32_i24) X(v_mad_u32_u24) X(v_mad_i32_i24) X(v_and_b32) X(v_or_b32) X(v_xor_b32) X(v_or3_b32) X(v_and_or_b32) \
 X(v_lshlrev_b32) X(v_lshrrev_b32) X(v_ashrrev_i32) X(v_lshl_or_b32) X(v_lshl_add_u32) X(v_add_lshl_u32) X(v_add3_u32) X(v_xad_u32) X(v_bfe_u32) X(v_bfe_i32) X(v_bfi_b32) X(v_alignbit_b32) X(v_alignbyte_b32) \
 X(v_min_u32) X(v_max_u32) X(v_min_i32) X(v_max_i32) X(v_max3_u32) X(v_min3_u32) X(v_med3_i32) X(v_add_u16) X(v_sub_u16) X(v_mul_lo_u16) X(v_lshrrev_b16) X(v_lshlrev_b16) X(v_mbcnt_lo_u32_b32) X(v_mbcnt_hi_u32_b32) X(v_bcnt_u32_b32) \
 X(v_ffbl_b32) X(v_ffbh_u32) X(v_bfrev_b32) X(v_bfm_b32) X(v_dot4_i32_i8) X(v_dot4c_i32_i8) X(v_dot8_i32_i4) X(v_dot2_f32_f16) X(v_dot2c_f32_f16) \
 X(v_add_f32) X(v_sub_f32) X(v_subrev_f32) X(v_mul_f32) X(v_mul_legacy_f32) X(v_fma_f32) X(v_mad_f32) X(v_fmac_f32) X(v_mac_f32) X(v_max_f32) X(v_min_f32) X(v_med3_f32) X(v_max3_f32) X(v_min3_f32) X(v_fmaak_f32) X(v_fmamk_f32) X(v_madak_f32) X(v_madmk_f32) \
 X(v_rcp_f32) X(v_rcp_iflag_f32) X(v_sqrt_f32) X(v_rsq_f32) X(v_exp_f32) X(v_log_f32) X(v_rndne_f32) X(v_floor_f32) X(v_trunc_f32) X(v_frexp_mant_f32) X(v_frexp_exp_i32_f32) X(v_ceil_f32) X(v_fract_f32) X(v_ldexp_f32) X(v_sin_f32) X(v_cos_f32) X(v_div_fmas_f32) X(v_div_fixup_f32) \
 X(v_cvt_f32_u32) X(v_cvt_f32_i32) X(v_cvt_u32_f32) X(v_cvt_i32_f32) X(v_cvt_rpi_i32_f32) X(v_cvt_flr_i32_f32) X(v_cvt_f32_f16) X(v_cvt_f16_f32) X(v_cvt_f32_ubyte0) X(v_cvt_f32_ubyte1) X(v_cvt_f32_ubyte2) X(v_cvt_f32_ubyte3) \
 X(v_fma_mix_f32) X(v_fma_mixlo_f16) X(v_fma_mixhi_f16) X(v_perm_b32) X(v_pk_mul_f16) X(v_pk_add_f16) X(v_pk_fma_f16) X(v_pk_add_u16) X(v_pk_sub_i16) X(v_pk_mul_lo_u16) X(v_pk_mad_i16) X(v_pk_lshlrev_b16) X(v_pk_lshrrev_b16) X(v_pk_ashrrev_i16) \
 X(v_cvt_pkrtz_f16_f32) X(v_cmp_class_f32) X(v_cmpx_class_f32) X(v_subbrev_co_u32) X(v_med3_u32) X(v_xnor_b32) X(v_pack_b32_f16) X(s_memtime) X(s_bitset1_b32) X(s_bitset0_b32) \
 X(v_add_f64) X(v_mul_f64) X(v_fma_f64) X(v_max_f64) X(v_min_f64) X(v_cvt_f64_f32) X(v_cvt_f64_i32) X(v_cvt_f64_u32) X(v_cvt_f32_f64) X(v_frexp_exp_i32_f64) X(v_frexp_mant_f64) X(v_cmp_class_f64) X(v_ldexp_f64) X(v_rsq_f64) X(v_rcp_f64) X(v_div_scale_f64) X(v_div_fmas_f64) X(v_div_fixup_f64) X(v_cmp_f64) \
 X(ds_add_u32) X(ds_or_b32) X(ds_max_f32) X(ds_max_u32) \
 X(v_mul_f16) X(v_add_f16) X(v_fma_f16) X(v_sub_f16) \
 X(ds_read) X(ds_write) X(ds_swizzle_b32) X(ds_bpermute_b32) X(ds_permute_b32) X(m_load) X(m_store) X(m_atomic_add) X(m_atomic_sub) X(m_atomic_or) X(m_atomic_and) X(m_atomic_swap) X(m_atomic_umax) X(m_atomic_smax) \
 X(ds_atomic) X(m_atomic_umin) X(m_atomic_smin) X(m_atomic_xor) X(m_atomic_cmpswap)   /* new names only here at the end: stored traces keep the numbers */
enum Code {
#define X(n) n,
    LIST(X)
#undef X
    CODES
};
static const std::unordered_map<std::string, int>& names() {
    static const std::unordered_map<std::string, int> m = {
#define X(n) {#n, n},
        LIST(X)
#undef X
    };
    return m;
}
struct Seg { u64 va, size; u8* p; u64 remote; };                          // p null: memory of process pid at remote
// a * b + c with ONE rounding to half precision, as the card does it: rounded to odd on the way down
static inline float fma_odd(double a, double b, double c) {
    const double p = a * b, q = p + c; if (!std::isfinite(q)) return float(q);
    const double z = q - p, e = (p - (q - z)) + (c - z); u64 u; double r = q; memcpy(&u, &r, 8);
    if (e != 0 && !(u & 1)) { u += (e > 0) == (r > 0) ? 1 : -1; memcpy(&r, &u, 8); }
    float f = float(r); if (std::isfinite(f) && double(f) != r) { u32 v; memcpy(&v, &f, 4); if (!(v & 1)) { v += (std::fabs(double(f)) < std::fabs(r)) ? 1 : -1; memcpy(&f, &v, 4); } } return f;
}
struct Ev { u32 op; u32 at; u32 n; };                                     // instruction, lines or cost, count
constexpr u32 SYNC = 1u << 30;                                         // n: a write by one lane or an atomic, which another group may wait for; or a read past level 1 (glc).
                                                                        // Behind its lines: the address of the word; for a read also how many such writes it must see
constexpr u32 ROW = 1u << 31;                                          // n: this many plain instructions op, op + 1, ... with at = n = 0
struct Trace { std::vector<Ev> ev; std::vector<u64> lines; };
struct Prog { std::vector<Op> ops; std::vector<int> index; std::vector<std::array<int8_t, 64>> dpp; };
struct Job {
    u32 vgpr = 256; const Prog* pr; std::vector<Seg> seg; int pid; bool dry; u32 lds; u32 wx, wy, wz, ng[3]; u32 entry; std::vector<u32> sg; int gx_at, gy_at, gz_at;
    std::vector<u8> kernarg, packet; std::string err; std::mutex mu; std::atomic<bool> bad{false}; u64 limit, base = 0; std::vector<std::pair<u64, u64>> gaps; u64 soft_at = 0, soft_n = 0; u32 soft_bytes = 0, soft_write = 0;   // gaps: inside live memory, but behind the end of a buffer
    std::mutex sm; std::unordered_map<u64, u32> synced;   // line -> writes of the kind SYNC
};
constexpr u64 KA = 0x700000000000ull, DP = 0x710000000000ull;
static u8* find(Job& j, u64 a, u32 n, const Seg** remote) {
    for (auto it = j.seg.rbegin(); it != j.seg.rend(); ++it)
        if (a >= it->va && a + n <= it->va + it->size) { if (it->p) return it->p + (a - it->va); *remote = &*it; return nullptr; }
    return nullptr;
}
struct Tlb { const Seg* s = nullptr; };
// The card faults here and may hang the PC. Every access outside live memory ends the launch with its address.
static void outside(Job& j, u64 a, u32 n, const char* w) { std::lock_guard<std::mutex> l(j.mu); if (!j.bad.exchange(true)) { char t[96]; snprintf(t, 96, "%s of %u bytes outside memory at 0x%llx", w, n, (unsigned long long)a); j.err = t; } }
static void rd(Job& j, Tlb& t, u64 a, void* d, u32 n) {
    if (t.s && a >= t.s->va && a + n <= t.s->va + t.s->size) { memcpy(d, t.s->p + (a - t.s->va), n); return; }
    if (a >= KA && a < KA + (1 << 20)) { memset(d, 0, n); if (a - KA + n <= j.kernarg.size()) memcpy(d, &j.kernarg[a - KA], n); return; }
    if (a >= DP && a < DP + (1 << 20)) { memset(d, 0, n); if (a - DP + n <= j.packet.size()) memcpy(d, &j.packet[a - DP], n); return; }
    const Seg* r = nullptr;
    if (u8* p = find(j, a, n, &r)) { for (auto& s : j.seg) if (s.p && a >= s.va && a + n <= s.va + s.size) t.s = &s; memcpy(d, p, n); return; }
    memset(d, 0, n);
    if (r) { iovec l{d, n}, q{(void*)(r->remote + (a - r->va)), n}; (void)!process_vm_readv(j.pid, &l, 1, &q, 1, 0); } else if (n > 4) for (u32 k = 0; k < n; k += 4) rd(j, t, a + k, (u8*)d + k, std::min(4u, n - k)); /* across two buffers */ else outside(j, a, n, "read");
}
static void wr(Job& j, Tlb& t, u64 a, const void* d, u32 n) {
    if (j.dry) { const Seg* q = nullptr; if (!find(j, a, n, &q) && !q) { if (n > 4) for (u32 k = 0; k < n; k += 4) wr(j, t, a + k, (const u8*)d + k, std::min(4u, n - k)); else outside(j, a, n, "write"); } return; }
    if (t.s && a >= t.s->va && a + n <= t.s->va + t.s->size) { memcpy(t.s->p + (a - t.s->va), d, n); return; }
    const Seg* r = nullptr;
    if (u8* p = find(j, a, n, &r)) { memcpy(p, d, n); return; }
    if (r) { iovec l{(void*)d, n}, q{(void*)(r->remote + (a - r->va)), n}; (void)!process_vm_writev(j.pid, &l, 1, &q, 1, 0); } else if (n > 4) for (u32 k = 0; k < n; k += 4) wr(j, t, a + k, (const u8*)d + k, std::min(4u, n - k)); else outside(j, a, n, "write");
}
// Behind the end of a buffer, but still in its last page (or in the free part of an arena): the card does not fault, the value is somebody else's.
static bool in_gap(const Job& j, u64 a, u64 b) { auto it = std::upper_bound(j.gaps.begin(), j.gaps.end(), std::make_pair(a, ~u64(0))); if (it != j.gaps.begin() && std::prev(it)->second > a) return true; return it != j.gaps.end() && it->first < b; }
static void soft(Job& j, u64 a, u32 n, bool w) { std::lock_guard<std::mutex> l(j.mu); if (!j.soft_n++) { j.soft_at = a; j.soft_bytes = n; } if (w && !j.soft_write) { j.soft_write = 1; j.soft_at = a; j.soft_bytes = n; } }
typedef u32 Vec[64] __attribute__((aligned(32)));
#define L for (int l = 0; l < 64; ++l)
static inline float F(u32 x) { float f; memcpy(&f, &x, 4); return f; }
static inline u32 B(float x) { u32 f; memcpy(&f, &x, 4); return f; }
static inline float H(u32 x) { return _cvtsh_ss((u16)x); }
static inline u32 HB(float x) { return _cvtss_sh(x, 0); }
static inline float mn(float a, float b) { return std::isnan(a) ? b : std::isnan(b) ? a : a < b ? a : b; }
static inline float mx(float a, float b) { return std::isnan(a) ? b : std::isnan(b) ? a : a > b ? a : b; }
struct Wave {
    Job& j; const Prog& P; u8* lds; u32 ip; u32 s[130]; u32 scc = 0; Vec* v; Trace* tr; bool done = false, at_barrier = false; Tlb tl; u64 count = 0; u32 seen[106] = {}, back = ~0u, same = 0; u64 since = 0; size_t evs = 0, lns = 0; bool wrote = false, look = false; std::vector<u32> kept;
    // Loads give their value at once here, on the card later. A register whose load is still on its way must not be read or written before s_waitcnt covers it:
    // the late value would destroy it (page fault of 2026-12-25 11:01, inline assembly without a wait). fifo: 0 card memory (reads and writes return in order), 1 local memory and scalar reads.
    struct Late { u8 kind, unit; u16 idx, n; u32 pc; }; std::vector<Late> late[2]; u64 due[2][4] = {};
    static bool hits(const u64* m, u32 i, u32 n) { for (; n; --n, ++i) if (i < 256 && m[i >> 6] >> (i & 63) & 1) return true; return false; }
    void redo() { memset(due, 0, sizeof due); for (auto& q : late) for (auto& x : q) for (u32 i = x.idx; i < x.idx + x.n && i < 256u; ++i) due[x.kind - 1][i >> 6] |= 1ull << (i & 63); }
    void arrive(const Op& o) { bool any = false; const int keep[2] = {o.vm, o.lgkm};
        for (int f = 0; f < 2; ++f) { auto& q = late[f]; if (int(q.size()) <= keep[f]) continue; any = true;
            if (f && keep[f]) { std::vector<Late> y; for (size_t i = 0; i < q.size(); ++i) if (q[i].unit == U_SMEM || int(q.size() - i) <= keep[f]) y.push_back(q[i]); q = y; }     // scalar reads come in any order: only lgkmcnt(0) is certain
            else q.erase(q.begin(), q.end() - keep[f]); }
        if (any) redo(); }
    void early(const Op& o) {                                               // before the instruction is executed
        const bool ld = o.unit == U_LOAD || (o.unit == U_ATOMIC || o.unit == U_LDS) && o.glc || o.code == ds_read || o.code >= ds_swizzle_b32 && o.code <= ds_permute_b32 || o.unit == U_SMEM || o.code == s_memtime;
        if (!late[0].empty() || !late[1].empty()) for (int k = 0; k < std::min(o.na, 6); ++k) { const Src& x = o.a[k]; if (x.kind != 1 && x.kind != 2 || !hits(due[x.kind - 1], x.idx, x.lo)) continue;
            u32 from = 0; bool bad = false; for (int f = 0; f < 2; ++f) for (auto& y : late[f]) if (y.kind == x.kind && u32(x.idx) < u32(y.idx + y.n) && y.idx < x.idx + x.lo && !(ld && k == 0 && y.unit == o.unit)) { bad = true; from = y.pc; }
            if (bad) stop(std::string(x.kind == 1 ? "s" : "v") + std::to_string(x.idx) + (x.lo > 1 ? ".." + std::to_string(x.idx + x.lo - 1) : "") + " is used at " + std::to_string(o.pc) + " before the load at " + std::to_string(from) + " has arrived: s_waitcnt missing"); }
        const int f = o.unit == U_LOAD || o.unit == U_STORE || o.unit == U_ATOMIC ? 0 : o.unit == U_LDS || o.unit == U_SMEM || o.code == s_memtime ? 1 : -1; if (f < 0) return;
        const Src& d = o.a[0]; late[f].push_back({ld ? d.kind : u8(2), u8(o.unit), u16(ld ? d.idx : 0), u16(ld ? d.lo : 0), u32(o.pc)}); if (late[f].size() > 64) late[f].erase(late[f].begin()); if (ld) redo(); }
    u32 regs = 0;
    Wave(Job& j_, u8* l, Vec* v_, Trace* t) : j(j_), P(*j_.pr), lds(l), v(v_), tr(t) { memset(s, 0, sizeof s); }
    u64 s64(int i) const { return u64(s[i]) | u64(s[i + 1]) << 32; }
    void put64(int i, u64 x) { s[i] = (u32)x; s[i + 1] = u32(x >> 32); }
    u32 g(const Src& o) const { switch (o.kind) { case 1: return s[o.idx]; case 3: return o.lo; case 4: return scc; case 5: return !s64(106); case 6: return !s64(126); case 2: return v[o.idx][0]; } return 0; }
    u64 g64(const Src& o) const { return o.kind == 1 ? s64(o.idx) : o.kind == 3 ? u64(o.lo) | u64(o.hi) << 32 : g(o); }
    [[noreturn]] void stop(const std::string& w) { throw w; }
    void ev(u32 at = 0, u32 n = 0) {
        if (!tr) return;
        if (!at && !n) { if (!tr->ev.empty()) { Ev& b = tr->ev.back(); if (b.n & ROW && b.op + (b.n & ~ROW) == ip - 1) { ++b.n; return; } } tr->ev.push_back({ip - 1, 0, ROW | 1}); return; }
        tr->ev.push_back({ip - 1, at, n});
    }
    // one source as 64 numbers
    const u32* in(const Op& o, int k, Vec& tmp, int part = 0) {
        const Src& a = o.a[k]; const u32* p;
        if (a.kind == 2) p = v[a.idx + part];
        else { const u32 c = a.kind == 1 ? s[a.idx + part] : a.kind == 3 ? (part ? a.hi : a.lo) : g(a); L tmp[l] = c; p = tmp; }
        const int q = k - 1;
        if (q == 0 && o.dpp >= 0) { Vec t; const auto& m = P.dpp[o.dpp]; L t[l] = m[l] < 0 ? 0 : p[m[l]]; memcpy(tmp, t, 256); p = tmp; }
        if (q < 2 && q >= 0 && o.sel[q]) {
            const int c = o.sel[q], sh = c < 5 ? 8 * (c - 1) : 16 * (c - 5); const u32 w = c < 5 ? 255 : 65535;
            if (a.sext) { const int up = c < 5 ? 24 : 16; L tmp[l] = u32(i32((p[l] >> sh & w) << up) >> up); } else L tmp[l] = p[l] >> sh & w;
            p = tmp;
        }
        if (o.isfloat && (a.abs || a.neg)) { const u32 an = a.abs ? 0x7fffffffu : ~0u, x = a.neg ? 0x80000000u : 0; L tmp[l] = (p[l] & an) ^ x; p = tmp; }
        return p;
    }
    void out(const Op& o, const Vec& r0, u32 reg, u64 ex) {
        Vec r; const u32* p = r0;
        if (o.clamp && (o.isfloat || o.code == v_fma_mix_f32)) { L { float f = F(r0[l]); r[l] = B(f > 1 ? 1.f : f > 0 ? f : 0.f); } p = r; }
        u32* d = v[reg];
        if (o.dst_sel) { const int c = o.dst_sel, sh = c < 5 ? 8 * (c - 1) : 16 * (c - 5); const u32 w = (c < 5 ? 255u : 65535u) << sh; Vec t; L t[l] = (o.dst_keep ? d[l] & ~w : 0) | (p[l] << sh & w); memcpy(r, t, 256); p = r; }
        if (ex == ~0ull) memcpy(d, p, 256); else L if (ex >> l & 1) d[l] = p[l];
    }
    // A short loop round that read memory past level 1, wrote nothing and changed at most eight scalar registers (a counter, a clock) waits for somebody:
    // let the others work, and leave the round out of the trace. The time comes from the write it waits for (SYNC).
    void around(u32 to) {
        bool idle = false; const u64 len = count - since; since = count;
        if (look && !wrote && len <= 64) {
            if (back == to && !kept.empty()) { int n = 0; for (int i = 0; i < 106; ++i) n += seen[i] != s[i]; idle = n <= 8 && !memcmp(kept.data(), v, kept.size() * 4); }
            if (idle) { ++same; count = since -= len; if (tr) { tr->ev.resize(evs); tr->lines.resize(lns); } }
            else { kept.resize(size_t(regs) * 64); memcpy((void*)kept.data(), v, kept.size() * 4); }
            memcpy(seen, s, sizeof seen);
        } else kept.clear();
        if (!idle) { same = 0; if (tr) { evs = tr->ev.size(); lns = tr->lines.size(); } }
        back = to; wrote = look = false;
    }
    int step();
    void scalar(const Op& o); void vector(const Op& o); void memory(const Op& o); void local(const Op& o);
};
int Wave::step() {
    if (ip >= P.ops.size()) stop("end of code");
    const Op& o = P.ops[ip++];
    if (o.code < 0) stop("instruction not known at " + std::to_string(o.pc));
    if (++count > j.limit) stop("no end: waiting for something that never comes?");
    if (o.unit == U_WAIT) arrive(o); else early(o);
    switch (o.unit) {
    case U_WAIT: case U_NOP: ev(); return 0;
    case U_END: ev(); done = true; return 1;
    case U_BARRIER: ev(); at_barrier = true; return 2;
    case U_BRANCH: {
        bool t = false; const u64 vcc = s64(106), ex = s64(126);
        switch (o.code) { case s_branch: t = true; break; case s_cbranch_scc1: t = scc; break; case s_cbranch_scc0: t = !scc; break; case s_cbranch_vccz: t = !vcc; break; case s_cbranch_vccnz: t = vcc; break; case s_cbranch_execz: t = !ex; break; case s_cbranch_execnz: t = ex; break; }
        ev(t); if (t) { if (o.target < 0) stop("jump outside"); if (u32(o.target) < ip) around(o.target); ip = o.target; } return 0; }
    case U_SMEM: {
        u64 b = g64(o.a[1]); if (o.two) b &= (1ull << 48) - 1; const u64 a = (b + g(o.a[2]) + i64(o.offset)) & ~3ull;
        if (!j.gaps.empty() && in_gap(j, a, a + o.nbytes)) soft(j, a, o.nbytes, false);
        rd(j, tl, a, &s[o.a[0].idx], o.nbytes); if (tr) { const u32 k = tr->lines.size(); tr->lines.push_back(a >> 6); if ((a + o.nbytes - 1) >> 6 != a >> 6) tr->lines.push_back((a >> 6) + 1); ev(k, tr->lines.size() - k); } return 0; }
    case U_SALU: ev(); scalar(o); return 0;
    case U_VALU: ev(); vector(o); return 0;
    case U_LDS: local(o); return 0;
    default: memory(o); return 0;
    }
}
void Wave::scalar(const Op& o) {
    const Src* a = o.a; const int d = a[0].idx;
    auto R = [&](u32 x, bool set = true) { s[d] = x; if (set) scc = x != 0; };
    auto R64 = [&](u64 x) { put64(d, x); scc = x != 0; };
    switch (o.code) {
    case s_mov_b32: s[d] = g(a[1]); break; case s_mov_b64: put64(d, g64(a[1])); break; case s_movk_i32: s[d] = i32(int16_t(g(a[1]))); break;
    case s_cselect_b32: s[d] = g(scc ? a[1] : a[2]); break; case s_cselect_b64: put64(d, g64(scc ? a[1] : a[2])); break; case s_cmov_b32: if (scc) s[d] = g(a[1]); break;
    case s_getpc_b64: put64(d, j.base + o.pc + 4); break; case s_mul_i32: s[d] = g(a[1]) * g(a[2]); break; case s_mulk_i32: s[d] *= i32(int16_t(g(a[1]))); break;
    case s_mul_hi_u32: s[d] = u64(g(a[1])) * g(a[2]) >> 32; break; case s_mul_hi_i32: s[d] = i64(i32(g(a[1]))) * i32(g(a[2])) >> 32; break;
    case s_addk_i32: { i32 r; scc = __builtin_add_overflow(i32(s[d]), i32(int16_t(g(a[1]))), &r); s[d] = r; break; }
    case s_add_u32: { const u64 r = u64(g(a[1])) + g(a[2]); s[d] = r; scc = r >> 32; break; } case s_addc_u32: { const u64 r = u64(g(a[1])) + g(a[2]) + scc; s[d] = r; scc = r >> 32; break; }
    case s_sub_u32: { const u32 x = g(a[1]), y = g(a[2]); s[d] = x - y; scc = y > x; break; } case s_subb_u32: { const u64 x = g(a[1]), y = u64(g(a[2])) + scc; s[d] = x - y; scc = y > x; break; }
    case s_add_i32: { i32 r; const u32 c = __builtin_add_overflow(i32(g(a[1])), i32(g(a[2])), &r); s[d] = r; scc = c; break; } case s_sub_i32: { i32 r; const u32 c = __builtin_sub_overflow(i32(g(a[1])), i32(g(a[2])), &r); s[d] = r; scc = c; break; }
    case s_min_u32: { const u32 x = g(a[1]), y = g(a[2]); scc = x < y; s[d] = scc ? x : y; break; } case s_max_u32: { const u32 x = g(a[1]), y = g(a[2]); scc = x > y; s[d] = scc ? x : y; break; }
    case s_min_i32: { const i32 x = g(a[1]), y = g(a[2]); scc = x < y; s[d] = scc ? x : y; break; } case s_max_i32: { const i32 x = g(a[1]), y = g(a[2]); scc = x > y; s[d] = scc ? x : y; break; }
    case s_bfe_u32: case s_bfe_i32: { const u32 c = g(a[2]), f = c & 31, w = c >> 16 & 127; u64 r = u64(g(a[1])) >> f & ((1ull << w) - 1); if (o.code == s_bfe_i32 && w && w < 32) r = i32(u32(r) << (32 - w)) >> (32 - w); R(r); break; }
    case s_abs_i32: R(std::abs(i32(g(a[1])))); break;
    case s_lshl1_add_u32: case s_lshl2_add_u32: case s_lshl3_add_u32: case s_lshl4_add_u32: { const u64 r = (u64(g(a[1])) << (o.code - s_lshl1_add_u32 + 1)) + g(a[2]); s[d] = r; scc = r >> 32 != 0; break; }
    case s_bfm_b32: s[d] = ((1u << (g(a[1]) & 31)) - 1) << (g(a[2]) & 31); break; case s_bfm_b64: put64(d, ((1ull << (g(a[1]) & 63)) - 1) << (g(a[2]) & 63)); break;
    case s_ff1_i32_b32: { const u32 x = g(a[1]); s[d] = x ? __builtin_ctz(x) : ~0u; break; } case s_ff1_i32_b64: { const u64 x = g64(a[1]); s[d] = x ? __builtin_ctzll(x) : ~0u; break; }
    case s_flbit_i32_b32: { const u32 x = g(a[1]); s[d] = x ? __builtin_clz(x) : ~0u; break; } case s_bcnt1_i32_b32: R(__builtin_popcount(g(a[1]))); break; case s_bcnt1_i32_b64: R(__builtin_popcountll(g64(a[1]))); break;
    case s_sext_i32_i16: s[d] = i32(int16_t(g(a[1]))); break; case s_sext_i32_i8: s[d] = i32(int8_t(g(a[1]))); break; case s_brev_b32: { u32 x = g(a[1]), r = 0; for (int i = 0; i < 32; ++i) r |= (x >> i & 1) << (31 - i); s[d] = r; break; }
    case s_pack_ll_b32_b16: s[d] = (g(a[1]) & 65535) | g(a[2]) << 16; break; case s_pack_lh_b32_b16: s[d] = (g(a[1]) & 65535) | (g(a[2]) & 0xffff0000); break; case s_pack_hh_b32_b16: s[d] = g(a[1]) >> 16 | (g(a[2]) & 0xffff0000); break;
    case s_and_b32: R(g(a[1]) & g(a[2])); break; case s_or_b32: R(g(a[1]) | g(a[2])); break; case s_xor_b32: R(g(a[1]) ^ g(a[2])); break; case s_andn2_b32: R(g(a[1]) & ~g(a[2])); break; case s_orn2_b32: R(g(a[1]) | ~g(a[2])); break;
    case s_nand_b32: R(~(g(a[1]) & g(a[2]))); break; case s_nor_b32: R(~(g(a[1]) | g(a[2]))); break; case s_xnor_b32: R(~(g(a[1]) ^ g(a[2]))); break; case s_not_b32: R(~g(a[1])); break;
    case s_lshl_b32: R(g(a[1]) << (g(a[2]) & 31)); break; case s_lshr_b32: R(g(a[1]) >> (g(a[2]) & 31)); break; case s_ashr_i32: R(i32(g(a[1])) >> (g(a[2]) & 31)); break;
    case s_and_b64: R64(g64(a[1]) & g64(a[2])); break; case s_or_b64: R64(g64(a[1]) | g64(a[2])); break; case s_xor_b64: R64(g64(a[1]) ^ g64(a[2])); break; case s_andn2_b64: R64(g64(a[1]) & ~g64(a[2])); break; case s_orn2_b64: R64(g64(a[1]) | ~g64(a[2])); break;
    case s_nand_b64: R64(~(g64(a[1]) & g64(a[2]))); break; case s_nor_b64: R64(~(g64(a[1]) | g64(a[2]))); break; case s_xnor_b64: R64(~(g64(a[1]) ^ g64(a[2]))); break; case s_not_b64: R64(~g64(a[1])); break;
    case s_lshl_b64: R64(g64(a[1]) << (g(a[2]) & 63)); break; case s_lshr_b64: R64(g64(a[1]) >> (g(a[2]) & 63)); break; case s_ashr_i64: R64(i64(g64(a[1])) >> (g(a[2]) & 63)); break;
    case s_and_saveexec_b64: case s_or_saveexec_b64: case s_xor_saveexec_b64: case s_andn2_saveexec_b64: case s_orn2_saveexec_b64: {
        const u64 x = g64(a[1]), e = s64(126); put64(d, e); const u64 r = o.code == s_and_saveexec_b64 ? x & e : o.code == s_or_saveexec_b64 ? x | e : o.code == s_xor_saveexec_b64 ? x ^ e : o.code == s_andn2_saveexec_b64 ? x & ~e : x | ~e; put64(126, r); scc = r != 0; break; }
    case s_memtime: put64(d, o.offset ? count * 4 / 69 : count * 4); break;      /* s_memrealtime counts at 25 MHz */ case s_bitset1_b32: s[d] |= 1u << (g(a[1]) & 31); break; case s_bitset0_b32: s[d] &= ~(1u << (g(a[1]) & 31)); break;
    case s_bitcmp1_b32: scc = g(a[0]) >> (g(a[1]) & 31) & 1; break; case s_bitcmp0_b32: scc = !(g(a[0]) >> (g(a[1]) & 31) & 1); break;
    case s_cmp_eq_u64: scc = g64(a[0]) == g64(a[1]); break; case s_cmp_lg_u64: scc = g64(a[0]) != g64(a[1]); break;
    default: {
        const u32 x = g(a[0]); u32 y = g(a[1]); const bool k = o.code >= s_cmpk_eq_u32; if (k) y = o.code >= s_cmpk_eq_i32 ? u32(i32(int16_t(y))) : y & 65535;
        const int c = o.code - (k ? s_cmpk_eq_u32 : s_cmp_eq_u32); if (c < 0 || c > 11) stop("scalar op");
        const i64 p = c < 6 ? i64(x) : i64(i32(x)), q = c < 6 ? i64(y) : i64(i32(y)); switch (c % 6) { case 0: scc = p == q; break; case 1: scc = p != q; break; case 2: scc = p > q; break; case 3: scc = p >= q; break; case 4: scc = p < q; break; case 5: scc = p <= q; break; }
    } }
}
void Wave::vector(const Op& o) {
    u64 on = s64(126); if (o.dpp >= 0) { const auto& m = P.dpp[o.dpp]; L if (m[l] == -2) on &= ~(1ull << l); }          // DPP: lanes without a source or masked out keep their old value
    const u64 ex = on; const int d = o.a[0].idx; Vec t0, t1, t2, t3, r;
    switch (o.code) {
    case v_nop: return;
    case v_readfirstlane_b32: s[d] = o.a[1].kind == 2 ? v[o.a[1].idx][ex ? __builtin_ctzll(ex) : 0] : g(o.a[1]); return;
    case v_readlane_b32: s[d] = v[o.a[1].idx][g(o.a[2]) & 63]; return;
    case v_writelane_b32: v[d][g(o.a[2]) & 63] = g(o.a[1]); return;
    case v_add_co_u32: case v_sub_co_u32: case v_subrev_co_u32: case v_addc_co_u32: case v_subb_co_u32: case v_subbrev_co_u32: {
        const u32 *x = in(o, 2, t0), *y = in(o, 3, t1); const u64 ci = o.na > 4 ? s64(o.a[4].idx) : 0; u64 co = 0;
        L { u64 q; if (o.code == v_add_co_u32 || o.code == v_addc_co_u32) q = u64(x[l]) + y[l] + (ci >> l & 1); else if (o.code == v_subrev_co_u32 || o.code == v_subbrev_co_u32) q = u64(y[l]) - x[l] - (ci >> l & 1); else q = u64(x[l]) - y[l] - (ci >> l & 1); r[l] = q; co |= (q >> 32 & 1) << l; }
        put64(o.a[1].idx, co & ex); out(o, r, d, ex); return; }
    case v_lshlrev_b64: case v_lshrrev_b64: { const u32 *k = in(o, 1, t0), *x = in(o, 2, t1), *y = in(o, 2, t2, 1); Vec h; L { u64 q = u64(x[l]) | u64(y[l]) << 32; q = o.code == v_lshlrev_b64 ? q << (k[l] & 63) : q >> (k[l] & 63); r[l] = q; h[l] = q >> 32; } out(o, r, d, ex); out(o, h, d + 1, ex); return; }
    case v_mad_u64_u32: { const u32 *x = in(o, 2, t0), *y = in(o, 3, t1), *z = in(o, 4, t2), *w = in(o, 4, t3, 1); Vec h; L { const u64 q = u64(x[l]) * y[l] + (u64(z[l]) | u64(w[l]) << 32); r[l] = q; h[l] = q >> 32; } out(o, r, d, ex); out(o, h, d + 1, ex); return; }
    case v_div_scale_f32: { const u32* x = in(o, 2, t0); memcpy(r, x, 256); out(o, r, d, ex); put64(o.a[1].idx, 0); return; }
    case v_cmp_class_f32: case v_cmpx_class_f32: { const u32 *x = in(o, 1, t0), *y = in(o, 2, t1); u64 m = 0; L { const float f = F(x[l]); const bool n = std::signbit(f); const int c = std::isnan(f) ? 1 : std::isinf(f) ? (n ? 2 : 9) : f == 0 ? (n ? 5 : 6) : std::fpclassify(f) == FP_SUBNORMAL ? (n ? 4 : 7) : (n ? 3 : 8); m |= u64(y[l] >> c & 1 || (c == 1 && y[l] & 1)) << l; } m &= ex; put64(d, m); if (o.code == v_cmpx_class_f32) put64(126, m); return; }
    case v_add_f64: case v_mul_f64: case v_fma_f64: case v_max_f64: case v_min_f64: case v_cvt_f64_f32: case v_cvt_f64_i32: case v_cvt_f64_u32: case v_cvt_f32_f64: case v_frexp_exp_i32_f64: case v_frexp_mant_f64: case v_cmp_class_f64: case v_ldexp_f64: case v_rsq_f64: case v_rcp_f64: case v_div_scale_f64: case v_div_fmas_f64: case v_div_fixup_f64: case v_cmp_f64: {
        const bool sc = o.code == v_div_scale_f64; double q[3][64]; Vec h; u64 m = 0; const bool one = o.code == v_cvt_f64_f32 || o.code == v_cvt_f64_i32 || o.code == v_cvt_f64_u32;
        for (int k = 0; k < 3; ++k) { const int at = k + (sc ? 2 : 1); if (at >= o.na) break; const Src& a = o.a[at]; const u32* x = in(o, at, t0); if (one || ((o.code == v_ldexp_f64 || o.code == v_cmp_class_f64) && k == 1)) { L q[k][l] = o.code == v_cvt_f64_f32 ? double(F((a.abs ? x[l] & 0x7fffffff : x[l]) ^ (a.neg ? 0x80000000u : 0))) : o.code == v_cvt_f64_u32 ? double(x[l]) : double(i32(x[l])); continue; } const u32* y = in(o, at, t1, 1); L { const u64 z = u64(x[l]) | u64(y[l]) << 32; double f; memcpy(&f, &z, 8); if (a.abs) f = std::fabs(f); q[k][l] = a.neg ? -f : f; } }
        L { const double A = q[0][l], C = q[1][l], D = q[2][l]; double z = A; switch (o.code) { case v_add_f64: z = A + C; break; case v_mul_f64: z = A * C; break; case v_div_fmas_f64: case v_fma_f64: z = std::fma(A, C, D); break; case v_max_f64: z = std::fmax(A, C); break; case v_min_f64: z = std::fmin(A, C); break; case v_ldexp_f64: z = std::ldexp(A, int(C)); break; case v_frexp_mant_f64: { int e; if (std::isfinite(A)) z = std::frexp(A, &e); break; }
              case v_cmp_class_f64: { const bool n = std::signbit(A); const int c = std::isnan(A) ? 1 : std::isinf(A) ? (n ? 2 : 9) : A == 0 ? (n ? 5 : 6) : std::fpclassify(A) == FP_SUBNORMAL ? (n ? 4 : 7) : (n ? 3 : 8); const u32 y = u32(i32(C)); m |= u64(y >> c & 1 || (c == 1 && y & 1)) << l; break; } case v_rsq_f64: z = 1 / std::sqrt(A); break; case v_rcp_f64: z = 1 / A; break; case v_div_fixup_f64: z = D / C; break;
              case v_cmp_f64: { const bool t[12] = {A == C, A != C, A > C, A >= C, A < C, A <= C, !(A > C), !(A >= C), !(A < C), !(A <= C), A != A || C != C, A == A && C == C}; m |= u64(t[o.offset]) << l; } } u64 b; memcpy(&b, &z, 8); r[l] = b; h[l] = b >> 32; if (o.code == v_cvt_f32_f64) r[l] = B(float(A)); if (o.code == v_frexp_exp_i32_f64) { int e = 0; if (std::isfinite(A)) std::frexp(A, &e); r[l] = u32(e); } }
        if (o.code == v_cmp_f64 || o.code == v_cmp_class_f64) { put64(d, m & ex); return; } out(o, r, d, ex); if (o.code != v_cvt_f32_f64 && o.code != v_frexp_exp_i32_f64) out(o, h, d + 1, ex); if (sc) put64(o.a[1].idx, 0); return; }
    case v_cmp: case v_cmpx: {     // offset: relation, bits: type 0 u32 1 i32 2 f32 3 u64 4 i64 5 u16 6 i16
        const u32 *x = in(o, 1, t0), *y = in(o, 2, t1); u64 m = 0;
        auto rel = [&](auto p, auto q) { switch (o.offset) { case 0: return p == q; case 1: return p != q; case 2: return p > q; case 3: return p >= q; case 4: return p < q; case 5: return p <= q; case 6: return !(p > q); case 7: return !(p >= q); case 8: return !(p < q); case 9: return !(p <= q); case 10: return p != p || q != q; default: return p == p && q == q; } };
        if (o.bits == 3 || o.bits == 4) { const u32 *p = in(o, 1, t2, 1), *q = in(o, 2, t3, 1); L { const u64 A = u64(x[l]) | u64(p[l]) << 32, C = u64(y[l]) | u64(q[l]) << 32; m |= u64(o.bits == 3 ? rel(A, C) : rel(i64(A), i64(C))) << l; } }
        else L m |= u64(o.bits == 0 ? rel(x[l], y[l]) : o.bits == 1 ? rel(i32(x[l]), i32(y[l])) : o.bits == 2 ? rel(F(x[l]), F(y[l])) : o.bits == 5 ? rel(u16(x[l]), u16(y[l])) : rel(int16_t(x[l]), int16_t(y[l]))) << l;
        m &= ex; put64(d, m); if (o.code == v_cmpx) put64(126, m); return; }
    }
    const int n = o.na - 1; static const Vec zero{};
    const u32 *a = n > 0 ? in(o, 1, t0) : zero, *b = n > 1 ? in(o, 2, t1) : zero, *c = n > 2 && o.a[3].kind != 0 ? in(o, 3, t2) : zero; const u32* w = v[d];
#define V(name, expr) case name: L r[l] = (expr); break;
#define A F(a[l])
#define B_ F(b[l])
#define C_ F(c[l])
    auto s24 = [](u32 x) { return i32(x << 8) >> 8; };
    auto mix = [&](int k, const u32* x, int l) { float f = (o.opsel_hi >> k & 1) ? H(o.opsel >> k & 1 ? x[l] >> 16 : x[l]) : F(x[l]); if (o.a[k + 1].abs) f = std::fabs(f); return o.a[k + 1].neg ? -f : f; };
    auto pk = [&](auto f) { L { u32 q = 0; for (int h = 0; h < 2; ++h) { auto g2 = [&](int k, const u32* x) { const bool hi = h ? (o.opsel_hi >> k & 1) : (o.opsel >> k & 1); return u32(hi ? x[l] >> 16 : x[l]) & 65535; }; q |= (u32(f(g2(0, a), g2(1, b), g2(2, c))) & 65535) << 16 * h; } r[l] = q; } };
    switch (o.code) {
    case v_cndmask_b32: { const u64 m = g64(o.a[3]); L r[l] = m >> l & 1 ? b[l] : a[l]; break; }
    V(v_mov_b32, a[l]) V(v_not_b32, ~a[l]) /* clamp: stay at 0 or at the largest number */
    V(v_add_u32, o.clamp && a[l] + b[l] < a[l] ? ~0u : a[l] + b[l]) V(v_sub_u32, o.clamp && b[l] > a[l] ? 0 : a[l] - b[l]) V(v_subrev_u32, o.clamp && a[l] > b[l] ? 0 : b[l] - a[l]) V(v_mul_lo_u32, a[l] * b[l]) V(v_mul_hi_u32, u64(a[l]) * b[l] >> 32)
    V(v_mul_u32_u24, (a[l] & 0xffffff) * (b[l] & 0xffffff)) V(v_mul_i32_i24, u32(s24(a[l])) * u32(s24(b[l]))) V(v_mad_u32_u24, (a[l] & 0xffffff) * (b[l] & 0xffffff) + c[l]) V(v_mad_i32_i24, u32(s24(a[l])) * u32(s24(b[l])) + c[l])
    V(v_and_b32, a[l] & b[l]) V(v_or_b32, a[l] | b[l]) V(v_xor_b32, a[l] ^ b[l]) V(v_or3_b32, a[l] | b[l] | c[l]) V(v_and_or_b32, (a[l] & b[l]) | c[l])
    V(v_lshlrev_b32, b[l] << (a[l] & 31)) V(v_lshrrev_b32, b[l] >> (a[l] & 31)) V(v_ashrrev_i32, i32(b[l]) >> (a[l] & 31)) V(v_lshl_or_b32, a[l] << (b[l] & 31) | c[l]) V(v_lshl_add_u32, (a[l] << (b[l] & 31)) + c[l]) V(v_add_lshl_u32, (a[l] + b[l]) << (c[l] & 31)) V(v_add3_u32, a[l] + b[l] + c[l]) V(v_xad_u32, (a[l] ^ b[l]) + c[l])
    V(v_bfe_u32, a[l] >> (b[l] & 31) & ((1u << (c[l] & 31)) - 1)) case v_bfe_i32: L { const u32 f = b[l] & 31, k = c[l] & 31; const u32 q = a[l] >> f & ((1u << k) - 1); r[l] = k ? u32(i32(q << (32 - k)) >> (32 - k)) : 0; } break;
    V(v_bfi_b32, (a[l] & b[l]) | (~a[l] & c[l])) V(v_alignbit_b32, (u64(a[l]) << 32 | b[l]) >> (c[l] & 31)) V(v_alignbyte_b32, (u64(a[l]) << 32 | b[l]) >> 8 * (c[l] & 3))
    V(v_min_u32, std::min(a[l], b[l])) V(v_max_u32, std::max(a[l], b[l])) V(v_min_i32, std::min(i32(a[l]), i32(b[l]))) V(v_max_i32, std::max(i32(a[l]), i32(b[l]))) V(v_max3_u32, std::max(std::max(a[l], b[l]), c[l])) V(v_min3_u32, std::min(std::min(a[l], b[l]), c[l]))
    V(v_med3_i32, std::max(std::min(i32(a[l]), i32(b[l])), std::min(std::max(i32(a[l]), i32(b[l])), i32(c[l]))))
    V(v_add_u16, (a[l] + b[l]) & 65535) V(v_sub_u16, (a[l] - b[l]) & 65535) V(v_mul_lo_u16, (a[l] & 65535) * (b[l] & 65535) & 65535) V(v_lshrrev_b16, (b[l] & 65535) >> (a[l] & 15)) V(v_lshlrev_b16, b[l] << (a[l] & 15) & 65535)
    V(v_mbcnt_lo_u32_b32, __builtin_popcount(a[l] & u32(l >= 32 ? ~0u : (1u << l) - 1)) + b[l]) V(v_mbcnt_hi_u32_b32, (l > 32 ? __builtin_popcount(a[l] & ((1u << (l - 32)) - 1)) : 0) + b[l]) V(v_bcnt_u32_b32, __builtin_popcount(a[l]) + b[l])
    V(v_ffbl_b32, a[l] ? __builtin_ctz(a[l]) : ~0u) V(v_ffbh_u32, a[l] ? __builtin_clz(a[l]) : ~0u) case v_bfrev_b32: L { u32 q = 0; for (int i = 0; i < 32; ++i) q |= (a[l] >> i & 1) << (31 - i); r[l] = q; } break;
    V(v_bfm_b32, ((1u << (a[l] & 31)) - 1) << (b[l] & 31))
    case v_dot4_i32_i8: case v_dot4c_i32_i8: L { i32 q = o.code == v_dot4_i32_i8 ? c[l] : w[l]; for (int k = 0; k < 4; ++k) q += i32(int8_t(a[l] >> 8 * k)) * int8_t(b[l] >> 8 * k); r[l] = q; } break;
    case v_dot8_i32_i4: L { i32 q = c[l]; for (int k = 0; k < 8; ++k) q += (i32(a[l] << (28 - 4 * k)) >> 28) * (i32(b[l] << (28 - 4 * k)) >> 28); r[l] = q; } break;
    V(v_dot2_f32_f16, B(std::fma(H(a[l] >> 16), H(b[l] >> 16), std::fma(H(a[l]), H(b[l]), C_)))) V(v_dot2c_f32_f16, B(std::fma(H(a[l] >> 16), H(b[l] >> 16), std::fma(H(a[l]), H(b[l]), F(w[l])))))
    V(v_add_f32, B(A + B_)) V(v_sub_f32, B(A - B_)) V(v_subrev_f32, B(B_ - A)) V(v_mul_f32, B(A * B_)) V(v_mul_legacy_f32, B(A * B_)) V(v_fma_f32, B(std::fma(A, B_, C_))) V(v_fmac_f32, B(std::fma(A, B_, F(w[l])))) V(v_fmaak_f32, B(std::fma(A, B_, C_))) V(v_fmamk_f32, B(std::fma(A, B_, C_)))
    case v_mad_f32: case v_madak_f32: case v_madmk_f32: L { const volatile float q = A * B_; r[l] = B(q + C_); } break; case v_mac_f32: L { const volatile float q = A * B_; r[l] = B(q + F(w[l])); } break;
    V(v_max_f32, B(mx(A, B_))) V(v_min_f32, B(mn(A, B_))) V(v_med3_f32, B(mx(mn(A, B_), mn(mx(A, B_), C_)))) V(v_max3_f32, B(mx(mx(A, B_), C_))) V(v_min3_f32, B(mn(mn(A, B_), C_)))
    V(v_rcp_f32, B(1.f / A)) V(v_rcp_iflag_f32, B(1.f / A)) V(v_sqrt_f32, B(std::sqrt(A))) V(v_rsq_f32, B(1.f / std::sqrt(A))) V(v_exp_f32, B(std::exp2(A))) V(v_log_f32, B(std::log2(A))) V(v_rndne_f32, B(std::nearbyint(A))) V(v_floor_f32, B(std::floor(A))) V(v_frexp_mant_f32, B([](float a) { int e; return std::isfinite(a) ? std::frexp(a, &e) : a; }(A))) V(v_frexp_exp_i32_f32, u32([](float a) { int e = 0; if (std::isfinite(a)) std::frexp(a, &e); return e; }(A))) V(v_trunc_f32, B(std::trunc(A))) V(v_ceil_f32, B(std::ceil(A))) V(v_fract_f32, B(A - std::floor(A))) V(v_ldexp_f32, B(std::ldexp(A, i32(b[l]))))
    V(v_sin_f32, B(std::sin(A * 6.2831853f))) V(v_cos_f32, B(std::cos(A * 6.2831853f))) V(v_div_fmas_f32, B(std::fma(A, B_, C_))) V(v_div_fixup_f32, B(C_ / B_))
    V(v_cvt_f32_u32, B(float(a[l]))) V(v_cvt_f32_i32, B(float(i32(a[l]))))
    V(v_cvt_u32_f32, A >= 4294967296.f ? ~0u : A > 0 ? u32(A) : 0) case v_cvt_i32_f32: case v_cvt_rpi_i32_f32: case v_cvt_flr_i32_f32: L { float f = A; f = o.code == v_cvt_i32_f32 ? std::trunc(f) : o.code == v_cvt_rpi_i32_f32 ? std::floor(f + .5f) : std::floor(f); r[l] = std::isnan(f) ? 0 : f >= 2147483648.f ? 0x7fffffff : f <= -2147483648.f ? 0x80000000u : u32(i32(f)); } break;
    V(v_cvt_f32_f16, B(H(((o.a[1].abs ? a[l] & 0x7fff : a[l] & 65535)) ^ (o.a[1].neg ? 0x8000 : 0)))) V(v_cvt_f16_f32, HB(A)) V(v_cvt_f32_ubyte0, B(float(a[l] & 255))) V(v_cvt_f32_ubyte1, B(float(a[l] >> 8 & 255))) V(v_cvt_f32_ubyte2, B(float(a[l] >> 16 & 255))) V(v_cvt_f32_ubyte3, B(float(a[l] >> 24)))
    V(v_fma_mix_f32, B(std::fma(mix(0, a, l), mix(1, b, l), mix(2, c, l)))) V(v_fma_mixlo_f16, (w[l] & 0xffff0000) | HB(fma_odd(mix(0, a, l), mix(1, b, l), mix(2, c, l)))) V(v_fma_mixhi_f16, (w[l] & 65535) | HB(fma_odd(mix(0, a, l), mix(1, b, l), mix(2, c, l))) << 16)
    case v_perm_b32: L { const u64 x = u64(a[l]) << 32 | b[l]; u32 q = 0; for (int k = 0; k < 4; ++k) { const u32 z = c[l] >> 8 * k & 255; const u32 y = z < 8 ? u32(x >> 8 * z) & 255 : z == 12 ? 0 : z > 12 ? 255 : (x >> (16 * (z - 8) + 15) & 1) ? 255 : 0; q |= y << 8 * k; } r[l] = q; } break;
    case v_pk_mul_f16: pk([](u32 x, u32 y, u32) { return HB(H(x) * H(y)); }); break; case v_pk_add_f16: pk([](u32 x, u32 y, u32) { return HB(H(x) + H(y)); }); break; case v_pk_fma_f16: pk([](u32 x, u32 y, u32 z) { return HB(fma_odd(H(x), H(y), H(z))); }); break;
    case v_pk_add_u16: pk([](u32 x, u32 y, u32) { return x + y; }); break; case v_pk_sub_i16: pk([](u32 x, u32 y, u32) { return x - y; }); break; case v_pk_mul_lo_u16: pk([](u32 x, u32 y, u32) { return x * y; }); break; case v_pk_mad_i16: pk([](u32 x, u32 y, u32 z) { return x * y + z; }); break;
    case v_pk_lshlrev_b16: pk([](u32 x, u32 y, u32) { return y << (x & 15); }); break; case v_pk_lshrrev_b16: pk([](u32 x, u32 y, u32) { return y >> (x & 15); }); break; case v_pk_ashrrev_i16: pk([](u32 x, u32 y, u32) { return u32(int16_t(y) >> (x & 15)); }); break;
    V(v_cvt_pkrtz_f16_f32, _cvtss_sh(A, 3) | u32(_cvtss_sh(B_, 3)) << 16) V(v_med3_u32, std::max(std::min(a[l], b[l]), std::min(std::max(a[l], b[l]), c[l]))) V(v_xnor_b32, ~(a[l] ^ b[l])) V(v_pack_b32_f16, (a[l] & 65535) | b[l] << 16)
    V(v_mul_f16, HB(H(a[l]) * H(b[l]))) V(v_add_f16, HB(H(a[l]) + H(b[l]))) V(v_sub_f16, HB(H(a[l]) - H(b[l]))) V(v_fma_f16, HB(fma_odd(H(a[l]), H(b[l]), H(c[l]))))
    default: stop("vector op");
    }
    out(o, r, d, ex);
}
static std::mutex atomics;
void Wave::memory(const Op& o) {
    const u64 ex = s64(126); const u32 n = o.nbytes; u64 ad[64]; const Src* a = o.a; const Src *adr, *dat, *base;
    if (o.two) {                                                            // buffer
        const u64 rs = s64(a[2].idx); const u64 b0 = (rs & ((1ull << 48) - 1)) + o.offset + g(a[3]); const u32 st = rs >> 48 & 0x3fff; const u32* x = v[a[1].idx];
        L { ad[l] = b0; if (o.idxen) ad[l] += u64(x[l]) * st; if (o.offen) ad[l] += v[a[1].idx + (o.idxen ? 1 : 0)][l]; } dat = &a[0];
    } else {
        const bool ld = o.unit == U_LOAD, ret = o.unit == U_ATOMIC && o.glc; const int k = ld ? 1 : ret ? 1 : 0;
        adr = &a[k]; dat = ld ? &a[0] : &a[k + 1]; base = o.na > (ld ? 2 : k + 2) ? &a[ld ? 2 : k + 2] : nullptr;
        if (base && base->kind == 1) { const u64 b = s64(base->idx); L ad[l] = b + v[adr->idx][l] + i64(o.offset); } else L ad[l] = (u64(v[adr->idx][l]) | u64(v[adr->idx + 1][l]) << 32) + i64(o.offset);
    }
    if (ex && !j.gaps.empty()) { u64 lo = ~0ull, hi = 0; L if (ex >> l & 1) { lo = std::min(lo, ad[l]); hi = std::max(hi, ad[l]); } if (in_gap(j, lo, hi + n)) L if (ex >> l & 1 && in_gap(j, ad[l], ad[l] + n)) soft(j, ad[l], n, o.unit != U_LOAD); }
    bool sync = false; u64 at = 0; size_t end = 0;
    if (tr) {
        u64 q[128]; int m = 0; L if (ex >> l & 1) { q[m++] = ad[l] >> 6; if ((ad[l] + n - 1) >> 6 != ad[l] >> 6) q[m++] = (ad[l] + n - 1) >> 6; }
        u32 half = 0, all = 0, quads = 0; for (int h = 0; h < 2; ++h) { u64 y[64]; int c = 0; for (int l = 32 * h; l < 32 * h + 32; ++l) if (ex >> l & 1) y[c++] = ad[l] >> 6; std::sort(y, y + c); half += std::unique(y, y + c) - y; }
        for (int h = 0; h < 64; h += 4) quads += (ex >> h & 15) != 0;
        std::sort(q, q + m); m = std::unique(q, q + m) - q; const u32 k = tr->lines.size(); { u64 y[64]; int c = 0; L if (ex >> l & 1) y[c++] = ad[l] >> 6; std::sort(y, y + c); all = std::unique(y, y + c) - y; } tr->lines.push_back(std::max({4u, n >= 8 ? quads : 0u, (half + all + 1) / 2})); tr->lines.insert(tr->lines.end(), q, q + m);
        if (m && n == 4 && (o.unit != U_LOAD || o.glc)) { at = ad[__builtin_ctzll(ex)]; sync = true; L if (ex >> l & 1) sync &= ad[l] == at; if (sync) { tr->lines.push_back(at); if (o.unit == U_LOAD) tr->lines.push_back(0); } } ev(k, m | (sync ? SYNC : 0)); end = tr->lines.size();
    }
    if (o.unit != U_LOAD) wrote = true; else if (o.glc) look = true;
    if (o.unit == U_ATOMIC) {
        std::lock_guard<std::mutex> lk(atomics); Vec r{};
        L if (ex >> l & 1) { u32 was; rd(j, tl, ad[l], &was, 4); const u32 x = v[dat->idx][l]; u32 z = 0; switch (o.code) { case m_atomic_add: z = was + x; break; case m_atomic_sub: z = was - x; break; case m_atomic_or: z = was | x; break; case m_atomic_and: z = was & x; break; case m_atomic_swap: z = x; break; case m_atomic_umax: z = std::max(was, x); break; case m_atomic_smax: z = std::max(i32(was), i32(x)); break; case m_atomic_umin: z = std::min(was, x); break; case m_atomic_smin: z = std::min(i32(was), i32(x)); break; case m_atomic_xor: z = was ^ x; break; case m_atomic_cmpswap: z = was == v[dat->idx + 1][l] ? x : was; break; } wr(j, tl, ad[l], &z, 4); r[l] = was; }
        if (o.glc) L if (ex >> l & 1) v[a[0].idx][l] = r[l];
        if (sync) { std::lock_guard<std::mutex> z(j.sm); ++j.synced[at]; }
        return;
    }
    const u32 nw = (n + 3) / 4;
    if (o.unit == U_LOAD) { L if (ex >> l & 1) {
        u32 b[4] = {}; rd(j, tl, ad[l], b, n);
        if (n >= 4) for (u32 k = 0; k < nw; ++k) v[dat->idx + k][l] = b[k];
        else { u32 x = b[0]; if (o.bits & 1) x = n == 1 ? u32(i32(int8_t(x))) : u32(i32(int16_t(x))); u32& t = v[dat->idx][l]; t = o.bits & 2 ? (o.bits & 4 ? (t & 65535) | x << 16 : (t & 0xffff0000) | (x & 65535)) : x; } }
    } else L if (ex >> l & 1) { u32 b[4]; for (u32 k = 0; k < nw; ++k) b[k] = v[dat->idx + k][l]; if (o.bits & 4) b[0] >>= 16; wr(j, tl, ad[l], b, n); }
    if (sync) { std::lock_guard<std::mutex> z(j.sm); if (o.unit == U_STORE) ++j.synced[at]; else if (const auto it = j.synced.find(at); it != j.synced.end()) tr->lines[end - 1] = it->second; }
}
void Wave::local(const Op& o) {
    const u64 ex = s64(126); const Src* a = o.a;
    if (o.code >= ds_swizzle_b32 && o.code <= ds_permute_b32) {
        ev(o.code == ds_swizzle_b32 ? 22 : 61); Vec r{}; if (o.code == ds_swizzle_b32) { const u32* x = v[a[1].idx]; const auto& m = P.dpp[o.dpp]; L r[l] = m[l] < 0 ? 0 : x[m[l]]; }
        else if (o.code == ds_bpermute_b32) L r[l] = v[a[2].idx][v[a[1].idx][l] >> 2 & 63]; else L if (ex >> l & 1) r[v[a[1].idx][l] >> 2 & 63] = v[a[2].idx][l];
        L if (ex >> l & 1) v[a[0].idx][l] = r[l]; return;
    }
    if (o.code == ds_atomic) {                                              // equal words go one after the other. offset0: which one, glc: the old value comes back
        enum { ADD, SUB, RSUB, INC, DEC, MIN_I, MAX_I, MIN_U, MAX_U, AND, OR, XOR, MSKOR, CMPST, CMPST_F, MIN_F, MAX_F, ADD_F, XCHG }; wrote = true;
        const Src *ad = &a[o.glc ? 1 : 0], *d1 = ad + 1, *d2 = ad + 2; Vec old{};
        u32 bank[32] = {}, top = 0; L if (ex >> l & 1) { const u32 p = v[ad->idx][l] + o.offset; top = std::max(top, ++bank[p / 4 & 31]); u32 x, y = v[d1->idx][l]; const u32 y2 = o.na > (o.glc ? 3 : 2) && d2->kind == 2 ? v[d2->idx][l] : 0; if (u64(p) + 4 > j.lds) continue; memcpy(&x, lds + p, 4); old[l] = x;
            switch (o.offset0) { case ADD: x += y; break; case SUB: x -= y; break; case RSUB: x = y - x; break; case INC: x = x >= y ? 0 : x + 1; break; case DEC: x = x == 0 || x > y ? y : x - 1; break; case MIN_I: x = std::min(i32(x), i32(y)); break; case MAX_I: x = std::max(i32(x), i32(y)); break; case MIN_U: x = std::min(x, y); break; case MAX_U: x = std::max(x, y); break;
                case AND: x &= y; break; case OR: x |= y; break; case XOR: x ^= y; break; case MSKOR: x = (x & ~y) | y2; break; case CMPST: x = x == y ? y2 : x; break; case CMPST_F: x = F(x) == F(y) ? y2 : x; break; case MIN_F: x = B(mn(F(x), F(y))); break; case MAX_F: x = B(mx(F(x), F(y))); break; case ADD_F: x = B(F(x) + F(y)); break; case XCHG: x = y; break; }
            memcpy(lds + p, &x, 4); }
        if (o.glc) L if (ex >> l & 1) v[a[0].idx][l] = old[l];
        ev(std::max(42u, 20 * top + 1)); return;
    }
    const bool W = o.code == ds_write; if (W) wrote = true; const u32 n = o.nbytes, nw = std::max(1u, n / 4); const u32* ad = v[a[W ? 0 : 1].idx]; const int parts = o.two ? 2 : 1;
    const u32 off[2] = {u32(o.two ? o.offset0 * int(n) * (o.stride64 ? 64 : 1) : o.offset), u32(o.offset1) * n * (o.stride64 ? 64u : 1u)};
    if (tr) {                                                               // 32 banks of 4 bytes; equal words are read together
        // 32 words go to 32 banks at a time: 32 lanes with one word, 16 with two, 8 with four. Equal words of such a group are read together.
        // Measured with known addresses (ops1.log): 2.1 free, 4.1 random in 8 KB, 6.1 16-bit random in 1 KB, 16.1 random 16 byte, 64 one bank.
        // ops2.log: the two halves of read2/write2 go one after the other; a wide access at an unaligned address takes one lane per cycle.
        const u32 step = std::max(1u, 32 / nw); u32 sum = 0; bool odd = false; if (nw > 1) L if (ex >> l & 1) odd |= ((ad[l] + off[0]) & (n - 1)) != 0;
        for (int k = 0; k < parts; ++k) for (u32 b = 0; b < 64; b += step) { u32 q[64]; int m = 0; for (u32 l = b; l < b + step; ++l) if (ex >> l & 1) for (u32 e = 0; e < nw; ++e) q[m++] = (ad[l] + off[k]) / 4 + e;
            if (!W) { std::sort(q, q + m); m = std::unique(q, q + m) - q; } u32 bank[32] = {}, top = 0; for (int i = 0; i < m; ++i) top = std::max(top, ++bank[q[i] & 31]); sum += std::max(1u, top); }
        if (odd) sum = std::max(sum, 64u);
        ev(W ? std::max(40u, 10 * sum) + (n == 16 ? 22 : 2) : 10 * sum + 1);
    }
    const u32 lim = j.lds; L if (ex >> l & 1) for (int k = 0, at = ad[l]; k < parts; ++k) {       // the result may replace the address
        const u32 p = u32(at) + off[k];
        if (W) { u32 b[4]; for (u32 e = 0; e < nw; ++e) b[e] = v[a[1 + k].idx + e][l]; if (o.bits & 4) b[0] >>= 16; if (u64(p) + n <= lim) memcpy(lds + p, b, n); }
        else { u32 b[4] = {}; if (u64(p) + n <= lim) memcpy(b, lds + p, n); if (n >= 4) for (u32 e = 0; e < nw; ++e) v[a[0].idx + k * nw + e][l] = b[e]; else { const u32 x = o.bits & 1 ? (n == 1 ? u32(i32(int8_t(b[0]))) : u32(i32(int16_t(b[0])))) : b[0]; u32& t = v[a[0].idx][l]; t = o.bits & 2 ? (o.bits & 4 ? (t & 65535) | x << 16 : (t & 0xffff0000) | (x & 65535)) : x; } }
    }
}
struct Group {
    std::vector<u8> lds; std::vector<Wave> w; Vec* regs; u32 left; std::vector<Trace>* tr;
    Group(Job& j, u32 k, std::vector<Trace>* t) : lds(j.lds + 16), tr(t) {
        const u32 items = j.wx * j.wy * j.wz, nw = (items + 63) / 64; regs = (Vec*)aligned_alloc(64, size_t(nw) * 256 * 256); memset(regs, 0, size_t(nw) * 256 * 256); left = nw; if (t) t->resize(nw);
        const u32 id[3] = {k % j.ng[0], k / j.ng[0] % j.ng[1], k / (j.ng[0] * j.ng[1])};
        for (u32 i = 0; i < nw; ++i) {
            w.emplace_back(j, lds.data(), regs + size_t(i) * 256, t ? &(*t)[i] : nullptr); Wave& x = w.back(); x.ip = j.entry; x.regs = j.vgpr; std::copy(j.sg.begin(), j.sg.end(), x.s);
            if (j.gx_at >= 0) x.s[j.gx_at] = id[0]; if (j.gy_at >= 0) x.s[j.gy_at] = id[1]; if (j.gz_at >= 0) x.s[j.gz_at] = id[2];
            u64 e = 0; L { const u32 q = 64 * i + l; x.v[0][l] = q % j.wx; x.v[1][l] = q / j.wx % j.wy; x.v[2][l] = q / (j.wx * j.wy); if (q < items) e |= 1ull << l; } x.put64(126, e);
        }
    }
    ~Group() { free(regs); }
    Group(const Group&) = delete;
    // 0 finished, 1 worked, 2 everybody waits for another group
    int turn(u32 slice) {
        u32 wait = 0; bool busy = false;
        for (auto& x : w) {
            if (x.done) continue;
            if (!x.at_barrier) { for (u32 i = 0; i < slice && !x.done && !x.at_barrier && x.same < 8; ++i) x.step(); if (x.same >= 8) x.same = 0; else busy = true; }
            if (x.done) --left; else if (x.at_barrier) ++wait;
        }
        if (left && wait == left) for (auto& x : w) x.at_barrier = false;
        return !left ? 0 : busy ? 1 : 2; }
};
// ---- time ----
struct Par { double clock, launch, group, group_wave, dram, l2, l1, lat_l1, lat_l2, lat_dram, lat_lds, lat_sm, lat_sm_miss, branch, fetch, valu_gap, valu_cost, cus, l2_bytes, l2_ways, ta, first, lat_salu, skew, lds_gap, vm_gap, chan, chan_shift, chan_hash, l2chan, tlb, tlb_page, tlb_miss, l1_plain, l2_shift, l2_hash, fair, sm_port, sm_miss, sm_ways, sm_map, sm_bytes, sm_ret, sm_line, spare[2]; };
struct Lru {                                                                // set-associative, tag 0 = empty
    int sets, ways; bool plain = false; std::vector<u64> t; std::vector<double> at; double* now = nullptr;      // at: when the line is there
    Lru(int lines, int w) : sets(std::max(1, lines / w)), ways(w), t(size_t(sets) * w), at(size_t(sets) * w) {}
    bool hit(u64 x) { const size_t z = size_t((plain ? x : x ^ x >> 7 ^ x >> 13) % sets) * ways; u64* p = &t[z]; double* a = &at[z]; now = a; ++x; for (int i = 0; i < ways; ++i) if (p[i] == x) { const double b = a[i]; for (; i; --i) { p[i] = p[i - 1]; a[i] = a[i - 1]; } p[0] = x; a[0] = b; return true; } for (int i = ways - 1; i; --i) { p[i] = p[i - 1]; a[i] = a[i - 1]; } p[0] = x; a[0] = 0; return false; }
};
struct Tw { u32 cu, simd, group, wave, pc = 0, sub = 0; const Trace* tr; std::vector<double> vm, lg; double ready = 0, sm = 0; };
struct Out { double us, alu, lds, dram_b, l2_b, l1_b, vmem, start_us, instr, at_once, waves_simd, stall_mem, stall_lds, ta, tlb_miss, sm_lines, sm_miss, pad[7]; };
using Group_tr = std::vector<Trace>;
// Where play() gets the traces: groups come in order, each is given back when it has ended, so only the groups on the card need memory.
struct Feed { u32 n; std::function<const Group_tr*(u32)> get; std::function<void(u32)> drop; };
static bool play(const Prog& P, Feed& g, u32 nw, u32 vgpr, u32 lds, const Par& p, Out& R) {
    static const auto slow = [] { std::vector<u8> s(CODES, 1); for (int c : {v_mul_lo_u32, v_mul_hi_u32, v_mad_u64_u32, v_lshlrev_b64, v_lshrrev_b64}) s[c] = 2; for (int c : {v_rcp_f32, v_rcp_iflag_f32, v_sqrt_f32, v_rsq_f32, v_exp_f32, v_log_f32, v_sin_f32, v_cos_f32}) s[c] = 4; return s; }();
    const int NC = int(p.cus); struct Cu { double valu[4] = {}, salu[4] = {}, lds = 0, ta = 0, bus = 0, sm = 0; int load[4] = {}; u32 ldsb = 0; }; std::vector<Cu> cu(NC);
    std::vector<Lru> l1(NC, Lru(256, 4)), kc(p.sm_map ? 24 : NC / 3 + 1, Lru(256, p.sm_ways > 0 ? int(p.sm_ways) : 4)), ic(NC / 3 + 1, Lru(512, 4)); Lru l2(int(p.l2_bytes / 64), int(p.l2_ways));
    // KFD topology of the MI50: 24 scalar caches; 16 serve three units, 4 serve two, 4 serve one. sm_map 1: units as listed there, per shader engine 3 3 3 3 2 1. 2: the same, but groups are dealt to the four engines in turn
    static const auto KM = [] { std::array<u8, 60> m{}; for (int u = 0; u < 60; ++u) { const int e = u / 15, k = u % 15; m[u] = u8(e * 6 + (k < 12 ? k / 3 : k < 14 ? 4 : 5)); } return m; }(); std::vector<double> kp(kc.size()), km(kc.size());
    // card memory and level 2 are many channels side by side; addresses decide which one, so an unlucky order uses only some of them
    const int NM = std::max(1, int(p.chan)), N2 = std::max(1, int(p.l2chan)), SH = int(p.chan_shift), HA = int(p.chan_hash), S2 = p.l2_shift < 0 ? SH : int(p.l2_shift), H2 = p.l2_hash < 0 ? HA : int(p.l2_hash);
    for (auto& x : l1) x.plain = p.l1_plain; std::vector<Lru> tlb(p.tlb > 0 ? NC : 0, Lru(std::max(1, int(p.tlb)), std::max(1, int(p.tlb)))); const int PS = int(p.tlb_page) - 6; for (auto& x : tlb) x.plain = true;
    std::vector<double> dq(NM), lq(N2); const double dk = 64 / p.dram * NM, lk = 64 / p.l2 * N2;
    auto at = [&](u64 l, int n, int sh, int HA) { u64 k = l >> sh; if (HA == 1) k ^= k >> 5 ^ k >> 10 ^ k >> 15; else if (HA == 2) k ^= k >> 4 ^ k >> 9; else if (HA == 3) k = k * 0x9E3779B97F4A7C15ull >> 40; return size_t(k % n); };
    const int per = std::min(8, std::max(1, 256 / int(std::max(4u, vgpr)))); const u32 G = g.n; bool gone = false;      // at most 8 waves per SIMD, 1,920 on the card: MEASURED (ops4, launches of 1,920 waves run at once, 2,400 do not)
    struct Gs { u32 left, wait = 0; double t = 0; std::vector<u32> parked; }; std::vector<Gs> gs(G); std::vector<Tw> w; w.reserve(size_t(G) * nw);
    // who goes first at the same moment: fair 0 the oldest wave, 1 the one that has waited longest
    struct E { double t; u32 id; double since = -1; bool operator<(const E& b) const { return t != b.t ? t > b.t : since != b.since ? since > b.since : id > b.id; } }; const bool fair = p.fair != 0; std::priority_queue<E> q; u32 next = 0; double disp = 0, end = 0; int rr = 0; const double step = (p.group + p.group_wave * nw) * p.clock;
    auto fits = [&](Cu& c) { int f = 0; for (int x : c.load) f += per - x; return f >= int(nw) && c.ldsb + lds <= 65536; };
    auto place = [&](double now) { while (next < G) { int k = -1; for (int i = 0; i < NC; ++i) if (fits(cu[(rr + i) % NC])) { k = (rr + i) % NC; break; } if (k < 0) return; rr = k + 1; disp = std::max(disp, now) + step; Cu& c = cu[k]; c.ldsb += lds; gs[next].left = nw;
        const Group_tr* got = g.get(next); if (!got) { gone = true; return; }
        for (u32 i = 0; i < nw; ++i) { int s = 0; for (int x = 1; x < 4; ++x) if (c.load[x] < c.load[s]) s = x; ++c.load[s]; { Tw z{}; z.cu = k; z.simd = s; z.group = next; z.wave = i; z.tr = &(*got)[i]; w.push_back(std::move(z)); } q.push({disp + p.first, u32(w.size() - 1)}); } ++next; } };
    // SIM_TL=FILE: start and end of every instruction of wave SIM_TLW (0) in every group: group, address, start, next (cycles)
    const u32 tlw = getenv("SIM_TLW") ? atoi(getenv("SIM_TLW")) : 0; FILE* tlf = getenv("SIM_TL") ? fopen((std::string(getenv("SIM_TL")) + "." + std::to_string(G)).c_str(), "w") : nullptr;
    place(0); R.start_us = 0;
    struct Meet { u32 n = 0; double land = 0; std::vector<std::pair<u32, u32>> wait; }; std::unordered_map<u64, Meet> meet; bool loose = false; double now_ = 0;
    while (!q.empty() || [&] { if (loose) return false; for (auto& m : meet) for (auto& z : m.second.wait) q.push({now_, z.second}); loose = true; return !q.empty(); }()) {
        if (gone) return false;
        const E top = q.top(); const double t = top.t; const u32 id = top.id; const double since = fair ? (top.since < 0 ? t : top.since) : -1; now_ = t; q.pop(); Tw& x = w[id]; Cu& c = cu[x.cu]; const Trace& tr = *x.tr;
        if (x.pc >= tr.ev.size()) { double e = t; for (double v : x.vm) e = std::max(e, v); end = std::max(end, e); --c.load[x.simd]; if (!--gs[x.group].left) { c.ldsb -= lds; g.drop(x.group); place(e); } x.vm = {}; x.lg = {}; continue; }
        const Ev z = tr.ev[x.pc]; const bool row = z.n & ROW; const Ev e = row ? Ev{z.op + x.sub, 0, 0} : Ev{z.op, z.at, z.n & ~SYNC}; const bool sync = !row && z.n & SYNC; const Op& o = P.ops[e.op]; auto step1 = [&] { if (row && ++x.sub < (z.n & ~ROW)) return; x.sub = 0; ++x.pc; }; double nxt = t + 4;
        if (!ic[x.cu / 3].hit(u64(o.pc) >> 6)) { q.push({t + p.fetch, id}); continue; }
        switch (o.unit) {
        case U_VALU: { double& f = c.valu[x.simd]; if (f > t) { q.push({f, id, since}); continue; } const double k = 4. * slow[o.code]; f = t + k * p.valu_cost; R.alu += k / 4; nxt = t + std::max(k, p.valu_gap); if (o.code == v_readfirstlane_b32 || o.code == v_cmp || o.code == v_cmpx) nxt += p.lat_salu; break; }
        case U_LDS: { if (c.lds > t + 32) { q.push({c.lds - 32, id, since}); continue; } const double k = e.at / 10.; c.lds = std::max(t, c.lds) + k; R.lds += k; x.lg.push_back(c.lds + p.lat_lds); nxt = t + p.lds_gap; break; }
        case U_LOAD: case U_STORE: case U_ATOMIC: {
            if (sync && o.unit == U_LOAD && !loose) if (const u32 need = tr.lines[e.at + 2 + e.n]) { Meet& m = meet[tr.lines[e.at + 1 + e.n]]; if (m.n < need) { m.wait.push_back({need, id}); continue; } if (m.land > t) { q.push({m.land, id}); continue; } }
            if (c.ta > t + 64) { q.push({c.ta - 64, id, since}); continue; }
            const u64* ln = &tr.lines[e.at + 1]; const double kt = std::max(p.ta, double(tr.lines[e.at]) * 64 / p.l1); c.ta = std::max(t, c.ta) + kt; R.ta += kt; R.vmem += 1; double done = c.ta + p.lat_l1; if (!tlb.empty()) { for (u32 i = 0; i < e.n; ++i) if ((!i || ln[i] >> PS != ln[i - 1] >> PS) && !tlb[x.cu].hit(ln[i] >> PS)) { c.ta += p.tlb_miss; R.tlb_miss += 1; } done = c.ta + p.lat_l1; }
            for (u32 i = 0; i < e.n; ++i) {
                c.bus = std::max(c.bus, c.ta - 8) + 64 / p.l1; R.l1_b += 64;
                double* here = nullptr; if (o.unit == U_LOAD) { Lru& a = l1[x.cu]; const bool h = a.hit(ln[i]); here = a.now; if (h) { done = std::max({done, c.bus + p.lat_l1, *here}); continue; } } double got;
                double& l2q = lq[at(ln[i], N2, S2, H2)]; l2q = std::max(l2q, c.ta) + lk; R.l2_b += 64;
                if (l2.hit(ln[i])) got = std::max(l2q, *l2.now) + p.lat_l2; else { double& dram = dq[at(ln[i], NM, SH, HA)]; dram = std::max(dram, c.ta) + dk; R.dram_b += 64; *l2.now = dram + p.lat_dram - p.lat_l2; got = o.unit == U_LOAD ? dram + p.lat_dram : l2q + p.lat_l2; if (o.unit != U_LOAD) *l2.now = 0; } if (here) *here = got; done = std::max(done, got);
            }
            if (sync && o.unit != U_LOAD) { Meet& m = meet[ln[e.n]]; ++m.n; m.land = std::max(m.land, done); std::erase_if(m.wait, [&](auto& z) { if (z.first > m.n) return false; q.push({std::max(t, m.land), z.second}); return true; }); }
            x.vm.push_back(std::max(done, x.vm.empty() ? 0. : x.vm.back())); nxt = t + p.vm_gap; break; }
        case U_SMEM: {                                                              // sm_port 0: every unit has a port of its own (4 cycles) and misses are free of load. Else one port per cache of 16 KB, cycles per line; sm_bytes > 0: cycles per 64 bytes asked for, at least sm_bytes; sm_miss: cycles per 32 bytes fetched for a miss; sm_ret: cycles per byte until the values are in the registers of the wave, one read after the other; sm_line 1: a miss waits behind the vector reads in the queues of level 2 and memory, 0: it is a client of its own and only takes its share
            const size_t kn = p.sm_map ? KM[p.sm_map == 2 ? x.cu % 4 * 15 + x.cu % 60 / 4 : x.cu % 60] : x.cu / 3; Lru& k = kc[kn]; const bool port = p.sm_port > 0; double& busy = port ? kp[kn] : c.sm; if (port && busy > t + 32) { q.push({busy - 32, id, since}); continue; }
            R.sm_lines += e.n; busy = std::max(t, busy) + (port ? p.sm_port * (p.sm_bytes > 0 ? std::max(p.sm_bytes, double(o.nbytes)) / 64 : std::max(1u, e.n)) : 4); double done = busy + p.lat_sm;
            for (u32 i = 0; i < e.n; ++i) { const u64 y = tr.lines[e.at + i]; const bool h = k.hit(y); double* here = k.now; if (!h) { R.sm_miss += 1; double from = busy; if (port) { km[kn] = std::max(km[kn], busy) + p.sm_miss * (o.nbytes > 32 * e.n ? 2 : 1); double& l2q = lq[at(y, N2, S2, H2)]; l2q = std::max(l2q, km[kn]) + lk; from = p.sm_line > 0 ? l2q : km[kn]; R.l2_b += 64; }
                if (l2.hit(y)) *here = std::max(from, *l2.now) + p.lat_sm_miss; else { if (port) { double& dram = dq[at(y, NM, SH, HA)]; dram = std::max(dram, from) + dk; if (p.sm_line > 0) from = dram; R.dram_b += 64; } *l2.now = from + p.lat_dram - p.lat_l2; *here = from + p.lat_sm_miss + p.lat_dram - p.lat_l2; } } done = std::max(done, *here); }
            if (p.sm_ret > 0) done = x.sm = std::max(done, x.sm) + p.sm_ret * o.nbytes; x.lg.push_back(done); break; }
        case U_WAIT: { double to = t; auto cut = [&](std::vector<double>& a, int keep) { std::erase_if(a, [&](double y) { return y <= t; }); if (int(a.size()) > keep) { std::sort(a.begin(), a.end()); to = std::max(to, a[a.size() - keep - 1]); } }; const double b4 = to; cut(x.vm, o.vm); R.stall_mem += to - b4; const double b5 = to; cut(x.lg, o.lgkm); R.stall_lds += to - b5; nxt = std::max(t + 4, to + 4); break; }
        case U_BARRIER: { Gs& s = gs[x.group]; step1(); s.t = std::max(s.t, t); s.parked.push_back(id); if (s.parked.size() == s.left) { for (u32 i : s.parked) q.push({s.t + 8, i}); s.parked.clear(); s.t = 0; } continue; }
        case U_BRANCH: nxt = t + (e.at ? p.branch : 8); break;
        case U_SALU: { double& f = c.salu[x.simd]; if (f > t) { q.push({f, id, since}); continue; } f = t + 4; break; }
        default: break;
        }
        if (tlf && x.wave == tlw) fprintf(tlf, "%u %x %.0f %.0f\n", x.group, o.pc, t, nxt);
        step1(); R.instr += 1; q.push({nxt, id});
    }
    if (tlf) fclose(tlf);
    R.us = p.launch + end / p.clock; R.start_us = disp / p.clock; R.waves_simd = per; R.at_once = lds ? std::min<double>(per * 4 / nw, 65536 / lds) : per * 4 / nw; return true;
}
// ---- interface for isa.py / card.py ----
extern "C" {
int emu_code(const char* n) { const auto& m = names(); const auto it = m.find(n); return it == m.end() ? -1 : it->second; }
int emu_op_bytes() { return sizeof(Op); }
void* emu_prog(const Op* ops, int n, const int8_t* dpp, int nd) { auto* p = new Prog; p->ops.assign(ops, ops + n); p->dpp.resize(nd); memcpy(p->dpp.data(), dpp, size_t(nd) * 64); return p; }
struct Launch { u64 va[4]; u32 block[3], groups[3]; u32 lds, entry, nsg; i32 at[3]; u32 sg[32]; i32 pid, dry, threads; u32 vgpr; u64 limit; u32 first, count, stride, timed; };
// runs groups first, first+stride, ... (count of them; dry: no writes); timed: also play them and fill out
static void play_all(const Prog& P, const std::vector<std::vector<Trace>>& tr, const u32* h, const Par* par, Out* out, int sets, int threads) {
    std::atomic<int> n{0}; std::vector<std::thread> pt; auto one = [&] { for (int k; (k = n++) < sets;) { out[k] = {}; Feed f{u32(tr.size()), [&](u32 i) { return &tr[i]; }, [](u32) {}}; play(P, f, h[0], h[1], h[2], par[k], out[k]); } };
    for (int i = 1; i < std::min(sets, threads); ++i) pt.emplace_back(one); one(); for (auto& t : pt) t.join();
}
static FILE* save(const char* f, const Prog& P, u64 groups, const u32* h) {     // number 1: before runs of plain instructions were joined, still readable
    FILE* o = fopen(f, "wb"); if (!o) return o; const u64 a[8] = {0x33435254u, sizeof(Op), P.ops.size(), h[0], h[1], h[2], groups, sizeof(Ev)}; fwrite(a, 8, 8, o); fwrite(P.ops.data(), sizeof(Op), P.ops.size(), o); return o;
}
static void save_group(FILE* o, const Group_tr& g) {
    for (auto& t : g) { const u64 m[2] = {t.ev.size(), t.lines.size()}; fwrite(m, 8, 2, o); fwrite(t.ev.data(), sizeof(Ev), m[0], o); fwrite(t.lines.data(), 8, m[1], o); }
}
static thread_local std::vector<u64> did[2];
static void tidy(std::vector<u64>& d) { std::sort(d.begin(), d.end()); d.erase(std::unique(d.begin(), d.end()), d.end()); }
static void footprint(const Prog& P, const Group_tr& g, std::vector<u64>* did) {
    for (auto& t : g) { for (auto e : t.ev) { if (e.n & ROW) continue; e.n &= ~SYNC; const int u = P.ops[e.op].unit; const u32 at = e.at + (u != U_SMEM);
        if (u == U_LOAD || u == U_SMEM || u == U_ATOMIC) for (u32 i = 0; i < e.n; ++i) { const u64 x = t.lines[at + i] >> 6; if (did[0].empty() || did[0].back() != x) did[0].push_back(x); }
        if (u == U_STORE || u == U_ATOMIC) for (u32 i = 0; i < e.n; ++i) did[1].push_back(t.lines[at + i]); }
        for (int z = 0; z < 2; ++z) if (auto& d = did[z]; d.size() > d.capacity() / 2 && d.size() > 1u << 16) { tidy(d); if (d.size() * 4 > d.capacity()) d.reserve(d.size() * 4); } }
}
struct Saved { Prog P; std::vector<std::vector<Trace>> tr; u32 h[3]; };
void* emu_load(const char* f) {                                             // a stored launch, for replay with other parameters
    FILE* o = fopen(f, "rb"); if (!o) return nullptr; u64 a[8]; auto* s = new Saved; auto rdn = [&](void* p, size_t z, size_t n) { return fread(p, z, n, o) == n; };
    if (!rdn(a, 8, 8) || (a[0] != 0x31435254u && a[0] != 0x33435254u) || a[1] != sizeof(Op) || a[7] != sizeof(Ev)) { fclose(o); delete s; return nullptr; }
    s->P.ops.resize(a[2]); rdn(s->P.ops.data(), sizeof(Op), a[2]); for (int i = 0; i < 3; ++i) s->h[i] = a[3 + i]; s->tr.resize(a[6]);
    for (auto& g : s->tr) { g.resize(a[3]); for (auto& t : g) { u64 m[2]; if (!rdn(m, 8, 2)) { fclose(o); delete s; return nullptr; } t.ev.resize(m[0]); rdn(t.ev.data(), sizeof(Ev), m[0]); t.lines.resize(m[1]); rdn(t.lines.data(), 8, m[1]); } } fclose(o); return s;
}
static thread_local std::vector<std::pair<u64, u64>> next_gaps; static thread_local u64 soft_out[4];
void emu_gaps(const u64* p, int n) { next_gaps.clear(); for (int i = 0; i < n; ++i) next_gaps.push_back({p[2 * i], p[2 * i + 1]}); std::sort(next_gaps.begin(), next_gaps.end()); }      // for the next emu_run of this thread
const u64* emu_soft() { return soft_out; }                                  // accesses in gaps, first address, bytes, was a write
u64 emu_did(int w, const u64** p) { *p = did[w].data(); return did[w].size(); }
void emu_free(void* s) { delete (Saved*)s; }
void emu_replay(void* s, const Par* par, Out* out, int sets, int threads) { auto* x = (Saved*)s; play_all(x->P, x->tr, x->h, par, out, sets, threads); }
int emu_run(void* prog, const Launch* a, const Seg* seg, int nseg, const u8* ka, u32 nka, const u8* pkt, u32 npkt, const Par* par, Out* out, char* err, int nerr, const char* file) {
    Job j; j.pr = (Prog*)prog; j.seg.assign(seg, seg + nseg); j.pid = a->pid; j.dry = a->dry; j.lds = a->lds; j.wx = a->block[0]; j.wy = a->block[1]; j.wz = a->block[2]; memcpy(j.ng, a->groups, 12); j.entry = a->entry; j.sg.assign(a->sg, a->sg + a->nsg); j.gx_at = a->at[0]; j.gy_at = a->at[1]; j.gz_at = a->at[2]; j.kernarg.assign(ka, ka + nka); j.packet.assign(pkt, pkt + npkt); j.limit = a->limit; j.base = a->va[0]; j.gaps = std::move(next_gaps); next_gaps.clear(); j.vgpr = std::min(256u, std::max(4u, a->vgpr));
    // Groups run in order a little ahead of the clock; the clock takes them when a unit has room and frees them when they end.
    const bool timed = a->timed; const u32 h[3] = {(j.wx * j.wy * j.wz + 63) / 64, a->vgpr, a->lds}, per = std::min(8, std::max(1, 256 / int(std::max(4u, a->vgpr)))),
        room = 60 * std::max(1u, std::min<u32>(per * 4 / h[0], a->lds ? 65536 / a->lds : ~0u)), ahead = room + 8 * a->threads;        // room: so many groups are on the card at once
    std::atomic<u64> stir{0}; u32 alive = 0;
    std::vector<std::unique_ptr<Group_tr>> tr(timed ? a->count : 0); std::vector<u8> ready(timed ? a->count : 0); u32 next = 0, taken = 0; std::mutex m; std::condition_variable cv; std::vector<std::thread> th; std::string why;
    std::vector<u64> marks[2];
    auto work = [&] {
        std::vector<u64> mine[2];
        try {
            struct Live { std::unique_ptr<Group> g; u32 k; }; std::vector<Live> live; size_t many = 4; u64 last = ~0ull; u32 calm = 0; auto since = std::chrono::steady_clock::now();
            // A few groups per thread; when all of them wait for another group, more start, up to what the card holds.
            for (;;) {
                while (live.size() < many) {
                    u32 k; { std::unique_lock<std::mutex> l(m); auto may = [&] { return next < a->count && alive < room && (!timed || next < taken + ahead); }; if (live.empty()) cv.wait(l, [&] { return j.bad || next >= a->count || may(); }); if (j.bad || !may()) break; k = next++; ++alive; if (timed) tr[k] = std::make_unique<Group_tr>(); }
                    ++stir; live.push_back({std::make_unique<Group>(j, a->first + k * a->stride, timed ? tr[k].get() : nullptr), k}); }
                if (live.empty() || j.bad) break;
                bool work = false;
                for (size_t i = 0; i < live.size();) { const int q = live[i].g->turn(live.size() > 4 ? 2000 : 20000); if (q != 2) { work = true; ++stir; } if (q) { ++i; continue; }
                    const u32 k = live[i].k; live.erase(live.begin() + i); if (timed) { for (auto& t : *tr[k]) { t.ev.shrink_to_fit(); t.lines.shrink_to_fit(); } footprint(*j.pr, *tr[k], mine); }
                    { std::lock_guard<std::mutex> l(m); if (timed) ready[k] = 1; --alive; } cv.notify_all(); }
                if (work) { calm = 0; continue; }
                many = std::min<size_t>(many * 2, room); std::this_thread::yield();
                if (const u64 z = stir; z != last || !calm) { last = z; calm = 1; since = std::chrono::steady_clock::now(); } else if (++calm > 1000 && std::chrono::steady_clock::now() - since > std::chrono::seconds(5) && !live.empty()) {
                    const auto& g = live[0]; int pc = 0; u32 wv = 0; for (u32 i = 0; i < g.g->w.size(); ++i) if (!g.g->w[i].done && !g.g->w[i].at_barrier) { wv = i; pc = j.pr->ops[g.g->w[i].ip].pc; break; }
                    std::lock_guard<std::mutex> l(m); throw "deadlock: " + std::to_string(alive) + " groups wait for something that never comes (group " + std::to_string(a->first + g.k * a->stride) + " wave " + std::to_string(wv) + " at " + std::to_string(pc) + "); the card holds " + std::to_string(room) + " of the " + std::to_string(a->count) + " groups at once"; }
            }
        } catch (const std::string& s) { { std::lock_guard<std::mutex> l(j.mu); if (!j.bad) why = s; j.bad = true; } }
        for (auto& d : mine) tidy(d);
        { std::lock_guard<std::mutex> l(m); for (int i = 0; i < 2; ++i) { marks[i].insert(marks[i].end(), mine[i].begin(), mine[i].end()); tidy(marks[i]); } }
        cv.notify_all();
    };
    for (int i = 0; i < a->threads; ++i) th.emplace_back(work);
    if (timed) {
        FILE* f = file ? save(file, *j.pr, a->count, h) : nullptr; out[0] = {};
        Feed feed{a->count, [&](u32 k) -> const Group_tr* { std::unique_lock<std::mutex> l(m); taken = k + 1; cv.notify_all(); cv.wait(l, [&] { return j.bad || ready[k]; }); if (j.bad) return nullptr; l.unlock(); if (f) save_group(f, *tr[k]); return tr[k].get(); }, [&](u32 k) { tr[k].reset(); }};
        const bool ok = play(*j.pr, feed, h[0], h[1], h[2], par[0], out[0]); if (f) fclose(f); if (!ok && file) remove(file);
    }
    for (auto& t : th) t.join();
    soft_out[0] = j.soft_n; soft_out[1] = j.soft_at; soft_out[2] = j.soft_bytes; soft_out[3] = j.soft_write;
    if (j.bad) { snprintf(err, nerr, "%s", (why.empty() ? j.err : why).c_str()); return 1; }
    if (timed) for (int i = 0; i < 2; ++i) did[i] = std::move(marks[i]);
    return 0;
}
}
