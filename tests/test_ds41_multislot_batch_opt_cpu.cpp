// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU oracle for VJ_DS41_MULTISLOT_BATCH_OPT=1.
//
// Compiles the slot-aware kernel sources under VJ_DS41_CSA_CPU_EMU, so the
// per-row address/stride mapping used by the gfx906 objects is exercised
// against the scalar CSA/RoPE/indexer CPU references bit-for-bit.
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_slot_idx.hip"
#include "ops/kernels/vj_ds41_verify_slot_attn.hip"
#include "core/ds41_defaults.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
int fails = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++fails; } } while (0)

uint64_t va(const void* p) { return reinterpret_cast<uint64_t>(p); }
bool same_bytes(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

float val(uint32_t i) { return float(int((i * 197u + i / 17u) % 211u) - 105) / 256.0f; }

void test_flags() {
    unsetenv("VJ_DS41_MULTI_SLOT");
    unsetenv("VJ_DS41_MULTISLOT_BATCH_OPT");
    CHECK(!vegajet::ds41_multislot_batch_opt_enabled());
    setenv("VJ_DS41_MULTI_SLOT", "1", 1);
    CHECK(!vegajet::ds41_multislot_batch_opt_enabled());
    setenv("VJ_DS41_MULTISLOT_BATCH_OPT", "1", 1);
    CHECK(vegajet::ds41_multislot_batch_opt_enabled());
    setenv("VJ_DS41_MULTISLOT_BATCH_OPT", "0", 1);
    CHECK(!vegajet::ds41_multislot_batch_opt_enabled());
    unsetenv("VJ_DS41_MULTISLOT_BATCH_OPT");
    unsetenv("VJ_DS41_MULTI_SLOT");
}

void test_csa() {
    constexpr uint32_t M = 4, heads = 4, D = 512, winRow = 528, cmpRow = 288;
    constexpr uint32_t winSlots = 128, cmpRows = 512, nsel = 512;
    const uint32_t sid[M] = {3, 0, 2, 1};
    const uint32_t pos[M] = {17, 131, 5, 69};
    const uint32_t winStride = winSlots * winRow, cmpStride = cmpRows * cmpRow;
    const uint32_t qStride = heads * D * 4u, oStride = heads * D * 2u, selStride = nsel * 4u;

    std::vector<uint8_t> win(4 * winStride), cmp(4 * cmpStride);
    for (uint32_t s = 0; s < 4; ++s) {
        for (uint32_t r = 0; r < winSlots; ++r) {
            uint8_t* row = win.data() + s * winStride + r * winRow;
            for (uint32_t d = 0; d < 512; ++d) row[d] = uint8_t(0x10u + ((d * 7u + r * 13u + s * 5u) % 0x60u));
            for (uint32_t d = 0; d < 16; ++d) row[512 + d] = uint8_t(124u + ((d + r + s) % 5u));
        }
        for (uint32_t r = 0; r < cmpRows; ++r) {
            uint8_t* row = cmp.data() + s * cmpStride + r * cmpRow;
            for (uint32_t d = 0; d < 256; ++d) row[d] = uint8_t((d * 11u + r * 3u + s * 7u) & 0xffu);
            for (uint32_t d = 0; d < 32; ++d) row[256 + d] = uint8_t(0x30u + ((d + r + s) % 0x20u));
        }
    }
    std::vector<float> qh(M * heads * D), sink(heads), rope(32);
    for (size_t i = 0; i < qh.size(); ++i) qh[i] = val(uint32_t(i + 7));
    for (size_t i = 0; i < sink.size(); ++i) sink[i] = val(uint32_t(i + 91));
    for (uint32_t i = 0; i < 32; ++i) rope[i] = 0.2f / float(i + 1u);
    std::vector<uint16_t> oq(M * heads * D), ref_oq(M * heads * D);
    std::vector<int32_t> sel(M * nsel);
    for (uint32_t m = 0; m < M; ++m) {
        const uint32_t cv = (pos[m] + 1u) / 4u;
        for (uint32_t j = 0; j < nsel; ++j)
            sel[m * nsel + j] = (j < cv) ? int32_t((j * 3u + m) % cv) : -1;
    }
    uint32_t status = 0;
    std::vector<uint8_t> ws(M * vjmla_abi::kSplitWsBytes);

    for (uint32_t wph : {1u, 4u}) {
        std::fill(oq.begin(), oq.end(), 0);
        std::fill(ref_oq.begin(), ref_oq.end(), 0);
        vjslot::SlotCsaArgs sa{};
        auto& c = sa.attn.csa;
        c.qh = va(qh.data()); c.win = va(win.data()); c.cmp = va(cmp.data()); c.sel = va(sel.data());
        c.sink = va(sink.data()); c.rope = va(rope.data()); c.oq = va(oq.data()); c.status = va(&status);
        c.os = va(ws.data());
        c.heads = heads; c.lat = 512; c.rope_dim = 64; c.window = 128; c.win_slots = winSlots;
        c.n_sel = nsel; c.win_stride = winRow; c.cmp_stride = cmpRow; c.softmax_scale = 0.04419417382415922f;
        c.flags = vjds41spec::kMlaFlagBf16Out; c.pad = 4; c.cmp_visible = 0; c.pos = 0; c.src_layer = 0;
        sa.win_stride = winStride; sa.cmp_stride = cmpStride;
        sa.attn.q_stride = qStride; sa.attn.out_stride = oStride; sa.attn.sel_stride = selStride;
        sa.wph = wph;
        for (uint32_t m = 0; m < M; ++m) { sa.slot[m] = sid[m]; sa.pos[m] = pos[m]; }

        for (uint32_t m = 0; m < M; ++m) {
            const int rc = vj_ds41_slot_cpu_csa_attn(sa, m);
            CHECK(rc == 0);
            // Scalar reference: one independently built MlaLatentArgs for this slot.
            auto ref = sa.attn.csa;
            ref.pos = pos[m];
            ref.win = va(win.data()) + uint64_t(sid[m]) * winStride;
            ref.cmp = va(cmp.data()) + uint64_t(sid[m]) * cmpStride;
            ref.qh = va(qh.data()) + uint64_t(m) * qStride;
            ref.oq = va(ref_oq.data()) + uint64_t(m) * oStride;
            ref.sel = va(sel.data()) + uint64_t(m) * selStride;
            const uint32_t rr = (wph == 1u) ? vj_ds41_cpu_csa_attn(ref)
                                            : vj_ds41_cpu_csa_attn_split(ref, wph, nullptr);
            CHECK(rr == 0);
        }
        CHECK(same_bytes(oq.data(), ref_oq.data(), oq.size() * sizeof(uint16_t)));
        CHECK(status == 0);
    }
    // Defensive guards: invalid row / wph are rejected and the real tail row is valid.
    vjslot::SlotCsaArgs bad{};
    CHECK(vj_ds41_slot_cpu_csa_attn(bad, 0) == 1);
    CHECK(vj_ds41_slot_cpu_csa_attn(bad, vjslot::kMaxRows) == 1);
}

void test_rope() {
    constexpr uint32_t M = 4, nTasks = 3, ringTask = 1, ringSlots = 128, D = 512;
    const uint32_t sid[M] = {3, 0, 2, 1};
    const uint32_t pos[M] = {61, 130, 127, 5};
    const uint32_t dims[nTasks] = {128, D, 256};
    const uint32_t rows[nTasks] = {2, 1, 1};
    const int32_t signs[nTasks] = {1, -1, 1};
    const int32_t deltas[nTasks] = {0, 0, -3};
    const uint32_t xstride[nTasks] = {(2u * 128u + 16u) * 4u, D * 4u, 256u * 4u};
    std::vector<float> freq(32);
    for (uint32_t i = 0; i < 32; ++i) freq[i] = 0.2f / float(i + 1u);

    std::vector<std::vector<float>> sel_x(nTasks), ref_x(nTasks);
    for (uint32_t t = 0; t < nTasks; ++t) {
        const uint32_t words = xstride[t] / 4u;
        sel_x[t].resize(size_t(M) * words);
        for (size_t i = 0; i < sel_x[t].size(); ++i) sel_x[t][i] = val(uint32_t(i + t * 1009u));
        ref_x[t] = sel_x[t];
    }
    const uint32_t ringBytes = ringSlots * (D + D / 32u);
    std::vector<uint8_t> ring(4 * ringBytes, 0), ringRef(4 * ringBytes, 0);

    vjslot::SlotRopeArgs sa{};
    sa.n = nTasks; sa.ring_task = ringTask; sa.ring_slots = ringSlots; sa.D = D; sa.fmt = 1; sa.M = M;
    sa.ring_dst_base = va(ring.data());
    sa.ring_dst_stride = ringBytes;
    uint64_t packed = 0;
    for (uint32_t m = 0; m < M; ++m) {
        sa.pos[m] = pos[m];
        packed |= uint64_t(sid[m] & 15u) << (4u * m);
    }
    sa.slot_packed = packed;
    for (uint32_t t = 0; t < nTasks; ++t) {
        sa.x[t] = va(sel_x[t].data()); sa.table[t] = va(freq.data());
        sa.rows[t] = rows[t]; sa.dim[t] = dims[t]; sa.x_stride[t] = xstride[t];
        sa.pos_delta[t] = deltas[t]; sa.sign[t] = signs[t];
    }
    CHECK(vj_ds41_slot_cpu_rope_m(sa) == 0);

    // Independent scalar CPU rope_ring_fused per slot row on the untouched copy.
    for (uint32_t m = 0; m < M; ++m) {
        vjds41spec::RopeRingFusedArgs r{};
        r.rope.n = nTasks; r.ring_task = ringTask; r.ring_slots = ringSlots; r.D = D; r.fmt = 1; r.m = 1;
        r.start_pos = pos[m];
        r.ring_dst = va(ringRef.data()) + uint64_t(sid[m]) * ringBytes;
        for (uint32_t t = 0; t < nTasks; ++t) {
            r.rope.x[t] = va(ref_x[t].data()) + uint64_t(m) * xstride[t];
            r.rope.table[t] = va(freq.data());
            r.rope.rows[t] = rows[t]; r.rope.dim[t] = dims[t];
            r.rope.pos[t] = pos[m] + static_cast<uint32_t>(deltas[t]);
            r.rope.sign[t] = signs[t];
        }
        CHECK(vj_ds41_cpu_rope_ring_fused(r) == 0);
    }
    for (uint32_t t = 0; t < nTasks; ++t)
        CHECK(same_bytes(sel_x[t].data(), ref_x[t].data(), ref_x[t].size() * 4u));
    CHECK(same_bytes(ring.data(), ringRef.data(), ring.size()));
    // Guard: invalid ring_task is rejected.
    vjslot::SlotRopeArgs bad = sa;
    bad.ring_task = bad.n;
    CHECK(vj_ds41_slot_cpu_rope_m(bad) == 1);
}

void test_idx() {
    constexpr uint32_t M = 4;
    const uint32_t sid[M] = {3, 0, 2, 1};
    const uint32_t pos[M] = {7, 13, 9, 15};
    // ---- ratio-r pool (ratio=4, dim=16) ----
    {
        constexpr uint32_t dim = 16, ratio = 4;
        std::vector<float> value(M * dim), gate(M * dim), norm(dim), lat(M * dim), latRef(M * dim);
        for (size_t i = 0; i < value.size(); ++i) { value[i] = val(uint32_t(i + 3)); gate[i] = val(uint32_t(i + 529)); }
        for (size_t i = 0; i < norm.size(); ++i) norm[i] = val(uint32_t(i + 1103));
        const uint32_t poolFloats = ratio * 2u * dim;
        std::vector<float> pool(4 * poolFloats, 0), poolRef(4 * poolFloats, 0);
        vjslot::SlotIdxArgs a{};
        a.rows.base[0] = va(value.data()); a.rows.stride[0] = dim * 4u;
        a.rows.base[1] = va(gate.data());  a.rows.stride[1] = dim * 4u;
        a.rows.base[2] = va(norm.data());
        a.rows.base[3] = va(pool.data());  a.slot_stride[3] = poolFloats * 4u;
        a.rows.base[4] = va(lat.data());   a.rows.stride[4] = dim * 4u;
        a.rows.param[0] = dim; a.rows.param[1] = ratio;
        const float eps = 1e-5f; std::memcpy(&a.rows.param[2], &eps, 4);
        for (uint32_t m = 0; m < M; ++m) { a.slot[m] = sid[m]; a.pos[m] = pos[m]; }
        a.rows.ratio = 0;
        for (uint32_t m = 0; m < M; ++m) {
            vj_ds41_slot_cpu_pool(a, m);
            float* pr = poolRef.data() + sid[m] * poolFloats;
            vj_ds41_cpu_pool(value.data() + m * dim, gate.data() + m * dim, norm.data(), pr,
                             latRef.data() + m * dim, pos[m], ratio, dim, eps);
        }
        CHECK(same_bytes(lat.data(), latRef.data(), lat.size() * 4u));
        CHECK(same_bytes(pool.data(), poolRef.data(), pool.size() * 4u));
    }
    // ---- fp4_row mode 0, token-local destination ----
    {
        constexpr uint32_t dim = 64, rows = 1;
        std::vector<float> src(M * rows * dim), dst(M * rows * dim), dstRef(M * rows * dim);
        for (size_t i = 0; i < src.size(); ++i) src[i] = val(uint32_t(i + 2003));
        vjslot::SlotIdxArgs a{};
        a.rows.base[0] = va(src.data()); a.rows.stride[0] = rows * dim * 4u;
        a.rows.base[1] = va(dst.data()); a.rows.stride[1] = rows * dim * 4u;
        a.rows.param[0] = rows; a.rows.param[1] = dim; a.rows.param[2] = 0; a.rows.param[3] = 0;
        for (uint32_t m = 0; m < M; ++m) { a.slot[m] = sid[m]; a.pos[m] = pos[m]; }
        for (uint32_t m = 0; m < M; ++m) {
            vj_ds41_slot_cpu_fp4_row_fast(a, m);
            vj_ds41_cpu_fp4_row_fast(src.data() + m * rows * dim, dstRef.data() + m * rows * dim,
                                     rows, dim, 0u, 0u);
        }
        CHECK(same_bytes(dst.data(), dstRef.data(), dst.size() * 4u));
    }
    // ---- ikey_mx4_write (persistent per-slot row) + idx_score_mx4 + idx_select_fast ----
    {
        constexpr uint32_t dim = 128, heads = 4, maxKeys = 8, ratio = 4, nMax = 64;
        const uint32_t keyRow = 68u, slotKeyStride = maxKeys * keyRow;
        std::vector<float> src(M * dim);
        for (size_t i = 0; i < src.size(); ++i) src[i] = val(uint32_t(i + 3001));
        std::vector<uint8_t> ikey(4 * slotKeyStride, 0), ikeyRef(4 * slotKeyStride, 0);
        vjslot::SlotIdxArgs aw{};
        aw.rows.base[0] = va(src.data()); aw.rows.stride[0] = dim * 4u;
        aw.rows.base[1] = va(ikey.data()); aw.slot_stride[1] = slotKeyStride; aw.rows.stride[1] = keyRow;
        aw.rows.param[0] = 1; aw.rows.param[1] = dim; aw.rows.param[2] = 2; aw.rows.param[3] = keyRow;
        aw.rows.ratio = ratio;
        for (uint32_t m = 0; m < M; ++m) { aw.slot[m] = sid[m]; aw.pos[m] = pos[m]; }
        for (uint32_t m = 0; m < M; ++m) {
            vj_ds41_slot_cpu_ikey_mx4_write(aw, m);
            vj_ds41_cpu_fp4_row(src.data() + m * dim,
                                ikeyRef.data() + sid[m] * slotKeyStride + (pos[m] / ratio) * keyRow,
                                1u, dim, 2u, keyRow);
        }
        CHECK(same_bytes(ikey.data(), ikeyRef.data(), ikey.size()));

        std::vector<float> iq(M * heads * dim), iw(M * heads), score(M * nMax), scoreRef(M * nMax);
        for (size_t i = 0; i < iq.size(); ++i) iq[i] = val(uint32_t(i + 4001));
        for (size_t i = 0; i < iw.size(); ++i) iw[i] = val(uint32_t(i + 4401));
        vjslot::SlotIdxArgs as{};
        as.rows.base[0] = va(iq.data()); as.rows.stride[0] = heads * dim * 4u;
        as.rows.base[1] = va(ikey.data()); as.slot_stride[1] = slotKeyStride;
        as.rows.base[2] = va(iw.data()); as.rows.stride[2] = heads * 4u;
        as.rows.base[3] = va(score.data()); as.rows.stride[3] = nMax * 4u;
        as.rows.param[0] = heads; as.rows.param[1] = dim; as.rows.ratio = ratio;
        for (uint32_t m = 0; m < M; ++m) { as.slot[m] = sid[m]; as.pos[m] = pos[m]; }
        for (uint32_t m = 0; m < M; ++m) {
            vj_ds41_slot_cpu_idx_score_mx4(as, m);
            const uint32_t vis = (pos[m] + 1u) / ratio;
            vj_ds41_cpu_idx_score_mx4(iq.data() + m * heads * dim,
                                      ikey.data() + sid[m] * slotKeyStride,
                                      iw.data() + m * heads, scoreRef.data() + m * nMax,
                                      vis, heads, dim);
        }
        CHECK(same_bytes(score.data(), scoreRef.data(), score.size() * 4u));

        std::vector<int32_t> sel(M * 512, 0), selRef(M * 512, 0);
        vjslot::SlotIdxArgs al{};
        al.rows.base[0] = va(score.data()); al.rows.stride[0] = nMax * 4u;
        al.rows.base[1] = va(sel.data()); al.rows.stride[1] = 512u * 4u;
        al.rows.ratio = ratio;
        for (uint32_t m = 0; m < M; ++m) { al.slot[m] = sid[m]; al.pos[m] = pos[m]; }
        for (uint32_t m = 0; m < M; ++m) {
            vj_ds41_slot_cpu_idx_select_fast(al, m);
            vj_ds41_cpu_idx_select_fast(score.data() + m * nMax, selRef.data() + m * 512, nullptr,
                                        (pos[m] + 1u) / ratio, 0u, 0u, 0u);
        }
        CHECK(same_bytes(sel.data(), selRef.data(), sel.size() * 4u));
    }
}
}  // namespace

int main() {
    test_flags();
    test_csa();
    test_rope();
    test_idx();
    if (fails) {
        std::printf("FAIL DS41 multislot batch opt CPU oracle: %d failures\n", fails);
        return 1;
    }
    std::printf("PASS DS41 multislot batch opt CPU oracle: flags, slot CSA (wph 1/4), slot RoPE ring, slot indexer/pool/select\n");
    return 0;
}
