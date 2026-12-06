// SPDX-License-Identifier: AGPL-3.0-only
// GemvIqPacked on the CPU interpreter, for every VJ_IQ_PACKED type (IQ2_XXS, IQ3_XXS, IQ4_NL, IQ2_S, IQ4_XS, Q2_0):
// dense and expert-indexed (routed slabs selected by ids, per-plane slab strides, shared and per-expert x) against the
// ggml-exact disk decoders (quant::DecoderRegistry::decode_row_f32) and a serial FP32 dot -- the semantics the
// vj_vm_moe_iq_<type> kernels (ops/kernels/vj_vm_moe_iq.hip) and the FFN super-kernels implement.
#include "core/quant_repacker.hpp"
#include "core/vm_interp.hpp"
#include "ops/kernels/vj_vm_desc.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace vm = vegajet::vm;
namespace vmi = vegajet::vminterp;
namespace q = vegajet::quant;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what, const std::string& detail = {}) {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) ++g_fail;
}

struct Arena {
    vmi::Memory mem;
    uint64_t next = 0x100000;
    uint64_t put(const void* p, size_t n) {
        const uint64_t va = next;
        next += (n + 4095) / 4096 * 4096 + 4096;
        std::memcpy(mem.add_region(va, std::max<size_t>(n, 1)), p, n);
        return va;
    }
    uint64_t zeros(size_t n) {
        std::vector<uint8_t> z(n, 0);
        return put(z.data(), n);
    }
};

// Disk blocks whose scales are small and finite: random bytes, then every block's leading f16 d set to 2^-8.
std::vector<uint8_t> disk_rows(uint32_t type, uint32_t rows, uint32_t cols, uint32_t seed) {
    const auto& reg = q::DecoderRegistry::instance();
    const uint64_t rb = reg.row_bytes(static_cast<q::DiskQuantType>(type), cols);
    std::vector<uint8_t> d(rb * rows);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (auto& b : d) {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        b = static_cast<uint8_t>(s >> 24);
    }
    const auto* fi = reg.find(static_cast<q::DiskQuantType>(type));
    const uint32_t bb = fi->block_bytes, be = fi->block_elems;
    for (uint64_t blk = 0; blk < uint64_t(rows) * (cols / be); ++blk) {
        d[blk * bb] = 0x00;
        d[blk * bb + 1] = 0x1C;  // f16 2^-8
    }
    return d;
}

void run_type(uint32_t type) {
    const auto& reg = q::DecoderRegistry::instance();
    const auto dt = static_cast<q::DiskQuantType>(type);
    const auto* fi = reg.find(dt);
    const std::string tn = fi ? fi->name : std::to_string(type);
    if (!fi) {
        check(false, tn + ": decoder registered");
        return;
    }
    const uint32_t rows = 6, cols = 2 * 256, experts = 5, k = 3;
    const uint64_t rb = reg.row_bytes(dt, cols);
    // the routed tensor: experts slabs of rows x cols, repacked to VJ_IQ_PACKED one slab at a time and concatenated
    // plane by plane, exactly as the engine's image_experts lays a routed image out
    std::vector<uint8_t> disk = disk_rows(type, rows * experts, cols, type * 31 + 7);
    std::vector<std::vector<uint8_t>> plane(3);
    std::vector<uint64_t> stride(3, 0);
    for (uint32_t e = 0; e < experts; ++e) {
        const auto p = q::repack_to_vj_iq(dt, disk.data() + uint64_t(e) * rows * rb, rows, cols);
        const std::vector<uint8_t>* src[3] = {&p.scale_plane, &p.sign_plane, &p.index_plane};
        for (int i = 0; i < 3; ++i) {
            stride[i] = src[i]->size();
            plane[i].insert(plane[i].end(), src[i]->begin(), src[i]->end());
        }
    }
    // reference: decoded rows (ggml-exact) . x, serial FP32
    std::vector<float> wf(size_t(rows) * experts * cols);
    for (uint32_t r = 0; r < rows * experts; ++r) reg.decode_row_f32(dt, disk.data() + r * rb, wf.data() + size_t(r) * cols, cols);
    std::vector<float> x(size_t(k) * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.01f * float(int(i * 37 % 201) - 100);
    const auto ref = [&](uint32_t e, uint32_t r, const float* xx) {
        float a = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) a = std::fma(wf[(size_t(e) * rows + r) * cols + c], xx[c], a);
        return a;
    };

    Arena A;
    const uint64_t pv[3] = {A.put(plane[0].data(), plane[0].size()), A.put(plane[1].data(), plane[1].size()),
                            A.put(plane[2].data(), plane[2].size())};
    const uint64_t xv = A.put(x.data(), x.size() * 4);
    // dense: expert 2's slab as a plain matrix
    {
        vm::IqGemvDesc g{};
        g.scale_plane = pv[0] + 2 * stride[0];
        g.sign_plane = pv[1] + 2 * stride[1];
        g.index_plane = pv[2] + 2 * stride[2];
        g.x = xv;
        g.y = A.zeros(rows * 4);
        g.rows = rows;
        g.cols = cols;
        g.type = type;
        vm::VjVmOpDesc op{};
        op.opcode = vm::GemvIqPacked;
        op.ptr0 = A.put(&g, sizeof g);
        std::string why;
        const bool ok = vmi::run_op(A.mem, op, &why);
        const float* y = A.mem.ptr<float>(g.y, rows);
        double md = 0;
        for (uint32_t r = 0; r < rows; ++r) md = std::max(md, double(std::fabs(y[r] - ref(2, r, x.data()))));
        check(ok && md == 0.0, tn + ": dense GemvIqPacked equals the ggml-decoded rows . x", why + " max |d| " + std::to_string(md));
    }
    // expert-indexed, shared x (gate / up) and per-expert x (down)
    const uint32_t ids[k] = {4, 0, 2};
    for (bool split : {false, true}) {
        vm::IqGemvDesc g{};
        g.scale_plane = pv[0];
        g.sign_plane = pv[1];
        g.index_plane = pv[2];
        g.x = xv;
        g.y = A.zeros(size_t(k) * rows * 4);
        g.rows = rows;
        g.cols = cols;
        g.type = type;
        vm::VjExpertIqGemvDesc e{};
        e.ids = A.put(ids, sizeof ids);
        e.scale_stride = stride[0];
        e.sign_stride = stride[1];
        e.index_stride = stride[2];
        e.x_stride = split ? uint64_t(cols) * 4 : 0;
        e.k = k;
        e.experts = experts;
        vm::VjVmOpDesc op{};
        op.opcode = vm::GemvIqPacked;
        op.flags = vm::ExpertIndexed;
        op.ptr0 = A.put(&g, sizeof g);
        op.ptr1 = A.put(&e, sizeof e);
        std::string why;
        const bool ok = vmi::run_op(A.mem, op, &why);
        const float* y = A.mem.ptr<float>(g.y, size_t(k) * rows);
        double md = 0;
        for (uint32_t j = 0; j < k; ++j)
            for (uint32_t r = 0; r < rows; ++r)
                md = std::max(md, double(std::fabs(y[j * rows + r] - ref(ids[j], r, x.data() + (split ? size_t(j) * cols : 0)))));
        check(ok && md == 0.0, tn + (split ? ": expert-indexed, per-expert x (down)" : ": expert-indexed, shared x (gate / up)"),
              why + " max |d| " + std::to_string(md));
        // an id past the expert count is refused, never read
        const uint32_t bad[k] = {4, 5, 2};
        std::memcpy(A.mem.ptr<uint32_t>(e.ids, k), bad, sizeof bad);
        why.clear();
        check(!vmi::run_op(A.mem, op, &why) && !why.empty(), tn + ": an expert id >= experts is refused", why);
    }
}

// IqActRound against independent transcriptions of ggml's activation quantizers: quantize_row_q8_K_ref (blocks of
// 256, iscale = -127 / signed max, nearest_int = round half to even, MIN 127, d = 1 / iscale) and the Q8_0 rule the
// VM's own activations use (blocks of 32, amax / 127).
void run_act() {
    const uint32_t rows = 3, cols = 512;
    std::vector<float> x(size_t(rows) * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.013f * float(int(i * 7919 % 2003) - 1001) * (i % 97 == 0 ? 9.0f : 1.0f);
    x[300] = 50.0f;
    x[301] = -50.0f;  // a +-|max| tie: the first index (300, positive) sets the Q8_K sign
    for (uint32_t qb : {32u, 256u}) {
        Arena A;
        vm::VjVmOpDesc op{};
        op.opcode = vm::IqActRound;
        op.ptr0 = A.put(x.data(), x.size() * 4);
        op.ptr1 = A.zeros(x.size() * 4);
        op.rows = rows;
        op.cols = cols;
        op.aux0 = qb;
        std::string why;
        const bool ok = vmi::run_op(A.mem, op, &why);
        const float* y = A.mem.ptr<float>(op.ptr1, x.size());
        size_t bad = 0;
        for (size_t b = 0; b < x.size() / qb; ++b) {
            const float* xb = x.data() + b * qb;
            float amax = 0, mx = 0;
            for (uint32_t j = 0; j < qb; ++j)
                if (std::fabs(xb[j]) > amax) amax = std::fabs(xb[j]), mx = xb[j];
            for (uint32_t j = 0; j < qb; ++j) {
                float want;
                if (qb == 32) {
                    const float d = amax / 127.0f;
                    want = amax > 0 ? float(std::max(-127, std::min(127, int(std::nearbyint(xb[j] * (127.0f / amax)))))) * d : 0.0f;
                } else {
                    const float iscale = -127.0f / mx;
                    want = mx != 0 ? float(std::min(127, int(std::nearbyint(iscale * xb[j])))) * (1.0f / iscale) : 0.0f;
                }
                bad += y[b * qb + j] != want;
            }
        }
        check(ok && bad == 0, std::string("IqActRound ") + (qb == 32 ? "Q8_0 (32)" : "Q8_K (256)") + " equals the ggml rule",
              why + " " + std::to_string(bad) + " differing values");
    }
}

}  // namespace

int main() {
    run_act();
    for (uint32_t t : {16u, 18u, 20u, 22u, 23u, 42u}) run_type(t);
    if (g_fail) {
        std::printf("test_vm_interp_iq: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_vm_interp_iq: all checks passed\n");
    return 0;
}
