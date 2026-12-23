// SPDX-License-Identifier: AGPL-3.0-only
// Offline bring-up units (no device): wo_a bf16 image, activation-format match for the W4 trunk, swl10 object selection.
#include "core/fp8_block_bf16.hpp"
#include "core/moe_dot8_select.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_interp.hpp"
#include "core/vm_lower_ds41.hpp"
#include "core/fp4_ue8m0.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// ---------------------------------------------------------------------------------------------- wo_a bf16 image
static void test_wo_a_bf16() {
    const uint64_t groups = 2, R = 8, dg = 64, rows = groups * R, cols = dg, br = 8, bc = 32;
    std::mt19937 rng(7);
    std::vector<uint8_t> w(rows * cols), sc((rows / br) * (cols / bc));
    for (auto& b : w) { do { b = uint8_t(rng()); } while ((b & 0x7f) == 0x7f); }  // no NaN code
    for (auto& e : sc) e = uint8_t(120 + rng() % 12);
    std::vector<uint16_t> img(rows * cols);
    std::string why;
    CHECK(fp8bf16::dequant_rows(w.data(), sc.data(), rows, cols, br, bc, 0, rows, img.data(), &why));
    bool exact = true;
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t c = 0; c < cols; ++c) {
            const float ref = quant::fp8_e4m3_to_f32(w[r * cols + c]) * quant::ue8m0_to_f32(sc[(r / br) * (cols / bc) + c / bc]);
            const float got = fp8bf16::bf16_to_f32(img[r * cols + c]);
            if (std::fabs(got - ref) > std::fabs(ref) * 0.0079f + 1e-30f) exact = false;  // bf16: 8 bits of mantissa
        }
    CHECK(exact);
    // a row slice equals the same rows of the whole image
    std::vector<uint16_t> part((rows - 3 - 5) * cols);
    CHECK(fp8bf16::dequant_rows(w.data(), sc.data(), rows, cols, br, bc, 5, rows - 3, part.data(), &why));
    CHECK(std::memcmp(part.data(), img.data() + 5 * cols, part.size() * 2) == 0);
    sc[0] = 0xFF;  // non-finite scale: refused
    CHECK(!fp8bf16::dequant_rows(w.data(), sc.data(), rows, cols, br, bc, 0, rows, img.data(), &why));

    // the dispatcher accepts the bf16 image and refuses the FP8 / Q8 sized one
    vmds41::WoAIn in;
    in.groups = uint32_t(groups); in.R = uint32_t(R); in.dg = uint32_t(dg); in.o_stride = uint32_t(groups * dg);
    in.o = 0x1000; in.o_bytes = uint64_t(in.o_stride) * 2; in.out = 0x2000; in.out_bytes = groups * R * 4;
    in.wo_a = 0x3000;
    in.wo_a_bytes = fp8bf16::grouped_image_bytes(groups, R, dg);
    vmling::Dispatch d;
    CHECK(vmds41::pack_wo_a(in, &d, &why));
    in.wo_a_bytes = groups * R * dg;  // FP8 / Q8 bytes: half the bf16 size
    CHECK(!vmds41::pack_wo_a(in, &d, &why));
}

// ---------------------------------------------------------------------------------------------- Dot8 activation match
namespace vmi = vegajet::vminterp;
static uint64_t put(vmi::Memory& m, uint64_t& next, const void* p, size_t n) {
    const uint64_t va = next;
    next += (n + 0xfff) & ~uint64_t(0xfff);
    std::memcpy(m.add_region(va, n), p, n);
    return va;
}
static uint64_t take(vmi::Memory& m, uint64_t& next, size_t n) {
    const uint64_t va = next;
    next += (n + 0xfff) & ~uint64_t(0xfff);
    m.add_region(va, n);
    return va;
}

static void test_dot8_activation_match() {
    namespace vm = vegajet::vm;
    const uint32_t rows = 16, cols = 256, nb = cols / 32, wrow = cols / 8;
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> i4(-8, 7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint32_t> w(size_t(rows) * wrow, 0);
    std::vector<int> wc(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c) {
            wc[size_t(r) * cols + c] = i4(rng);
            w[size_t(r) * wrow + c / 8] |= (uint32_t(wc[size_t(r) * cols + c]) & 0xFu) << (4 * (c % 8));
        }
    std::vector<uint16_t> wd(size_t(rows) * nb);
    for (auto& v : wd) v = 0x2c00;  // fp16 0.0625
    std::vector<float> x(cols);
    for (auto& v : x) v = nd(rng);

    vmi::Memory mem;
    uint64_t next = 0x10000;
    const uint64_t vw = put(mem, next, w.data(), w.size() * 4), vwd = put(mem, next, wd.data(), wd.size() * 2);
    const uint64_t vx = put(mem, next, x.data(), x.size() * 4);
    const uint64_t vq4 = take(mem, next, size_t(nb) * 16), vs4 = take(mem, next, size_t(nb) * 2 * 4);
    const uint64_t vq8 = take(mem, next, cols), vs8 = take(mem, next, size_t(nb) * 4);
    const uint64_t y4 = take(mem, next, rows * 4), y8 = take(mem, next, rows * 4);
    std::string why;
    vm::VjVmOpDesc q{};
    q.opcode = vm::QuantizeF32; q.rows = 1; q.cols = cols; q.ptr0 = vx; q.ptr1 = vq4; q.ptr2 = vs4; q.flags = vm::Sub4Activation;
    CHECK(vmi::run_op(mem, q, &why));
    q.ptr1 = vq8; q.ptr2 = vs8; q.flags = 0;
    CHECK(vmi::run_op(mem, q, &why));
    vm::VjVmOpDesc g{};
    g.opcode = vm::GemvQ4Dot8; g.rows = rows; g.cols = cols; g.ptr0 = vw; g.ptr1 = vwd;
    g.ptr2 = vq4; g.ptr3 = vs4; g.ptr4 = y4; g.flags = vm::Sub4Activation;  // what the lowering now sets
    CHECK(vmi::run_op(mem, g, &why));
    // reference: dequantised weights . float activations
    double max_ref = 0, max_err4 = 0;
    std::vector<double> ref(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        double a = 0;
        for (uint32_t c = 0; c < cols; ++c) a += double(wc[size_t(r) * cols + c]) * 0.0625 * double(x[c]);
        ref[r] = a;
        max_ref = std::max(max_ref, std::fabs(a));
    }
    const float* yy = mem.ptr<float>(y4, rows);
    for (uint32_t r = 0; r < rows; ++r) max_err4 = std::max(max_err4, std::fabs(double(yy[r]) - ref[r]));
    std::printf("dot8 (int4 acts) max|err|=%.4f  max|ref|=%.4f\n", max_err4, max_ref);
    CHECK(max_err4 < 0.15 * max_ref);  // 4-bit activations: ~1/14 per-element step, averaged over 256 terms
    // the mismatch the lowering used to emit: int8 codes read as packed int4 -> garbage, far outside the bound
    g.ptr2 = vq8; g.ptr3 = vs8; g.ptr4 = y8; g.flags = 0;
    if (vmi::run_op(mem, g, &why)) {
        double e8 = 0;
        const float* y2 = mem.ptr<float>(y8, rows);
        for (uint32_t r = 0; r < rows; ++r) e8 = std::max(e8, std::fabs(double(y2[r]) - ref[r]));
        std::printf("dot8 (int8 acts, mismatched) max|err|=%.4f\n", e8);
        CHECK(e8 > 2.0 * max_err4);
    }
}

static void test_assign_formats() {
    namespace vp = vegajet::vmplan;
    namespace vm = vegajet::vm;
    vp::TokenPlan p;
    vp::Launch l;
    l.kernel = vp::Kernel::Ffn;
    l.ops = {vm::QuantizeF32, vm::GemvQ4Dot8, vm::QuantizeF32, vm::GemvQ8Dp4a, vm::QuantizeF32, vm::GemvQ4Dot8, vm::GemvQ8Dp4a};
    l.roles = {"", "a.weight", "", "b.weight", "", "c.weight", "d.weight"};
    l.io = {"aq,as<x", "y1<aq,as", "bq,bs<x", "y2<bq,bs", "cq,cs<x", "y3<cq,cs", "y4<cq,cs"};
    p.launches.push_back(l);
    std::vector<std::string> conflicts;
    vp::assign_activation_formats(p, &conflicts);
    const auto& f = p.launches[0].flags;
    CHECK(f.size() == 7);
    CHECK(f[0] & vm::Sub4Activation);   // read only by Dot8
    CHECK(!(f[2] & vm::Sub4Activation)); // read only by Q8
    CHECK(!(f[4] & vm::Sub4Activation) && conflicts.size() == 1 && conflicts[0] == "cq");  // mixed: reported, not guessed
}

static void test_swl10_select() {
    CHECK(std::string(moe_dot8::object_for(0.0f)) == "vj_moe_dot8.hsaco");
    CHECK(std::string(moe_dot8::object_for(-1.0f)) == "vj_moe_dot8.hsaco");
    CHECK(std::string(moe_dot8::object_for(10.0f)) == "vj_moe_dot8_swl10.hsaco");
    CHECK(moe_dot8::limit_supported(0.0f) && moe_dot8::limit_supported(10.0f) && !moe_dot8::limit_supported(7.0f));
}

static void test_raw_selection() {
    static const char* exclude = nullptr;
    const auto env = [](const char* key) -> const char* {
        if (exclude && !std::strcmp(key, exclude)) return "1";
        return !std::strcmp(key, "VJ_DS41_RAW_650GBS") || !std::strcmp(key, "VJ_DS41_RAW_MEGA_FUSE") ? "1" : nullptr;
    };
    const auto off = vmplan::ds41_toggles_from_env([](const char*) -> const char* { return nullptr; });
    CHECK(!off.raw_650 && !off.raw_mega);
    const auto raw = vmplan::ds41_toggles_from_env(env);
    CHECK(raw.raw_650 && raw.raw_mega && raw.router_super && raw.fuse_attn_chain && raw.fuse_dual_rms_v2);
    for (const char* key : {"VJ_DS41_DSPARK", "VEGAJET_DS41_VERIFY"}) {
        exclude = key;
        const auto other = vmplan::ds41_toggles_from_env(env);
        CHECK(!other.raw_650 && !other.raw_mega);
    }
    exclude = "VJ_DS41_FAST_PREFILL";
    {
        const auto other = vmplan::ds41_toggles_from_env(env);
        CHECK(other.raw_650 && other.raw_mega && other.fast_prefill);
    }
    for (unsigned cols : {1280u, 2048u, 2816u, 3072u, 4096u, 8192u}) {
        vmds41::TrunkGemvIn t{};
        t.w = 0x10000; t.ws = 0x20000; t.x = 0x30000; t.y = 0x40000;
        t.rows = 5120; t.cols = cols; t.fuse_q = true;
        t.x_bytes = cols * 4; t.y_bytes = t.rows * 4;
        vmling::Dispatch base, candidate;
        CHECK(vmds41::pack_trunk_gemv(t, &base, nullptr));
        t.raw_650 = true;
        CHECK(vmds41::pack_trunk_gemv(t, &candidate, nullptr));
        CHECK(base.args == candidate.args && base.symbol != "vj_ds41_raw_wob");
        if (cols >= 2048 && cols <= 4096) {
            CHECK(candidate.symbol == "vj_ds41_raw_wob" && candidate.grid_x == 320 * 256 && candidate.wg_x == 256);
        } else CHECK(base.symbol == candidate.symbol);
    }
}

int main() {
    test_raw_selection();
    test_wo_a_bf16();
    test_dot8_activation_match();
    test_assign_formats();
    test_swl10_select();
    std::printf(fails ? "FAILED %d\n" : "OK\n", fails);
    return fails ? 1 : 0;
}
