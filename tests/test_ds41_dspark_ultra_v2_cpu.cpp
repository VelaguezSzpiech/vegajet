// SPDX-License-Identifier: AGPL-3.0-only
// Run the actual device bodies with the repository's wave64 CPU shim. Only the
// TP mailbox is omitted: test_ds41_dspark_ultra_v2_bind checks all three ranks.
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"
#include "ops/kernels/vj_dspark_woa.hip"
#include "ops/kernels/vj_dspark_ultra_v2.hip"
#include "core/ds41_dspark_markov.hpp"
#include "core/vm_dspark_straight.hpp"
#include <cstdio>
#include <random>

namespace v2 = vjdsparkv2;
namespace ds = vjdsparkstraight;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"line %d: %s\n",__LINE__,#x); return 1; } } while (0)

static float reduce(float* v, unsigned n) {
    for (unsigned s = n/2; s; s /= 2)
        for (unsigned i = 0; i < s; ++i) v[i] += v[i+s];
    return v[0];
}
int main() {
    std::mt19937 rng(43);
    auto sample = [&] { return float(int(rng()%10001)-5000)/3701; };
    // Exercise both M specializations, a partial output group, and a K tail
    // beyond both the 64-block WoA stride and the 96-block dense LDS tile.
    constexpr unsigned m = 5, n = 5, nb = 97, k = nb*32;
    std::vector<uint4> codes(n*nb);
    std::vector<uint16_t> scales(n*nb);
    for (auto& u : codes) u = {unsigned(rng()),unsigned(rng()),unsigned(rng()),unsigned(rng())};
    for (auto& s : scales) s = uint16_t(0x2300+rng()%1024);
    std::vector<uint8_t> image(n*nb*18), pack(m*nb*40);
    std::memcpy(image.data(),codes.data(),n*nb*16);
    std::memcpy(image.data()+n*nb*16,scales.data(),n*nb*2);
    std::vector<float> raw(m*k), base(m*n), out(m*n);
    for (auto& x : raw) x = sample();
    VjDsparkWoa a{};
    a.weights = uintptr_t(image.data()); a.queries = m; a.rows = n; a.dg = k;
    auto p = a, b = a;
    for (unsigned t = 0; t < m; ++t) {
        a.x[t] = p.x[t] = uintptr_t(&raw[t*k]); a.y[t] = uintptr_t(&base[t*n]);
        p.y[t] = b.x[t] = uintptr_t(&pack[t*nb*40]); b.y[t] = uintptr_t(&out[t*n]);
    }
    vj_emu_launch(dim3(2),dim3(256),true,[&]{ vjdelta::vj_dspark_woa_w4(a); });
    vj_emu_launch(dim3(m*((nb+7)/8)),dim3(256),true,[&]{ v2::vj_dspark_woa_prep_v2(p); });
    vj_emu_launch(dim3(2),dim3(256),true,[&]{ v2::vj_dspark_woa_w4_v2(b); });
    CHECK(!std::memcmp(base.data(),out.data(),m*n*4));

    ds::DenseArgs tile{};
    tile.w = uintptr_t(codes.data()); tile.ws = uintptr_t(scales.data());
    tile.rows = n; tile.cols = k; tile.m = m; tile.format = ds::W4A4;
    for (unsigned t = 0; t < m; ++t)
        tile.row[t] = {uintptr_t(&codes[t*nb]),uintptr_t(&raw[t*nb*2]),uintptr_t(&out[t*n])};
    const auto nib = [&](unsigned r, unsigned i) {
        unsigned u = image[(r*k+i)/2] >> ((i%2)*4) & 15;
        return u < 8 ? int(u) : int(u)-16;
    };
    for (unsigned t = 0; t < m; ++t) for (unsigned r = 0; r < n; ++r) {
        float lanes[32]{};
        for (unsigned j = 0; j < nb; ++j) {
            int dot = 0;
            for (unsigned i = 32*j; i < 32*j+32; ++i) dot += nib(r,i)*nib(t,i);
            lanes[j%32] = std::fma(float(dot), vjdelta::w4_f16_to_f32(scales[r*nb+j])*raw[(t*nb+j)*2], lanes[j%32]);
        }
        base[t*n+r] = reduce(lanes,32);
    }
    for (unsigned count : {3u,5u}) {
        std::fill(out.begin(),out.end(),-INFINITY);
        tile.m = count;
        vj_emu_launch(dim3(1),dim3(256),true,[&]{ v2::vj_dspark_tile_w4a4_v2(tile); });
        CHECK(!std::memcmp(base.data(),out.data(),count*n*4));
        if (count < m) CHECK(out[count*n] == -INFINITY);
    }

    constexpr unsigned rows = 517, cols = 256;
    std::vector<float> mat(rows*cols), x(cols), y(rows), logits(rows);
    std::vector<unsigned> map(rows), partial(2*v2::kParts);
    for (unsigned i = 0; i < rows; ++i) map[i] = 3*(rows-i);
    unsigned anchor = 5103;
    for (unsigned stage = 0; stage < 3; ++stage) {
        for (auto& z : mat) z = float(int(rng()%16)-8)*(stage ? 1025.f/32768.f : 0.125f);
        mat[4] = -0.f;
        if (stage == 2) mat.back() = 0.1234567f; // not on the decoded Q4 lattice
        std::vector<uint8_t> blob(mat.size()*4);
        std::memcpy(blob.data(), mat.data(), blob.size());
        const auto fmt = v2::pack_markov(blob);
        CHECK(fmt == (stage == 0 ? unsigned(ds::BF16) : stage == 1 ? v2::kQ8Exact : unsigned(ds::Wave64)));
        if (stage == 2) CHECK(!std::memcmp(blob.data(),mat.data(),blob.size()));
        for (unsigned i = 0; i < cols; ++i) x[i] = sample() + float((anchor>>(i%12))&3);
        // Bind a real descriptor to the packed image. Reject even a one-byte
        // underrun, and never let compact weights reach a non-V2 consumer.
        namespace vm = vegajet::vm;
        vm::VjVmOpDesc op{};
        op.opcode = vm::GemvF32; op.rows = rows; op.cols = cols;
        op.ptr0 = uintptr_t(blob.data()); op.ptr1 = uintptr_t(x.data()); op.ptr2 = uintptr_t(y.data());
        ds::F32Args f{};
        auto bind = [&](bool enabled, size_t bytes) {
            return vegajet::vmengine::dsparkbind::pack(ds::F32, 1, [&](size_t) { return op; },
                [&](size_t, uint64_t codes, uint64_t scales) { return codes <= bytes && !scales ? op.ptr0 : 0; },
                [](uint64_t) -> const vm::VjExpertGemvDesc* { return nullptr; },
                [](size_t,size_t) { return cols*4; }, [](size_t,size_t) { return rows*4; },
                [&](const char* name, const auto& args, unsigned groups) {
                    if (std::strcmp(name,"vj_dspark_markov_v2") || sizeof args != sizeof f || groups != (rows+3)/4)
                        return false;
                    std::memcpy(&f,&args,sizeof f);
                    return true;
                }, [](const char*) { return false; }, true, false, 60, 5120, 0, true, enabled, fmt);
        };
        CHECK(!bind(false, blob.size()) && !bind(true, blob.size()-1));
        CHECK(bind(true, blob.size()) && f.format == fmt);
        vj_emu_launch(dim3(f.gemv_groups),dim3(256),true,[&]{ v2::vj_dspark_markov_v2(f); });
        float best = -INFINITY;
        unsigned expected = ~0u;
        for (unsigned r = 0; r < rows; ++r) {
            float lanes[64]{};
            for (unsigned j = 0; j < cols; ++j) {
                auto& z = lanes[j/2%64];
                z = std::fma(mat[r*cols+j],x[j],z);
            }
            const float ref = reduce(lanes,64);
            CHECK(!std::memcmp(&ref,&y[r],4));
            logits[r] = out[stage*n+r%n]*0.001f;
            if (stage == 1 && (r == 0 || r == rows-1)) logits[r] = INFINITY;
            const unsigned id = stage ? map[r] : 42+r;
            const float score = logits[r]+ref;
            if (score > best || (score == best && id < expected)) { best = score; expected = id; }
        }
        vjds41spec::HeadArgs h{};
        h.x = uintptr_t(logits.data()); h.w = uintptr_t(y.data()); h.rows = rows; h.row0 = 42;
        h.part = uintptr_t(partial.data()); h.ws = stage ? uintptr_t(map.data()) : 0;
        h.out_next = uintptr_t(&anchor); h.tp_n = 1;
        vj_emu_launch(dim3(v2::kParts),dim3(256),true,[&]{ v2::vj_dspark_argpart_v2(h); });
        vj_emu_launch(dim3(1),dim3(256),true,[&]{ v2::vj_dspark_argmax_v2(h); });
        CHECK(anchor == expected);
        std::printf("stage %u: exact token %u\n",stage,anchor);
        partial[v2::kParts] = 0; partial[0] = 0x7f800000u;
        unsigned corrupt = ~0u; h.out_next = uintptr_t(&corrupt);
        vj_emu_launch(dim3(1),dim3(256),true,[&]{ v2::vj_dspark_argmax_v2(h); });
        CHECK(corrupt == 0 && corrupt != expected);
    }
}
