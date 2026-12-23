// SPDX-License-Identifier: AGPL-3.0-only
#include "core/quant_repacker.hpp"
#include "core/subwave_upload.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_ds41_q2_moe.hpp"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "tests/test_common.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <string_view>

namespace {
using namespace vegajet;
using namespace vjverify;
struct Vec { uint32_t x,y,z,w; };
void parity(unsigned cols, unsigned M) {
    constexpr unsigned rows = 32;
    std::mt19937 gen(cols+M);
    std::vector<float> f(rows*cols);
    for (auto& x : f) x = (int(gen()%1024)-380)/32768.f;
    using F = quant::NativeFormat;
    const auto src = quant::pack_f32_to_vj_sub4(f.data(), rows, cols, F::VJ_Q3_DOT8);
    const auto ref = quant::transcode_vj_sub4_q3_to_q2(src);
    uint64_t off = src.qs.size()*4;
    std::vector<uint8_t> image(src.total_bytes()), il;
    std::memcpy(image.data(), src.qs.data(), off);
    std::memcpy(image.data()+off, src.dm.data(), src.dm.size()*4);
    std::string why;
    VJ_CHECK(quant::transcode_planar_expert_q3_to_q2(image, off, rows, cols, 64, &why));
    VJ_CHECK(subwave::planar_to_row_interleaved(F::VJ_Q2_DOT8, image, off, cols, &il, nullptr, &why));
    const unsigned B = cols/32, width = B == 24 ? 8 : 32;
    VJ_CHECK(il.size() == rows*B*10);
    bool caught = false;
    for (unsigned m = 0; m < M; ++m) {
        std::vector<int8_t> x(cols);
        for (auto& a : x) a = int(gen()%255)-127;
        for (unsigned r = 0; r < rows; ++r) {
            float a[32]{}, b[32]{};
            const auto* row = il.data()+r*B*10;
            for (unsigned k = 0; k < B; ++k) {
                int d = 0, sum = 0;
                uint8_t q[32];
                for (unsigned j = 0; j < 32; ++j) {
                    const int c = x[k*32+j];
                    q[perm_stripe(j)] = uint8_t(c); sum += c;
                    d += c*int((ref.qs[(r*B+k)*2+j/16] >> (2*(j%16))) & 3);
                }
                const auto meta = ref.dm[(r*B+k)/2];
                uint32_t words[2], mt;
                std::memcpy(words, row + 8*k, 8);
                std::memcpy(&mt, row + 8*B + (k/2)*4, 4);
                VJ_CHECK(meta == mt);
                Vec lo, hi;
                std::memcpy(&lo,q,16); std::memcpy(&hi,q+16,16);
                const auto dot = [&](unsigned w) { return vjq2moe::half_dot(words[1], hi, vjq2moe::half_dot(w,lo)); };
                VJ_CHECK(dot(words[0]) == d);
                caught |= dot(words[0]^1) != d;
                const float xs = (1 + k%7)/1024.f;
                const float scale = f16_to_f32(uint16_t(meta))*xs, z = f16_to_f32(meta>>16);
                const unsigned lane = k%width;
                a[lane] = std::fma(scale, std::fma(-z,float(sum),float(d)), a[lane]);
                b[lane] = std::fma(f16_to_f32(uint16_t(mt))*xs,
                    std::fma(-f16_to_f32(mt>>16),float(sum),float(dot(words[0]))), b[lane]);
            }
            for (unsigned j = width/2; j; j >>= 1) for (unsigned i = 0; i < j; ++i) {
                a[i] += a[i+j]; b[i] += b[i+j];
            }
            VJ_CHECK(!std::memcmp(a,b,sizeof a));
        }
    }
    VJ_CHECK(caught);
}
}
int main() {
    for (unsigned m : {1u,4u,6u}) for (unsigned k : {5120u,768u}) parity(k,m);
    setenv("VJ_DS41_Q2_MOE_LAYERS", "3,1-2,3", 1);
    setenv("VJ_DS41_Q2_DOWN", "1", 1);
    const auto t = vmplan::ds41_toggles_from_env();
    VJ_CHECK(t.k7_moe && t.q2_down && t.q2_moe_layers == std::vector<int>({1,2,3}));
    VJ_CHECK(vmds41::verify_gu_compact_on() && vmds41::verify_down_split_on());
    VJ_CHECK(std::string_view(vmds41::verify_gu_objects()[0]) == "vj_ds41_verify_gu_m4_compact.hsaco");
    setenv("VJ_DS41_Q2_DOWN", "0", 1);
    VJ_CHECK(!vmds41::q2_down_on() && vmds41::verify_gu_compact_on());
    unsetenv("VJ_DS41_Q2_MOE_LAYERS");
    VJ_CHECK(!vmds41::q2_moe_on());
}
