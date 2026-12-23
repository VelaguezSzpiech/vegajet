// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_ds41_dispatch.hpp"
#define VJ_DS41_RMS_QUANT_CPU_EMU 1
#include "ops/kernels/vj_ds41_rms_quant.hip"
#define VJ_DS41_RMS_QUANT_FAST_CPU_EMU 1
#include "ops/kernels/vj_ds41_rms_quant_fast.hip"
#include <cstdio>
#include <cstdlib>
#include <cstring>

int ds41_micro_schedule_test();
namespace {
using namespace vegajet;
using A = vjds41spec::RmsQuantArgs;
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
struct Data {
    float x[12][40], out[12][36], sc[12][4];
    int8_t q[12][48];
};

// Pure quant modes bypass the RMS CPU emulator. Inputs are exact multiples
// of the expected scale, with a known max in lane zero.
void quant(A a) {
    auto* x = reinterpret_cast<float*>(a.x);
    auto* q = reinterpret_cast<int8_t*>(a.q);
    auto* sc = reinterpret_cast<float*>(a.sc);
    float mx = 0;
    for (unsigned i = 0; i < 32; ++i) mx = fmaxf(mx, fabsf(x[i]));
    sc[0] = mx / (a.mode == 3 ? 7.f : 127.f);
    int sum = 0;
    for (unsigned i = 0; i < 32; ++i) {
        const int c = int(nearbyintf(x[i] / sc[0]));
        sum += c;
        if (a.mode == 4) q[i] = int8_t(c);
        else if (i & 1) q[i / 2] |= int8_t((c & 15) << 4);
        else q[i / 2] = int8_t(c & 15);
    }
    if (a.mode == 3) sc[1] = sc[0] * sum;
}

void parity(uint32_t m, unsigned mode, const char* symbol, unsigned count, unsigned wg) {
    Data actual[2]{}, expected[2]{};
    float w[32];
    for (int i = 0; i < 32; ++i) w[i] = float(i + 1) / 32;
    A raw[2]{};
    auto scalar = [&](Data& d, unsigned i, unsigned t) {
        A a{};
        a.mode = i ? 2 : mode; a.cols = 32; a.eps = 1e-5f;
        a.x = uintptr_t(d.x[t]);
        if (a.mode < 3) { a.w = uintptr_t(w); a.out = uintptr_t(d.out[t]); }
        if (a.mode != 2) { a.q = uintptr_t(d.q[t]); a.sc = uintptr_t(d.sc[t]); }
        return a;
    };
    for (unsigned i = 0; i < count; ++i) {
        raw[i] = scalar(actual[i], i, 0);
        for (unsigned t = 0; t < m; ++t) {
            for (int j = 0; j < 32; ++j) {
                int c = (j + int(t + i)) % 15 - 7;
                if (!j) c = mode == 4 ? 127 : 7;
                actual[i].x[t][j] = expected[i].x[t][j] = float(c * int(t + 1));
            }
        }
    }
    const auto resolve = [&](uint64_t va, uint64_t* base, uint64_t* stride) {
        *base = va;
        for (auto& d : actual) {
            if (va == uintptr_t(d.x)) *stride = sizeof d.x[0];
            else if (va == uintptr_t(d.out)) *stride = sizeof d.out[0];
            else if (va == uintptr_t(d.q)) *stride = sizeof d.q[0];
            else if (va == uintptr_t(d.sc)) *stride = sizeof d.sc[0];
            else continue;
            return true;
        }
        return false;
    };
    vjmicro::Args args{};
    const char* kernel = nullptr;
    const auto pack = [&](unsigned grid) {
        return vmds41::pack_micro_rows(symbol, raw, count * sizeof(A), wg, grid, m, resolve, args, kernel);
    };
    REQUIRE(!pack(wg * count - 1));
    REQUIRE(pack(wg * count));
    REQUIRE(!std::strcmp(kernel, !std::strcmp(symbol, "vj_ds41_quant_aux") ? vjmicro::kAuxSymbol : vjmicro::kRmsSymbol));
    for (unsigned i = 0; i < count; ++i) for (unsigned t = 0; t < m; ++t) {
        auto a = vjmicro::at(args.rows[i], t);
        auto ref = scalar(expected[i], i, t);
        if (a.mode < 3) {
            vjrmsq::vj_ds41_rms_quant_cpu(a);
            if (wg == 512) vjrmqfast::row_cpu(ref);
            else vjrmsq::vj_ds41_rms_quant_cpu(ref);
        } else {
            quant(a);
            int sum = 0;
            for (unsigned j = 0; j < 32; ++j) {
                int c = int(expected[i].x[t][j]) / int(t + 1);
                sum += c;
                if (mode == 4) expected[i].q[t][j] = int8_t(c);
                else expected[i].q[t][j / 2] |= int8_t((c & 15) << (4 * (j % 2)));
            }
            expected[i].sc[t][0] = float(t + 1);
            if (mode == 3) expected[i].sc[t][1] = float(sum * int(t + 1));
        }
    }
    REQUIRE(!std::memcmp(actual, expected, sizeof actual));
    args.rows[0].x -= 4;
    REQUIRE(vjmicro::at(args.rows[0], 1).x != uintptr_t(actual[0].x[1]));
    raw[0].x = 0;
    REQUIRE(!pack(wg * count));
}
} // namespace

int main() {
    unsetenv("VJ_DS41_VERIFY_MICRO_BATCH");
    REQUIRE(!vegajet::vmds41::verify_micro_batch_on());
    for (unsigned m = 2; m <= 12; ++m) for (unsigned mode = 0; mode <= 4; ++mode) {
        parity(m, mode, "vj_ds41_quant_aux", 1, 256);
        if (mode <= 2) parity(m, mode, "vj_ds41_rms_quant", 1, 256);
        if (mode < 2) {
            parity(m, mode, "vj_ds41_rms_quant_pair", 2, 256);
            parity(m, mode, "vj_ds41_rms_quant_pair_fast", 2, 512);
        }
    }
    return ds41_micro_schedule_test() ? 1 : 0;
}
