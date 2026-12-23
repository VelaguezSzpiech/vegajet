// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity + strict code-object gate test for VJ_DS41_VERIFY_REG_TILE=1:
// ops/kernels/vj_ds41_verify_fast_dense_tile.hip (vj_verify_fast_dense_tile_m4 / _m6).
//
// For M = 2..6 and the real DS41 heavy dense trunk geometries (wq_b / wo_b W4A4, wq_a / wkv Q8, W4A8 QKV_W4,
// shared-expert W4A4) it checks:
//   * the M-token 2D register-tiled weight-once kernel is bit-exact against M independent M=1 calls of the same
//     kernel (per-token outputs are independent, weights streamed once);
//   * relL2 <= 1e-6 against M independent M=1 vj_ds41_trunk_gemv_b_cpu calls (production packers for weights and
//     the same Q8 / packed-int4 activation producer contracts);
//   * VJ_DS41_FUSE_WO_Q=1 fused raw-fp32 prologue parity against the pre-quantised path;
//   * the M<=4 object has LDS <= 12288 B (12 KiB cliff guard) and M=5..6 <= 15667 B, <= 48 VGPR, 0 spills,
//     lds_dword == 0, s_bfe_i64 == 0, and the ELF hidden_block_count_x offset equals align_up(host kernarg_bytes, 8)
//     (when the built .hsaco files are present).
#include "core/quant_repacker.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/hsaco_isa_scan.hpp"

#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#define VJ_VERIFY_DENSE_CPU_EMU 1
#include "ops/kernels/vj_ds41_trunk_gemv_b.hip"
#include "ops/kernels/vj_ds41_verify_fast_dense_tile.hip"
namespace vjdensetile = vjfastdense;

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace qt = vegajet::quant;
using vjdensetile::VerifyDenseTileArgs;
using vjdensetile::kW4A4;
using vjdensetile::kQ8;
using vjdensetile::kW4A8;
using vjds41trunk_b::TrunkGemvBArgs;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

int32_t rne(float v) { return static_cast<int32_t>(std::nearbyint(v)); }

struct ActImage {
    std::vector<uint8_t> x;
    std::vector<uint8_t> xs;
};

ActImage quant_act(const std::vector<float>& x, uint32_t cols, uint32_t format) {
    ActImage out;
    const uint32_t nb = cols / 32u;
    if (format == kW4A4) {
        out.x.assign(cols / 2u, 0);
        out.xs.resize(static_cast<size_t>(nb) * 8u);
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(x[b * 32u + j]));
            const float d = amax * (1.0f / 7.0f);
            const float id = amax > 0.0f ? 7.0f / amax : 0.0f;
            int32_t sum = 0;
            for (uint32_t j = 0; j < 32u; ++j) {
                int32_t c = amax > 0.0f ? rne(x[b * 32u + j] * id) : 0;
                c = std::max(-8, std::min(7, c));
                sum += c;
                const uint8_t nib = static_cast<uint8_t>(c) & 0xFu;
                uint8_t& dst = out.x[b * 16u + (j >> 1)];
                if ((j & 1u) == 0u) dst = nib;
                else dst = static_cast<uint8_t>(dst | (nib << 4));
            }
            const float s0 = d, s1 = d * static_cast<float>(sum);
            std::memcpy(out.xs.data() + static_cast<size_t>(b) * 8u, &s0, 4);
            std::memcpy(out.xs.data() + static_cast<size_t>(b) * 8u + 4u, &s1, 4);
        }
    } else {
        out.x.assign(cols, 0);
        out.xs.resize(static_cast<size_t>(nb) * 4u);
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(x[b * 32u + j]));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) {
                int32_t c = amax > 0.0f ? rne(x[b * 32u + j] * id) : 0;
                c = std::max(-127, std::min(127, c));
                out.x[b * 32u + j] = static_cast<uint8_t>(static_cast<int8_t>(c));
            }
            std::memcpy(out.xs.data() + static_cast<size_t>(b) * 4u, &d, 4);
        }
    }
    return out;
}

struct Case {
    const char* role;
    uint32_t rows;
    uint32_t cols;
    uint32_t format;
};

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

// Replay the four lane addresses and integer reduction independently of the
// serial dot in vj_verify_dense_tile_cpu. A dropped partial must be detectable.
bool quad_matches(const VerifyDenseTileArgs& a, bool corrupt = false) {
    using namespace vjdensetile;
    const auto w = dt_make_srd(a.w), ws = dt_make_srd(a.ws);
    const uint32_t nb = a.cols / 32u;
    for (uint32_t m = 0; m < a.M; ++m) {
        const auto* expected = reinterpret_cast<const float*>(a.y + m * a.y_tok_bytes);
        for (uint32_t r = 0; r < a.rows; ++r) {
            float acc = 0;
            for (uint32_t b = 0; b < nb; ++b) {
                const auto x = dt_act_block(a, m, b);
                uint32_t words[8];
                std::memcpy(words, &x.xlo, 16);
                std::memcpy(words + 4, &x.xhi, 16);
                int32_t d = 0;
                for (uint32_t p = 0; p < (corrupt ? 3u : 4u); ++p) {
                    const uint32_t i = p * (a.format == kW4A4 ? 1u : 2u);
                    const uint32_t off = ((r * nb + b) * 4u + p) * (a.format == kQ8 ? 8u : 4u);
                    d += dt_partial(a.format, dt_ld32_cached(w, off),
                                    a.format == kQ8 ? dt_ld32_cached(w, off + 4u) : 0u, words[i], words[i + 1u]);
                }
                const float scale = dt_f16(dt_ld16_stream(ws, (r * nb + b) * 2u)) * x.scale;
                acc = fmaf(float(d - x.sum8), scale, acc);
            }
            if (std::memcmp(&acc, expected + r, sizeof acc)) return false;
        }
    }
    return true;
}

void run_case(const Case& cs, uint32_t M, uint32_t seed) {
    const uint32_t rows = cs.rows, cols = cs.cols, nb = cols / 32u;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W(static_cast<size_t>(rows) * cols);
    for (float& v : W) v = nd(rng);

    std::vector<uint32_t> w4_words;
    std::vector<int8_t> w8_qs;
    std::vector<uint16_t> wds;
    if (cs.format == kQ8) {
        const qt::PackedVjQ8 p = qt::pack_f32_to_vj_q8(W.data(), rows, cols);
        w8_qs = p.qs;
        wds = p.ds;
    } else {
        const qt::PackedVjQ4Dot8 p = qt::pack_f32_to_vj_q4_dot8(W.data(), rows, cols);
        w4_words = p.qs;
        wds = p.ds;
    }

    const uint32_t x_stride = (cs.format == kW4A4) ? cols / 2u : cols;
    const uint32_t xs_stride = (cs.format == kW4A4) ? nb * 8u : nb * 4u;
    const uint32_t y_stride = rows * 4u;
    std::vector<std::vector<float>> xf(M, std::vector<float>(cols));
    std::vector<uint8_t> x_all(static_cast<size_t>(M) * x_stride, 0);
    std::vector<uint8_t> xs_all(static_cast<size_t>(M) * xs_stride, 0);
    std::vector<uint8_t> xf_all(static_cast<size_t>(M) * cols * 4u, 0);
    for (uint32_t m = 0; m < M; ++m) {
        for (float& v : xf[m]) v = nd(rng) * 0.5f;
        const ActImage ai = quant_act(xf[m], cols, cs.format);
        CHECK(ai.x.size() == x_stride && ai.xs.size() == xs_stride);
        std::memcpy(x_all.data() + static_cast<size_t>(m) * x_stride, ai.x.data(), x_stride);
        std::memcpy(xs_all.data() + static_cast<size_t>(m) * xs_stride, ai.xs.data(), xs_stride);
        std::memcpy(xf_all.data() + static_cast<size_t>(m) * cols * 4u, xf[m].data(), cols * 4u);
    }

    std::vector<float> y_m(static_cast<size_t>(M) * rows, -999.0f);
    VerifyDenseTileArgs da{};
    da.w = cs.format == kQ8 ? reinterpret_cast<uint64_t>(w8_qs.data())
                            : reinterpret_cast<uint64_t>(w4_words.data());
    da.ws = reinterpret_cast<uint64_t>(wds.data());
    da.x = reinterpret_cast<uint64_t>(x_all.data());
    da.xs = reinterpret_cast<uint64_t>(xs_all.data());
    da.y = reinterpret_cast<uint64_t>(y_m.data());
    da.rows = rows; da.cols = cols; da.format = cs.format; da.flags = 0u; da.M = M;
    da.x_tok_bytes = x_stride; da.xs_tok_bytes = xs_stride; da.y_tok_bytes = y_stride;
    vjdensetile::vj_verify_dense_tile_cpu(da, vjdensetile::dense_tile_grid(rows));

    CHECK(quad_matches(da));
    CHECK(!quad_matches(da, true));
    // (1) Bit-exact parity against M independent M=1 calls of the same dense tile kernel.
    std::vector<float> y_dense_m1(static_cast<size_t>(M) * rows, -777.0f);
    for (uint32_t m = 0; m < M; ++m) {
        VerifyDenseTileArgs d1 = da;
        d1.M = 1u;
        d1.x = da.x + static_cast<uint64_t>(m) * x_stride;
        d1.xs = da.xs + static_cast<uint64_t>(m) * xs_stride;
        d1.y = reinterpret_cast<uint64_t>(y_dense_m1.data() + static_cast<size_t>(m) * rows);
        vjdensetile::vj_verify_dense_tile_cpu(d1, vjdensetile::dense_tile_grid(rows));
    }
    CHECK(std::memcmp(y_m.data(), y_dense_m1.data(), y_m.size() * sizeof(float)) == 0);

    // (2) relL2 <= 1e-6 against M independent M=1 production vj_ds41_trunk_gemv_b_cpu calls.
    std::vector<float> y_ref(static_cast<size_t>(M) * rows, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        TrunkGemvBArgs a{};
        a.w = da.w; a.ws = da.ws;
        a.x = da.x + static_cast<uint64_t>(m) * x_stride;
        a.xs = da.xs + static_cast<uint64_t>(m) * xs_stride;
        a.y = reinterpret_cast<uint64_t>(y_ref.data() + static_cast<size_t>(m) * rows);
        a.rows = rows; a.cols = cols; a.format = cs.format; a.flags = 0u;
        vjds41trunk_b::vj_ds41_trunk_gemv_b_cpu(a, vjds41trunk_b::vj_ds41_trunk_gemv_b_grid(rows));
    }
    const double rel_ref = rel_l2(y_m, y_ref);
    CHECK(rel_ref <= 1e-6);
    if (rel_ref > 1e-6) std::printf("  %s M=%u fmt=%u relL2 vs M=1 trunk_gemv_b = %.3g\n", cs.role, M, cs.format, rel_ref);

    // (3) VJ_DS41_FUSE_WO_Q=1 fused raw-fp32 prologue parity against the pre-quantised path.
    if (cs.format == kW4A4 || cs.format == kQ8 || cs.format == kW4A8) {
        std::vector<float> y_fuse(static_cast<size_t>(M) * rows, -888.0f);
        VerifyDenseTileArgs df = da;
        df.x = reinterpret_cast<uint64_t>(xf_all.data());
        df.xs = 0ull;
        df.flags = vjdensetile::kFlagFuseQ;
        df.x_tok_bytes = cols * 4u;
        df.xs_tok_bytes = 0u;
        df.y = reinterpret_cast<uint64_t>(y_fuse.data());
        vjdensetile::vj_verify_dense_tile_cpu(df, vjdensetile::dense_tile_grid(rows));
        CHECK(quad_matches(df));
        const double rel_f = rel_l2(y_fuse, y_m);
        CHECK(rel_f <= 1e-6);
        if (rel_f > 1e-6) std::printf("  %s M=%u fmt=%u fused relL2 = %.3g\n", cs.role, M, cs.format, rel_f);
    }

    std::printf("reg-tile %-11s %3ux%-4u fmt=%u M=%u  bit-exact M=1 dense / relL2 %.3g vs trunk_gemv_b: PASS\n",
                cs.role, rows, cols, cs.format, M, rel_ref);
}

std::string find_hsaco(const char* name) {
    for (const char* env : {"VJ_DS41_VERIFY_HSACO_DIR", "VJ_HSACO_DIR", "VEGAJET_HSACO_DIR"}) {
        if (const char* d = std::getenv(env); d && *d) {
            const std::string cand = std::string(d) + "/" + name;
            if (std::FILE* f = std::fopen(cand.c_str(), "rb")) { std::fclose(f); return cand; }
        }
    }
    for (const char* d : {"hsaco", "build-gpu/hsaco", "../build-gpu/hsaco", "build/hsaco", "build/cpu-release/hsaco"}) {
        const std::string cand = std::string(d) + "/" + name;
        if (std::FILE* f = std::fopen(cand.c_str(), "rb")) { std::fclose(f); return cand; }
    }
    return {};
}

std::string find_llvm_tool(const char* tool) {
    // These paths feed popen below; accept only shell-safe absolute prefixes.
    const char* env = std::getenv("VEGAJET_ROCM_PATH");
    constexpr auto safe = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./+-";
    const std::string root = env && *env == '/' && !env[std::strspn(env, safe)] ? env : "/opt/therock-7.12";
    const std::string names[] = {
        root + "/lib/llvm/bin/" + tool,
        root + "/llvm/bin/" + tool,
        std::string("/opt/rocm/lib/llvm/bin/") + tool,
        std::string("/opt/rocm/llvm/bin/") + tool,
    };
    for (const auto& p : names) {
        if (std::FILE* f = std::fopen(p.c_str(), "rb")) { std::fclose(f); return p; }
    }
    return {};
}

void check_gates() {
    CHECK(vjdensetile::dense_tile_lds_bytes(4u) == 5120u && vjdensetile::dense_tile_lds_bytes(4u) <= 12288u);
    CHECK(vjdensetile::dense_tile_lds_bytes(6u) == 7680u && vjdensetile::dense_tile_lds_bytes(6u) <= 15667u &&
          vjdensetile::dense_tile_lds_bytes(6u) < 16128u);
    CHECK(sizeof(VerifyDenseTileArgs) == 96u && offsetof(VerifyDenseTileArgs, format) == 48u &&
          offsetof(VerifyDenseTileArgs, M) == 56u && offsetof(VerifyDenseTileArgs, y_tok_bytes) == 68u);
    CHECK(vjdensetile::kRowsPerWave == 16u && vjdensetile::kThreads == 256u);
    CHECK(vjdensetile::dense_tile_grid(65) == 2u);
    for (uint32_t M : {4u, 6u}) {
        const char* name = M == 4u ? "vj_ds41_verify_fast_dense_tile_m4.hsaco" : "vj_ds41_verify_fast_dense_tile_m6.hsaco";
        const std::string path = find_hsaco(name);
        if (path.empty()) {
            std::printf("hsaco metadata audit      %s absent (CPU-only build): skipped\n", name);
            continue;
        }
        vegajet::bundle::Gfx906Budget bud;
        bud.max_vgpr = 48;
        bud.max_lds_bytes = M == 4u ? 12288u : 15667u;
        bud.max_private_bytes = 0;
        bud.wavefront_size = 64;
        const auto rep = vegajet::bundle::inspect_code_object_file(path, bud);
        CHECK(rep.ok && rep.error.empty() && rep.kernels.size() == 1u);
        const std::string want = M == 4u ? "vj_verify_fast_dense_tile_m4" : "vj_verify_fast_dense_tile_m6";
        if (rep.kernels.size() == 1u) {
            const auto& k = rep.kernels[0];
            CHECK(k.name == want);
            CHECK(k.vgpr_count <= 48u);
            CHECK(k.group_segment_fixed_size <= bud.max_lds_bytes);
            CHECK(k.group_segment_fixed_size == vjdensetile::dense_tile_lds_bytes(M));
            CHECK(k.private_segment_fixed_size == 0u);
            CHECK(k.wavefront_size == 64u);
            // Host launches the kernel with sizeof(VerifyDenseTileArgs) explicit bytes; the AQL implicit block
            // (hidden_block_count_x) must start exactly at align_up(kernarg_bytes, 8).
            const uint32_t host_kernarg_bytes = static_cast<uint32_t>(sizeof(VerifyDenseTileArgs));
            const uint32_t want_hidden = (host_kernarg_bytes + 7u) & ~7u;
            CHECK(host_kernarg_bytes == 96u && k.has_args);
            bool saw_explicit = false, saw_hidden = false;
            for (const auto& a : k.args) {
                if (a.cls == vegajet::bundle::ArgClass::Explicit) {
                    if (a.has_offset && a.has_size) CHECK(a.offset + a.size <= host_kernarg_bytes);
                    if (a.has_offset && a.has_size && a.offset == 0u && a.size == host_kernarg_bytes) saw_explicit = true;
                }
                if (a.value_kind == "hidden_block_count_x") {
                    CHECK(a.has_offset && a.offset == want_hidden);
                    saw_hidden = a.has_offset && a.offset == want_hidden;
                }
            }
            CHECK(saw_explicit && saw_hidden);
        }
        const auto isa = vegajet::isa::scan_code_object_file(path);
        CHECK(isa.ok && isa.errors.empty() && isa.findings.empty());
        CHECK(isa.mubuf_lds_dword == 0u);
        const std::string od = find_llvm_tool("llvm-objdump");
        if (!od.empty()) {
            const std::string cmd = od + " -d --mcpu=gfx906 '" + path + "' 2>/dev/null";
            std::FILE* pp = popen(cmd.c_str(), "r");
            CHECK(pp != nullptr);
            char line[1024];
            uint64_t bfe = 0;
            while (pp && std::fgets(line, sizeof line, pp)) {
                const char* cut = std::strstr(line, "//");
                const size_t n = cut ? static_cast<size_t>(cut - line) : std::strlen(line);
                const std::string code(line, n);
                size_t pos = 0;
                while ((pos = code.find("s_bfe_i64", pos)) != std::string::npos) { ++bfe; pos += 9; }
            }
            if (pp) pclose(pp);
            CHECK(bfe == 0u);
        }
        const std::string re = find_llvm_tool("llvm-readelf");
        if (!re.empty()) {
            const std::string cmd = re + " --notes '" + path + "' 2>/dev/null";
            std::FILE* pp = popen(cmd.c_str(), "r");
            CHECK(pp != nullptr);
            char line[1024];
            while (pp && std::fgets(line, sizeof line, pp)) {
                const std::string l(line);
                for (const char* key : {"private_segment_fixed_size:", "sgpr_spill_count:", "vgpr_spill_count:"}) {
                    const size_t at = l.find(key);
                    if (at == std::string::npos) continue;
                    const long long v = std::atoll(l.c_str() + at + std::strlen(key));
                    CHECK(v == 0);
                }
            }
            if (pp) pclose(pp);
        }
        std::printf("hsaco metadata audit      %s LDS=%u (<=%u) VGPR<=48 0-spill lds_dword=0 s_bfe_i64=0: PASS\n",
                    name, vjdensetile::dense_tile_lds_bytes(M), bud.max_lds_bytes);
    }
}

}  // namespace

int main() {
    check_gates();
    const Case cases[] = {
        {"tail", 67u, 1056u, kW4A8},
        {"wq_b", 64u, 2560u, kW4A4},
        {"wo_b", 64u, 4096u, kW4A8},
        {"wq_a", 64u, 5120u, kQ8},
        {"wkv", 48u, 5120u, kQ8},
        {"shexp", 48u, 5120u, kW4A4},
    };
    uint32_t seed = 0xD5E11u;
    for (uint32_t M = 2u; M <= 6u; ++M)
        for (const Case& cs : cases)
            run_case(cs, M, seed += 97u);
    if (fails) {
        std::printf("test_ds41_verify_reg_tile_cpu: %d FAIL\n", fails);
        return 1;
    }
    std::printf("DS41 verify 2D register-tiled dense-tile CPU parity + HSACO gates PASS\n");
    return 0;
}
