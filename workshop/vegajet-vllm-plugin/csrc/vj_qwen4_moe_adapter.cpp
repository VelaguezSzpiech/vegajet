// SPDX-License-Identifier: AGPL-3.0-only
// Direct HIP module adapter (hipModuleLoadData / hipModuleGetFunction / hipModuleLaunchKernel)
// + exact CPU reference oracle for Qwen4-35B-A3B K-quant routed MoE.
// Strictly lazy-loads libamdhip64.so only when a GPU call is invoked (CPU-safe on HOLD).
#include "vj_qwen4_moe_abi.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Minimal HIP driver API declarations (no compile-time link against libamdhip64)
using hipError_t = int;
using hipModule_t = void*;
using hipFunction_t = void*;
using hipStream_t = void*;

constexpr hipError_t kHipSuccess = 0;
static void* const kHipLaunchParamBufferPointer = reinterpret_cast<void*>(1);
static void* const kHipLaunchParamBufferSize    = reinterpret_cast<void*>(2);
static void* const kHipLaunchParamEnd           = reinterpret_cast<void*>(3);

struct HipApi {
    void* handle = nullptr;
    hipError_t (*hipGetDevice)(int*) = nullptr;
    hipError_t (*hipModuleLoadData)(hipModule_t*, const void*) = nullptr;
    hipError_t (*hipModuleUnload)(hipModule_t) = nullptr;
    hipError_t (*hipModuleGetFunction)(hipFunction_t*, hipModule_t, const char*) = nullptr;
    hipError_t (*hipModuleLaunchKernel)(
        hipFunction_t, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, hipStream_t, void**, void**) = nullptr;
    const char* (*hipGetErrorString)(hipError_t) = nullptr;

    bool init(std::string& err) {
        if (handle) return true;
        const char* candidates[] = {"libamdhip64.so.7", "libamdhip64.so", "libamdhip64.so.6"};
        for (const char* name : candidates) {
            handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (handle) break;
        }
        if (!handle) {
            err = std::string("dlopen libamdhip64 failed: ") + (dlerror() ? dlerror() : "unknown");
            return false;
        }
        auto sym = [&](auto& fn, const char* s) -> bool {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(handle, s));
            if (!fn) {
                err = std::string("missing HIP symbol: ") + s;
                return false;
            }
            return true;
        };
        return sym(hipGetDevice, "hipGetDevice")
            && sym(hipModuleLoadData, "hipModuleLoadData")
            && sym(hipModuleUnload, "hipModuleUnload")
            && sym(hipModuleGetFunction, "hipModuleGetFunction")
            && sym(hipModuleLaunchKernel, "hipModuleLaunchKernel")
            && sym(hipGetErrorString, "hipGetErrorString");
    }
};

struct DeviceModule {
    hipModule_t mod = nullptr;
    hipFunction_t fn_quant = nullptr;
    hipFunction_t fn_q4k = nullptr;
    hipFunction_t fn_q5k = nullptr;
    hipFunction_t fn_q6k = nullptr;
    hipFunction_t fn_silu_quant = nullptr;
    hipFunction_t fn_wsum = nullptr;
};

std::mutex g_mu;
HipApi g_hip;
std::unordered_map<int, DeviceModule> g_mods;
thread_local std::string g_last_err;

void set_err(const std::string& s) { g_last_err = s; }

template <typename KA>
hipError_t launch_ka(hipFunction_t fn, unsigned gx, unsigned gy, unsigned bx, hipStream_t stream, KA ka) {
    size_t sz = sizeof(KA);
    void* extra[] = {
        kHipLaunchParamBufferPointer, &ka,
        kHipLaunchParamBufferSize, &sz,
        kHipLaunchParamEnd
    };
    return g_hip.hipModuleLaunchKernel(fn, gx, gy, 1, bx, 1, 1, 0, stream, nullptr, extra);
}

// ---- Exact IEEE-754 half <-> float helpers for CPU oracle ----
float fp16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

uint16_t f32_to_fp16(float v) {
    uint32_t f;
    std::memcpy(&f, &v, 4);
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = int32_t((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t half = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) half += 1u;
        return static_cast<uint16_t>(sign | half);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t half = (uint32_t(exp) << 10) | (mant >> 13);
    half += round_bit;
    return static_cast<uint16_t>(sign | half);
}

inline void scale_min_k4_cpu(uint32_t j, const uint8_t* q, uint32_t& sc, uint32_t& m) {
    if (j < 4u) {
        sc = q[j] & 63u;
        m = q[j + 4u] & 63u;
    } else {
        sc = (q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6) << 4);
        m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline float half_at_cpu(const uint8_t* p) {
    return fp16_to_f32(uint16_t(p[0] | (uint16_t(p[1]) << 8)));
}

void quant_q8_cpu(const float* x, uint32_t rows, uint32_t K, int8_t* q, float* d) {
    const uint32_t nb = K / 32u;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float* xb = x + uint64_t(r) * K + b * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
            const float dd = amax / 127.0f;
            const float id = dd != 0.0f ? 1.0f / dd : 0.0f;
            int8_t* qb = q + uint64_t(r) * K + b * 32u;
            for (uint32_t i = 0; i < 32u; ++i) {
                float s = std::round(xb[i] * id);
                if (s > 127.0f) s = 127.0f;
                if (s < -127.0f) s = -127.0f;
                qb[i] = static_cast<int8_t>(s);
            }
            d[uint64_t(r) * nb + b] = fp16_to_f32(f32_to_fp16(dd));
        }
    }
}

float kq_sub_cpu(uint32_t type_id, const uint8_t* row, uint32_t sb, const int8_t* xq32, float xs) {
    const uint32_t sbk = sb >> 3;
    const uint32_t sub = sb & 7u;
    if (type_id == VJ_GGML_Q6_K) {
        const uint8_t* b = row + uint64_t(sbk) * 210u;
        const uint32_t h = sub >> 2, kk = sub & 3u;
        const uint8_t* ql = b + 64u * h + (kk & 1u) * 32u;
        const uint8_t* qh = b + 128u + 32u * h;
        const uint32_t nsh = (kk >= 2u) ? 4u : 0u;
        const uint32_t hsh = 2u * kk;
        int32_t s0 = 0, s1 = 0, x0 = 0, x1 = 0;
        for (int i = 0; i < 16; ++i) {
            int32_t v0 = int32_t(((ql[i] >> nsh) & 0xFu) | (((qh[i] >> hsh) & 0x3u) << 4));
            int32_t v1 = int32_t(((ql[16 + i] >> nsh) & 0xFu) | (((qh[16 + i] >> hsh) & 0x3u) << 4));
            s0 += v0 * int32_t(xq32[i]);
            x0 += int32_t(xq32[i]);
            s1 += v1 * int32_t(xq32[16 + i]);
            x1 += int32_t(xq32[16 + i]);
        }
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u + 8u * h + 2u * kk);
        return half_at_cpu(b + 208u) * xs * (float(sc[0]) * float(s0 - 32 * x0) + float(sc[1]) * float(s1 - 32 * x1));
    } else {
        const uint8_t* b = row + uint64_t(sbk) * (type_id == VJ_GGML_Q4_K ? 144u : 176u);
        uint32_t sc, m;
        scale_min_k4_cpu(sub, b + 4u, sc, m);
        const uint8_t* qs = b + (type_id == VJ_GGML_Q4_K ? 16u : 48u) + 32u * (sub >> 1);
        const uint32_t nsh = (sub & 1u) * 4u;
        int32_t acc = 0, sumx = 0;
        for (int i = 0; i < 32; ++i) {
            int32_t v = int32_t((qs[i] >> nsh) & 0xFu);
            if (type_id == VJ_GGML_Q5_K) {
                v |= int32_t(((b[16u + i] >> sub) & 1u) << 4);
            }
            acc += v * int32_t(xq32[i]);
            sumx += int32_t(xq32[i]);
        }
        return xs * (half_at_cpu(b) * float(sc) * float(acc) - half_at_cpu(b + 2u) * float(m) * float(sumx));
    }
}

void gemv_kq_cpu(
    uint32_t type_id,
    const uint8_t* wq,
    const int8_t* xq,
    const float* xd,
    const int32_t* ids,
    float* y,
    uint32_t rows,
    uint32_t cols,
    uint32_t slots,
    uint32_t x_group,
    uint32_t num_experts) {
    const uint32_t blk_bytes = (type_id == VJ_GGML_Q4_K) ? 144u : ((type_id == VJ_GGML_Q5_K) ? 176u : 210u);
    const uint32_t rb = (cols / 256u) * blk_bytes;
    const uint32_t nsb = cols / 32u;
    for (uint32_t slot = 0; slot < slots; ++slot) {
        const int32_t eid = ids[slot];
        if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) {
            std::memset(y + uint64_t(slot) * rows, 0, sizeof(float) * rows);
            continue;
        }
        const uint32_t xslot = x_group ? (slot / x_group) : slot;
        const int8_t* xqr = xq + uint64_t(xslot) * cols;
        const float* xdr = xd + uint64_t(xslot) * nsb;
        const uint64_t base_row = uint64_t(eid) * rows;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* rowp = wq + (base_row + r) * uint64_t(rb);
            float sum = 0.0f;
            for (uint32_t sb = 0; sb < nsb; ++sb) {
                sum += kq_sub_cpu(type_id, rowp, sb, xqr + sb * 32u, xdr[sb]);
            }
            y[uint64_t(slot) * rows + r] = sum;
        }
    }
}

}  // namespace

extern "C" {

const char* vj_last_error() {
    return g_last_err.c_str();
}

int vj_abi_version() {
    return 1;
}

int vj_hip_load_module(const char* hsaco_path) {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string err;
    if (!g_hip.init(err)) {
        set_err(err);
        return -1;
    }
    int dev = 0;
    hipError_t rc = g_hip.hipGetDevice(&dev);
    if (rc != kHipSuccess) {
        set_err(std::string("hipGetDevice failed: ") + g_hip.hipGetErrorString(rc));
        return -2;
    }
    if (g_mods.count(dev)) return 0;

    std::ifstream f(hsaco_path, std::ios::binary | std::ios::ate);
    if (!f) {
        set_err(std::string("Cannot open HSACO: ") + hsaco_path);
        return -3;
    }
    std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(static_cast<size_t>(sz));
    if (!f.read(buf.data(), sz)) {
        set_err("Failed reading HSACO bytes");
        return -4;
    }

    DeviceModule dm;
    rc = g_hip.hipModuleLoadData(&dm.mod, buf.data());
    if (rc != kHipSuccess) {
        set_err(std::string("hipModuleLoadData failed: ") + g_hip.hipGetErrorString(rc));
        return -5;
    }
    auto get_fn = [&](hipFunction_t& fn, const char* name) -> bool {
        hipError_t r = g_hip.hipModuleGetFunction(&fn, dm.mod, name);
        if (r != kHipSuccess) {
            set_err(std::string("hipModuleGetFunction(") + name + ") failed: " + g_hip.hipGetErrorString(r));
            return false;
        }
        return true;
    };
    if (!get_fn(dm.fn_quant, "vj_q4x_quant_q8_any")
        || !get_fn(dm.fn_q4k, "vj_q4x_gemv_q4k")
        || !get_fn(dm.fn_q5k, "vj_q4x_gemv_q5k")
        || !get_fn(dm.fn_q6k, "vj_q4x_gemv_q6k")
        || !get_fn(dm.fn_silu_quant, "vj_q4x_silu_mul_quant_q8")
        || !get_fn(dm.fn_wsum, "vj_q4x_moe_weighted_sum")) {
        g_hip.hipModuleUnload(dm.mod);
        return -6;
    }
    g_mods[dev] = dm;
    return 0;
}

int vj_hip_unload_all() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_hip.handle) return 0;
    for (auto& kv : g_mods) {
        if (kv.second.mod) g_hip.hipModuleUnload(kv.second.mod);
    }
    g_mods.clear();
    return 0;
}

int vj_hip_launch_moe(
    uint64_t x_ptr,
    uint64_t w13_ptr,
    uint64_t w2_ptr,
    uint64_t topk_ids_ptr,
    uint64_t topk_weights_ptr,
    uint64_t out_ptr,
    uint64_t ws_xq_ptr,
    uint64_t ws_xd_ptr,
    uint64_t ws_gate_up_ptr,
    uint64_t ws_mid_q_ptr,
    uint64_t ws_mid_d_ptr,
    uint64_t ws_down_ptr,
    uint32_t M,
    uint32_t D,
    uint32_t inter,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t w13_type,
    uint32_t w2_type,
    uint32_t dtype,
    uint64_t stream_u64) {
    if (M == 0 || D == 0 || inter == 0 || top_k == 0 || (D % 256u) != 0 || (inter % 256u) != 0) {
        set_err("Invalid MoE dimensions (D and inter must be positive multiples of 256)");
        return -10;
    }
    int dev = 0;
    DeviceModule dm;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!g_hip.handle) {
            set_err("HIP module not loaded");
            return -11;
        }
        hipError_t rc = g_hip.hipGetDevice(&dev);
        if (rc != kHipSuccess) {
            set_err("hipGetDevice failed");
            return -12;
        }
        auto it = g_mods.find(dev);
        if (it == g_mods.end()) {
            set_err("No HSACO module loaded on current device");
            return -13;
        }
        dm = it->second;
    }

    auto pick_fn = [&](uint32_t t) -> hipFunction_t {
        if (t == VJ_GGML_Q4_K) return dm.fn_q4k;
        if (t == VJ_GGML_Q5_K) return dm.fn_q5k;
        if (t == VJ_GGML_Q6_K) return dm.fn_q6k;
        return nullptr;
    };
    hipFunction_t fn_w13 = pick_fn(w13_type);
    hipFunction_t fn_w2  = pick_fn(w2_type);
    if (!fn_w13 || !fn_w2) {
        set_err("Unsupported GGML weight type");
        return -14;
    }

    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_u64);
    const uint32_t slots = M * top_k;

    // 1. Quantize x [M, D] -> ws_xq [M, D], ws_xd [M, D/32]
    VjQuantQ8KA ka_q{x_ptr, ws_xq_ptr, ws_xd_ptr, D, M, D, D, D / 32u, dtype};
    hipError_t rc = launch_ka(dm.fn_quant, (D + 255u) / 256u, M, 256u, stream, ka_q);
    if (rc != kHipSuccess) { set_err("launch quant failed"); return -20; }

    // 2. W13 gate+up GEMV: [slots, 2*inter]
    const uint32_t nsb_d = D >> 5;
    const uint32_t g_d = nsb_d >= 32u ? 32u : (nsb_d >= 16u ? 16u : 8u);
    const uint32_t rpb_d = 4u * (64u / g_d);
    VjGemvKqKA ka_w13{w13_ptr, ws_xq_ptr, ws_xd_ptr, ws_gate_up_ptr, topk_ids_ptr,
                      2u * inter, D, D, D / 32u, 2u * inter, top_k, num_experts, 0u};
    rc = launch_ka(fn_w13, (2u * inter + rpb_d - 1u) / rpb_d, slots, 256u, stream, ka_w13);
    if (rc != kHipSuccess) { set_err("launch w13 failed"); return -21; }

    // 3. Fused SiLU(gate)*up + Q8 quant: [slots, inter]
    VjSiluMulQuantQ8KA ka_s{ws_gate_up_ptr, ws_mid_q_ptr, ws_mid_d_ptr, inter, slots, 2u * inter, inter, inter / 32u, dtype};
    rc = launch_ka(dm.fn_silu_quant, (inter + 255u) / 256u, slots, 256u, stream, ka_s);
    if (rc != kHipSuccess) { set_err("launch silu_mul_quant failed"); return -22; }

    // 4. W2 down GEMV: [slots, D]
    const uint32_t nsb_i = inter >> 5;
    const uint32_t g_i = nsb_i >= 32u ? 32u : (nsb_i >= 16u ? 16u : 8u);
    const uint32_t rpb_i = 4u * (64u / g_i);
    VjGemvKqKA ka_w2{w2_ptr, ws_mid_q_ptr, ws_mid_d_ptr, ws_down_ptr, topk_ids_ptr,
                     D, inter, inter, inter / 32u, D, 1u, num_experts, 0u};
    rc = launch_ka(fn_w2, (D + rpb_i - 1u) / rpb_i, slots, 256u, stream, ka_w2);
    if (rc != kHipSuccess) { set_err("launch w2 failed"); return -23; }

    // 5. Weighted sum -> out [M, D]
    VjWeightedSumKA ka_ws{ws_down_ptr, topk_weights_ptr, out_ptr, D, M, top_k, dtype};
    rc = launch_ka(dm.fn_wsum, (D + 255u) / 256u, M, 256u, stream, ka_ws);
    if (rc != kHipSuccess) { set_err("launch weighted_sum failed"); return -24; }

    return 0;
}

// Exact CPU reference oracle matching the GPU kernels' arithmetic
int vj_cpu_moe_oracle(
    const float* x,
    const uint8_t* w13,
    const uint8_t* w2,
    const int32_t* topk_ids,
    const float* topk_weights,
    float* out,
    uint32_t M,
    uint32_t D,
    uint32_t inter,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t w13_type,
    uint32_t w2_type) {
    if (M == 0 || D == 0 || inter == 0 || top_k == 0 || (D % 256u) != 0 || (inter % 256u) != 0) {
        set_err("Invalid CPU oracle dimensions");
        return -1;
    }
    if ((w13_type != VJ_GGML_Q4_K && w13_type != VJ_GGML_Q5_K && w13_type != VJ_GGML_Q6_K)
        || (w2_type != VJ_GGML_Q4_K && w2_type != VJ_GGML_Q5_K && w2_type != VJ_GGML_Q6_K)) {
        set_err("Unsupported quant type in CPU oracle");
        return -2;
    }
    const uint32_t slots = M * top_k;
    std::vector<int8_t> xq(uint64_t(M) * D);
    std::vector<float>  xd(uint64_t(M) * (D / 32u));
    quant_q8_cpu(x, M, D, xq.data(), xd.data());

    std::vector<float> gate_up(uint64_t(slots) * 2u * inter);
    gemv_kq_cpu(w13_type, w13, xq.data(), xd.data(), topk_ids, gate_up.data(),
                2u * inter, D, slots, top_k, num_experts);

    std::vector<float> mid(uint64_t(slots) * inter);
    for (uint32_t s = 0; s < slots; ++s) {
        const float* row = gate_up.data() + uint64_t(s) * 2u * inter;
        float* dst = mid.data() + uint64_t(s) * inter;
        for (uint32_t i = 0; i < inter; ++i) {
            const float g = row[i];
            const float u = row[inter + i];
            dst[i] = (g / (1.0f + std::exp(-g))) * u;
        }
    }

    std::vector<int8_t> mid_q(uint64_t(slots) * inter);
    std::vector<float>  mid_d(uint64_t(slots) * (inter / 32u));
    quant_q8_cpu(mid.data(), slots, inter, mid_q.data(), mid_d.data());

    std::vector<float> down(uint64_t(slots) * D);
    gemv_kq_cpu(w2_type, w2, mid_q.data(), mid_d.data(), topk_ids, down.data(),
                D, inter, slots, 1u, num_experts);

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (uint32_t e = 0; e < top_k; ++e) {
                acc += down[(uint64_t(m) * top_k + e) * D + d] * topk_weights[uint64_t(m) * top_k + e];
            }
            out[uint64_t(m) * D + d] = acc;
        }
    }
    return 0;
}

}  // extern "C"
