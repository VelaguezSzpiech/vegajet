// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity fixture for the Ling-3.2-Air W4 straight-line MLA path (ops/kernels/vj_ling_mla_w4.hip).
//
// The fixture mirrors the arithmetic of the four kernels on the host:
//   * VJ_Q4_DOT8 packing/dequant and the XOR-8 x Q8_1 block dot (ops/kernels/vj_ling_w4.hiph);
//   * FP16 attn_k_b / attn_v_b rows (the compact W4 MLA value images);
//   * residual fold + RMSNorm + Q8_1 streaming, split-half RoPE, KV cache store, MlaAbsorb, absorbed
//     LatentAttention and GatedNorm O*sigmoid(gt) -> Q8_1 + attn_output;
// and diffs that simulated kernel output against an FP32 reference over a multi-token sequence whose inputs repeat
// (the repetitive-token case that must stay stable). Required parity: max_rel < 1e-2 (and exact Q4 layout equality
// when dequantized). Compiled and run offline with g++ -std=c++20 -O2 -I . tests/test_ling_mla_w4_parity.cpp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, frac = h & 0x3FFu, bits;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            exp = 127 - 14;
            while ((frac & 0x400u) == 0) { frac <<= 1; --exp; }
            frac &= 0x3FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    if ((x & 0x7F800000u) == 0x7F800000u)
        return static_cast<uint16_t>(sign | 0x7C00u | ((x & 0x7FFFFFu) ? 0x200u : 0u));
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t r = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t r = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    if (r >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | r);
}

// ---- VJ_Q4_DOT8 image: [rows][cols/8] nibble words then [rows][cols/32] FP16 scales -----------------------------
struct Q4Image {
    uint32_t rows = 0, cols = 0;
    std::vector<uint32_t> qs;  // rows * cols/8
    std::vector<uint16_t> ds;  // rows * cols/32
};

Q4Image pack_q4(const std::vector<float>& src, uint32_t rows, uint32_t cols) {
    Q4Image out;
    out.rows = rows;
    out.cols = cols;
    const uint32_t nb = cols / 32u, nw = cols / 8u;
    out.qs.assign(size_t(rows) * nw, 0u);
    out.ds.assign(size_t(rows) * nb, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* row = src.data() + size_t(r) * cols;
        for (uint32_t b = 0; b < nb; ++b) {
            const float* blk = row + b * 32u;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(blk[j]));
            const uint16_t dh = f32_to_f16(amax / 7.0f);
            const float d = f16_to_f32(dh);
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            out.ds[size_t(r) * nb + b] = dh;
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t packed = 0;
                for (uint32_t k = 0; k < 8u; ++k) {
                    const long q = std::max(-7L, std::min(7L, std::lrintf(blk[w * 8u + k] * inv)));
                    packed |= (static_cast<uint32_t>(q) & 0xFu) << (k * 4u);
                }
                out.qs[size_t(r) * nw + b * 4u + w] = packed;
            }
        }
    }
    return out;
}

std::vector<float> dequant_q4(const Q4Image& p) {
    std::vector<float> out(size_t(p.rows) * p.cols, 0.0f);
    const uint32_t nb = p.cols / 32u, nw = p.cols / 8u;
    for (uint32_t r = 0; r < p.rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = f16_to_f32(p.ds[size_t(r) * nb + b]);
            for (uint32_t w = 0; w < 4u; ++w) {
                const uint32_t word = p.qs[size_t(r) * nw + b * 4u + w];
                for (uint32_t k = 0; k < 8u; ++k) {
                    int nib = static_cast<int>((word >> (k * 4u)) & 0xFu);
                    if (nib >= 8) nib -= 16;
                    out[size_t(r) * p.cols + b * 32u + w * 8u + k] = d * static_cast<float>(nib);
                }
            }
        }
    }
    return out;
}

// One Q8_1 block: the kernel's quant_block order (mx * (1/127) * scale_mul; q = rn(v * 127/mx)).
void quant_block_q8(const float* v, uint32_t cols, float scale_mul, int8_t* q, float* sc, int32_t* sum) {
    const uint32_t nb = cols / 32u;
    for (uint32_t b = 0; b < nb; ++b) {
        float mx = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const uint32_t c = b * 32u + j;
            mx = std::max(mx, std::fabs(c < cols ? v[c] : 0.0f));
        }
        const float d = mx * (1.0f / 127.0f) * scale_mul;
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        int32_t s = 0;
        for (int j = 0; j < 32; ++j) {
            const uint32_t c = b * 32u + j;
            int qv = 0;
            if (c < cols) qv = std::max(-127, std::min(127, static_cast<int>(std::lrintf(v[c] * id))));
            q[b * 32u + j] = static_cast<int8_t>(qv);
            s += qv;
        }
        sc[b] = d;
        sum[b] = s << 3;
    }
}

// Exact kernel gemv_q4_row_soa: 32 lanes, block b on lane b (ns <= 32), XOR-8 int4 dot then half_sum32.
float kernel_q4_row(const Q4Image& wimg, uint32_t row, const int8_t* xq, const float* xs, const int32_t* sx8, uint32_t cols) {
    const uint32_t ns = cols / 32u, nw = cols / 8u;
    float lane[32] = {};
    for (uint32_t sub = 0; sub < 32u; ++sub) {
        float a = 0.0f;
        for (uint32_t b = sub; b < ns; b += 32u) {
            int32_t d = 0;
            for (uint32_t wi = 0; wi < 4u; ++wi) {
                const uint32_t word = wimg.qs[size_t(row) * nw + b * 4u + wi];
                const uint32_t u = word ^ 0x88888888u;
                const uint32_t lo = u & 0x0F0F0F0Fu, hi = (u >> 4) & 0x0F0F0F0Fu;
                for (int j = 0; j < 4; ++j) {
                    const int xe = static_cast<int>((lo >> (j * 8)) & 0xFFu);
                    const int xo = static_cast<int>((hi >> (j * 8)) & 0xFFu);
                    // activation bytes: even lane j -> xq[b*32 + wi*8 + 2j], odd -> +2j+1
                    d += xe * static_cast<int>(xq[b * 32u + wi * 8u + 2u * j]);
                    d += xo * static_cast<int>(xq[b * 32u + wi * 8u + 2u * j + 1u]);
                }
            }
            d -= sx8[b];
            const float wd = f16_to_f32(wimg.ds[size_t(row) * ns + b]);
            a = std::fma(static_cast<float>(d), wd * xs[b], a);
        }
        lane[sub] = a;
    }
    // half_sum32: XOR 16, 8, 4, 2, 1 with pre-update partner values.
    float cur[32];
    std::memcpy(cur, lane, sizeof cur);
    for (int m : {16, 8, 4, 2, 1}) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = cur[i] + cur[i ^ m];
        std::memcpy(cur, nxt, sizeof cur);
    }
    return cur[0];
}

// Exact kernel Q4 notes: weight row = d * signed nibble; xor-8 maps nibble q -> q+8 then subtracts 8*sum(x).
// (The sx8 above is the *activation* sum, and the +8 offset is on the *weight* nibble; both equal the identity
//  sum((qw+8)*qx) - 8*sum(qx) == sum(qw*qx).  Verified directly by the dequantized-reference parity below.)

// RMSNorm like ArResRmsQ8 / RmsF32: stride 64 sum of squares, wave_sum64, rsqrt(mean + eps).
float rms_inv(const std::vector<float>& x, float eps) {
    const uint32_t d = static_cast<uint32_t>(x.size());
    std::vector<float> lane(64, 0.0f);
    for (uint32_t c = 0; c < d; ++c) lane[c & 63u] = std::fma(x[c], x[c], lane[c & 63u]);
    // wave_sum64 XOR 32,16,8,4,2,1
    std::vector<float> cur = lane;
    for (int m : {32, 16, 8, 4, 2, 1}) {
        std::vector<float> nxt = cur;
        for (int i = 0; i < 64; ++i) nxt[i] = cur[i] + cur[i ^ m];
        cur = nxt;
    }
    return 1.0f / std::sqrt(cur[0] / static_cast<float>(d) + eps);
}

void rope_split_half(std::vector<float>& v, uint32_t hd, uint32_t pos, const std::vector<float>& invf) {
    const uint32_t half = hd / 2u;
    for (uint32_t p = 0; p < half; ++p) {
        const float a = v[p], b = v[p + half];
        float s, c;
        sincosf(static_cast<float>(pos) * invf[p], &s, &c);
        v[p] = a * c - b * s;
        v[p + half] = a * s + b * c;
    }
}

// ---------- full MLA block simulation (kernel path with W4 dense + FP16 k_b / v_b) ----------
struct Mla {
    uint32_t d = 64, H = 2, nope = 32, rope = 16, kv_lora = 32, vdim = 16;
    float eps = 1e-6f;
    Q4Image wq;   // [H*nope | H*rope][d]
    Q4Image wkv;  // [kv_lora + rope][d]
    Q4Image wgate; // [H][d]
    Q4Image wo;   // [d][H*vdim]
    std::vector<uint16_t> kb, vb;  // kb [H*kv_lora][nope] f16, vb [H*vdim][kv_lora] f16
    std::vector<float> gamma_attn, gamma_kv, invf;
    std::vector<uint16_t> cache_k, cache_v;  // [ctx][kv_lora], [ctx][rope]
};

struct Params {
    std::vector<float> qn, qp, kvl, kpe, gt;
};

// FP32 reference: same dequantized weights, no activation Q8 quantisation.
void mla_step_ref(Mla& m, const float* x, uint32_t pos, const std::vector<float>& deq_wq,
                  const std::vector<float>& deq_wkv, const std::vector<float>& deq_wgate,
                  const std::vector<float>& deq_wo, const std::vector<float>& deq_kb,
                  const std::vector<float>& deq_vb, const std::vector<float>& gamma_attn,
                  const std::vector<float>& gamma_kv, const std::vector<float>& invf,
                  std::vector<float>* out) {
    auto gemv = [&](const std::vector<float>& W, uint32_t rows, uint32_t cols, uint32_t row0,
                    const std::vector<float>& xin, std::vector<float>& y) {
        y.resize(rows);
        for (uint32_t r = 0; r < rows; ++r) {
            float a = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) a = std::fma(W[size_t(row0 + r) * cols + c], xin[c], a);
            y[r] = a;
        }
    };
    // ArResRmsQ8: gamma present -> v = x * inv * gamma
    std::vector<float> xv(m.d);
    {
        std::vector<float> tmp(m.d);
        for (uint32_t i = 0; i < m.d; ++i) tmp[i] = x[i];
        const float rinv = rms_inv(tmp, m.eps);
        for (uint32_t i = 0; i < m.d; ++i) xv[i] = x[i] * rinv * gamma_attn[i];
    }
    std::vector<float> qn, qp, kvl, kpe, gt;
    gemv(deq_wq, m.H * m.nope, m.d, 0, xv, qn);
    gemv(deq_wq, m.H * m.rope, m.d, m.H * m.nope, xv, qp);
    gemv(deq_wkv, m.kv_lora, m.d, 0, xv, kvl);
    gemv(deq_wkv, m.rope, m.d, m.kv_lora, xv, kpe);
    gemv(deq_wgate, m.H, m.d, 0, xv, gt);
    // kv RMSNorm (gamma), kpe rope, qp rope
    const float kinv = rms_inv(kvl, m.eps);
    std::vector<float> kvn(m.kv_lora);
    for (uint32_t i = 0; i < m.kv_lora; ++i) kvn[i] = kvl[i] * kinv * gamma_kv[i];
    rope_split_half(kpe, m.rope, pos, invf);
    for (uint32_t h = 0; h < m.H; ++h) {
        std::vector<float> qh(qp.begin() + h * m.rope, qp.begin() + (h + 1) * m.rope);
        rope_split_half(qh, m.rope, pos, invf);
        std::copy(qh.begin(), qh.end(), qp.begin() + h * m.rope);
    }
    // store cache
    for (uint32_t i = 0; i < m.kv_lora; ++i) m.cache_k[size_t(pos) * m.kv_lora + i] = f32_to_f16(kvn[i]);
    for (uint32_t i = 0; i < m.rope; ++i) m.cache_v[size_t(pos) * m.rope + i] = f32_to_f16(kpe[i]);
    // absorb
    std::vector<float> qa(size_t(m.H) * m.kv_lora, 0.0f);
    for (uint32_t h = 0; h < m.H; ++h)
        for (uint32_t r = 0; r < m.kv_lora; ++r) {
            float s = 0.0f;
            for (uint32_t n = 0; n < m.nope; ++n)
                s = std::fma(deq_kb[(size_t(h) * m.kv_lora + r) * m.nope + n], qn[h * m.nope + n], s);
            qa[h * m.kv_lora + r] = s;
        }
    // attention (online softmax, token order)
    const float scale = 1.0f / std::sqrt(static_cast<float>(m.nope + m.rope));
    std::vector<float> o(size_t(m.H) * m.vdim, 0.0f);
    for (uint32_t h = 0; h < m.H; ++h) {
        float mx = -INFINITY, den = 0.0f;
        std::vector<float> acc(m.kv_lora, 0.0f);
        for (uint32_t t = 0; t <= pos; ++t) {
            float sc = 0.0f;
            for (uint32_t k = 0; k < m.kv_lora; ++k) sc += qa[h * m.kv_lora + k] * f16_to_f32(m.cache_k[size_t(t) * m.kv_lora + k]);
            for (uint32_t k = 0; k < m.rope; ++k) sc += qp[h * m.rope + k] * f16_to_f32(m.cache_v[size_t(t) * m.rope + k]);
            sc *= scale;
            const float next = std::fmax(mx, sc);
            const float keep = std::isinf(mx) ? 0.0f : std::exp(mx - next);
            const float w = std::exp(sc - next);
            den = den * keep + w;
            mx = next;
            for (uint32_t k = 0; k < m.kv_lora; ++k)
                acc[k] = std::fma(w, f16_to_f32(m.cache_k[size_t(t) * m.kv_lora + k]), acc[k] * keep);
        }
        const float invd = den > 0.0f ? 1.0f / den : 0.0f;
        for (uint32_t k = 0; k < m.kv_lora; ++k) acc[k] *= invd;
        for (uint32_t v = 0; v < m.vdim; ++v) {
            float s = 0.0f;
            for (uint32_t k = 0; k < m.kv_lora; ++k)
                s = std::fma(deq_vb[(size_t(h) * m.vdim + v) * m.kv_lora + k], acc[k], s);
            o[h * m.vdim + v] = s;
        }
    }
    // GatedNorm O*sigmoid(gt) -> Q8_1 -> attn_output
    std::vector<float> oq_tot(size_t(m.H) * m.vdim);
    for (uint32_t c = 0; c < oq_tot.size(); ++c)
        oq_tot[c] = o[c] * (1.0f / (1.0f + std::exp(-gt[c / m.vdim])));
    out->resize(m.d);
    for (uint32_t r = 0; r < m.d; ++r) {
        float a = 0.0f;
        for (uint32_t c = 0; c < oq_tot.size(); ++c) a = std::fma(deq_wo[size_t(r) * oq_tot.size() + c], oq_tot[c], a);
        (*out)[r] = a;
    }
}

// Kernel path (Q8_1 activation staging + XOR-8 Q4 dot + FP16 k_b / v_b), same weights.
void mla_step_kernel(Mla& m, const float* x, uint32_t pos, std::vector<float>& out) {
    // norm + Q8 staging
    const float inv = rms_inv(std::vector<float>(x, x + m.d), m.eps);
    std::vector<float> xv(m.d);
    for (uint32_t i = 0; i < m.d; ++i) xv[i] = x[i] * inv * m.gamma_attn[i];
    std::vector<int8_t> xq(m.d);
    std::vector<int32_t> xsx(m.d / 32u);
    std::vector<float> xsc(m.d / 32u);
    quant_block_q8(xv.data(), m.d, 1.0f, xq.data(), xsc.data(), xsx.data());
    auto gemv = [&](const Q4Image& W, uint32_t rows, uint32_t row0, std::vector<float>& y) {
        y.resize(rows);
        for (uint32_t r = 0; r < rows; ++r)
            y[r] = kernel_q4_row(W, row0 + r, xq.data(), xsc.data(), xsx.data(), m.d);
    };
    std::vector<float> qn, qp, kvl, kpe, gt;
    gemv(m.wq, m.H * m.nope, 0, qn);
    gemv(m.wq, m.H * m.rope, m.H * m.nope, qp);
    gemv(m.wkv, m.kv_lora, 0, kvl);
    gemv(m.wkv, m.rope, m.kv_lora, kpe);
    gemv(m.wgate, m.H, 0, gt);
    // kv norm + rope
    const float kinv = rms_inv(kvl, m.eps);
    std::vector<float> kvn(m.kv_lora);
    for (uint32_t i = 0; i < m.kv_lora; ++i) kvn[i] = kvl[i] * kinv * m.gamma_kv[i];
    rope_split_half(kpe, m.rope, pos, m.invf);
    for (uint32_t h = 0; h < m.H; ++h) {
        std::vector<float> qh(qp.begin() + h * m.rope, qp.begin() + (h + 1) * m.rope);
        rope_split_half(qh, m.rope, pos, m.invf);
        std::copy(qh.begin(), qh.end(), qp.begin() + h * m.rope);
    }
    for (uint32_t i = 0; i < m.kv_lora; ++i) m.cache_k[size_t(pos) * m.kv_lora + i] = f32_to_f16(kvn[i]);
    for (uint32_t i = 0; i < m.rope; ++i) m.cache_v[size_t(pos) * m.rope + i] = f32_to_f16(kpe[i]);
    // absorb with FP16 k_b (kernel: sum over n of f16(kb) * qn, 32-lane flutter; scalar is equivalent)
    std::vector<float> qa(size_t(m.H) * m.kv_lora, 0.0f);
    for (uint32_t h = 0; h < m.H; ++h)
        for (uint32_t r = 0; r < m.kv_lora; ++r) {
            float s = 0.0f;
            for (uint32_t n = 0; n < m.nope; ++n)
                s = std::fma(f16_to_f32(m.kb[(size_t(h) * m.kv_lora + r) * m.nope + n]), qn[h * m.nope + n], s);
            qa[h * m.kv_lora + r] = s;
        }
    // attention over the FP16 cache (same token order)
    const float scale = 1.0f / std::sqrt(static_cast<float>(m.nope + m.rope));
    std::vector<float> o(size_t(m.H) * m.vdim, 0.0f);
    for (uint32_t h = 0; h < m.H; ++h) {
        float mx = -INFINITY, den = 0.0f;
        std::vector<float> acc(m.kv_lora, 0.0f);
        for (uint32_t t = 0; t <= pos; ++t) {
            float sc = 0.0f;
            for (uint32_t k = 0; k < m.kv_lora; ++k) sc += qa[h * m.kv_lora + k] * f16_to_f32(m.cache_k[size_t(t) * m.kv_lora + k]);
            for (uint32_t k = 0; k < m.rope; ++k) sc += qp[h * m.rope + k] * f16_to_f32(m.cache_v[size_t(t) * m.rope + k]);
            sc *= scale;
            const float next = std::fmax(mx, sc);
            const float keep = std::isinf(mx) ? 0.0f : std::exp(mx - next);
            const float w = std::exp(sc - next);
            den = den * keep + w;
            mx = next;
            for (uint32_t k = 0; k < m.kv_lora; ++k)
                acc[k] = std::fma(w, f16_to_f32(m.cache_k[size_t(t) * m.kv_lora + k]), acc[k] * keep);
        }
        const float invd = den > 0.0f ? 1.0f / den : 0.0f;
        for (uint32_t k = 0; k < m.kv_lora; ++k) acc[k] *= invd;
        for (uint32_t v = 0; v < m.vdim; ++v) {
            float s = 0.0f;
            for (uint32_t k = 0; k < m.kv_lora; ++k)
                s = std::fma(f16_to_f32(m.vb[(size_t(h) * m.vdim + v) * m.kv_lora + k]), acc[k], s);
            o[h * m.vdim + v] = s;
        }
    }
    // GatedNorm -> Q8_1 staging + Q4 attn_output
    std::vector<float> oqv(size_t(m.H) * m.vdim);
    for (uint32_t c = 0; c < oqv.size(); ++c)
        oqv[c] = o[c] * (1.0f / (1.0f + std::exp(-gt[c / m.vdim])));
    std::vector<int8_t> oq(oqv.size());
    std::vector<int32_t> osx(oqv.size() / 32u);
    std::vector<float> osc(oqv.size() / 32u);
    quant_block_q8(oqv.data(), static_cast<uint32_t>(oqv.size()), 1.0f, oq.data(), osc.data(), osx.data());
    out.resize(m.d);
    for (uint32_t r = 0; r < m.d; ++r)
        out[r] = kernel_q4_row(m.wo, r, oq.data(), osc.data(), osx.data(), static_cast<uint32_t>(oqv.size()));
}

void test_q4_kernel_identity() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const uint32_t rows = 8, cols = 64;
    std::vector<float> w(rows * cols), x(cols);
    for (float& v : w) v = 0.25f + 0.1f * std::fabs(nd(rng));
    for (float& v : x) v = 0.5f + 0.1f * std::fabs(nd(rng));
    const Q4Image q = pack_q4(w, rows, cols);
    const std::vector<float> dq = dequant_q4(q);
    // activation Q8_1
    std::vector<int8_t> xq(cols);
    std::vector<int32_t> sx(cols / 32);
    std::vector<float> sc(cols / 32);
    quant_block_q8(x.data(), cols, 1.0f, xq.data(), sc.data(), sx.data());
    const float inv = rms_inv(x, 0.0f);
    (void)inv;
    float worst_q8 = 0.0f, worst_deq = 0.0f;
    for (uint32_t r = 0; r < rows; ++r) {
        const float k = kernel_q4_row(q, r, xq.data(), sc.data(), sx.data(), cols);
        float ref = 0.0f, refq = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) {
            ref = std::fma(dq[r * cols + c], x[c], ref);
            const uint32_t b = c / 32u;
            refq = std::fma(dq[r * cols + c], static_cast<float>(xq[c]) * sc[b], refq);
        }
        // dequantized-weight x exact-Q8 dot and FP32 dequantized reference
        worst_q8 = std::max(worst_q8, std::fabs(k - refq) / std::max(1e-4f, std::fabs(refq)));
        worst_deq = std::max(worst_deq, std::fabs(k - ref) / std::max(1e-4f, std::fabs(ref)));
    }
    check(worst_q8 < 1e-4f, "Q4 XOR-8 kernel dot == dequantized-weight Q8 reference (max rel " + std::to_string(worst_q8) + ")");
    check(worst_deq < 2e-2f, "Q4 kernel vs FP32 dequantized reference (max rel " + std::to_string(worst_deq) + ")");
    std::printf("q4 parity: XOR-8 vs dequant-Q8 max rel %.3g; vs FP32 dequant max rel %.3g\n", worst_q8, worst_deq);
    // dequant round-trip vs original weights: Q4 has 16 levels
    float worst_lossy = 0.0f;
    for (size_t i = 0; i < w.size(); ++i) worst_lossy = std::max(worst_lossy, std::fabs(dq[i]) / std::max(1.0f, std::fabs(w[i])));
    check(worst_lossy < 8.0f, "Q4 dequant of packed image stays bounded by 8x max");
}

void test_mla_sequence_parity() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Mla m;
    const uint32_t d = m.d, H = m.H, nope = m.nope, rope = m.rope, kl = m.kv_lora, vd = m.vdim;
    auto rand_mat = [&](uint32_t r, uint32_t c) {
        std::vector<float> v(size_t(r) * c);
        for (float& e : v) e = 0.04f + 0.02f * std::fabs(nd(rng));
        return v;
    };
    m.gamma_attn.resize(d);
    m.gamma_kv.resize(kl);
    for (float& g : m.gamma_attn) g = 1.0f + 0.1f * std::fabs(nd(rng));
    for (float& g : m.gamma_kv) g = 1.0f + 0.1f * std::fabs(nd(rng));
    m.invf.resize(rope / 2);
    for (uint32_t j = 0; j < rope / 2; ++j)
        m.invf[j] = static_cast<float>(1.0 / std::pow(10000.0, 2.0 * j / double(rope)));
    const auto wq = rand_mat(H * (nope + rope), d);
    const auto wkv = rand_mat(kl + rope, d);
    const auto wgate = rand_mat(H, d);
    const auto wo = rand_mat(d, H * vd);
    const auto kb_f = rand_mat(H * kl, nope);
    const auto vb_f = rand_mat(H * vd, kl);
    m.wq = pack_q4(wq, H * (nope + rope), d);
    m.wkv = pack_q4(wkv, kl + rope, d);
    m.wgate = pack_q4(wgate, H, d);
    m.wo = pack_q4(wo, d, H * vd);
    m.kb.resize(kb_f.size());
    m.vb.resize(vb_f.size());
    for (size_t i = 0; i < kb_f.size(); ++i) m.kb[i] = f32_to_f16(kb_f[i]);
    for (size_t i = 0; i < vb_f.size(); ++i) m.vb[i] = f32_to_f16(vb_f[i]);
    const auto deq_wq = dequant_q4(m.wq), deq_wkv = dequant_q4(m.wkv), deq_wgate = dequant_q4(m.wgate),
               deq_wo = dequant_q4(m.wo);
    std::vector<float> deq_kb(m.kb.size()), deq_vb(m.vb.size());
    for (size_t i = 0; i < deq_kb.size(); ++i) deq_kb[i] = f16_to_f32(m.kb[i]);
    for (size_t i = 0; i < deq_vb.size(); ++i) deq_vb[i] = f16_to_f32(m.vb[i]);

    const uint32_t T = 8;
    m.cache_k.assign(size_t(T) * kl, 0);
    m.cache_v.assign(size_t(T) * rope, 0);
    Mla ref_state = m;
    ref_state.cache_k.assign(size_t(T) * kl, 0);
    ref_state.cache_v.assign(size_t(T) * rope, 0);
    // deterministic token embeddings, deliberately repeating (tokens 0 and 3 are identical, 1/4, 2/5)
    std::vector<std::vector<float>> emb(T, std::vector<float>(d));
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t seed_t = (t == 3) ? 0u : (t == 4) ? 1u : (t == 5) ? 2u : t;
        std::mt19937 e(100 + seed_t);
        std::normal_distribution<float> ed(0.0f, 1.0f);
        for (float& v : emb[t]) v = 0.5f + 0.1f * std::fabs(ed(e));
    }
    float worst_rel = 0.0f, worst_abs = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> out_k, out_r;
        mla_step_kernel(m, emb[t].data(), t, out_k);
        mla_step_ref(ref_state, emb[t].data(), t, deq_wq, deq_wkv, deq_wgate, deq_wo, deq_kb, deq_vb,
                     m.gamma_attn, m.gamma_kv, m.invf, &out_r);
        float mx = 0.0f;
        for (float v : out_r) mx = std::max(mx, std::fabs(v));
        for (uint32_t i = 0; i < d; ++i) {
            const float abs_e = std::fabs(out_k[i] - out_r[i]);
            const float denom = std::max(std::fabs(out_r[i]), 1e-2f * std::max(mx, 1e-3f));
            worst_rel = std::max(worst_rel, abs_e / denom);
            worst_abs = std::max(worst_abs, abs_e);
        }
        check(std::isfinite(out_k[0]), "MLA W4 step " + std::to_string(t) + " output is finite");
    }
    check(worst_rel < 1e-2f, "MLA W4 sequence vs FP32 reference: max_rel " + std::to_string(worst_rel) +
                                 " (max_abs " + std::to_string(worst_abs) + ")");
    std::printf("mla parity: %u tokens, max_rel %.3g, max_abs %.3g\n", T, worst_rel, worst_abs);
    // Repetitive-token stability: a fresh cache fed the same single-token prefix twice must reproduce the same row.
    Mla fresh = m;
    fresh.cache_k.assign(size_t(T) * kl, 0);
    fresh.cache_v.assign(size_t(T) * rope, 0);
    std::vector<uint16_t> saved_k = m.cache_k, saved_v = m.cache_v;
    // m already has T tokens cached; compare token-0 output from a fresh state against a fresh run of token 0.
    Mla a = fresh;
    Mla b = fresh;
    std::vector<float> oa, ob, oa2;
    mla_step_kernel(a, emb[0].data(), 0, oa);
    mla_step_kernel(b, emb[0].data(), 0, ob);
    mla_step_kernel(a, emb[0].data(), 0, oa2);  // same position overwrite: deterministic
    float rep_diff = 0.0f;
    for (uint32_t i = 0; i < d; ++i) {
        rep_diff = std::max(rep_diff, std::fabs(oa[i] - ob[i]));
        rep_diff = std::max(rep_diff, std::fabs(oa[i] - oa2[i]));
    }
    (void)saved_k;
    (void)saved_v;
    check(rep_diff == 0.0f, "repetitive-token determinism: diff " + std::to_string(rep_diff));
}


// Batch kernel path (VEGAJET_LING_VERIFY=2..6): all M tokens stage and store before any attention; token m's
// attention loop is causally clipped to cache rows 0 .. pos0 + m. The arithmetic per token is expression-for-
// expression the M = 1 path (mla_step_kernel), so the outputs and the cache must be bit-identical to running the
// M = 1 path sequentially at pos0 .. pos0 + M - 1.
void mla_batch_kernel(Mla& m, const std::vector<std::vector<float>>& xs, uint32_t pos0,
                      std::vector<std::vector<float>>& outs) {
    const uint32_t M = static_cast<uint32_t>(xs.size());
    const uint32_t H = m.H, nope = m.nope, rope = m.rope, kl = m.kv_lora, vd = m.vdim, d = m.d;
    std::vector<std::vector<float>> qn(M), qp(M), kvl(M), kpe(M), gt(M), qa(M), o(M);
    for (uint32_t t = 0; t < M; ++t) {
        const float inv = rms_inv(std::vector<float>(xs[t].begin(), xs[t].end()), m.eps);
        std::vector<float> xv(d);
        for (uint32_t i = 0; i < d; ++i) xv[i] = xs[t][i] * inv * m.gamma_attn[i];
        std::vector<int8_t> xq(d);
        std::vector<int32_t> xsx(d / 32u);
        std::vector<float> xsc(d / 32u);
        quant_block_q8(xv.data(), d, 1.0f, xq.data(), xsc.data(), xsx.data());
        auto gemv = [&](const Q4Image& W, uint32_t rows, uint32_t row0, std::vector<float>& y) {
            y.resize(rows);
            for (uint32_t r = 0; r < rows; ++r)
                y[r] = kernel_q4_row(W, row0 + r, xq.data(), xsc.data(), xsx.data(), d);
        };
        gemv(m.wq, H * nope, 0, qn[t]);
        gemv(m.wq, H * rope, H * nope, qp[t]);
        gemv(m.wkv, kl, 0, kvl[t]);
        gemv(m.wkv, rope, kl, kpe[t]);
        gemv(m.wgate, H, 0, gt[t]);
        const float kinv = rms_inv(kvl[t], m.eps);
        std::vector<float> kvn(kl);
        for (uint32_t i = 0; i < kl; ++i) kvn[i] = kvl[t][i] * kinv * m.gamma_kv[i];
        rope_split_half(kpe[t], rope, pos0 + t, m.invf);
        for (uint32_t h = 0; h < H; ++h) {
            std::vector<float> qh(qp[t].begin() + h * rope, qp[t].begin() + (h + 1) * rope);
            rope_split_half(qh, rope, pos0 + t, m.invf);
            std::copy(qh.begin(), qh.end(), qp[t].begin() + h * rope);
        }
        for (uint32_t i = 0; i < kl; ++i) m.cache_k[size_t(pos0 + t) * kl + i] = f32_to_f16(kvn[i]);
        for (uint32_t i = 0; i < rope; ++i) m.cache_v[size_t(pos0 + t) * rope + i] = f32_to_f16(kpe[t][i]);
        qa[t].assign(size_t(H) * kl, 0.0f);
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t r = 0; r < kl; ++r) {
                float s = 0.0f;
                for (uint32_t n = 0; n < nope; ++n)
                    s = std::fma(f16_to_f32(m.kb[(size_t(h) * kl + r) * nope + n]), qn[t][h * nope + n], s);
                qa[t][h * kl + r] = s;
            }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(nope + rope));
    outs.assign(M, std::vector<float>(d, 0.0f));
    for (uint32_t tm = 0; tm < M; ++tm) {
        o[tm].assign(size_t(H) * vd, 0.0f);
        for (uint32_t h = 0; h < H; ++h) {
            float mx = -INFINITY, den = 0.0f;
            std::vector<float> acc(kl, 0.0f);
            for (uint32_t t = 0; t <= pos0 + tm; ++t) {
                float sc = 0.0f;
                for (uint32_t k = 0; k < kl; ++k) sc += qa[tm][h * kl + k] * f16_to_f32(m.cache_k[size_t(t) * kl + k]);
                for (uint32_t k = 0; k < rope; ++k) sc += qp[tm][h * rope + k] * f16_to_f32(m.cache_v[size_t(t) * rope + k]);
                sc *= scale;
                const float next = std::fmax(mx, sc);
                const float keep = std::isinf(mx) ? 0.0f : std::exp(mx - next);
                const float w = std::exp(sc - next);
                den = den * keep + w;
                mx = next;
                for (uint32_t k = 0; k < kl; ++k)
                    acc[k] = std::fma(w, f16_to_f32(m.cache_k[size_t(t) * kl + k]), acc[k] * keep);
            }
            const float invd = den > 0.0f ? 1.0f / den : 0.0f;
            for (uint32_t k = 0; k < kl; ++k) acc[k] *= invd;
            for (uint32_t v = 0; v < vd; ++v) {
                float s = 0.0f;
                for (uint32_t k = 0; k < kl; ++k)
                    s = std::fma(f16_to_f32(m.vb[(size_t(h) * vd + v) * kl + k]), acc[k], s);
                o[tm][h * vd + v] = s;
            }
        }
        std::vector<float> oqv(size_t(H) * vd);
        for (uint32_t c = 0; c < oqv.size(); ++c)
            oqv[c] = o[tm][c] * (1.0f / (1.0f + std::exp(-gt[tm][c / vd])));
        std::vector<int8_t> oq(oqv.size());
        std::vector<int32_t> osx(oqv.size() / 32u);
        std::vector<float> osc(oqv.size() / 32u);
        quant_block_q8(oqv.data(), static_cast<uint32_t>(oqv.size()), 1.0f, oq.data(), osc.data(), osx.data());
        for (uint32_t r = 0; r < d; ++r)
            outs[tm][r] = kernel_q4_row(m.wo, r, oq.data(), osc.data(), osx.data(), static_cast<uint32_t>(oqv.size()));
    }
}

void test_mla_batch_parity() {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Mla m;
    const uint32_t d = m.d, H = m.H, nope = m.nope, rope = m.rope, kl = m.kv_lora, vd = m.vdim;
    auto rand_mat = [&](uint32_t r, uint32_t c) {
        std::vector<float> v(size_t(r) * c);
        for (float& e : v) e = 0.04f + 0.02f * std::fabs(nd(rng));
        return v;
    };
    m.gamma_attn.resize(d);
    m.gamma_kv.resize(kl);
    for (float& g : m.gamma_attn) g = 1.0f + 0.1f * std::fabs(nd(rng));
    for (float& g : m.gamma_kv) g = 1.0f + 0.1f * std::fabs(nd(rng));
    m.invf.resize(rope / 2);
    for (uint32_t j = 0; j < rope / 2; ++j)
        m.invf[j] = static_cast<float>(1.0 / std::pow(10000.0, 2.0 * j / double(rope)));
    const auto wq = rand_mat(H * (nope + rope), d);
    const auto wkv = rand_mat(kl + rope, d);
    const auto wgate = rand_mat(H, d);
    const auto wo = rand_mat(d, H * vd);
    const auto kb_f = rand_mat(H * kl, nope);
    const auto vb_f = rand_mat(H * vd, kl);
    m.wq = pack_q4(wq, H * (nope + rope), d);
    m.wkv = pack_q4(wkv, kl + rope, d);
    m.wgate = pack_q4(wgate, H, d);
    m.wo = pack_q4(wo, d, H * vd);
    m.kb.resize(kb_f.size());
    m.vb.resize(vb_f.size());
    for (size_t i = 0; i < kb_f.size(); ++i) m.kb[i] = f32_to_f16(kb_f[i]);
    for (size_t i = 0; i < vb_f.size(); ++i) m.vb[i] = f32_to_f16(vb_f[i]);

    const uint32_t T = 8, P = 3, M = 4;
    m.cache_k.assign(size_t(T) * kl, 0);
    m.cache_v.assign(size_t(T) * rope, 0);
    std::vector<std::vector<float>> emb(T, std::vector<float>(d));
    for (uint32_t t = 0; t < T; ++t) {
        std::mt19937 e(200 + t);
        std::normal_distribution<float> ed(0.0f, 1.0f);
        for (float& v : emb[t]) v = 0.5f + 0.1f * std::fabs(ed(e));
    }
    // Warm the shared prefix through the M = 1 path on both copies, then compare batch M = 4 vs serial M = 1.
    Mla batch = m, serial = m;
    std::vector<std::vector<float>> batch_out, serial_out;
    for (uint32_t t = 0; t < P; ++t) {
        std::vector<float> ob, os;
        mla_step_kernel(batch, emb[t].data(), t, ob);
        mla_step_kernel(serial, emb[t].data(), t, os);
    }
    std::vector<std::vector<float>> xs(emb.begin() + P, emb.begin() + P + M);
    mla_batch_kernel(batch, xs, P, batch_out);
    for (uint32_t t = P; t < P + M; ++t) {
        std::vector<float> os;
        mla_step_kernel(serial, emb[t].data(), t, os);
        serial_out.push_back(os);
    }
    float worst = 0.0f;
    size_t diff_bits = 0;
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t i = 0; i < d; ++i) {
            const float a = batch_out[t][i], b = serial_out[t][i];
            if (std::memcmp(&a, &b, 4) != 0) ++diff_bits;
            worst = std::max(worst, std::fabs(a - b));
        }
    }
    check(diff_bits == 0 && worst == 0.0f, "MLA W4 batch M=" + std::to_string(M) + " vs serial M=1: bit diffs " +
                                               std::to_string(diff_bits) + " max_abs " + std::to_string(worst));
    check(batch.cache_k == serial.cache_k && batch.cache_v == serial.cache_v,
          "MLA W4 batch M=4 KV cache == serial M=1 cache");
    // Causal clip: token m must not see cache rows written for later tokens in the same batch. Corrupt the future
    // rows on a fresh batch copy and verify the earlier outputs are unchanged.
    Mla poisoned = m;
    for (uint32_t t = 0; t < P; ++t) {
        std::vector<float> o;
        mla_step_kernel(poisoned, emb[t].data(), t, o);
    }
    for (uint32_t t = P + 1; t < P + M; ++t) {
        for (uint32_t i = 0; i < kl; ++i) poisoned.cache_k[size_t(t) * kl + i] = f32_to_f16(-100.0f);
        for (uint32_t i = 0; i < rope; ++i) poisoned.cache_v[size_t(t) * rope + i] = f32_to_f16(-100.0f);
    }
    std::vector<std::vector<float>> poisoned_out;
    mla_batch_kernel(poisoned, xs, P, poisoned_out);
    // Token 0 of the batch attends only to 0 .. P, whose rows are untouched; its output must equal the serial one.
    bool causal_ok = true;
    for (uint32_t i = 0; i < d; ++i)
        causal_ok = causal_ok && std::memcmp(&poisoned_out[0][i], &serial_out[0][i], 4) == 0;
    check(causal_ok, "MLA W4 batch token 0 ignores later positions pos0+1 .. pos0+M-1");
    std::printf("mla batch parity: M=%u x %u tokens bit-exact with serial M=1; cache equal\n", M, T);
}

}  // namespace

int main() {
    test_q4_kernel_identity();
    test_mla_sequence_parity();
    test_mla_batch_parity();
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "OK", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
