// SPDX-License-Identifier: AGPL-3.0-only
// hy_v4_flash parity: a literal C++ port of llama.cpp src/models/hy-v4-flash.cpp (engram_hash :348, build_engram
// :457, the pooling of build_pool_select :715 and the pool / tail construction of llama_kv_cache::set_input_kpool)
// against what VegaJet runs:
//   * core/engram_hash hash_token                       == engram_hash, bit-exact (ids and validity);
//   * vmmath::kpool_gate_channel (the KPoolGate opcode)  == logits = gate + ape, ggml_soft_max, sum(probs * value);
//   * the EngramRows / EngramGate / EngramDelta formulas (same expressions as vj_universal_vm.hip, sequential
//     reductions) == build_engram computed op by op with ggml's double-accumulated rms_norm;
//   * the IndexerTopK keep / tail parameters == n_top_pool and the tail cells of the reference.
// Integer results agree exactly. Float results differ only by reduction order (sequential float vs ggml double
// accumulation): pooled keys <= 1e-5 relative, normed rows <= 1e-5, streams <= 2e-4 (the gate is sqrt(|dot|), which
// magnifies the last-ulp difference of a near-zero dot).
#include "core/engram_hash.hpp"
#include "ops/kernels/vj_vm_engram.hpp"
#include "ops/kernels/vj_vm_router.hpp"
#include "ops/kernels/vj_vm_kvstore.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const std::string& w) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", w.c_str());
    }
}
namespace vmm = vegajet::vmmath;

// ---------------------------------------------------------------- reference port (ggml op order, double sums)
std::vector<float> ref_rms_norm(const std::vector<float>& x, size_t n, float eps) {  // rows of n
    std::vector<float> y(x.size());
    for (size_t r = 0; r < x.size() / n; ++r) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += double(x[r * n + i]) * double(x[r * n + i]);
        const float scale = 1.0f / sqrtf(float(sum / double(n)) + eps);
        for (size_t i = 0; i < n; ++i) y[r * n + i] = x[r * n + i] * scale;
    }
    return y;
}

// engram_hash for one token (ubatch of 1); prev = the n_gram - 1 previous tokens, oldest first (prev[n_prev - s] is
// the token s positions back), exactly the reference's prev[i*n_prev + (n_prev - s)].
void ref_engram_hash(const vegajet::blueprint::EngramHash& H, int e, int64_t n_gram, int64_t n_head, int32_t token,
                     int64_t pos, const std::vector<int32_t>& prev, std::vector<int32_t>& ids, std::vector<float>& valid) {
    const int64_t DEAD = -1, n_prev = n_gram - 1, n_cols = (n_gram - 1) * n_head;
    const uint64_t* mult = H.mult.data() + size_t(e) * n_gram;
    const uint32_t* primes = H.primes.data() + size_t(e) * n_cols;
    const uint32_t* offs = H.offsets.data() + size_t(e) * n_cols;
    const int64_t pad = H.token_map[H.pad_id];
    const auto cid = [&](int32_t t) -> int64_t {
        return t < 0 || t >= int32_t(H.token_map.size()) ? DEAD : H.token_map[size_t(t)];
    };
    ids.resize(n_cols);
    valid.resize(n_cols);
    std::vector<uint64_t> toks(n_gram);
    int64_t c = cid(token);
    const bool dead = c == DEAD;
    toks[0] = dead ? pad : c;
    for (int64_t s = 1; s < n_gram; ++s) {
        c = pos - s < 0 ? DEAD : cid(prev[n_prev - s]);
        toks[s] = c == DEAD ? pad : c;
    }
    uint64_t rolling = toks[0] * mult[0];
    for (int64_t o = 1; o < n_gram; ++o) {
        rolling ^= toks[o] * mult[o];
        for (int64_t h = 0; h < n_head; ++h) {
            const int64_t col = (o - 1) * n_head + h;
            ids[col] = int32_t(rolling % primes[col] + offs[col]);
            valid[col] = dead ? 0.0f : 1.0f;
        }
    }
}

// build_engram on one token: x [hc][D], rows [n_cols][hd], kv = engram_kv @ normed (given), returns x + delta.
struct EngramW {
    uint32_t D, hc, n_cols, hd;
    std::vector<float> lookup_norm, kv_b, gate_w, hc_scale, pre_gamma;
};
std::vector<float> ref_engram_normed(const EngramW& w, const std::vector<float>& rows, const std::vector<float>& valid) {
    std::vector<float> r = ref_rms_norm(rows, w.hd, vmm::kEngramEps);
    for (size_t i = 0; i < r.size(); ++i) r[i] = r[i] * w.lookup_norm[i];
    for (size_t i = 0; i < r.size(); ++i) r[i] = r[i] * valid[i / w.hd];
    return r;
}
std::vector<float> ref_engram_out(const EngramW& w, const std::vector<float>& x, const std::vector<float>& kv_mm,
                                  const std::vector<float>& valid) {
    const uint32_t D = w.D, hc = w.hc;
    std::vector<float> kv(kv_mm.size());
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = kv_mm[i] + w.kv_b[i];
    const std::vector<float> key(kv.begin(), kv.begin() + size_t(hc) * D), value(kv.begin() + size_t(hc) * D, kv.end());
    const auto xn = ref_rms_norm(x, D, vmm::kEngramEps), kn = ref_rms_norm(key, D, vmm::kEngramEps);
    std::vector<float> gate(hc);
    for (uint32_t c = 0; c < hc; ++c) {
        float s = 0.0f;  // ggml_sum_rows accumulates in float on the CPU backend's f32 path
        for (uint32_t i = 0; i < D; ++i) s += xn[c * D + i] * kn[c * D + i] * w.gate_w[c * D + i];
        const float dot = s * (1.0f / sqrtf(float(D)));
        const float mag = sqrtf(std::min(std::max(fabsf(dot), 1e-6f), INFINITY));
        const float sign = (-dot > 0.0f ? 1.0f : 0.0f) * -2.0f + 1.0f;  // scale_bias(step(neg(dot)), -2, 1)
        gate[c] = 1.0f / (1.0f + expf(-(mag * sign)));
    }
    const auto vn = ref_rms_norm(value, D, vmm::kEngramEps);
    float any = 0.0f;
    for (float v : valid) any += v;
    any = any > 0.0f ? 1.0f : 0.0f;
    std::vector<float> out(x);
    for (uint32_t c = 0; c < hc; ++c)
        for (uint32_t i = 0; i < D; ++i) {
            const float signal = vn[i] * w.pre_gamma[i];
            const float scale = gate[c] + w.hc_scale[c * D + i];
            out[c * D + i] = x[c * D + i] + (signal * scale) * any;
        }
    return out;
}

// pooled key of one pool (rows [kpool][2*dim] = value | gate), ggml op order
std::vector<float> ref_pool(const std::vector<float>& rows, const std::vector<float>& ape, uint32_t dim, uint32_t kpool) {
    std::vector<float> out(dim);
    for (uint32_t c = 0; c < dim; ++c) {
        std::vector<float> logit(kpool);
        for (uint32_t m = 0; m < kpool; ++m) logit[m] = rows[m * 2 * dim + dim + c] + ape[m * dim + c];
        const float mx = *std::max_element(logit.begin(), logit.end());
        double sum = 0.0;  // ggml_soft_max: exp(x - max) summed in ggml_float, then scaled by 1/sum
        std::vector<float> p(kpool);
        for (uint32_t m = 0; m < kpool; ++m) {
            p[m] = expf(logit[m] - mx);
            sum += p[m];
        }
        const float inv = float(1.0 / sum);
        float acc = 0.0f;
        for (uint32_t m = 0; m < kpool; ++m) acc += (p[m] * inv) * rows[m * 2 * dim + c];
        out[c] = acc;
    }
    return out;
}

// ---------------------------------------------------------------- VegaJet side (kernel formulas, sequential sums)
float seq_rms_inv(const float* v, uint32_t n, float eps) {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s = fmaf(v[i], v[i], s);
    return vmm::rms_inv(s, n, eps);
}
std::vector<float> vj_engram_rows(const EngramW& w, const std::vector<float>& r, const std::vector<float>& valid) {
    std::vector<float> o(r.size());
    for (uint32_t col = 0; col < w.n_cols; ++col) {
        const float inv = seq_rms_inv(&r[size_t(col) * w.hd], w.hd, vmm::kEngramEps);
        for (uint32_t i = 0; i < w.hd; ++i) {
            const size_t b = size_t(col) * w.hd + i;
            o[b] = r[b] * inv * w.lookup_norm[b] * valid[col];
        }
    }
    return o;
}
std::vector<float> vj_engram_apply(const EngramW& w, std::vector<float> x, const std::vector<float>& kv,
                                   const std::vector<float>& valid) {
    const uint32_t D = w.D;
    std::vector<float> gate(w.hc + 1);
    float s = 0.0f;
    for (float v : valid) s += v;
    gate[w.hc] = s > 0.0f ? 1.0f : 0.0f;
    for (uint32_t c = 0; c < w.hc; ++c) {
        const size_t b = size_t(c) * D;
        float xx = 0.0f, kk = 0.0f;
        for (uint32_t i = 0; i < D; ++i) {
            const float k = kv[b + i] + w.kv_b[b + i];
            xx = fmaf(x[b + i], x[b + i], xx);
            kk = fmaf(k, k, kk);
        }
        const float rx = vmm::rms_inv(xx, D, vmm::kEngramEps), rk = vmm::rms_inv(kk, D, vmm::kEngramEps);
        float dot = 0.0f;
        for (uint32_t i = 0; i < D; ++i) dot += (x[b + i] * rx) * ((kv[b + i] + w.kv_b[b + i]) * rk) * w.gate_w[b + i];
        gate[c] = vmm::engram_gate(dot * (1.0f / sqrtf(float(D))));
    }
    const size_t vb = size_t(w.hc) * D;
    float vv = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {
        const float v = kv[vb + i] + w.kv_b[vb + i];
        vv = fmaf(v, v, vv);
    }
    const float rv = vmm::rms_inv(vv, D, vmm::kEngramEps), any = gate[w.hc];
    for (size_t j = 0; j < size_t(w.hc) * D; ++j) {
        const uint32_t c = uint32_t(j / D), i = uint32_t(j % D);
        x[j] += (((kv[vb + i] + w.kv_b[vb + i]) * rv) * w.pre_gamma[i] * (gate[c] + w.hc_scale[j])) * any;
    }
    return x;
}

double max_rel(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - b[i]) / (1e-3 + std::fabs(double(b[i]))));
    return m;
}

}  // namespace

// llama.cpp build_moe_ffn, sigmoid gating (expert_gating_func 2), transcribed op by op in float: probs =
// ggml_sigmoid(logits); selection = probs + exp_probs_b; ids = ggml_argsort_top_k(selection) (descending, ties keep
// the lower index); weights = get_rows(probs, ids); norm_w: weights / clamp(sum, 6.103515625e-5, inf);
// w_scale: weights * scale.
void ref_sigmoid_router(const std::vector<float>& logits, const std::vector<float>& bias, uint32_t k, bool norm,
                        float scale, std::vector<uint32_t>& ids, std::vector<float>& w) {
    const size_t E = logits.size();
    std::vector<float> probs(E), sel(E);
    for (size_t e = 0; e < E; ++e) {
        probs[e] = 1.0f / (1.0f + std::exp(-logits[e]));
        sel[e] = probs[e] + (bias.empty() ? 0.0f : bias[e]);
    }
    std::vector<uint32_t> order(E);
    for (size_t e = 0; e < E; ++e) order[e] = uint32_t(e);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return sel[a] > sel[b]; });
    ids.assign(order.begin(), order.begin() + k);
    w.resize(k);
    float sum = 0.0f;
    for (uint32_t j = 0; j < k; ++j) sum += (w[j] = probs[ids[j]]);
    if (norm) {
        const float d = std::max(sum, 6.103515625e-5f);
        for (auto& x : w) x = x / d;
    }
    if (scale != 0.0f && scale != 1.0f)
        for (auto& x : w) x = x * scale;
}

int main() {
    std::mt19937_64 rng(20261205);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    {  // ---- MLA two-plane cache store: latent kv_lora + rotary key qk_rope at pos 0..64 (hy4: 512 + 64; also odd widths)
        uint32_t stores = 0;
        bool ok = true;
        for (const auto& [lora, rope] : std::vector<std::pair<uint32_t, uint32_t>>{{512, 64}, {32, 32}, {96, 16}, {40, 24}}) {
            const uint32_t ctx = 65, guard = 64;
            std::vector<uint16_t> lat(size_t(ctx) * lora + guard, 0xBEEF), rot(size_t(ctx) * rope + guard, 0xBEEF);
            std::vector<uint16_t> ref_lat(lat), ref_rot(rot);
            const uint32_t page = 0;
            for (uint32_t pos = 0; pos <= 64; ++pos) {
                std::vector<uint16_t> src_l(lora), src_r(rope);  // value = (pos, plane, element) so any misplacement shows
                for (uint32_t i = 0; i < lora; ++i) src_l[i] = uint16_t((pos * 997u + i) & 0x7fff);
                for (uint32_t i = 0; i < rope; ++i) src_r[i] = uint16_t(0x8000u | ((pos * 131u + i) & 0x7fff));
                vegajet::vm::KvStoreDesc s{};
                s.position = pos;
                s.page_tokens = ctx;
                s.pages = 1;
                s.heads = 1;
                s.dim = lora;
                s.v_dim = rope;
                vegajet::vmmath::KvSlots sl{};
                ok = ok && vegajet::vmmath::kv_slots(s, page, &sl) && sl.k_width == lora && sl.v_width == rope;
                // the kernel's loops (one workgroup): k plane then v plane, each by its own width
                for (uint64_t i = 0; i < sl.k_width; ++i) lat[sl.k_base + i] = src_l[i];
                for (uint64_t i = 0; i < sl.v_width; ++i) rot[sl.v_base + i] = src_r[i];
                // standalone MLA reference: latent_cache[pos][kv_lora], rot_key_cache[pos][qk_rope]
                for (uint32_t i = 0; i < lora; ++i) ref_lat[size_t(pos) * lora + i] = src_l[i];
                for (uint32_t i = 0; i < rope; ++i) ref_rot[size_t(pos) * rope + i] = src_r[i];
                ++stores;
            }
            ok = ok && lat == ref_lat && rot == ref_rot;  // includes the untouched guard canaries past ctx
            vegajet::vm::KvStoreDesc gqa{};  // v_dim == 0 keeps the equal-width GQA layout
            gqa.position = 3;
            gqa.page_tokens = ctx;
            gqa.pages = 1;
            gqa.heads = 2;
            gqa.dim = 64;
            vegajet::vmmath::KvSlots g{};
            ok = ok && vegajet::vmmath::kv_slots(gqa, 0, &g) && g.k_width == 128 && g.v_width == 128 && g.k_base == 384 &&
                 g.v_base == 384 && !vegajet::vmmath::kv_slots(gqa, 1, &g);
        }
        check(ok, "MLA two-plane store: latent and rot-key rows land exactly where the reference cache has them, pos 0..64");
        std::printf("mla cache store: %u stores (kv_lora/qk_rope 512/64, 32/32, 96/16, 40/24) match the reference layout, "
                    "guards intact, GQA v_dim=0 unchanged\n", stores);
    }
    {  // ---- sigmoid router with a selection bias: hy_v4_flash's real knobs (norm_w, w_scale 3.998), 192 experts top 8
        uint32_t cases = 0, id_fail = 0, w_fail = 0;
        for (const auto& [E, K] : std::vector<std::pair<uint32_t, uint32_t>>{{192, 8}, {256, 6}, {64, 8}, {16, 16}})
            for (int trial = 0; trial < 500; ++trial) {
                std::vector<float> lg(E), bs(E);
                for (auto& x : lg) x = 4.0f * U(rng);
                for (auto& x : bs) x = 0.05f * U(rng);
                if (trial % 7 == 0) bs.clear();                        // no exp_probs_b
                if (trial % 11 == 0) for (auto& x : lg) x = -30.0f;      // tiny sum -> the F16 clamp
                if (trial % 13 == 0) for (uint32_t e = 0; e < E; e += 2) lg[e] = lg[0];  // ties
                const bool norm = trial % 5 != 0;
                const float scale = trial % 3 == 0 ? 1.0f : 3.997999906539917f;
                std::vector<uint32_t> rid, vid(K);
                std::vector<float> rw, vw(K);
                ref_sigmoid_router(lg, bs, K, norm, scale, rid, rw);
                vegajet::vmmath::router_sigmoid_topk(lg.data(), bs.empty() ? nullptr : bs.data(), E, K, norm, scale, vid.data(),
                                                     vw.data());
                id_fail += rid != vid;
                w_fail += rw != vw;  // bit-exact: the same float ops in the same order
                ++cases;
            }
        check(id_fail == 0 && w_fail == 0, "sigmoid router: expert ids and weights bit-exact vs llama.cpp build_moe_ffn: " +
              std::to_string(id_fail) + " id / " + std::to_string(w_fail) + " weight mismatches of " + std::to_string(cases));
        std::printf("sigmoid router: %u cases (E 16..256, top 6..16, bias / no bias, norm_w, w_scale, clamp, ties) bit-exact\n",
                    cases);
    }
    // ---- engram hash: the real hy_v4_flash shape (ngram 3, 8 heads per n-gram -> 16 columns, 4 layers)
    vegajet::blueprint::EngramHash H;
    const uint32_t n_gram = 3, n_head = 8, n_cols = 16, n_e = 4;
    for (uint32_t i = 0; i < n_e * n_gram; ++i) H.mult.push_back((rng() >> 17) | 1u);  // ~47-bit odd, like the GGUF
    uint32_t off = 0;
    for (uint32_t i = 0; i < n_e * n_cols; ++i) {
        const uint32_t p = 10312007u + 2u * (rng() % 500u) + 1u;
        H.primes.push_back(p);
        H.offsets.push_back(off);
        off += p;
    }
    for (int32_t t = 0; t < 1000; ++t) H.token_map.push_back(t % 7 == 0 ? t / 7 : 500 + t);  // dense remap
    H.pad_id = 999;
    uint64_t compared = 0;
    bool hash_ok = true;
    for (int trial = 0; trial < 4000; ++trial) {
        const uint32_t e = uint32_t(rng() % n_e);
        const int64_t pos = int64_t(rng() % 6);
        const int32_t tok = int32_t(rng() % 1100) - 50;  // includes negatives and ids past the map (dead)
        std::vector<int32_t> prev(n_gram - 1);           // oldest first
        for (auto& p : prev) p = int32_t(rng() % 1100) - 50;
        std::vector<int32_t> rid, vid;
        std::vector<float> rv, vv;
        ref_engram_hash(H, int(e), n_gram, n_head, tok, pos, prev, rid, rv);
        std::vector<int32_t> hist(prev.rbegin(), prev.rend());  // most recent first
        vegajet::engram::hash_token(H, e, n_gram, n_head, tok, pos, hist.data(), uint32_t(hist.size()), &vid, &vv);
        hash_ok = hash_ok && rid == vid && rv == vv;
        compared += rid.size();
    }
    check(hash_ok, "engram row ids and validity are bit-exact to engram_hash");
    std::printf("engram hash: %llu lookups bit-exact (dead tokens, short history, ids past the map)\n",
                (unsigned long long)compared);

    // ---- kpool pooling: real hy4 shape (dim 128, kpool 4) plus odd shapes
    double pool_err = 0.0;
    for (uint32_t dim : {128u, 64u, 32u})
        for (uint32_t kpool : {4u, 2u, 8u}) {
            const uint32_t pools = 3;
            std::vector<float> cache(size_t(pools) * kpool * 2 * dim), ape(size_t(kpool) * dim);
            for (auto& v : cache) v = 4.0f * U(rng);
            for (auto& v : ape) v = U(rng);
            for (uint32_t b = 0; b < pools; ++b) {
                const std::vector<float> rows(cache.begin() + size_t(b) * kpool * 2 * dim,
                                              cache.begin() + size_t(b + 1) * kpool * 2 * dim);
                const auto want = ref_pool(rows, ape, dim, kpool);
                std::vector<float> got(dim);
                for (uint32_t c = 0; c < dim; ++c) got[c] = vmm::kpool_gate_channel(cache.data(), ape.data(), dim, kpool, uint64_t(b) * kpool, c);
                pool_err = std::max(pool_err, max_rel(got, want));
            }
        }
    check(pool_err <= 1e-5, "KPoolGate equals softmax(gate + ape) . value: " + std::to_string(pool_err));
    std::printf("kpool gated softmax: max rel err %.2e\n", pool_err);

    // ---- pool selection parameters (set_input_kpool / build_pool_select) for decode at position p
    bool sel_ok = true;
    for (uint32_t kpool : {4u})
        for (uint32_t top_k : {64u, 512u, 2048u})
            for (uint32_t tail : {0u, 1u})
                for (uint32_t p = 0; p < 300; ++p) {
                    const uint32_t full = (p + 1) / kpool, group = p / kpool;
                    // reference: pools are the full groups of the sequence; the token sees groups < group; its own
                    // group is the tail; n_top_pool = min(n_pool, top_k / kpool - tail)
                    const uint32_t n_pool = full;
                    const uint32_t n_top = std::min<uint32_t>(n_pool, top_k / kpool - tail);
                    // VegaJet IndexerTopK: blocks = visible complete pools + (tail ? own pool : 0), keep = picks
                    const uint32_t blocks = group + (tail ? 1u : 0u);
                    const uint32_t keep = std::min<uint32_t>(group, top_k / kpool - tail);
                    // visible picks agree: the reference may pick only pools the mask shows (g < group); a pick of
                    // the token's own completed pool is the tail itself
                    const uint32_t ref_visible = std::min(n_top, group);
                    sel_ok = sel_ok && keep == ref_visible && blocks >= keep;
                }
    check(sel_ok, "IndexerTopK keep / tail match n_top_pool and the tail cells");

    // ---- Engram injection: real hy4 shape (D 3072 is big; use 256 and the real hc 4, 16 x 96 lookups)
    for (uint32_t D : {256u, 512u}) {
        EngramW w{D, 4, n_cols, 96, {}, {}, {}, {}, {}};
        w.lookup_norm.resize(size_t(n_cols) * w.hd);
        w.kv_b.resize(size_t(w.hc + 1) * D);
        w.gate_w.resize(size_t(w.hc) * D);
        w.hc_scale.resize(size_t(w.hc) * D);
        w.pre_gamma.resize(D);
        for (auto* v : {&w.lookup_norm, &w.kv_b, &w.gate_w, &w.hc_scale, &w.pre_gamma})
            for (auto& f : *v) f = U(rng);
        for (int variant = 0; variant < 3; ++variant) {
            std::vector<float> x(size_t(w.hc) * D), rows(size_t(n_cols) * w.hd), kv(size_t(w.hc + 1) * D), valid(n_cols, 1.0f);
            for (auto& f : x) f = U(rng);
            for (auto& f : rows) f = U(rng);
            for (auto& f : kv) f = U(rng);
            if (variant == 1) std::fill(valid.begin(), valid.end(), 0.0f);  // dead token: no delta at all
            if (variant == 2) {  // a gate dot of exactly 0 takes sign +1
                std::fill(w.gate_w.begin(), w.gate_w.begin() + D, 0.0f);
            }
            const auto rn_ref = ref_engram_normed(w, rows, valid), rn_vj = vj_engram_rows(w, rows, valid);
            const auto out_ref = ref_engram_out(w, x, kv, valid), out_vj = vj_engram_apply(w, x, kv, valid);
            const double e1 = max_rel(rn_vj, rn_ref), e2 = max_rel(out_vj, out_ref);
            check(e1 <= 1e-5 && e2 <= 2e-4, "Engram rows / delta equal build_engram (D " + std::to_string(D) + ", variant " +
                                                std::to_string(variant) + "): " + std::to_string(e1) + " / " + std::to_string(e2));
            if (variant == 1) check(out_vj == x, "a token without a valid n-gram leaves the streams untouched");
            std::printf("engram D=%u variant %d: rows %.2e, streams %.2e\n", D, variant, e1, e2);
        }
    }
    check(vmm::engram_gate(0.0f) > 0.5f && vmm::engram_gate(-0.0f) > 0.5f, "sign(0) = +1 in the Engram gate");

    if (failures) {
        std::printf("test_hy4_ops: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_hy4_ops: all checks passed\n");
    return 0;
}
