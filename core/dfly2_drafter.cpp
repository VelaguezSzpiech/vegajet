// DFly2-B6 block drafter for Hy4-Flash; contract in core/dfly2_drafter.hpp.
#include "core/dfly2_drafter.hpp"

#include "core/kfd_device.hpp"
#include "core/vm_engine.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>

namespace vegajet::dfly2 {
namespace {

bool set_why(std::string* why, const std::string& w) {
    if (why) *why = w;
    return false;
}

// ---- minimal JSON scanning (config.json and the safetensors header are flat, machine-written objects) ----
size_t skip_ws(const std::string& s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    return i;
}
size_t value_end(const std::string& s, size_t i) {  // end of the JSON value starting at i
    i = skip_ws(s, i);
    if (i >= s.size()) return i;
    if (s[i] == '"') {
        for (++i; i < s.size() && s[i] != '"'; ++i)
            if (s[i] == '\\') ++i;
        return i + 1;
    }
    if (s[i] == '{' || s[i] == '[') {
        int depth = 0;
        bool str = false;
        for (; i < s.size(); ++i) {
            if (str) {
                if (s[i] == '\\') ++i;
                else if (s[i] == '"') str = false;
                continue;
            }
            if (s[i] == '"') str = true;
            else if (s[i] == '{' || s[i] == '[') ++depth;
            else if ((s[i] == '}' || s[i] == ']') && --depth == 0) return i + 1;
        }
        return i;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    return i;
}
// Top-level members of the object starting at s[i] == '{': key -> raw value text.
std::map<std::string, std::string> members(const std::string& s, size_t i = 0) {
    std::map<std::string, std::string> out;
    i = skip_ws(s, i);
    if (i >= s.size() || s[i] != '{') return out;
    ++i;
    while (true) {
        i = skip_ws(s, i);
        if (i >= s.size() || s[i] == '}') break;
        if (s[i] != '"') break;
        const size_t k0 = i + 1, k1 = s.find('"', k0);
        if (k1 == std::string::npos) break;
        const std::string key = s.substr(k0, k1 - k0);
        i = skip_ws(s, k1 + 1);
        if (i >= s.size() || s[i] != ':') break;
        const size_t v0 = skip_ws(s, i + 1), v1 = value_end(s, v0);
        out[key] = s.substr(v0, v1 - v0);
        i = skip_ws(s, v1);
        if (i < s.size() && s[i] == ',') ++i;
    }
    return out;
}
std::vector<double> numbers(const std::string& v) {
    std::vector<double> out;
    std::string t;
    for (char c : v) {
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') t += c;
        else if (!t.empty()) {
            out.push_back(std::strtod(t.c_str(), nullptr));
            t.clear();
        }
    }
    if (!t.empty()) out.push_back(std::strtod(t.c_str(), nullptr));
    return out;
}
std::string unquote(const std::string& v) { return v.size() >= 2 && v.front() == '"' ? v.substr(1, v.size() - 2) : v; }

float bf16(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float half_to_f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    float f;
    if (e == 0) f = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) f = m ? NAN : INFINITY;
    else f = std::ldexp(static_cast<float>(m | 1024u), static_cast<int>(e) - 25);
    return s ? -f : f;
}
uint16_t f_to_half(float f) {  // round to nearest even, no NaN payloads needed here
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        m |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t hm = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t hm = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    uint32_t r = static_cast<uint32_t>(e) << 10 | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) ++r;
    return static_cast<uint16_t>(sign | r);
}

// ---- fp32 math for the host model ----
using Vec = std::vector<float>;
void rmsnorm(const float* x, const float* w, float* y, uint32_t n, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}
// y[r] = W[r] . x  (W [rows][cols] row-major), rows of a batch of M inputs (x [M][cols], y [M][rows])
void matmul(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols, uint32_t M) {
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t r = 0; r < rows; ++r) {
            const float* wr = W + uint64_t(r) * cols;
            const float* xm = x + uint64_t(m) * cols;
            float a = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) a += wr[c] * xm[c];
            y[uint64_t(m) * rows + r] = a;
        }
}
float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float siluf(float x) { return x / (1.0f + std::exp(-x)); }
void rope_norm(float* v, uint32_t pos, float theta) {  // 64-dim adjacent pairs
    for (uint32_t i = 0; i < 32; ++i) {
        const double inv = std::pow(double(theta), -double(2 * i) / 64.0), a = double(pos) * inv;
        const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a));
        const float x0 = v[2 * i], x1 = v[2 * i + 1];
        v[2 * i] = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
    }
}

// absorbed MLA for B queries over [ctx | block] keys; q_nope [B][H][192], q_pe [B][H][64] (roped),
// returns o [B][H][256]. Query b has block slot q = b + q0; blk_mode 0 = all block keys, 1 = key j visible iff j <= q.
// rel: [H][16] bias rel[h][q - j] on block keys, or null.
void mla(const Config& c, const float* q_nope, const float* q_pe, const CtxF32& ctx, const float* blat, const float* brot,
         uint32_t nb, uint32_t blk_mode, const float* rel, const float* sink, const float* kvb, uint32_t B, float* o,
         uint32_t q0 = 0) {
    const uint32_t H = c.heads, dn = c.nope, dv = c.vdim, kl = c.kv_lora;
    const float scale = 1.0f / std::sqrt(float(c.nope + c.rope));
    Vec qa(kl), s, lat(kl);
    for (uint32_t b = 0; b < B; ++b)
        for (uint32_t h = 0; h < H; ++h) {
            const float* wk = kvb + uint64_t(h) * (dn + dv) * kl;  // [dn][kl] then [dv][kl]
            const float* qn = q_nope + (uint64_t(b) * H + h) * dn;
            const float* qp = q_pe + (uint64_t(b) * H + h) * 64u;
            std::fill(qa.begin(), qa.end(), 0.0f);
            for (uint32_t n = 0; n < dn; ++n)
                for (uint32_t k = 0; k < kl; ++k) qa[k] += qn[n] * wk[uint64_t(n) * kl + k];
            const uint32_t qs = b + q0, nvis = blk_mode ? std::min(qs + 1u, nb) : nb;
            s.assign(ctx.n + nvis, 0.0f);
            float mx = sink[h];
            for (uint32_t j = 0; j < ctx.n + nvis; ++j) {
                const bool inb = j >= ctx.n;
                const float* lj = inb ? blat + uint64_t(j - ctx.n) * kl : ctx.lat + uint64_t(j) * kl;
                const float* rj = inb ? brot + uint64_t(j - ctx.n) * 64u : ctx.rot + uint64_t(j) * 64u;
                float a = 0.0f;
                for (uint32_t k = 0; k < kl; ++k) a += qa[k] * lj[k];
                for (uint32_t k = 0; k < 64; ++k) a += qp[k] * rj[k];
                a *= scale;
                if (inb && rel) a += rel[h * 16u + std::min(15u, qs - (j - ctx.n))];
                s[j] = a;
                mx = std::max(mx, a);
            }
            double den = std::exp(double(sink[h]) - mx);
            for (auto& v : s) {
                v = static_cast<float>(std::exp(double(v) - mx));
                den += v;
            }
            std::fill(lat.begin(), lat.end(), 0.0f);
            for (uint32_t j = 0; j < ctx.n + nvis; ++j) {
                const bool inb = j >= ctx.n;
                const float* lj = inb ? blat + uint64_t(j - ctx.n) * kl : ctx.lat + uint64_t(j) * kl;
                const float p = static_cast<float>(s[j] / den);
                for (uint32_t k = 0; k < kl; ++k) lat[k] += p * lj[k];
            }
            const float* wv = wk + uint64_t(dn) * kl;
            float* oo = o + (uint64_t(b) * H + h) * dv;
            for (uint32_t v = 0; v < dv; ++v) {
                float a = 0.0f;
                for (uint32_t k = 0; k < kl; ++k) a += lat[k] * wv[uint64_t(v) * kl + k];
                oo[v] = a;
            }
        }
}

// ---- VegaJet Q8 (int8 row-major + FP16 per-32 scale) packing for vj_vm_gemm_q8_kernel ----
void pack_q8(const float* W, uint32_t rows, uint32_t cols, std::vector<int8_t>* q, std::vector<uint16_t>* s) {
    const uint32_t nb = cols / 32u;
    q->resize(uint64_t(rows) * cols);
    s->resize(uint64_t(rows) * nb);
    for (uint64_t r = 0; r < rows; ++r)
        for (uint32_t b = 0; b < nb; ++b) {
            const float* x = W + r * cols + b * 32u;
            float mx = 0.0f;
            for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(x[i]));
            const float d = mx / 127.0f, id = mx > 0.0f ? 127.0f / mx : 0.0f;
            (*s)[r * nb + b] = f_to_half(d);
            for (int i = 0; i < 32; ++i)
                (*q)[r * cols + b * 32u + i] =
                    static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrint(x[i] * id)))));
        }
}

}  // namespace

const char* env_dir() {
    const char* d = std::getenv("VJ_DFLY2");  // VJ_DFLY2_PATH is the documented alias; VJ_DFLY2 wins when both are set
    if (!d || !*d) d = std::getenv("VJ_DFLY2_PATH");
    return d && *d ? d : nullptr;
}

uint32_t env_block_mask() {
    const char* m = std::getenv("VJ_DFLY2_BLOCK_MASK");
    return (m && (std::strcmp(m, "bidir") == 0 || std::strcmp(m, "0") == 0)) ? 0u : 1u;
}

// ---------------------------------------------------------------------------------------------------------------------
bool parse_config(const std::string& json, Config* c, std::string* why) {
    const auto m = members(json);
    const auto num = [&](const char* k, double* v) {
        auto it = m.find(k);
        if (it == m.end()) return false;
        const auto n = numbers(it->second);
        if (n.empty()) return false;
        *v = n[0];
        return true;
    };
    const auto str = [&](const char* k) { auto it = m.find(k); return it == m.end() ? std::string() : unquote(it->second); };
    if (str("model_type") != "hy4_angelspec_draft") return set_why(why, "DFly2: model_type is not hy4_angelspec_draft");
    struct U { const char* k; uint32_t* v; } us[] = {
        {"block_size", &c->block}, {"hidden_size", &c->hidden}, {"num_hidden_layers", &c->layers},
        {"num_attention_heads", &c->heads}, {"q_lora_rank", &c->q_lora}, {"kv_lora_rank", &c->kv_lora},
        {"qk_nope_head_dim", &c->nope}, {"qk_rope_head_dim", &c->rope}, {"v_head_dim", &c->vdim},
        {"num_experts", &c->experts}, {"num_experts_per_tok", &c->topk}, {"moe_intermediate_size", &c->moe_inter},
        {"routed_expert_hidden_size", &c->latent}, {"num_shared_experts", &c->shared},
        {"hidden_correction_intermediate_size", &c->hc_inter}, {"vocab_size", &c->vocab}};
    for (auto& u : us) {
        double v = 0;
        if (!num(u.k, &v) || v < 1) return set_why(why, std::string("DFly2 config: missing ") + u.k);
        *u.v = static_cast<uint32_t>(v);
    }
    double d = 0;
    if (num("rms_norm_eps", &d)) c->eps = static_cast<float>(d);
    if (num("router_scaling_factor", &d)) c->router_scale = static_cast<float>(d);
    if (num("swiglu_limit", &d)) c->swiglu_limit = static_cast<float>(d);
    if (num("mask_token_id", &d)) c->mask_token = static_cast<int32_t>(d);
    if (num("attentive_correction_source_layer", &d)) c->hc_source = static_cast<int32_t>(d);
    c->route_norm = str("route_norm") != "false";
    if (auto it = m.find("rope_parameters"); it != m.end()) {
        const auto rp = members(it->second);
        if (auto t = rp.find("rope_theta"); t != rp.end() && !numbers(t->second).empty())
            c->theta = static_cast<float>(numbers(t->second)[0]);
    }
    if (auto it = m.find("target_kv_layers"); it != m.end()) {
        const auto v = numbers(it->second);
        if (v.size() != 3) return set_why(why, "DFly2 config: target_kv_layers must list 3 layers");
        for (int i = 0; i < 3; ++i) c->kv_layers[i] = static_cast<uint32_t>(v[i]);
    }
    // what this implementation covers (each is a hard requirement of the kernels / reference)
    const bool ok = c->layers == 3 && c->block <= 8 && c->rope == 64 && c->kv_lora == 512 && c->nope + c->rope <= 256 &&
                    c->vdim <= 256 && c->topk <= 8 && c->experts <= 256 && c->shared == 1 && c->hidden % 256 == 0 &&
                    str("mtp_fusion") == "slot0" && str("draft_mlp_type") == "moe" && str("gated_mla") == "true" &&
                    str("attentive_correction") == "true" && str("enable_hidden_correction") == "true" &&
                    str("sample_from_anchor") == "false" && str("attentive_correction_block_mode") == "gated";
    if (!ok) return set_why(why, "DFly2 config: unsupported variant (needs 3 layers, block<=8, slot0 fusion, gated MLA, "
                                 "MoE, gated attentive correction, rope 64, kv_lora 512)");
    if (c->hc_source < -3 || c->hc_source > 2) return set_why(why, "DFly2 config: bad attentive_correction_source_layer");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
SafeTensors::~SafeTensors() {
    if (map_) ::munmap(map_, map_bytes_);
}

bool SafeTensors::open(const std::string& path, std::string* why) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return set_why(why, "DFly2: cannot open " + path);
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        return set_why(why, "DFly2: cannot stat " + path);
    }
    map_bytes_ = static_cast<size_t>(st.st_size);
    map_ = ::mmap(nullptr, map_bytes_, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (map_ == MAP_FAILED) {
        map_ = nullptr;
        return set_why(why, "DFly2: mmap failed for " + path);
    }
    uint64_t n = 0;
    std::memcpy(&n, map_, 8);
    if (n + 8 > map_bytes_) return set_why(why, "DFly2: bad safetensors header");
    const std::string hdr(static_cast<const char*>(map_) + 8, n);
    base_ = 8 + n;
    for (const auto& [k, v] : members(hdr)) {
        if (k == "__metadata__") continue;
        const auto f = members(v);
        Info in;
        in.dtype = unquote(f.count("dtype") ? f.at("dtype") : "");
        for (double x : numbers(f.count("shape") ? f.at("shape") : "")) in.shape.push_back(static_cast<uint64_t>(x));
        const auto off = numbers(f.count("data_offsets") ? f.at("data_offsets") : "");
        if (off.size() != 2) return set_why(why, "DFly2: bad data_offsets for " + k);
        in.off = static_cast<uint64_t>(off[0]);
        in.bytes = static_cast<uint64_t>(off[1] - off[0]);
        if (base_ + in.off + in.bytes > map_bytes_) return set_why(why, "DFly2: tensor out of file: " + k);
        t_[k] = in;
    }
    return true;
}

const SafeTensors::Info* SafeTensors::find(const std::string& name) const {
    auto it = t_.find(name);
    return it == t_.end() ? nullptr : &it->second;
}

std::vector<float> SafeTensors::f32(const std::string& name, uint64_t row0, uint64_t nrows) const {
    const Info* in = find(name);
    if (!in || in->shape.empty()) return {};
    const uint64_t total = std::accumulate(in->shape.begin(), in->shape.end(), uint64_t(1), std::multiplies<uint64_t>());
    const uint64_t row = total / in->shape[0];
    if (!nrows) nrows = in->shape[0] - row0;
    std::vector<float> out(nrows * row);
    const uint8_t* p = static_cast<const uint8_t*>(map_) + base_ + in->off;
    if (in->dtype == "BF16") {
        const uint16_t* u = reinterpret_cast<const uint16_t*>(p) + row0 * row;
        for (uint64_t i = 0; i < out.size(); ++i) out[i] = bf16(u[i]);
    } else if (in->dtype == "F32") {
        std::memcpy(out.data(), reinterpret_cast<const float*>(p) + row0 * row, out.size() * 4);
    } else {
        return {};
    }
    return out;
}

std::map<std::string, std::vector<uint64_t>> expected_shapes(const Config& c) {
    std::map<std::string, std::vector<uint64_t>> e;
    const uint64_t H = c.hidden, nh = c.heads, ql = c.q_lora, kl = c.kv_lora, dn = c.nope, dr = c.rope, dv = c.vdim;
    const uint64_t E = c.experts, I = c.moe_inter, Hr = c.latent, Ic = c.hc_inter;
    const std::string a = "model.hidden_correction.attention.", hc = "model.hidden_correction.";
    e[a + "block_gate.weight"] = {nh, 2 * H};
    e[a + "block_gate_bias"] = {nh, 16};
    e[a + "block_rel_bias"] = {nh, 16};
    e[a + "block_sink"] = {nh};
    e[a + "kv_a_layernorm.weight"] = {kl};
    e[a + "kv_b_proj.weight"] = {nh * (dn + dv), kl};
    e[a + "kv_in.weight"] = {kl + dr, 2 * H};
    e[a + "learnable_sink_param"] = {nh};
    e[a + "o_proj.weight"] = {H, nh * dv};
    e[a + "q_a_layernorm.weight"] = {ql};
    e[a + "q_b_proj.weight"] = {nh * (dn + dr), ql};
    e[a + "q_in.weight"] = {ql, 2 * H};
    e[hc + "down_proj.weight"] = {H, Ic};
    e[hc + "embed_norm.weight"] = {H};
    e[hc + "gate_proj.weight"] = {Ic, 2 * H};
    e[hc + "hidden_norm.weight"] = {H};
    e[hc + "up_proj.weight"] = {Ic, 2 * H};
    e["model.mtp_fusion.eh_proj.weight"] = {H, 2 * H};
    e["model.mtp_fusion.enorm.weight"] = {H};
    e["model.mtp_fusion.gate"] = {H};
    e["model.mtp_fusion.hnorm.weight"] = {H};
    e["model.norm.weight"] = {H};
    for (uint32_t l = 0; l < c.layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        for (const char* n : {"input_layernorm.weight", "post_attention_layernorm.weight", "mlp.combine_output_norm.weight",
                              "self_attn.post_proj_norm.weight"})
            e[p + n] = {H};
        e[p + "mlp.expert_bias"] = {E};
        e[p + "mlp.experts.down_proj"] = {E, Hr, I};
        e[p + "mlp.experts.gate_up_proj"] = {E, 2 * I, Hr};
        e[p + "mlp.gate.weight"] = {E, H};
        e[p + "mlp.routed_expert_down_proj.weight"] = {Hr, H};
        e[p + "mlp.routed_expert_up_proj.weight"] = {H, Hr};
        e[p + "mlp.shared_experts.down_proj.weight"] = {H, I};
        e[p + "mlp.shared_experts.gate_proj.weight"] = {I, H};
        e[p + "mlp.shared_experts.up_proj.weight"] = {I, H};
        e[p + "self_attn.kv_a_layernorm.weight"] = {kl};
        e[p + "self_attn.kv_a_proj_with_mqa.weight"] = {kl + dr, H};
        e[p + "self_attn.kv_b_proj.weight"] = {nh * (dn + dv), kl};
        e[p + "self_attn.learnable_sink_param"] = {nh};
        e[p + "self_attn.linear_gate.weight"] = {nh * dv, H};
        e[p + "self_attn.o_proj.weight"] = {H, nh * dv};
        e[p + "self_attn.q_a_layernorm.weight"] = {ql};
        e[p + "self_attn.q_a_proj.weight"] = {ql, H};
        e[p + "self_attn.q_b_proj.weight"] = {nh * (dn + dr), ql};
    }
    return e;
}

bool validate(const SafeTensors& st, const Config& c, std::string* why) {
    const auto e = expected_shapes(c);
    if (st.tensors().size() != e.size())
        return set_why(why, "DFly2: " + std::to_string(st.tensors().size()) + " tensors, expected " + std::to_string(e.size()));
    for (const auto& [k, shp] : e) {
        const auto* in = st.find(k);
        if (!in) return set_why(why, "DFly2: missing tensor " + k);
        if (in->shape != shp) return set_why(why, "DFly2: shape mismatch for " + k);
        if (in->dtype != "BF16" && in->dtype != "F32") return set_why(why, "DFly2: unsupported dtype for " + k);
    }
    return true;
}

void Q8Rows::row_f32(uint64_t r, float* out) const {
    const uint8_t* p = data + r * (cols / 32u) * 34u;
    for (uint64_t b = 0; b < cols / 32u; ++b, p += 34) {
        uint16_t d;
        std::memcpy(&d, p, 2);
        const float s = half_to_f(d);
        for (int i = 0; i < 32; ++i) out[b * 32u + i] = s * static_cast<float>(static_cast<int8_t>(p[2 + i]));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
bool HostModel::load(const std::string& dir, std::string* why) {
    std::ifstream f(dir + "/config.json");
    if (!f) return set_why(why, "DFly2: no config.json in " + dir);
    std::stringstream ss;
    ss << f.rdbuf();
    if (!parse_config(ss.str(), &cfg_, why)) return false;
    if (!st_.open(dir + "/model.safetensors", why)) return false;
    return validate(st_, cfg_, why);
}

const std::vector<float>& HostModel::w(const std::string& name) const {
    auto it = cache_.find(name);
    if (it != cache_.end()) return it->second;
    return cache_.emplace(name, st_.f32(name)).first->second;
}

bool HostModel::draft(const float* eb, const float* e_prev, const float* h, uint32_t p, const CtxF32* ctx,
                      const Q8Rows& head, const Q8Rows& embd, int32_t* out, std::vector<float>* logits,
                      std::string* why, uint32_t head_rows, uint32_t blk_mode) const {
    const Config& c = cfg_;
    const uint32_t B = c.block, D = c.hidden, H = c.heads, dn = c.nope, dq = c.nope + c.rope, dv = c.vdim, kl = c.kv_lora;
    const uint32_t V = head_rows ? std::min(head_rows, c.vocab) : c.vocab;
    if (!head.data || head.cols != D || head.rows < V) return set_why(why, "DFly2: target LM head not bound");
    if (!embd.data || embd.cols != D || embd.rows < V) return set_why(why, "DFly2: target token_embd not bound");
    // ---- stage 1: x0 = mtp_fusion(e0, h), x_i = emb(MASK); three draft layers over all slots in parallel
    Vec x(eb, eb + uint64_t(B) * D), t1(uint64_t(2) * D), t2(D);
    rmsnorm(eb, w("model.mtp_fusion.enorm.weight").data(), t1.data(), D, c.eps);
    rmsnorm(h, w("model.mtp_fusion.hnorm.weight").data(), t1.data() + D, D, c.eps);
    matmul(w("model.mtp_fusion.eh_proj.weight").data(), t1.data(), t2.data(), D, 2 * D, 1);
    const auto& g = w("model.mtp_fusion.gate");
    for (uint32_t i = 0; i < D; ++i) x[i] = eb[i] + g[i] * t2[i];
    for (uint32_t l = 0; l < c.layers; ++l) {
        const std::string pf = "model.layers." + std::to_string(l) + ".", a = pf + "self_attn.", mp = pf + "mlp.";
        Vec hn(uint64_t(B) * D), qa(uint64_t(B) * c.q_lora), q(uint64_t(B) * H * dq), kv(uint64_t(B) * (kl + 64)),
            gate(uint64_t(B) * H * dv), blat(uint64_t(B) * kl), brot(uint64_t(B) * 64), qn(uint64_t(B) * H * dn),
            qp(uint64_t(B) * H * 64), o(uint64_t(B) * H * dv), op(uint64_t(B) * D), tmp(D);
        for (uint32_t b = 0; b < B; ++b)
            rmsnorm(x.data() + uint64_t(b) * D, w(pf + "input_layernorm.weight").data(), hn.data() + uint64_t(b) * D, D, c.eps);
        matmul(w(a + "q_a_proj.weight").data(), hn.data(), qa.data(), c.q_lora, D, B);
        for (uint32_t b = 0; b < B; ++b)
            rmsnorm(qa.data() + uint64_t(b) * c.q_lora, w(a + "q_a_layernorm.weight").data(),
                    qa.data() + uint64_t(b) * c.q_lora, c.q_lora, c.eps);
        matmul(w(a + "q_b_proj.weight").data(), qa.data(), q.data(), H * dq, c.q_lora, B);
        matmul(w(a + "kv_a_proj_with_mqa.weight").data(), hn.data(), kv.data(), kl + 64, D, B);
        matmul(w(a + "linear_gate.weight").data(), hn.data(), gate.data(), H * dv, D, B);
        for (uint32_t b = 0; b < B; ++b) {
            rmsnorm(kv.data() + uint64_t(b) * (kl + 64), w(a + "kv_a_layernorm.weight").data(), blat.data() + uint64_t(b) * kl,
                    kl, c.eps);
            std::memcpy(brot.data() + uint64_t(b) * 64, kv.data() + uint64_t(b) * (kl + 64) + kl, 64 * 4);
            rope_norm(brot.data() + uint64_t(b) * 64, p + b, c.theta);
            for (uint32_t hh = 0; hh < H; ++hh) {
                const float* qr = q.data() + (uint64_t(b) * H + hh) * dq;
                std::memcpy(qn.data() + (uint64_t(b) * H + hh) * dn, qr, dn * 4);
                float* pe = qp.data() + (uint64_t(b) * H + hh) * 64;
                std::memcpy(pe, qr + dn, 64 * 4);
                rope_norm(pe, p + b, c.theta);
            }
        }
        mla(c, qn.data(), qp.data(), ctx[l], blat.data(), brot.data(), B, blk_mode ? 1u : 0u, nullptr,
            w(a + "learnable_sink_param").data(), w(a + "kv_b_proj.weight").data(), B, o.data());
        for (size_t i = 0; i < o.size(); ++i) o[i] *= sigmoidf(gate[i]);
        matmul(w(a + "o_proj.weight").data(), o.data(), op.data(), D, H * dv, B);
        for (uint32_t b = 0; b < B; ++b) {
            rmsnorm(op.data() + uint64_t(b) * D, w(a + "post_proj_norm.weight").data(), tmp.data(), D, c.eps);
            for (uint32_t i = 0; i < D; ++i) x[uint64_t(b) * D + i] += tmp[i];
        }
        // latent MoE
        Vec mm(uint64_t(B) * D), logit(uint64_t(B) * c.experts), r(uint64_t(B) * c.latent), acc(uint64_t(B) * c.latent, 0.0f),
            ru(uint64_t(B) * D), sg(uint64_t(B) * c.moe_inter), su(uint64_t(B) * c.moe_inter), sd(uint64_t(B) * D);
        for (uint32_t b = 0; b < B; ++b)
            rmsnorm(x.data() + uint64_t(b) * D, w(pf + "post_attention_layernorm.weight").data(), mm.data() + uint64_t(b) * D, D,
                    c.eps);
        matmul(w(mp + "gate.weight").data(), mm.data(), logit.data(), c.experts, D, B);
        matmul(w(mp + "routed_expert_down_proj.weight").data(), mm.data(), r.data(), c.latent, D, B);
        const auto& eb2 = w(mp + "expert_bias");
        for (uint32_t b = 0; b < B; ++b) {
            std::vector<float> sc(c.experts);
            for (uint32_t k = 0; k < c.experts; ++k) sc[k] = sigmoidf(logit[uint64_t(b) * c.experts + k]);
            std::vector<uint32_t> idx(c.experts);
            std::iota(idx.begin(), idx.end(), 0u);
            std::stable_sort(idx.begin(), idx.end(), [&](uint32_t i, uint32_t j) { return sc[i] + eb2[i] > sc[j] + eb2[j]; });
            float tot = 0.0f;
            for (uint32_t k = 0; k < c.topk; ++k) tot += sc[idx[k]];
            const float inv = c.route_norm ? c.router_scale / std::max(tot, 6.103515625e-5f) : c.router_scale;
            for (uint32_t k = 0; k < c.topk; ++k) {
                const uint32_t ex = idx[k];
                const auto gu = st_.f32(mp + "experts.gate_up_proj", ex, 1);  // [2I][Hr]
                const auto dw = st_.f32(mp + "experts.down_proj", ex, 1);     // [Hr][I]
                Vec t(2 * c.moe_inter), y(c.latent);
                matmul(gu.data(), r.data() + uint64_t(b) * c.latent, t.data(), 2 * c.moe_inter, c.latent, 1);
                for (uint32_t i = 0; i < c.moe_inter; ++i) {
                    const float gg = std::min(t[i], c.swiglu_limit);
                    const float uu = std::max(-c.swiglu_limit, std::min(c.swiglu_limit, t[c.moe_inter + i]));
                    t[i] = siluf(gg) * uu;
                }
                matmul(dw.data(), t.data(), y.data(), c.latent, c.moe_inter, 1);
                const float wk = sc[ex] * inv;
                for (uint32_t i = 0; i < c.latent; ++i) acc[uint64_t(b) * c.latent + i] += wk * y[i];
            }
        }
        matmul(w(mp + "routed_expert_up_proj.weight").data(), acc.data(), ru.data(), D, c.latent, B);
        matmul(w(mp + "shared_experts.gate_proj.weight").data(), mm.data(), sg.data(), c.moe_inter, D, B);
        matmul(w(mp + "shared_experts.up_proj.weight").data(), mm.data(), su.data(), c.moe_inter, D, B);
        for (size_t i = 0; i < sg.size(); ++i) sg[i] = siluf(sg[i]) * su[i];
        matmul(w(mp + "shared_experts.down_proj.weight").data(), sg.data(), sd.data(), D, c.moe_inter, B);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t i = 0; i < D; ++i) tmp[i] = ru[uint64_t(b) * D + i] + sd[uint64_t(b) * D + i];
            rmsnorm(tmp.data(), w(mp + "combine_output_norm.weight").data(), tmp.data(), D, c.eps);
            for (uint32_t i = 0; i < D; ++i) x[uint64_t(b) * D + i] += tmp[i];
        }
    }
    // ---- stage 2: hidden correction after the layers, sequential over slots i = 1..B-1.
    // Row j of the correction block: he_j = [rms(x_j)*hidden_norm ; rms(emb(t_j))*embed_norm], t_j = token at p+j-1
    // (t_0 = token p-1, t_1 = anchor, t_j = draft_{j-1}). Prefix keys of row j depend on he_j only, so they are
    // computed once when t_j is known; slot i queries rows 0..i.
    const std::string hc = "model.hidden_correction.", a = hc + "attention.";
    Vec emb(uint64_t(B) * D), he(uint64_t(B) * 2 * D), blat(uint64_t(B) * kl), brot(uint64_t(B) * 64), kv(kl + 64);
    std::memcpy(emb.data(), e_prev, uint64_t(D) * 4);
    std::memcpy(emb.data() + D, eb, uint64_t(D) * 4);
    const auto& rel = w(a + "block_rel_bias");
    const auto& gb = w(a + "block_gate_bias");
    const auto add_row = [&](uint32_t j) {
        float* hj = he.data() + uint64_t(j) * 2 * D;
        rmsnorm(x.data() + uint64_t(j) * D, w(hc + "hidden_norm.weight").data(), hj, D, c.eps);
        rmsnorm(emb.data() + uint64_t(j) * D, w(hc + "embed_norm.weight").data(), hj + D, D, c.eps);
        matmul(w(a + "kv_in.weight").data(), hj, kv.data(), kl + 64, 2 * D, 1);
        rmsnorm(kv.data(), w(a + "kv_a_layernorm.weight").data(), blat.data() + uint64_t(j) * kl, kl, c.eps);
        std::memcpy(brot.data() + uint64_t(j) * 64, kv.data() + kl, 64 * 4);
        rope_norm(brot.data() + uint64_t(j) * 64, p + j, c.theta);
    };
    if (logits) logits->assign(uint64_t(B - 1) * V, 0.0f);
    Vec gu(c.hc_inter), up(c.hc_inter), mlp(D), qa(c.q_lora), q(uint64_t(H) * dq), qn(uint64_t(H) * dn), qp(uint64_t(H) * 64),
        bg(H), oc(uint64_t(H) * dv), ob(uint64_t(H) * dv), att(D), y(D), row(D);
    const CtxF32 none{};
    add_row(0);
    for (uint32_t i = 1; i < B; ++i) {
        add_row(i);
        const float* hi = he.data() + uint64_t(i) * 2 * D;
        matmul(w(hc + "gate_proj.weight").data(), hi, gu.data(), c.hc_inter, 2 * D, 1);
        matmul(w(hc + "up_proj.weight").data(), hi, up.data(), c.hc_inter, 2 * D, 1);
        for (uint32_t k = 0; k < c.hc_inter; ++k) gu[k] = siluf(gu[k]) * up[k];
        matmul(w(hc + "down_proj.weight").data(), gu.data(), mlp.data(), D, c.hc_inter, 1);
        matmul(w(a + "q_in.weight").data(), hi, qa.data(), c.q_lora, 2 * D, 1);
        rmsnorm(qa.data(), w(a + "q_a_layernorm.weight").data(), qa.data(), c.q_lora, c.eps);
        matmul(w(a + "q_b_proj.weight").data(), qa.data(), q.data(), H * dq, c.q_lora, 1);
        for (uint32_t hh = 0; hh < H; ++hh) {
            std::memcpy(qn.data() + uint64_t(hh) * dn, q.data() + uint64_t(hh) * dq, dn * 4);
            std::memcpy(qp.data() + uint64_t(hh) * 64, q.data() + uint64_t(hh) * dq + dn, 64 * 4);
            rope_norm(qp.data() + uint64_t(hh) * 64, p + i, c.theta);
        }
        matmul(w(a + "block_gate.weight").data(), hi, bg.data(), H, 2 * D, 1);
        mla(c, qn.data(), qp.data(), ctx[c.layers], nullptr, nullptr, 0, 0, nullptr, w(a + "learnable_sink_param").data(),
            w(a + "kv_b_proj.weight").data(), 1, oc.data());
        mla(c, qn.data(), qp.data(), none, blat.data(), brot.data(), i + 1, 1, rel.data(), w(a + "block_sink").data(),
            w(a + "kv_b_proj.weight").data(), 1, ob.data(), i);
        for (uint32_t hh = 0; hh < H; ++hh) {
            const float gg = sigmoidf(bg[hh] + gb[hh * 16u + i]);
            for (uint32_t v = 0; v < dv; ++v) oc[uint64_t(hh) * dv + v] += gg * ob[uint64_t(hh) * dv + v];
        }
        matmul(w(a + "o_proj.weight").data(), oc.data(), att.data(), D, H * dv, 1);
        for (uint32_t k = 0; k < D; ++k) y[k] = x[uint64_t(i) * D + k] + mlp[k] + att[k];
        rmsnorm(y.data(), w("model.norm.weight").data(), y.data(), D, c.eps);
        float best = -INFINITY;
        int32_t arg = 0;
        for (uint32_t v = 0; v < V; ++v) {
            head.row_f32(v, row.data());
            float s2 = 0.0f;
            for (uint32_t k = 0; k < D; ++k) s2 += row[k] * y[k];
            if (logits) (*logits)[uint64_t(i - 1) * V + v] = s2;
            if (s2 > best) {
                best = s2;
                arg = static_cast<int32_t>(v);
            }
        }
        out[i - 1] = arg;
        if (i + 1 < B) embd.row_f32(static_cast<uint64_t>(arg), emb.data() + uint64_t(i + 1) * D);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU drafter
namespace {
struct Args {  // kernarg packer (natural alignment, as the engine's ArgPack)
    vmengine::BatchDispatch d{};
    uint32_t off = 0;
    template <class T>
    Args& operator()(T v) {
        const uint32_t a = static_cast<uint32_t>(alignof(T));
        off = (off + a - 1u) & ~(a - 1u);
        std::memcpy(d.kernarg + off, &v, sizeof(T));
        off += sizeof(T);
        return *this;
    }
};
}  // namespace

void GpuDrafter::quant(std::vector<vmengine::BatchDispatch>& d, uint64_t x, uint64_t q, uint64_t s, uint32_t M,
                       uint32_t cols) const {
    Args a;
    a(x)(q)(s)(M)(cols)(0u);
    a.d.kernel_object = tb_.quant;
    a.d.grid_x = ((M * (cols / 32u) + 7u) / 8u) * 256u;
    a.d.kernarg_bytes = a.off;
    d.push_back(a.d);
}

void GpuDrafter::gemm(std::vector<vmengine::BatchDispatch>& d, const Q8& w, uint64_t xq, uint64_t xs, uint64_t y,
                      uint32_t M) const {
    Args a;
    a(w.w)(w.s)(xq)(xs)(y)(w.rows)(w.cols)(M);
    a.d.kernel_object = tb_.gemm_q8;
    a.d.grid_x = ((w.rows + 7u) / 8u) * 256u;
    a.d.grid_y = (M + 3u) / 4u;
    a.d.kernarg_bytes = a.off;
    d.push_back(a.d);
}

bool GpuDrafter::init(vmengine::Backend& be, uint32_t rank, const HostModel& m, const TargetBind& tb, std::string* why) {
    cfg_ = m.cfg();
    rank_ = rank;
    tb_ = tb;
    const Config& c = cfg_;
    if (!tb.gemm_q8 || !tb.quant) return set_why(why, "DFly2: vj_vm_gemm_q8 / quant_batch kernels unavailable");
    if (!tb.head.data || tb.head.cols != c.hidden) return set_why(why, "DFly2: target output.weight (Q8_0) not bound");
    if (!tb.embd.data || tb.embd.cols != c.hidden) return set_why(why, "DFly2: target token_embd (Q8_0) not bound");
    head_rows_ = tb.head_rows ? std::min<uint32_t>(tb.head_rows, c.vocab) : c.vocab;
    if (tb.head.rows < head_rows_ || tb.embd.rows < c.vocab) return set_why(why, "DFly2: target vocab smaller than config");
    for (const char* k : {"vj_dfly2_rms_kernel", "vj_dfly2_concat_norm_kernel", "vj_dfly2_rope_kernel",
                          "vj_dfly2_head_gemm_kernel", "vj_dfly2_mla_attn_kernel", "vj_dfly2_router_kernel",
                          "vj_dfly2_expert_q8_kernel", "vj_dfly2_swiglu_kernel", "vj_dfly2_moe_combine_kernel",
                          "vj_dfly2_hc_mix_kernel", "vj_dfly2_add3_kernel", "vj_dfly2_embed_q8_kernel",
                          "vj_dfly2_argmax_kernel"}) {
        uint64_t ko = 0;
        if (!be.kernel(rank, k, &ko, why)) return false;
        k_[k] = ko;
    }
    {  // the mla_attn kernarg ABI this host code packs (trailing ctx_rot_split): refuse a stale code object
        uint64_t ko = 0;
        std::string kw;
        if (!be.kernel(rank, "vj_dfly2_abi_rotsplit_v1", &ko, &kw) || !ko)
            return set_why(why, "DFly2: vj_dfly2_hy4.hsaco predates the split-half rope-key ABI (no vj_dfly2_abi_rotsplit_v1); "
                                "rebuild it from ops/kernels/vj_dfly2_hy4.hip");
    }
    auto& arena = be.arena(rank);
    const auto up = [&](const void* src, uint64_t bytes, kfd::Tier tier, uint64_t* va) {
        *va = arena.alloc(std::max<uint64_t>(bytes, 256), 256, tier);
        if (!*va) return set_why(why, "DFly2: out of device memory (" + std::to_string(bytes) + " B)");
        weight_bytes_ += bytes;
        return be.upload(rank, *va, src, bytes, why);
    };
    const auto q8 = [&](const std::vector<float>& W, uint32_t rows, uint32_t cols, Q8* out) {
        std::vector<int8_t> q;
        std::vector<uint16_t> s;
        pack_q8(W.data(), rows, cols, &q, &s);
        out->rows = rows;
        out->cols = cols;
        return up(q.data(), q.size(), kfd::Tier::COLD, &out->w) && up(s.data(), s.size() * 2, kfd::Tier::COLD, &out->s);
    };
    const auto f32 = [&](const std::string& n, uint64_t* va) {
        const auto v = m.st().f32(n);
        return !v.empty() && up(v.data(), v.size() * 4, kfd::Tier::COLD, va);
    };
    const auto cat = [](std::vector<float> a, const std::vector<float>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    // FP16 per-head MLA matrices from kv_b [H][(dn + dv)][kl]: W_kb [H][dn][kl], W_vb^T [H][kl][dv]
    const auto mla_w = [&](const std::string& n, uint64_t* kb, uint64_t* vbt) {
        const auto w = m.st().f32(n);
        const uint32_t H = c.heads, dn = c.nope, dv = c.vdim, kl = c.kv_lora;
        std::vector<uint16_t> k(uint64_t(H) * dn * kl), v(uint64_t(H) * kl * dv);
        for (uint32_t h = 0; h < H; ++h) {
            const float* base = w.data() + uint64_t(h) * (dn + dv) * kl;
            for (uint32_t n2 = 0; n2 < dn; ++n2)
                for (uint32_t j = 0; j < kl; ++j) k[(uint64_t(h) * dn + n2) * kl + j] = f_to_half(base[uint64_t(n2) * kl + j]);
            for (uint32_t vv = 0; vv < dv; ++vv)
                for (uint32_t j = 0; j < kl; ++j)
                    v[(uint64_t(h) * kl + j) * dv + vv] = f_to_half(base[uint64_t(dn + vv) * kl + j]);
        }
        return up(k.data(), k.size() * 2, kfd::Tier::COLD, kb) && up(v.data(), v.size() * 2, kfd::Tier::COLD, vbt);
    };
    const uint32_t D = c.hidden, H = c.heads, dq = c.nope + c.rope, dv = c.vdim, kl = c.kv_lora, E = c.experts,
                   I = c.moe_inter, Hr = c.latent, Ic = c.hc_inter;
    const auto& st = m.st();
    // mtp fusion + head
    if (!q8(st.f32("model.mtp_fusion.eh_proj.weight"), D, 2 * D, &eh_) || !f32("model.mtp_fusion.enorm.weight", &f_enorm_) ||
        !f32("model.mtp_fusion.hnorm.weight", &f_hnorm_) || !f32("model.mtp_fusion.gate", &f_gate_) ||
        !f32("model.norm.weight", &final_norm_))
        return false;
    {  // target LM head rows [0, head_rows): a Q8 copy on this rank (the target's output.weight is row-sharded across ranks)
        const uint64_t V = head_rows_, nb = D / 32u;
        std::vector<int8_t> q(V * D);
        std::vector<uint16_t> s(V * nb);
        for (uint64_t r = 0; r < V; ++r) {
            const uint8_t* p = tb.head.data + r * nb * 34u;
            for (uint64_t b = 0; b < nb; ++b, p += 34) {
                std::memcpy(&s[r * nb + b], p, 2);
                std::memcpy(&q[r * D + b * 32u], p + 2, 32);
            }
        }
        lm_.rows = static_cast<uint32_t>(V);
        lm_.cols = D;
        if (!up(q.data(), q.size(), kfd::Tier::COLD, &lm_.w) || !up(s.data(), s.size() * 2, kfd::Tier::COLD, &lm_.s))
            return false;
    }
    {  // token_embd rows [0, head_rows) as raw ggml Q8_0 (drafted tokens are < head_rows) + 3 per-block staging rows
       // (anchor, MASK, token p-1) + the 8 gather ids, all refreshed by one small upload per block
        row_bytes_ = uint64_t(D / 32u) * 34u;
        const uint64_t tbl = row_bytes_ * head_rows_, tail = row_bytes_ * 3u + 32u;
        table_ = arena.alloc(tbl + tail, 256, kfd::Tier::COLD);
        if (!table_) return set_why(why, "DFly2: out of device memory for the embedding table");
        weight_bytes_ += tbl + tail;
        if (!be.upload(rank, table_, tb.embd.data, tbl, why)) return false;
        stage_ = table_ + tbl;
        tok_ = stage_ + row_bytes_ * 3u;
    }
    // hidden correction
    {
        const std::string hc = "model.hidden_correction.", a = hc + "attention.";
        if (!q8(cat(st.f32(hc + "gate_proj.weight"), st.f32(hc + "up_proj.weight")), 2 * Ic, 2 * D, &hc_gu_) ||
            !q8(st.f32(hc + "down_proj.weight"), D, Ic, &hc_down_) || !q8(st.f32(a + "q_in.weight"), c.q_lora, 2 * D, &hc_qin_) ||
            !q8(st.f32(a + "kv_in.weight"), kl + 64, 2 * D, &hc_kvin_) ||
            !q8(st.f32(a + "block_gate.weight"), H, 2 * D, &hc_bgate_) ||
            !q8(st.f32(a + "q_b_proj.weight"), H * dq, c.q_lora, &hc_qb_) || !q8(st.f32(a + "o_proj.weight"), D, H * dv, &hc_o_) ||
            !mla_w(a + "kv_b_proj.weight", &hc_wkb_, &hc_wvbt_) || !f32(a + "q_a_layernorm.weight", &hc_qa_norm_) ||
            !f32(a + "kv_a_layernorm.weight", &hc_kva_norm_) || !f32(a + "learnable_sink_param", &hc_sink_) ||
            !f32(a + "block_sink", &hc_bsink_) || !f32(a + "block_rel_bias", &hc_rel_) ||
            !f32(a + "block_gate_bias", &hc_gbias_) || !f32(hc + "hidden_norm.weight", &hc_hnorm_) ||
            !f32(hc + "embed_norm.weight", &hc_enorm_))
            return false;
    }
    for (uint32_t l = 0; l < 3; ++l) {
        const std::string pf = "model.layers." + std::to_string(l) + ".", a = pf + "self_attn.", mp = pf + "mlp.";
        Layer& L = L_[l];
        if (!q8(st.f32(a + "q_a_proj.weight"), c.q_lora, D, &L.q_a) || !q8(st.f32(a + "kv_a_proj_with_mqa.weight"), kl + 64, D, &L.kv_a) ||
            !q8(st.f32(a + "linear_gate.weight"), H * dv, D, &L.gate) || !q8(st.f32(a + "q_b_proj.weight"), H * dq, c.q_lora, &L.q_b) ||
            !q8(st.f32(a + "o_proj.weight"), D, H * dv, &L.o) || !mla_w(a + "kv_b_proj.weight", &L.w_kb, &L.w_vbt) ||
            !q8(st.f32(mp + "routed_expert_down_proj.weight"), Hr, D, &L.rdown) ||
            !q8(st.f32(mp + "routed_expert_up_proj.weight"), D, Hr, &L.rup) ||
            !q8(cat(st.f32(mp + "shared_experts.gate_proj.weight"), st.f32(mp + "shared_experts.up_proj.weight")), 2 * I, D,
                &L.sh_gu) ||
            !q8(st.f32(mp + "shared_experts.down_proj.weight"), D, I, &L.sh_down) ||
            !f32(pf + "input_layernorm.weight", &L.in_norm) || !f32(a + "q_a_layernorm.weight", &L.qa_norm) ||
            !f32(a + "kv_a_layernorm.weight", &L.kva_norm) || !f32(a + "post_proj_norm.weight", &L.post_proj) ||
            !f32(pf + "post_attention_layernorm.weight", &L.post_attn) || !f32(mp + "combine_output_norm.weight", &L.combine) ||
            !f32(a + "learnable_sink_param", &L.sink) || !f32(mp + "gate.weight", &L.router) || !f32(mp + "expert_bias", &L.ebias))
            return false;
        // experts: one Q8 image per tensor, expert-major ([E][rows][cols] int8, [E][rows][cols/32] FP16)
        for (int which = 0; which < 2; ++which) {
            const std::string n = mp + (which ? "experts.down_proj" : "experts.gate_up_proj");
            const uint32_t rows = which ? Hr : 2 * I, cols = which ? I : Hr;
            Q8& dst = which ? L.exp_down : L.exp_gu;
            dst.rows = rows;
            dst.cols = cols;
            const uint64_t qb = uint64_t(rows) * cols, sb = uint64_t(rows) * (cols / 32u) * 2u;
            dst.w = arena.alloc(qb * E, 256, kfd::Tier::COLD);
            dst.s = arena.alloc(sb * E, 256, kfd::Tier::COLD);
            if (!dst.w || !dst.s) return set_why(why, "DFly2: out of device memory for experts");
            for (uint32_t e = 0; e < E; ++e) {
                std::vector<int8_t> q;
                std::vector<uint16_t> s;
                const auto W = st.f32(n, e, 1);
                pack_q8(W.data(), rows, cols, &q, &s);
                if (!be.upload(rank, dst.w + e * qb, q.data(), qb, why) || !be.upload(rank, dst.s + e * sb, s.data(), sb, why))
                    return false;
            }
            weight_bytes_ += (qb + sb) * E;
        }
    }
    // scratch
    const uint32_t B = c.block, P = B * c.topk, maxw = std::max<uint32_t>({2 * D, 2 * Ic, H * dq, H * dv, 2 * I});
    struct S { uint64_t* va; uint64_t bytes; } sc[] = {
        {&E_, 4ull * B * D}, {&X_, 4ull * B * D}, {&A_, 4ull * B * maxw}, {&AQ_, 1ull * P * maxw}, {&AS_, 4ull * P * (maxw / 32)},
        {&QA_, 4ull * B * c.q_lora}, {&Q_, 4ull * B * H * dq}, {&KV_, 4ull * B * (kl + 64)}, {&G_, 4ull * B * H * dv},
        {&BLAT_, 4ull * B * kl}, {&BROT_, 4ull * B * 64}, {&QABS_, 4ull * B * H * kl}, {&LAT_, 4ull * B * H * kl},
        {&LAT2_, 4ull * B * H * kl}, {&O_, 4ull * B * H * dv}, {&O2_, 4ull * B * H * dv}, {&OP_, 4ull * B * D},
        {&MM_, 4ull * B * D}, {&IDS_, 4ull * P}, {&WTS_, 4ull * P}, {&R_, 4ull * B * Hr}, {&GUE_, 4ull * P * 2 * I},
        {&AE_, 4ull * P * I}, {&YE_, 4ull * P * Hr}, {&MC_, 4ull * B * Hr}, {&RU_, 4ull * B * D}, {&SGU_, 4ull * B * 2 * I},
        {&SD_, 4ull * B * D}, {&HE_, 4ull * B * 2 * D}, {&GU_, 4ull * B * 2 * Ic}, {&ACT_, 4ull * B * Ic}, {&MLP_, 4ull * B * D},
        {&BG_, 4ull * B * H}, {&FUS_, 4ull * 2 * D}, {&FUSED_, 4ull * D}, {&LOG_, 4ull * head_rows_}, {&OUT_, 4ull * B},
        {&EMB_, 4ull * B * D}, {&Y_, 4ull * D}};
    for (auto& s : sc) {
        *s.va = arena.alloc(s.bytes, 256, kfd::Tier::HOT);
        if (!*s.va) return set_why(why, "DFly2: out of device memory for scratch");
    }
    return true;
}

bool GpuDrafter::draft(vmengine::Backend& be, int32_t prev_tok, int32_t anchor, uint64_t h_va, uint32_t p, int32_t* out,
                       std::string* why) {
    const Config& c = cfg_;
    const uint32_t B = c.block, D = c.hidden, H = c.heads, dn = c.nope, dq = c.nope + c.rope, dv = c.vdim, kl = c.kv_lora,
                   I = c.moe_inter, Hr = c.latent, Ic = c.hc_inter, P = B * c.topk;
    const float l2t = std::log2(c.theta), scale = 1.0f / std::sqrt(float(dq));
    if (prev_tok < 0 || anchor < 0 || uint32_t(prev_tok) >= tb_.embd.rows || uint32_t(anchor) >= tb_.embd.rows)
        return set_why(why, "DFly2: token id out of range");
    {   // staging rows (anchor, MASK, prev) + gather ids, one upload
        std::vector<uint8_t> st(row_bytes_ * 3u + 32u);
        const int32_t src[3] = {anchor, c.mask_token, prev_tok};
        for (int r = 0; r < 3; ++r) std::memcpy(st.data() + r * row_bytes_, tb_.embd.data + uint64_t(src[r]) * row_bytes_, row_bytes_);
        const int32_t S = static_cast<int32_t>(head_rows_);
        const int32_t ids[8] = {S, S + 1, S + 1, S + 1, S + 1, S + 1, S + 2, S};  // X rows 0..5 | EMB rows 0, 1
        std::memcpy(st.data() + row_bytes_ * 3u, ids, 32);
        if (!be.upload(rank_, stage_, st.data(), st.size(), why)) return false;
    }
    std::vector<vmengine::BatchDispatch> d;
    d.reserve(256);
    const auto K = [&](const char* name, uint32_t grid_x_wg, uint32_t grid_y = 1) {
        Args a;
        a.d.kernel_object = k_.at(name);
        a.d.grid_x = grid_x_wg * 256u;
        a.d.grid_y = grid_y;
        return a;
    };
    const auto push = [&](Args& a) {
        a.d.kernarg_bytes = a.off;
        d.push_back(a.d);
    };
    const auto rms2 = [&](uint64_t x, uint64_t x2, uint64_t w, uint64_t y, uint32_t rows, uint32_t cols, uint32_t xs,
                          uint32_t ys, uint32_t mode) {
        Args a = K("vj_dfly2_rms_kernel", rows);
        a(x)(x2)(w)(y)(cols)(xs)(ys)(c.eps)(mode);
        push(a);
    };
    const auto rms = [&](uint64_t x, uint64_t w, uint64_t y, uint32_t rows, uint32_t cols, uint32_t xs, uint32_t ys,
                         uint32_t mode) { rms2(x, 0, w, y, rows, cols, xs, ys, mode); };
    const auto rope = [&](uint64_t in, uint64_t o, uint32_t rows, uint32_t heads, uint32_t ir, uint32_t ih, uint32_t orw,
                          uint32_t oh, uint32_t pos0) {
        Args a = K("vj_dfly2_rope_kernel", (rows * heads * 32u + 255u) / 256u);
        a(in)(o)(rows)(heads)(ir)(ih)(orw)(oh)(pos0)(l2t);
        push(a);
    };
    const auto head_gemm = [&](uint64_t W, uint64_t x, uint64_t y, uint64_t gate, uint32_t n_in, uint32_t n_out, uint32_t xb,
                               uint32_t xh, uint32_t rows) {
        Args a = K("vj_dfly2_head_gemm_kernel", H * ((n_out + 255u) / 256u));
        a(W)(x)(y)(gate)(H)(rows)(n_in)(n_out)(xb)(xh);
        push(a);
    };
    const auto attn = [&](uint32_t nq, uint32_t q0, uint64_t lat, uint64_t rot, uint32_t n_ctx, uint64_t blat, uint64_t brot,
                          uint32_t n_blk, uint32_t mode, uint64_t rel, uint64_t sink, uint64_t outl) {
        Args a = K("vj_dfly2_mla_attn_kernel", H * nq);
        a(QABS_)(Q_ + 4ull * dn)(H * dq)(dq)(lat)(rot)(n_ctx)(blat)(brot)(n_blk)(mode)(rel)(sink)(scale)(outl)(H)(q0)
         (tb_.rot_split_half ? 1u : 0u);
        push(a);
    };
    const auto swiglu = [&](uint64_t in, uint64_t o, uint32_t rows, uint32_t n, uint32_t stride, uint32_t uoff, float lim) {
        Args a = K("vj_dfly2_swiglu_kernel", (rows * n + 255u) / 256u);
        a(in)(o)(rows)(n)(stride)(uoff)(lim);
        push(a);
    };
    const auto add3 = [&](uint64_t o, uint64_t a0, uint64_t b0, uint64_t c0, uint64_t g0, uint32_t n) {
        Args a = K("vj_dfly2_add3_kernel", (n + 255u) / 256u);
        a(o)(a0)(b0)(c0)(g0)(n)(D);
        push(a);
    };
    const auto embed = [&](uint64_t ids, uint64_t o, uint32_t rows) {
        Args a = K("vj_dfly2_embed_q8_kernel", rows);
        a(table_)(ids)(o)(D);
        push(a);
    };
    const auto concat = [&](uint64_t h, uint32_t h_stride, uint64_t e, uint64_t wa, uint64_t wb, uint64_t o, uint32_t rows,
                            uint32_t h_first) {
        Args a = K("vj_dfly2_concat_norm_kernel", rows);
        a(h)(e)(wa)(wb)(o)(D)(c.eps)(h_first)(h_stride);
        push(a);
    };
    const uint64_t AQ2 = AQ_ + 1ull * P * 6144u, AS2 = AS_ + 4ull * P * 192u;  // second half of the Q8 scratch
    // q path (rows M) of an MLA block whose input rows are quantized in AQ_/AS_: Q_ (roped at pos0), QABS_ = q_nope W_kb
    const auto mla_q = [&](const Q8& qa, uint64_t qa_norm, const Q8& qb, uint64_t w_kb, uint32_t M, uint32_t pos0) {
        gemm(d, qa, AQ_, AS_, QA_, M);
        rms(QA_, qa_norm, QA_, M, c.q_lora, c.q_lora, c.q_lora, 0);
        quant(d, QA_, AQ2, AS2, M, c.q_lora);
        gemm(d, qb, AQ2, AS2, Q_, M);
        rope(Q_ + 4ull * dn, Q_ + 4ull * dn, M, H, H * dq, dq, H * dq, dq, pos0);
        head_gemm(w_kb, Q_, QABS_, 0, dn, kl, H * dq, dq, M);
    };
    // kv path (rows M): latent rows -> blat (normed), rope rows -> brot, block positions pos0..
    const auto mla_kv = [&](const Q8& kva, uint64_t kva_norm, uint64_t blat, uint64_t brot, uint32_t M, uint32_t pos0) {
        gemm(d, kva, AQ_, AS_, KV_, M);
        rms(KV_, kva_norm, blat, M, kl, kl + 64, kl, 0);
        rope(KV_ + 4ull * kl, brot, M, 1, kl + 64, 64, 64, 64, pos0);
    };
    // ---- stage 1 inputs: X rows = emb(anchor), emb(MASK) x5; EMB rows 0, 1 = emb(token p-1), emb(anchor)
    embed(tok_, X_, B);
    embed(tok_ + 24u, EMB_, 2);
    // slot 0: x0 = e0 + gate * eh_proj([rms(e0)*enorm ; rms(h)*hnorm])
    concat(h_va, 0, X_, f_hnorm_, f_enorm_, FUS_, 1, 0);
    quant(d, FUS_, AQ_, AS_, 1, 2 * D);
    gemm(d, eh_, AQ_, AS_, FUSED_, 1);
    add3(X_, X_, FUSED_, 0, f_gate_, D);
    // ---- three draft layers over all B slots
    for (uint32_t l = 0; l < 3; ++l) {
        const Layer& L = L_[l];
        rms(X_, L.in_norm, A_, B, D, D, D, 0);
        quant(d, A_, AQ_, AS_, B, D);
        gemm(d, L.gate, AQ_, AS_, G_, B);
        mla_kv(L.kv_a, L.kva_norm, BLAT_, BROT_, B, p);
        mla_q(L.q_a, L.qa_norm, L.q_b, L.w_kb, B, p);
        attn(B, 0, tb_.lat[l], tb_.rot[l], p, BLAT_, BROT_, B, tb_.blk_mode ? 1u : 0u, 0, L.sink, LAT_);
        head_gemm(L.w_vbt, LAT_, O_, G_, kl, dv, H * kl, kl, B);  // v-up fused with sigmoid(linear_gate)
        quant(d, O_, AQ_, AS_, B, H * dv);
        gemm(d, L.o, AQ_, AS_, OP_, B);
        rms(OP_, L.post_proj, X_, B, D, D, D, 1);
        rms(X_, L.post_attn, MM_, B, D, D, D, 0);
        Args rt = K("vj_dfly2_router_kernel", B);
        rt(MM_)(L.router)(L.ebias)(IDS_)(WTS_)(c.experts)(D)(c.topk)(c.router_scale)(c.route_norm ? 1u : 0u);
        push(rt);
        quant(d, MM_, AQ_, AS_, B, D);
        gemm(d, L.rdown, AQ_, AS_, R_, B);
        gemm(d, L.sh_gu, AQ_, AS_, SGU_, B);
        swiglu(SGU_, A_, B, I, 2 * I, I, 0.0f);
        quant(d, A_, AQ2, AS2, B, I);
        gemm(d, L.sh_down, AQ2, AS2, SD_, B);
        quant(d, R_, AQ_, AS_, B, Hr);
        {
            Args a = K("vj_dfly2_expert_q8_kernel", (L.exp_gu.rows + 7u) / 8u, P);
            a(L.exp_gu.w)(L.exp_gu.s)(AQ_)(AS_)(GUE_)(IDS_)(L.exp_gu.rows)(L.exp_gu.cols)(c.topk)(0u);
            push(a);
        }
        swiglu(GUE_, AE_, P, I, 2 * I, I, c.swiglu_limit);
        quant(d, AE_, AQ_, AS_, P, I);
        {
            Args a = K("vj_dfly2_expert_q8_kernel", (L.exp_down.rows + 7u) / 8u, P);
            a(L.exp_down.w)(L.exp_down.s)(AQ_)(AS_)(YE_)(IDS_)(L.exp_down.rows)(L.exp_down.cols)(c.topk)(1u);
            push(a);
        }
        {
            Args a = K("vj_dfly2_moe_combine_kernel", (B * Hr + 255u) / 256u);
            a(YE_)(WTS_)(MC_)(B)(c.topk)(Hr);
            push(a);
        }
        quant(d, MC_, AQ_, AS_, B, Hr);
        gemm(d, L.rup, AQ_, AS_, RU_, B);
        rms2(RU_, SD_, L.combine, X_, B, D, D, D, 1);  // x += rms(routed_up + shared) * combine_output_norm
    }
    // ---- stage 2: hidden correction, sequential over slots i = 1..B-1 (same dispatch list, no host round trip:
    // the embedding of draft_{i-1} is gathered on device from OUT_). Row j: he_j = [rms(x_j)*hn ; rms(emb_j)*en].
    const auto he_rows = [&](uint32_t j0, uint32_t n) {  // HE rows j0.. and their prefix keys (BLAT_/BROT_ rows j0..)
        concat(X_ + 4ull * j0 * D, D, EMB_ + 4ull * j0 * D, hc_hnorm_, hc_enorm_, HE_ + 8ull * j0 * D, n, 1);
        quant(d, HE_ + 8ull * j0 * D, AQ_, AS_, n, 2 * D);
        mla_kv(hc_kvin_, hc_kva_norm_, BLAT_ + 4ull * j0 * kl, BROT_ + 4ull * j0 * 64u, n, p + j0);
    };
    he_rows(0, 1);
    for (uint32_t i = 1; i < B; ++i) {
        if (i >= 2) embed(OUT_ + 4ull * (i - 2), EMB_ + 4ull * i * D, 1);
        he_rows(i, 1);  // leaves quant(he_i) in AQ_/AS_
        gemm(d, hc_gu_, AQ_, AS_, GU_, 1);
        gemm(d, hc_bgate_, AQ_, AS_, BG_, 1);
        mla_q(hc_qin_, hc_qa_norm_, hc_qb_, hc_wkb_, 1, p + i);
        swiglu(GU_, ACT_, 1, Ic, 2 * Ic, Ic, 0.0f);
        quant(d, ACT_, AQ_, AS_, 1, Ic);
        gemm(d, hc_down_, AQ_, AS_, MLP_, 1);
        attn(1, i, tb_.hc_lat, tb_.hc_rot, p, 0, 0, 0, 0, 0, hc_sink_, LAT_);
        attn(1, i, 0, 0, 0, BLAT_, BROT_, i + 1, 1, hc_rel_, hc_bsink_, LAT2_);
        head_gemm(hc_wvbt_, LAT_, O_, 0, kl, dv, H * kl, kl, 1);
        head_gemm(hc_wvbt_, LAT2_, O2_, 0, kl, dv, H * kl, kl, 1);
        Args mx = K("vj_dfly2_hc_mix_kernel", (H * dv + 255u) / 256u);
        mx(O_)(O2_)(BG_)(hc_gbias_)(O_)(1u)(H)(dv)(i);
        push(mx);
        quant(d, O_, AQ_, AS_, 1, H * dv);
        gemm(d, hc_o_, AQ_, AS_, OP_, 1);
        add3(Y_, X_ + 4ull * i * D, MLP_, OP_, 0, D);  // y_i = x_i + corr_i
        rms(Y_, final_norm_, A_, 1, D, D, D, 0);
        quant(d, A_, AQ_, AS_, 1, D);
        gemm(d, lm_, AQ_, AS_, LOG_, 1);
        Args am = K("vj_dfly2_argmax_kernel", 1);
        am(LOG_)(OUT_ + 4ull * (i - 1))(head_rows_);
        push(am);
    }
    if (!be.submit_batch_dispatches(rank_, d, why) || !be.wait(rank_, why)) return false;
    return be.download(rank_, out, OUT_, 4ull * (B - 1), why);
}

bool GpuDrafter::debug_compare(vmengine::Backend& be, const HostModel& m, int32_t prev_tok, int32_t anchor,
                               uint64_t h_va, uint32_t p, const int32_t* gpu_out, uint32_t n_gpu, std::string* report,
                               std::string* why) const {
    const Config& c = cfg_;
    const uint32_t B = c.block, D = c.hidden, kl = c.kv_lora;
    if (!h_va || p == 0) return set_why(why, "DFly2 debug: no h tap or empty context");
    if (prev_tok < 0 || anchor < 0 || uint64_t(prev_tok) >= tb_.embd.rows || uint64_t(anchor) >= tb_.embd.rows)
        return set_why(why, "DFly2 debug: token id out of range");
    std::vector<float> h(D);
    if (!be.download(rank_, h.data(), h_va, uint64_t(D) * 4u, why)) return false;
    // Device caches -> fp32 natural rows. Split-half cache index o holds natural dim pair(o) = o<32 ? 2o : 2(o-32)+1.
    const auto fetch = [&](uint64_t lat_va, uint64_t rot_va, std::vector<float>* lat, std::vector<float>* rot) {
        std::vector<uint16_t> l16(uint64_t(p) * kl), r16(uint64_t(p) * 64u);
        if (!be.download(rank_, l16.data(), lat_va, l16.size() * 2u, why) ||
            !be.download(rank_, r16.data(), rot_va, r16.size() * 2u, why))
            return false;
        lat->resize(l16.size());
        rot->resize(r16.size());
        for (size_t i = 0; i < l16.size(); ++i) (*lat)[i] = half_to_f(l16[i]);
        for (uint64_t j = 0; j < p; ++j)
            for (uint32_t o = 0; o < 64u; ++o) {
                const uint32_t nat = tb_.rot_split_half ? (o < 32u ? 2u * o : 2u * (o - 32u) + 1u) : o;
                (*rot)[j * 64u + nat] = half_to_f(r16[j * 64u + o]);
            }
        return true;
    };
    std::vector<float> lat[4], rot[4];
    for (uint32_t l = 0; l < 3; ++l)
        if (!fetch(tb_.lat[l], tb_.rot[l], &lat[l], &rot[l])) return false;
    const bool hc_shared = tb_.hc_lat == tb_.lat[2] && tb_.hc_rot == tb_.rot[2];
    if (hc_shared) {
        lat[3] = lat[2];
        rot[3] = rot[2];
    } else if (!fetch(tb_.hc_lat, tb_.hc_rot, &lat[3], &rot[3])) {
        return false;
    }
    CtxF32 ctx[4];
    for (uint32_t l = 0; l < 4; ++l) ctx[l] = CtxF32{lat[l].data(), rot[l].data(), p};
    std::vector<float> eb(uint64_t(B) * D), e_prev(D);
    tb_.embd.row_f32(uint64_t(anchor), eb.data());
    for (uint32_t b = 1; b < B; ++b) tb_.embd.row_f32(uint64_t(c.mask_token), eb.data() + uint64_t(b) * D);
    tb_.embd.row_f32(uint64_t(prev_tok), e_prev.data());
    std::vector<int32_t> cpu(B - 1, -1);
    if (!m.draft(eb.data(), e_prev.data(), h.data(), p, ctx, tb_.head, tb_.embd, cpu.data(), nullptr, why, head_rows_,
                 tb_.blk_mode))
        return false;
    const auto l2 = [](const float* v, uint64_t n) {
        double s = 0.0;
        for (uint64_t i = 0; i < n; ++i) s += double(v[i]) * v[i];
        return std::sqrt(s);
    };
    bool finite = true;
    for (float v : h) finite = finite && std::isfinite(v);
    uint32_t agree = 0;
    while (agree < n_gpu && agree < B - 1 && gpu_out[agree] == cpu[agree]) ++agree;
    std::ostringstream o;
    o << "[vegajet] dfly2 debug p=" << p << " prev=" << prev_tok << " anchor=" << anchor << " |h|=" << l2(h.data(), D)
      << (finite ? "" : " (NON-FINITE)") << " h[0..3]=" << h[0] << "," << h[1] << "," << h[2] << "," << h[3]
      << " |lat0[p-1]|=" << l2(lat[0].data() + uint64_t(p - 1) * kl, kl)
      << " |rot0[p-1]|=" << l2(rot[0].data() + uint64_t(p - 1) * 64u, 64) << " |lat2[p-1]|="
      << l2(lat[2].data() + uint64_t(p - 1) * kl, kl) << " gpu=[";
    for (uint32_t i = 0; i < n_gpu; ++i) o << (i ? " " : "") << gpu_out[i];
    o << "] cpu=[";
    for (uint32_t i = 0; i + 1 < B; ++i) o << (i ? " " : "") << cpu[i];
    o << "] agree_prefix=" << agree << "/" << std::min<uint32_t>(n_gpu, B - 1);
    // VJ_DFLY2_DEBUG_DIR=<dir>: also write the exact inputs (natural rope order, fp32) for an offline row-by-row
    // comparison against a llama.cpp capture (genesis-v2/opus-ag-dfly2-second-bug/calib/compare_target_state.py).
    if (const char* dd = std::getenv("VJ_DFLY2_DEBUG_DIR"); dd && *dd) {
        const std::string pre = std::string(dd) + "/dfly2_p" + std::to_string(p) + "_";
        const auto put = [&](const std::string& n, const std::vector<float>& v) {
            std::ofstream f(pre + n, std::ios::binary);
            f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
            return bool(f);
        };
        bool ok = put("h.f32", h);
        for (uint32_t l = 0; l < 3; ++l)
            ok = put("lat" + std::to_string(l) + ".f32", lat[l]) && put("rot" + std::to_string(l) + ".f32", rot[l]) && ok;
        std::ofstream mj(pre + "meta.json");
        mj << "{\"p\":" << p << ",\"prev\":" << prev_tok << ",\"anchor\":" << anchor << ",\"kv_layers\":[" << c.kv_layers[0]
           << "," << c.kv_layers[1] << "," << c.kv_layers[2] << "],\"rot_split_half\":" << (tb_.rot_split_half ? 1 : 0)
           << ",\"blk_mode\":" << tb_.blk_mode << ",\"gpu\":[";
        for (uint32_t i = 0; i < n_gpu; ++i) mj << (i ? "," : "") << gpu_out[i];
        mj << "],\"cpu\":[";
        for (uint32_t i = 0; i + 1 < B; ++i) mj << (i ? "," : "") << cpu[i];
        mj << "]}\n";
        o << (ok && mj ? " dumped " : " DUMP FAILED ") << pre << "*";
    }
    if (report) *report = o.str();
    return true;
}

}  // namespace vegajet::dfly2
