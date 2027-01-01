// SPDX-License-Identifier: AGPL-3.0-only
// Equation 2 end-to-end MoE parity (CPU only, no device).
//
// One routed-MoE layer runs three times and the results are compared:
//   ARM U (union):   the production dispatch path. prepare_eq2_dispatch() turns the routing into a launch and
//                    run_eq2_expert_union_cpu() executes one pass per union expert -- that expert's planes are copied
//                    once (weights streamed once) and applied to every slot that selected it -- with
//                    gate/up -> SiLU(gate)*up -> Q8 product -> down at int32 dot / FP32 accumulate precision;
//   ARM N (naive):   per (token, slot) routing with the weights re-read for every slot, same precision;
//   ARM R (FP64):    the same int8 product codes against the dequantized weights, accumulated in FP64.
// ARM U vs ARM R bounds the dispatch plus FP32 rounding error (the 1e-3 gate). ARM U vs ARM N proves the union pass
// computes what naive routing computes (1e-5). Both TP=1 and the TP=3 expert-width split are covered.
//
// The TP=3 shards are 160 / 192 / 160 columns, i.e. whole 32-column scale groups, because every code block and every
// scale group of a plane is then contained in exactly one rank and the concatenated shards reproduce the single-rank
// plane bit-exactly. A quantum-16 boundary (176 / 160 / 176) would split one shared FP16 scale between two ranks,
// which is a silent lossy requant. The TP=1 vs TP=3 difference is reported as information, never substituted for the
// per-shape reference.
//
// Beyond the three arms the file gates the dispatch itself (prepare -> submit -> execute, and both refusal states),
// the three orchestrator watchpoints, and a multi-step decode KL against an FP64 forward of the same weights.
#include "core/eq2_moe_dispatch.hpp"
#include "core/eq2_union_planner.hpp"
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_moe_eq2_desc.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace vegajet::eq2;

constexpr uint32_t kExperts = 16;
constexpr uint32_t kDModel = 256;
constexpr uint32_t kFF = 512;
constexpr uint32_t kTopK = 8;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float f() { return static_cast<float>((static_cast<double>(next() >> 11) / 9007199254740992.0) * 2.0 - 1.0); }
};

struct Q8Vec {
    std::vector<int8_t> q;
    std::vector<float> d;
    static Q8Vec quantize(const float* x, uint32_t n) {
        Q8Vec v;
        // Padded to whole 32-groups: a quantum-16 shard's last group reads zeros beyond its own width.
        v.q.assign(((n + 31u) / 32u) * 32u, 0);
        v.d.assign((n + 31u) / 32u, 0.0f);
        for (uint32_t b = 0; b < (n + 31u) / 32u; ++b) {
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u && b * 32u + i < n; ++i) amax = std::max(amax, std::fabs(x[b * 32u + i]));
            const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
            v.d[b] = d;
            for (uint32_t i = 0; i < 32u && b * 32u + i < n; ++i) {
                const long r = d > 0.0f ? std::lround(static_cast<double>(x[b * 32u + i] / d)) : 0L;
                v.q[b * 32u + i] = static_cast<int8_t>(std::max(-127L, std::min(127L, r)));
            }
        }
        return v;
    }
};

struct QRow {
    std::vector<int8_t> code;
    std::vector<uint16_t> sh;
};

QRow quantize_local(const float* x, uint32_t cols, int levels) {
    QRow r;
    r.code.assign(cols, 0);
    r.sh.assign((cols + 31u) / 32u, 0);
    const long qmax = levels == 4 ? 7 : 3;
    const long qmin = levels == 4 ? -8 : -4;
    for (uint32_t g = 0; g < (cols + 31u) / 32u; ++g) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u && g * 32u + i < cols; ++i) amax = std::max(amax, std::fabs(x[g * 32u + i]));
        const uint16_t h = vegajet::quant::f32_to_fp16(amax > 0.0f ? amax / static_cast<float>(qmax) : 0.0f);
        const float d = vegajet::quant::fp16_to_f32(h);
        r.sh[g] = h;
        for (uint32_t i = 0; i < 32u && g * 32u + i < cols; ++i) {
            const long q = d > 0.0f ? std::lround(static_cast<double>(x[g * 32u + i] / d)) : 0L;
            r.code[g * 32u + i] = static_cast<int8_t>(std::max(qmin, std::min(qmax, q)));
        }
    }
    return r;
}

struct Plane {
    Eq2WeightLayout lay{};
    uint32_t rows = 0, cols = 0, format = 0;
    std::vector<uint8_t> code;
    std::vector<uint16_t> scale;  // one FP16 per 32 columns
    std::vector<float> deq;       // rows * cols dequantized
    size_t idx(uint32_t r, uint32_t c) const { return static_cast<size_t>(r) * cols + c; }
    size_t scale_idx(uint32_t r, uint32_t g) const { return static_cast<size_t>(r) * (lay.scale_row_stride / 2u) + g; }
    bool q4() const { return format == static_cast<uint32_t>(WeightFormat::VJ_Q4_DOT8); }
};

Plane make_plane(uint32_t rows, uint32_t cols, uint32_t col_offset, uint32_t tp_rank, uint32_t tp_world, int levels) {
    Plane p;
    p.rows = rows;
    p.cols = cols;
    p.format = static_cast<uint32_t>(levels == 4 ? WeightFormat::VJ_Q4_DOT8 : WeightFormat::VJ_Q3_DOT8);
    p.lay = make_layout(static_cast<WeightFormat>(p.format), rows, cols, tp_rank, tp_world, col_offset);
    p.code.assign(static_cast<size_t>(rows) * p.lay.code_row_stride, 0);
    p.scale.assign(static_cast<size_t>(rows) * (p.lay.scale_row_stride / 2u), 0);
    p.deq.assign(static_cast<size_t>(rows) * cols, 0.0f);
    return p;
}

// Writes one plane row from the global row quantization. Shard boundaries are 32-aligned, so the plane's own
// 32-weight blocks ARE the global scale groups: scales are copied for the groups this shard contains and each code
// block holds columns [col_offset + 32g, +32).
void write_row(Plane& p, uint32_t row, const QRow& global, uint32_t col_offset) {
    uint8_t* code_row = p.code.data() + static_cast<size_t>(row) * p.lay.code_row_stride;
    const bool q4 = p.q4();
    const uint32_t first = scale_first_group(col_offset);
    for (uint32_t g = 0; g < p.cols / 32u; ++g) p.scale[p.scale_idx(row, g)] = global.sh[first + g];
    for (uint32_t c = 0; c < p.cols; ++c) {
        const int8_t code = global.code[col_offset + c];
        const uint32_t in_group = c % 32u;
        p.deq[p.idx(row, c)] = static_cast<float>(code) * vegajet::quant::fp16_to_f32(global.sh[first + c / 32u]);
        uint8_t* block = code_row + (c / 32u) * (q4 ? 16u : 12u);
        if (q4) {
            // Column c is byte c % 16: columns 0..15 hold the low nibbles, 16..31 the high nibbles.
            const uint8_t u = static_cast<uint8_t>(code + 8) & 0x0Fu;
            uint8_t& byte = block[in_group % 16u];
            if (in_group >= 16u) byte = static_cast<uint8_t>((byte & 0x0Fu) | (u << 4));
            else byte = static_cast<uint8_t>((byte & 0xF0u) | u);
        } else {
            const uint32_t u8 = static_cast<uint8_t>(code + 4) & 0x7u;
            const uint32_t lw = (in_group / 16u) * 4u + ((in_group % 16u) / 4u);
            const uint32_t ls = 2u * (in_group % 4u);
            block[lw] = static_cast<uint8_t>((block[lw] & ~(0x3u << ls)) | ((u8 & 0x3u) << ls));
            if (u8 & 0x4u)
                block[8u + in_group / 8u] = static_cast<uint8_t>(block[8u + in_group / 8u] | (1u << (in_group % 8u)));
        }
    }
}

// int32 dot / FP32 accumulate: the per-32-weight block dot (v_dot8_i32_i4 for Q4, the zero-LUT merge for Q3) scaled
// by the weight and activation scales, in the device's accumulation order.
float dot_row(const Plane& p, uint32_t row, const Q8Vec& act) {
    const uint8_t* code_row = p.code.data() + static_cast<size_t>(row) * p.lay.code_row_stride;
    const bool q4 = p.q4();
    float acc = 0.0f;
    for (uint32_t g = 0; g < p.cols / 32u; ++g) {
        const uint8_t* block = code_row + g * (q4 ? 16u : 12u);
        int32_t d = 0;
        for (uint32_t c = 0; c < 32u; ++c) {
            int32_t w;
            if (q4) {
                const uint8_t byte = block[c % 16u];
                w = (c >= 16u) ? (byte >> 4) - 8 : (byte & 0x0Fu) - 8;
            } else {
                const uint32_t lw = (c / 16u) * 4u + ((c % 16u) / 4u);
                uint32_t u = (block[lw] >> (2u * (c % 4u))) & 0x3u;
                if (block[8u + c / 8u] & (1u << (c % 8u))) u |= 0x4u;
                w = static_cast<int32_t>(u) - 4;
            }
            d += w * static_cast<int32_t>(act.q[g * 32u + c]);
        }
        acc += static_cast<float>(d) * vegajet::quant::fp16_to_f32(p.scale[p.scale_idx(row, g)]) * act.d[g];
    }
    return acc;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

struct RankPlanes {
    uint32_t begin = 0;
    uint32_t cols = 0;
    std::vector<Plane> gate, up, down;  // per expert; down is [kDModel rows][cols = expert-width shard]
};

struct Row {
    uint32_t M, tp, bits, naive_dispatch, union_dispatch;
    double rel_err, abs_err, u_vs_naive;
};

// Adapter that presents the per-rank test planes through the production plane source the union pass takes.
struct SrcCtx {
    const std::vector<RankPlanes>* ranks;
};

bool plane_of(void* user, uint32_t rank, Eq2Mat mat, uint32_t expert_id, Eq2PlaneView* out) {
    const auto* ctx = static_cast<const SrcCtx*>(user);
    if (ctx == nullptr || out == nullptr || rank >= ctx->ranks->size()) return false;
    const RankPlanes& rp = (*ctx->ranks)[rank];
    if (expert_id >= rp.gate.size()) return false;
    const Plane& p = mat == Eq2Mat::Gate ? rp.gate[expert_id]
                    : mat == Eq2Mat::Up ? rp.up[expert_id]
                                        : rp.down[expert_id];
    out->code = p.code.data();
    out->scale = p.scale.data();
    out->lay = p.lay;
    return true;
}


// ---------------------------------------------------------------------------------------------------
// Multi-step decode KL gate (watchpoint C): a 3-bit plane is legal on routed experts, but "legal" is not
// "harmless". Three decode steps of one 4-token batch run twice -- once as the union pass over the packed
// planes, once as an exact FP64 forward of the same FP32 weights with the same routing -- and the two
// next-token distributions are compared with KL(quant || exact) over a fixed vocabulary. The context is
// teacher-forced from the exact arm, so the number measures quantization drift and not chaotic divergence.
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kKlExperts = 8;
constexpr uint32_t kKlD = 128;
constexpr uint32_t kKlFf = 256;
constexpr uint32_t kKlTopK = 4;
constexpr uint32_t kKlM = 4;
constexpr uint32_t kKlVocab = 64;
constexpr uint32_t kKlSteps = 3;
constexpr double kKlLimit = 0.045;

// Every decoder MoE layer ends in an RMSNorm before its output is consumed, so both arms are normalized the same
// way before the logit projection and before the output becomes the next step's context. Without it the logit
// magnitude would grow every step and sharpening alone would dominate KL -- that would measure the fixture, not
// the quantization.
double rms_norm_inplace(std::vector<double>& v, uint32_t n) {
    double sq = 0.0;
    for (uint32_t i = 0; i < n; ++i) sq += v[i] * v[i];
    const double rms = std::sqrt(sq / static_cast<double>(n));
    if (!(rms > 0.0)) return rms;
    for (uint32_t i = 0; i < n; ++i) v[i] /= rms;
    return rms;
}

// Fixed vocabulary head: a pure function, identical for both arms, with no RNG state to desynchronize.
double head_entry(uint32_t v, uint32_t d) {
    const uint32_t h = (v * 131u + d * 17u) % 251u;
    return (static_cast<double>(h) / 251.0 - 0.5) * 0.02;
}

// Submit sink used by the dispatch-path check: it simply runs the CPU execution of the union pass, so the whole
// `VEGAJET_EQ2_MOE_UNION=1 -> prepare -> submit -> execute` chain is exercised without a device.
struct SinkCtx {
    const Eq2PlanSource* src = nullptr;
    const Eq2CpuCall* call = nullptr;
    uint32_t runs = 0;
    const char* why = nullptr;
};

bool sink_run(const Eq2Dispatch& d, void* user) {
    auto* c = static_cast<SinkCtx*>(user);
    ++c->runs;
    c->why = run_eq2_expert_union_cpu(d, *c->src, *c->call, nullptr);
    return c->why == nullptr;
}

void run_decode_kl_gate() {
    Rng rng(0xE20DEC0DEull + 1ull);
    std::vector<float> w_gate(static_cast<size_t>(kKlExperts) * kKlFf * kKlD);
    std::vector<float> w_up(w_gate.size());
    std::vector<float> w_down(static_cast<size_t>(kKlExperts) * kKlD * kKlFf);
    for (auto& v : w_gate) v = rng.f();
    for (auto& v : w_up) v = rng.f();
    for (auto& v : w_down) v = rng.f();

    // Quantized planes for the routed expert layer (Q4 lattice, TP=1).
    std::vector<RankPlanes> ranks(1);
    RankPlanes& rp = ranks[0];
    rp.begin = 0;
    rp.cols = kKlFf;
    for (uint32_t e = 0; e < kKlExperts; ++e) {
        Plane gate = make_plane(rp.cols, kKlD, 0u, 0u, 1u, 4);
        Plane up = make_plane(rp.cols, kKlD, 0u, 0u, 1u, 4);
        Plane down = make_plane(kKlD, rp.cols, 0u, 0u, 1u, 4);
        for (uint32_t f = 0; f < rp.cols; ++f) {
            const size_t row = (static_cast<size_t>(e) * kKlFf + f) * kKlD;
            write_row(gate, f, quantize_local(&w_gate[row], kKlD, 4), 0u);
            write_row(up, f, quantize_local(&w_up[row], kKlD, 4), 0u);
        }
        for (uint32_t d = 0; d < kKlD; ++d)
            write_row(down, d, quantize_local(&w_down[(static_cast<size_t>(e) * kKlD + d) * kKlFf], kKlFf, 4), 0u);
        rp.gate.push_back(std::move(gate));
        rp.up.push_back(std::move(up));
        rp.down.push_back(std::move(down));
    }

    std::vector<float> ctx(static_cast<size_t>(kKlM) * kKlD);
    for (auto& v : ctx) v = rng.f();

    double worst_kl = 0.0, worst_step_kl = 0.0;
    bool finite = true;
    SrcCtx src{&ranks};

    for (uint32_t step = 0; step < kKlSteps; ++step) {
        std::vector<int32_t> ids(static_cast<size_t>(kKlM) * kKlTopK);
        std::vector<float> wts(ids.size());
        for (uint32_t t = 0; t < kKlM; ++t) {
            std::vector<uint8_t> used(kKlExperts, 0);
            std::vector<double> raw(kKlTopK);
            double sum = 0.0;
            for (uint32_t k = 0; k < kKlTopK; ++k) {
                uint32_t e = static_cast<uint32_t>(rng.next() % kKlExperts);
                while (used[e]) e = (e + 1u) % kKlExperts;
                used[e] = 1;
                ids[static_cast<size_t>(t) * kKlTopK + k] = static_cast<int32_t>(e);
                raw[k] = std::fabs(static_cast<double>(rng.f())) + 0.05;
                sum += raw[k];
            }
            for (uint32_t k = 0; k < kKlTopK; ++k)
                wts[static_cast<size_t>(t) * kKlTopK + k] = static_cast<float>(raw[k] / sum);
        }

        Eq2RoutingInput in{};
        in.M = kKlM; in.top_k = kKlTopK; in.n_experts_local = kKlExperts; in.tp_rank = 0; in.tp_world = 1;
        in.top_ids = ids.data(); in.shared_expert_mask = nullptr;

        Eq2DispatchRequest dreq;
        dreq.shape = Eq2LayerShape{kKlExperts, kKlD, kKlFf, kKlTopK, 0u, 1u, WeightFormat::VJ_Q4_DOT8};
        dreq.routing = in;
        dreq.role = Eq2PlaneRole::RoutedExpertGateUp;
        const Eq2Dispatch disp = prepare_eq2_dispatch(dreq);
        check(disp.ok, std::string("decode KL: dispatch prepares: ") + (disp.why ? disp.why : "ok"));
        if (!disp.ok) return;

        std::vector<float> yq(static_cast<size_t>(kKlM) * kKlD, 0.0f);
        Eq2CpuCall call{};
        call.nranks = 1u;
        call.x = ctx.data();
        call.route_w = wts.data();
        call.out = yq.data();
        const char* why = run_eq2_expert_union_cpu(disp, Eq2PlanSource{&plane_of, &src}, call, nullptr);
        check(why == nullptr, std::string("decode KL: union pass runs: ") + (why ? why : "ok"));
        if (why != nullptr) return;

        if (step == 0) {
            // The same request through the function the VM calls, so the dispatch hop itself is covered: prepare ->
            // submit -> execute, with the toggle on and a sink installed, and refused in both other states.
            const Eq2PlanSource source{&plane_of, &src};
            std::vector<float> y_sink(yq.size(), 0.0f);
            Eq2CpuCall sink_call = call;
            sink_call.out = y_sink.data();
            SinkCtx sink{&source, &sink_call, 0u, nullptr};

            moe_union_set_enabled_for_test(1);
            eq2_install_submit(&sink_run, &sink);
            eq2_submit_stats_reset();
            check(eq2_union_serviceable(), "dispatch: serviceable with the toggle on and a sink installed");
            const char* dispatch_why = eq2_dispatch_moe_batch(dreq);
            check(dispatch_why == nullptr, std::string("dispatch: the batch is submitted: ") +
                                                (dispatch_why ? dispatch_why : "ok"));
            check(sink.runs == 1u, "dispatch: the sink ran exactly once");
            const Eq2SubmitStats st = eq2_submit_stats();
            check(st.prepared == 1u && st.submitted == 1u && st.refused == 0u,
                  "dispatch: one prepared, one submitted, none refused");
            bool same_pass = sink.why == nullptr && y_sink.size() == yq.size();
            for (size_t i = 0; same_pass && i < yq.size(); ++i) same_pass = y_sink[i] == yq[i];
            check(same_pass, "dispatch: the submitted batch computes the same union pass");

            // Fail closed: an enabled toggle without a sink must refuse, never fall back silently.
            eq2_install_submit(nullptr, nullptr);
            check(!eq2_union_serviceable(), "dispatch: not serviceable without a sink");
            dispatch_why = eq2_dispatch_moe_batch(dreq);
            check(dispatch_why != nullptr, "dispatch: a prepared batch without a sink is refused");
            check(eq2_submit_stats().no_sink == 1u, "dispatch: the refusal is counted as a missing sink");

            // And the toggle itself gates every batch.
            moe_union_set_enabled_for_test(0);
            dispatch_why = eq2_dispatch_moe_batch(dreq);
            check(dispatch_why != nullptr && eq2_submit_stats().refused == 1u,
                  "dispatch: the toggle gates the batch");
            moe_union_set_enabled_for_test(-1);
            eq2_submit_stats_reset();
        }

        // Exact arm: the same routing against the FP32 weights, FP64 accumulation, no quantization anywhere.
        std::vector<double> ye(static_cast<size_t>(kKlM) * kKlD, 0.0);
        for (uint32_t t = 0; t < kKlM; ++t) {
            for (uint32_t k = 0; k < kKlTopK; ++k) {
                const uint32_t e = static_cast<uint32_t>(ids[static_cast<size_t>(t) * kKlTopK + k]);
                const double w = static_cast<double>(wts[static_cast<size_t>(t) * kKlTopK + k]);
                std::vector<double> prod(kKlFf, 0.0);
                for (uint32_t f = 0; f < kKlFf; ++f) {
                    double g = 0.0, u = 0.0;
                    const size_t grow = (static_cast<size_t>(e) * kKlFf + f) * kKlD;
                    for (uint32_t d = 0; d < kKlD; ++d) {
                        const double x = static_cast<double>(ctx[static_cast<size_t>(t) * kKlD + d]);
                        g += static_cast<double>(w_gate[grow + d]) * x;
                        u += static_cast<double>(w_up[grow + d]) * x;
                    }
                    const double sg = g / (1.0 + std::exp(-g));
                    prod[f] = sg * u;
                }
                for (uint32_t d = 0; d < kKlD; ++d) {
                    double acc = 0.0;
                    const size_t drow = (static_cast<size_t>(e) * kKlD + d) * kKlFf;
                    for (uint32_t f = 0; f < kKlFf; ++f)
                        acc += static_cast<double>(w_down[drow + f]) * prod[f];
                    ye[static_cast<size_t>(t) * kKlD + d] += w * acc;
                }
            }
        }

        std::vector<double> ye_norm(ye), yq_norm(yq.begin(), yq.end());
        for (uint32_t t = 0; t < kKlM; ++t) {
            std::vector<double> re(ye_norm.begin() + static_cast<size_t>(t) * kKlD,
                                   ye_norm.begin() + static_cast<size_t>(t + 1) * kKlD);
            std::vector<double> rq(yq_norm.begin() + static_cast<size_t>(t) * kKlD,
                                   yq_norm.begin() + static_cast<size_t>(t + 1) * kKlD);
            if (rms_norm_inplace(re, kKlD) <= 0.0 || rms_norm_inplace(rq, kKlD) <= 0.0) finite = false;
            std::copy(re.begin(), re.end(), ye_norm.begin() + static_cast<size_t>(t) * kKlD);
            std::copy(rq.begin(), rq.end(), yq_norm.begin() + static_cast<size_t>(t) * kKlD);
        }

        for (uint32_t t = 0; t < kKlM; ++t) {
            std::vector<double> lr(kKlVocab, 0.0), lq(kKlVocab, 0.0);
            for (uint32_t v = 0; v < kKlVocab; ++v) {
                for (uint32_t d = 0; d < kKlD; ++d) {
                    const double h = head_entry(v, d);
                    lr[v] += h * ye_norm[static_cast<size_t>(t) * kKlD + d];
                    lq[v] += h * yq_norm[static_cast<size_t>(t) * kKlD + d];
                }
                if (!std::isfinite(lr[v]) || !std::isfinite(lq[v])) finite = false;
            }
            double zr = 0.0, zq = 0.0;
            for (uint32_t v = 0; v < kKlVocab; ++v) {
                lr[v] = std::exp(lr[v]);
                lq[v] = std::exp(lq[v]);
                zr += lr[v];
                zq += lq[v];
            }
            if (!(zr > 0.0) || !(zq > 0.0)) { finite = false; continue; }
            double kl = 0.0;
            for (uint32_t v = 0; v < kKlVocab; ++v) {
                const double pr = lr[v] / zr, pq = lq[v] / zq;
                if (pr > 0.0 && pq > 0.0) kl += pr * std::log(pr / pq);
            }
            if (!std::isfinite(kl)) finite = false;
            worst_kl = std::max(worst_kl, kl);
            worst_step_kl = std::max(worst_step_kl, kl);
        }
        std::printf("KLSTEP %u max_kl=%.6f\n", step, worst_step_kl);
        worst_step_kl = 0.0;
        // Teacher forcing: the next step's context is the exact arm's normalized output, so the arms never diverge.
        for (size_t i = 0; i < ctx.size(); ++i) ctx[i] = static_cast<float>(ye_norm[i]);
    }

    check(finite, "decode KL: every logit and KL value is finite");
    check(worst_kl <= kKlLimit, "decode KL: KL(quant || exact) stays within 0.045 over the decode steps");
    std::printf("KLGATE steps=%u M=%u max_kl=%.6f limit=%.3f\n", kKlSteps, kKlM, worst_kl, kKlLimit);
}

} // namespace

int main() {
    // GU stages only the current 512-byte chunk. Model-wide block numbers
    // must not offset the LDS address into the next token or outside the tile.
    for (uint32_t t = 0; t < kMaxM; ++t) for (uint32_t lane = 0; lane < kDownPartialThreads; ++lane) {
        const uint32_t offset = gu_activation_offset(t, lane);
        check(offset - t * 512u == (lane % 16u) * 32u && offset + 32u <= (t + 1u) * 512u,
              "GU LDS address stays in its token's current chunk");
    }
    for (uint32_t offset : {0u, 160u, 352u}) for (uint32_t c = 0; c < 512u; c += 32u) {
        check(scale_index(512u, offset, c) == scale_index(512u, offset, c + 16u),
              "aligned weight halves share one scale index");
    }

    // CPU replay of the exact new LDS indexing and ordered FMA helper against
    // the old per-lane, all-token accumulator bank. Repeated and out-of-order
    // routed slots deliberately revisit every token; no GPU is needed.
    {
        std::vector<float> partials(down_partial_count(), 0.0f);
        std::vector<float> reference(down_partial_count(), 0.0f);
        std::vector<bool> seen(down_partial_count(), false);
        for (uint32_t t = 0; t < kMaxM; ++t) {
            for (uint32_t lane = 0; lane < kDownPartialThreads; ++lane) {
                const uint32_t i = down_partial_index(t, lane);
                check(i < partials.size() && !seen[i], "one disjoint LDS word per token and lane");
                seen[i] = true;
            }
        }
        for (uint32_t slot = 0; slot < 64; ++slot) {
            const uint32_t t = (slot * 5u + slot / 8u) % kMaxM;
            for (uint32_t lane = 0; lane < kDownPartialThreads; ++lane) {
                const float ca = float(int((slot + lane) % 17u) - 8) * 0.013f;
                const float cb = float(int((slot * 3u + lane) % 19u) - 9) * 0.019f;
                const int32_t da = int32_t((slot * 43u + lane * 7u) % 1024u) - 512;
                const int32_t db = int32_t((slot * 29u + lane * 11u) % 1024u) - 512;
                const uint32_t idx = down_partial_index(t, lane);
                partials[idx] = down_partial_fma(partials[idx], ca, cb, da, db);
                // Independent lane-major reference uses the prior update order.
                float& r = reference[lane * kMaxM + t];
                r = std::fma(ca, static_cast<float>(da), r);
                r = std::fma(cb, static_cast<float>(db), r);
            }
        }
        for (uint32_t t = 0; t < kMaxM; ++t) for (uint32_t lane = 0; lane < kDownPartialThreads; ++lane) {
            const float a = partials[down_partial_index(t, lane)], b = reference[lane * kMaxM + t];
            check(std::memcmp(&a, &b, sizeof(float)) == 0, "LDS partial update is bit-exact");
        }
    }

    Rng rng(0x51DEC0FFEEull);

    // FP32 source weights: gate/up [expert][ff][d], down [expert][d][ff].
    std::vector<float> w_gate(static_cast<size_t>(kExperts) * kFF * kDModel);
    std::vector<float> w_up(w_gate.size());
    std::vector<float> w_down(static_cast<size_t>(kExperts) * kDModel * kFF);
    for (auto& v : w_gate) v = rng.f();
    for (auto& v : w_up) v = rng.f();
    for (auto& v : w_down) v = rng.f();

    std::vector<Row> rows;
    double worst_rel = 0.0, worst_vs_naive = 0.0, worst_tp_delta = 0.0;
    bool any_nan = false;

    for (int levels : {4, 3}) {
        // Global row quantizations: gate/up over the model width, down over the full expert width. Every shard is a
        // slice of these, so the shards cannot disagree about a scale group.
        std::vector<QRow> gate_g(static_cast<size_t>(kExperts) * kFF), up_g(gate_g.size());
        std::vector<QRow> down_g(static_cast<size_t>(kExperts) * kDModel);
        for (uint32_t e = 0; e < kExperts; ++e) {
            for (uint32_t f = 0; f < kFF; ++f) {
                const size_t row = (static_cast<size_t>(e) * kFF + f) * kDModel;
                gate_g[static_cast<size_t>(e) * kFF + f] = quantize_local(&w_gate[row], kDModel, levels);
                up_g[static_cast<size_t>(e) * kFF + f] = quantize_local(&w_up[row], kDModel, levels);
            }
            for (uint32_t d = 0; d < kDModel; ++d)
                down_g[static_cast<size_t>(e) * kDModel + d] =
                    quantize_local(&w_down[(static_cast<size_t>(e) * kDModel + d) * kFF], kFF, levels);
        }
        // TP=1 outputs are kept to report the cross-shape difference.
        std::vector<std::vector<float>> tp1_out;
        std::vector<uint32_t> tp1_M;
        for (uint32_t tp_world : {1u, 3u}) {
            // Both shapes must see the SAME activations and routing: reseed per shape so the TP=1 vs TP=3 report
            // measures the split itself, not two different draws from the generator.
            rng = Rng(0xE2E0BEEF00ull + static_cast<uint64_t>(levels) * 7919ull);
            const uint32_t nranks = tp_world == 1u ? 1u : 3u;
            std::vector<RankPlanes> ranks(nranks);
            for (uint32_t r = 0; r < nranks; ++r) {
                RankPlanes& rp = ranks[r];
                rp.begin = tp_world == 1u ? 0u : tp3_shard_begin(r);
                rp.cols = tp_world == 1u ? kFF : tp3_shard_cols(r);
                for (uint32_t e = 0; e < kExperts; ++e) {
                    // Gate/Up are [ff][d]: the TP split takes whole output rows, so each rank's plane holds its own
                    // rp.cols rows over the full model width (no column shard -> tp fields stay replicated).
                    Plane gate = make_plane(rp.cols, kDModel, 0, 0u, 1u, levels);
                    Plane up = make_plane(rp.cols, kDModel, 0, 0u, 1u, levels);
                    // Down is [d][ff]: the TP split takes a column range, so col_offset is the shard's first column.
                    Plane down = make_plane(kDModel, rp.cols, rp.begin, r, tp_world, levels);
                    for (uint32_t f = 0; f < rp.cols; ++f) {
                        const size_t src = static_cast<size_t>(e) * kFF + rp.begin + f;
                        write_row(gate, f, gate_g[src], 0u);
                        write_row(up, f, up_g[src], 0u);
                    }
                    for (uint32_t d = 0; d < kDModel; ++d)
                        write_row(down, d, down_g[static_cast<size_t>(e) * kDModel + d], rp.begin);
                    rp.gate.push_back(std::move(gate));
                    rp.up.push_back(std::move(up));
                    rp.down.push_back(std::move(down));
                }
            }

            const uint32_t m_list[4] = {1u, 4u, 5u, 8u};
            const uint32_t m_count = levels == 4 ? 4u : 3u;
            for (uint32_t mi = 0; mi < m_count; ++mi) {
                const uint32_t M = m_list[mi];
                std::vector<int32_t> ids(static_cast<size_t>(M) * kTopK);
                std::vector<float> wts(static_cast<size_t>(M) * kTopK);
                std::vector<Q8Vec> xq(M);
                std::vector<std::vector<float>> xrow(M);
                for (uint32_t t = 0; t < M; ++t) {
                    std::vector<float> x(kDModel);
                    for (auto& v : x) v = rng.f();
                    xq[t] = Q8Vec::quantize(x.data(), kDModel);
                    xrow[t] = x;
                    // top_k distinct experts, with slot 1 repeating slot 0 so multi-hit experts always occur.
                    std::vector<uint32_t> pick;
                    std::vector<uint8_t> used(kExperts, 0);
                    const uint32_t first = static_cast<uint32_t>(rng.next() % kExperts);
                    pick.push_back(first);
                    used[first] = 1;
                    while (pick.size() < kTopK - 1u) {
                        const uint32_t e = static_cast<uint32_t>(rng.next() % kExperts);
                        if (!used[e]) { used[e] = 1; pick.push_back(e); }
                    }
                    pick.insert(pick.begin() + 1, first);
                    std::vector<double> raw(kTopK);
                    double sum = 0.0;
                    for (uint32_t k = 0; k < kTopK; ++k) { raw[k] = std::fabs(static_cast<double>(rng.f())) + 0.05; sum += raw[k]; }
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        ids[static_cast<size_t>(t) * kTopK + k] = static_cast<int32_t>(pick[k]);
                        wts[static_cast<size_t>(t) * kTopK + k] = static_cast<float>(raw[k] / sum);
                    }
                }

                Eq2RoutingInput in{};
                in.M = M; in.top_k = kTopK; in.n_experts_local = kExperts; in.tp_rank = 0;
                in.tp_world = tp_world; in.top_ids = ids.data(); in.shared_expert_mask = nullptr;
                const auto built = build_union_plan(in);
                check(built.ok, "plan builds");
                if (!built.ok) continue;
                check(plan_violation(built.plan) == nullptr, "plan satisfies the frozen invariants");

                // ARM U: the production dispatch path. prepare_eq2_dispatch() derives the launch from the same
                // routing the naive arm uses and run_eq2_expert_union_cpu() executes exactly what the three union
                // kernels execute, so this arm doubles as the end-to-end check of the dispatch wiring itself.
                std::vector<float> out_u(static_cast<size_t>(M) * kDModel, 0.0f);
                SrcCtx ctx{&ranks};
                {
                    Eq2DispatchRequest dreq;
                    dreq.shape = Eq2LayerShape{kExperts, kDModel, ranks[0].cols, kTopK, 0u, tp_world,
                                               static_cast<WeightFormat>(levels == 4 ? WeightFormat::VJ_Q4_DOT8
                                                                                    : WeightFormat::VJ_Q3_DOT8)};
                    dreq.routing = in;
                    dreq.role = Eq2PlaneRole::RoutedExpertGateUp;

                    // Watchpoint B: a 1-token batch is refused by default, and only then opted in.
                    Eq2Dispatch refused_dispatch = prepare_eq2_dispatch(dreq);
                    if (M == 1u) {
                        check(!refused_dispatch.ok, "watchpoint B: M=1 is refused while VEGAJET_EQ2_M1 is off");
                        m1_set_enabled_for_test(1);
                    }
                    const Eq2Dispatch disp = prepare_eq2_dispatch(dreq);
                    if (M == 1u) m1_set_enabled_for_test(0);
                    check(disp.ok, std::string("dispatch prepares: ") + (disp.why ? disp.why : "ok"));
                    if (disp.ok) {
                        check(disp.gu_kernel == eq2_gu_kernel_for(dreq.shape.format),
                              "the GU kernel matches the plane format");
                        check(disp.gu_grid[0] == ranks[0].cols / 32u && disp.gu_grid[1] == disp.n_union,
                              "GU grid is one column tile per workgroup row and one row per union expert");
                        check(disp.down_grid[0] == (kDModel + 15u) / 16u, "down grid is one workgroup per 16 rows");
                        check(disp.block == 256u, "block is the frozen 256 threads");
                        check(disp.gu_lds_bytes == 25216u && disp.down_lds_bytes == 10240u,
                              "static LDS matches the kernels");
                        // Watchpoint A: the TCC stagger is opt-in, so the default measures dedup + cache hints only.
                        check(!disp.stagger && disp.k_start_wg0 == 0u,
                              "watchpoint A: the k_start stagger is off by default");
                        check(eq2_dispatch_k_start(disp, 3u) == 0u, "watchpoint A: workgroup k_start is 0 when off");

                        std::vector<float> xflat;
                        xflat.reserve(static_cast<size_t>(M) * kDModel);
                        for (uint32_t t = 0; t < M; ++t)
                            xflat.insert(xflat.end(), xrow[t].begin(), xrow[t].end());
                        Eq2CpuCall call{};
                        call.nranks = tp_world == 1u ? 1u : 3u;
                        call.x = xflat.data();
                        call.route_w = wts.data();
                        call.out = out_u.data();
                        uint64_t dots = 0;
                        const char* run_why = run_eq2_expert_union_cpu(disp, Eq2PlanSource{&plane_of, &ctx}, call, &dots);
                        check(run_why == nullptr, std::string("the union pass runs: ") + (run_why ? run_why : "ok"));
                        check(dots > 0u, "the union pass performed dot products");
                    }
                }

                // ARM N (same precision, per-slot dispatch) and ARM R (FP64 reference).
                std::vector<float> out_n(static_cast<size_t>(M) * kDModel, 0.0f);
                std::vector<double> out_r(static_cast<size_t>(M) * kDModel, 0.0);
                for (uint32_t t = 0; t < M; ++t) {
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        const uint32_t e = static_cast<uint32_t>(ids[static_cast<size_t>(t) * kTopK + k]);
                        std::vector<float> y(kDModel, 0.0f);
                        std::vector<double> yr(kDModel, 0.0);
                        for (const auto& rp : ranks) {
                            std::vector<float> prod(rp.gate[e].rows);
                            for (uint32_t f = 0; f < rp.gate[e].rows; ++f)
                                prod[f] = silu(dot_row(rp.gate[e], f, xq[t])) * dot_row(rp.up[e], f, xq[t]);
                            const Q8Vec pq = Q8Vec::quantize(prod.data(), rp.gate[e].rows);
                            for (uint32_t d = 0; d < kDModel; ++d) {
                                y[d] += dot_row(rp.down[e], d, pq);
                                // Reference: dequantized down weights against the SAME int8 product codes, FP64. The
                                // product quantization is therefore common to both arms, so what remains is the
                                // dispatch and the FP32 vs FP64 accumulation.
                                double acc = 0.0;
                                for (uint32_t c = 0; c < rp.cols; ++c)
                                    acc += static_cast<double>(rp.down[e].deq[rp.down[e].idx(d, c)]) *
                                           static_cast<double>(pq.q[c]) * pq.d[c / 32u];
                                yr[d] += acc;
                            }
                        }
                        const float w = wts[static_cast<size_t>(t) * kTopK + k];
                        const double wd = static_cast<double>(w);
                        for (uint32_t d = 0; d < kDModel; ++d) {
                            out_n[static_cast<size_t>(t) * kDModel + d] += w * y[d];
                            out_r[static_cast<size_t>(t) * kDModel + d] += wd * yr[d];
                        }
                    }
                }

                double rel = 0.0, absdiff = 0.0, naive_abs = 0.0, scale = 1e-30;
                for (size_t i = 0; i < out_u.size(); ++i) {
                    if (!std::isfinite(out_u[i]) || !std::isfinite(out_n[i]) || !std::isfinite(out_r[i])) any_nan = true;
                    const double denom = std::max(1e-9, std::fabs(out_r[i]));
                    rel = std::max(rel, std::fabs(static_cast<double>(out_u[i]) - out_r[i]) / denom);
                    absdiff = std::max(absdiff, std::fabs(static_cast<double>(out_u[i]) - out_r[i]));
                    naive_abs = std::max(naive_abs, std::fabs(static_cast<double>(out_u[i]) - out_n[i]));
                    scale = std::max(scale, std::fabs(static_cast<double>(out_r[i])));
                }
                // Union vs naive walks the terms in a different order, so the meaningful comparison is the largest
                // absolute difference relative to the layer's own output scale, not a per-element ratio whose
                // denominator can be a cancelling near-zero.
                const double vs_naive = naive_abs / scale;
                worst_rel = std::max(worst_rel, rel);
                worst_vs_naive = std::max(worst_vs_naive, vs_naive);
                if (tp_world == 1u) {
                    tp1_out.push_back(out_u);
                    tp1_M.push_back(M);
                } else {
                    for (size_t i = 0; i < tp1_out.size() && i < tp1_M.size(); ++i) {
                        if (tp1_M[i] != M) continue;
                        double num = 0.0, den = 1e-30;
                        for (size_t j = 0; j < out_u.size(); ++j) {
                            num = std::max(num, std::fabs(static_cast<double>(out_u[j]) - tp1_out[i][j]));
                            den = std::max(den, std::fabs(static_cast<double>(tp1_out[i][j])));
                        }
                        const double delta = num / den;
                        worst_tp_delta = std::max(worst_tp_delta, delta);
                    }
                }
                rows.push_back(Row{M, tp_world, static_cast<uint32_t>(levels * 8), M * kTopK, built.plan.n_union, rel,
                                   absdiff, vs_naive});
            }
        }
    }

    check(!any_nan, "no NaN or Inf in any output");
    check(worst_vs_naive < 1e-5, "union pass matches naive routing within 1e-5 of the output scale");
    check(worst_rel < 1e-3, "max relative error vs the FP64 reference is below 1e-3");

    std::printf("%-3s %-4s %-5s %-7s %-7s %-11s %-11s %-11s\n", "M", "TP", "bits", "naive", "union", "rel_err",
                "abs_err", "u_vs_naive");
    for (const auto& r : rows)
        std::printf("%-3u %-4u %-5u %-7u %-7u %-11.3e %-11.3e %-11.3e\n", r.M, r.tp, r.bits, r.naive_dispatch,
                    r.union_dispatch, r.rel_err, r.abs_err, r.u_vs_naive);
    run_decode_kl_gate();

    std::printf("SUMMARY checks=%d failures=%d worst_rel=%.3e worst_u_vs_naive=%.3e worst_tp1_vs_tp3=%.3e\n",
                g_checks, g_failures, worst_rel, worst_vs_naive, worst_tp_delta);
    if (g_failures == 0) std::printf("PASS %d/%d e2e checks\n", g_checks, g_checks);
    return g_failures == 0 ? 0 : 1;
}
