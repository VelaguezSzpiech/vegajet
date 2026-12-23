// SPDX-License-Identifier: AGPL-3.0-only
// qwen4exp end to end on the CPU: the universal VM engine runs the core/vm_lower_qwen4exp plan through InterpBackend
// (the real per-token kernarg programs, executed by the CPU interpreter) and is checked against the independent
// reference forward models/qwen4exp/qwen4exp_ref.cpp (llama.cpp's qwen4exp graph, gpu_q8 mode: Q8_0 matrices against
// int8 activations as on gfx906) on a small synthetic qwen4exp GGUF: 4 blocks (GDN, gated GQA, GDN + PLE, gated GQA),
// 4 hyper-connection streams, 8 experts top-2 plus the sigmoid-gated shared expert, at TP = 1, 2 and 3.
//
// The engine quantises activations where the kernels do and the reference where llama.cpp does, so the logits are
// compared with a tolerance; the greedy tokens must match exactly.
#include "core/ggml_types.hpp"
#include "core/gguf_reader.hpp"
#include "core/server.hpp"
#include "core/universal_executor.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_interp.hpp"
#include "core/vm_interp_backend.hpp"
#include "core/vm_lower_qwen4exp.hpp"
#include "models/model_blueprints.hpp"
#include "models/qwen4exp/qwen4exp_ref.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace bp = vegajet::blueprint;
namespace ve = vegajet::vmengine;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint32_t kF32 = 0, kQ8_0 = 8, kQ6_K = 14, kIQ4_NL = 20;

int g_fail = 0;
void check(bool ok, const char* what, const std::string& detail = std::string()) {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what, detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) ++g_fail;
}

void meta(vjtest::GgufWriter& w, uint32_t top_k = 64) {
    const std::string a = "qwen4exp.";
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", "qwen2");
    w.kv_u32(a + "embedding_length", 64);
    w.kv_u32(a + "block_count", 4);
    w.kv_u32(a + "attention.head_count", 4);
    w.kv_u32(a + "attention.head_count_kv", 1);
    w.kv_u32(a + "attention.key_length", 32);
    w.kv_u32(a + "attention.value_length", 32);
    w.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_u32(a + "rope.dimension_count", 16);
    w.kv_f32(a + "rope.freq_base", 1e7f);
    w.kv_u32(a + "ssm.group_count", 2);
    w.kv_u32(a + "ssm.time_step_rank", 4);
    w.kv_u32(a + "ssm.state_size", 32);
    w.kv_u32(a + "ssm.inner_size", 128);
    w.kv_u32(a + "ssm.conv_kernel", 4);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 512);  // as the real file: 16 row units, 5/5/6 at TP=3
    w.kv_u32(a + "expert_shared_feed_forward_length", 512);
    w.kv_u32(a + "hyper_connection.count", 4);
    w.kv_u32(a + "hyper_connection.low_rank", 32);
    w.kv_u32(a + "attention.indexer.head_count", 2);
    w.kv_u32(a + "attention.indexer.key_length", 32);
    w.kv_u32(a + "attention.indexer.top_k", top_k);
    w.kv_u32(a + "full_attention_interval", 2);
    w.kv_arr_u64(a + "attention.compress_ratios", {0, 4, 0, 4});  // as the real file: 4 on attention layers
    w.kv_arr_u64(a + "attention.recurrent_layers", {1, 0, 1, 0});
    w.kv_u32(a + "ple.conv_kernel", 4);
    w.kv_arr_i32(a + "ple.layers", {2});
    w.kv_u32(a + "ple.ngram_size", 3);
    w.kv_u32(a + "ple.heads_per_ngram", 2);
    w.kv_u32(a + "embedding_length_per_layer_input", 16);  // 4 lookups x 16 = d_model, as 16 x 128 = 2048 in the real file
    w.kv_arr_i32(a + "ple.head_vocab_sizes", {11, 13, 17, 19});
    w.kv_arr_i32(a + "ple.head_offsets", {0, 11, 24, 41});
    w.kv_arr_u64(a + "ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
    w.kv_u32(a + "ple.eos_token_id", 5);
}

uint64_t name_hash(const std::string& n) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : n) h = (h ^ c) * 1099511628211ull;
    return h;
}

// Every tensor the blueprint expects, with seeded values: vectors, norms, HC and the PLE table FP32 (small, around
// 1 for norms); projections Q8_0 with scale 1/256 so activations stay in range through 4 blocks.
bool g_q6 = false;  // the down projections in Q6_K (fixture 2)
bool g_iq = false;  // routed experts in IQ4_NL, kept VJ_IQ_PACKED (fixture 3)

std::string build_model(std::string* err, uint32_t top_k = 64) {
    vjtest::GgufWriter probe;
    meta(probe, top_k);
    probe.tensor("token_embd.weight", {64, 128}, kF32, std::vector<uint8_t>(size_t(64) * 128 * 4, 0));
    probe.tensor("output.weight", {64, 128}, kF32, std::vector<uint8_t>(size_t(64) * 128 * 4, 0));
    // the fused Qwen4-35B-A3B layout (down_inject, qkv_gate, beta_alpha): the blueprint picks it from these names
    for (const char* n : {"blk.0.hc_attn_down_inject.weight", "blk.0.attn_qkv_gate.weight", "blk.2.attn_qkv_gate.weight"})
        probe.tensor(n, {32, 1}, kF32, std::vector<uint8_t>(32 * 4, 0));
    const std::string pp = vjtest::write_temp(probe.build(), "q4exp_e2e_probe");
    vegajet::GgufFile f;
    bp::Description d;
    const bool ok = f.open(pp) && bp::describe(f, d, err);
    std::remove(pp.c_str());
    if (!ok) return {};
    vjtest::GgufWriter w;
    meta(w, top_k);
    for (const auto& t : d.tensors) {
        // the last listed shape is the packed form the real file carries (attn_q: query + output gate)
        std::vector<uint64_t> ne = t.name.find("attn_q.weight") != std::string::npos ? t.shapes.back() : t.shapes.front();
        for (auto& x : ne)
            if (x == 0) x = 1;
        uint64_t n = 1;
        for (uint64_t x : ne) n *= x;
        const uint64_t seed = name_hash(t.name);
        const bool norm = t.name.find("norm") != std::string::npos;
        const bool f32 = ne.size() < 2 || ne[0] % 32 != 0 || norm || t.name.find("hc_") != std::string::npos ||
                         t.name.find("per_layer_token_embd") != std::string::npos || t.name.find("ssm_a") != std::string::npos ||
                         t.name.find("ssm_dt") != std::string::npos || t.name.find("ffn_gate_inp") != std::string::npos ||
                         t.name.find("ssm_conv1d") != std::string::npos;
        // the down projections in Q6_K (256-value disk blocks, as Qwen4-35B-A3B UD-Q4_K_XL): 512 / 256 = 2 disk blocks
        // per row, so TP=3 must cut the K range inside a disk block (core/vm_weight_upload.cpp 32-aligned slices)
        const bool q6 = !f32 && t.name.find("ffn_down") != std::string::npos && ne[0] % 256 == 0 &&
                        g_q6;
        if (g_iq && !f32 && t.name.find("_exps.weight") != std::string::npos) {
            // IQ4_NL experts (Flash-Next's down type; 32-value blocks, d f16 + 16 B of nibbles into the IQ4_NL table),
            // which the reference also reads (its Q2_0 support is missing; that decoder is checked against ggml
            // directly). The engine keeps them bit-exact (VJ_IQ_PACKED) and runs them through the MoeIq launches.
            const uint32_t type = kIQ4_NL;
            uint64_t rows = 1;
            for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
            std::vector<uint8_t> data(vegajet::ggml_row_bytes(type, ne[0]) * rows);
            for (size_t blk = 0; blk * 18 < data.size(); ++blk) {
                data[blk * 18] = 0x00;
                data[blk * 18 + 1] = 0x1C;  // f16 1/256: table values up to 127, the Q8_0 fixture's scale
                for (size_t j = 0; j < 16; ++j)
                    data[blk * 18 + 2 + j] = static_cast<uint8_t>(((blk * 16 + j) * 2654435761ull + seed) >> 11);
            }
            w.tensor(t.name, ne, type, data);
            continue;
        }
        if (q6) {
            uint64_t rows = 1;
            for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
            std::vector<uint8_t> data(vegajet::ggml_row_bytes(kQ6_K, ne[0]) * rows);
            for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>((i * 2654435761ull + seed) >> 7);
            for (size_t blk = 0; blk * 210 < data.size(); ++blk) {  // per block: 128 ql, 64 qh, 16 int8 scales, f16 d
                for (size_t s = 0; s < 16; ++s) data[blk * 210 + 192 + s] = static_cast<uint8_t>(int8_t(int(s % 7) - 3) ? int8_t(int(s % 7) - 3) : 1);
                data[blk * 210 + 208] = 0x00;
                data[blk * 210 + 209] = 0x10;  // f16 2^-11
            }
            w.tensor(t.name, ne, kQ6_K, data);
            continue;
        }
        if (f32) {
            std::vector<uint8_t> data(n * 4);
            for (uint64_t i = 0; i < n; ++i) {
                const float r = 0.001f * float((i * 2654435761ull + seed) % 2001) - 1.0f;  // [-1, 1]
                float v = norm ? 1.0f + 0.25f * r : 0.1f * r;
                if (t.name.find("ssm_a") != std::string::npos) v = -0.5f - 0.25f * std::fabs(r);
                std::memcpy(&data[i * 4], &v, 4);
            }
            w.tensor(t.name, ne, kF32, data);
        } else {
            uint64_t rows = 1;
            for (size_t i = 1; i < ne.size(); ++i) rows *= ne[i];
            std::vector<uint8_t> data(vegajet::ggml_row_bytes(kQ8_0, ne[0]) * rows);
            for (size_t blk = 0; blk * 34 < data.size(); ++blk) {
                data[blk * 34] = 0x00;
                data[blk * 34 + 1] = 0x1C;  // f16 1/256
                for (size_t j = 0; j < 32; ++j)
                    data[blk * 34 + 2 + j] = static_cast<uint8_t>(int8_t(((blk * 32 + j) * 40503u + seed) % 255 - 127));
            }
            w.tensor(t.name, ne, kQ8_0, data);
        }
    }
    return vjtest::write_temp(w.build(), "q4exp_e2e");
}

// The split Qwen3.8-Flash-Next layout of the same weights: hc_*_down_inject -> hc_*_down + hc_*_inject,
// attn_qkv_gate -> attn_qkv + attn_gate, ssm_beta_alpha -> ssm_beta + ssm_alpha (row slices, llama.cpp order: the
// first tensor's rows come first). The engine must give the fused file's answer on it exactly.
std::string split_model(const std::string& fused) {
    vegajet::GgufFile f;
    if (!f.open(fused)) return {};
    vjtest::GgufWriter w;
    meta(w);
    const uint64_t n_z = 32ull * 4, hc = 4;  // ssm.state_size * ssm.time_step_rank; hyper_connection.count
    for (const auto& t : f.tensors()) {
        const uint8_t* p = f.tensor_data(t);
        const uint64_t rb = vegajet::ggml_row_bytes(t.type, t.ne[0]), rows = t.ne[1];
        std::vector<uint64_t> ne(t.ne, t.ne + t.n_dims);
        const auto emit = [&](const std::string& name, uint64_t r0, uint64_t n) {
            std::vector<uint64_t> s = ne;
            s[1] = n;
            w.tensor(name, s, t.type, std::vector<uint8_t>(p + r0 * rb, p + (r0 + n) * rb));
        };
        const auto cut = [&](const std::string& fused_suffix, const std::string& a, const std::string& b, uint64_t nb) {
            const size_t at = t.name.find(fused_suffix);
            if (at == std::string::npos) return false;
            const std::string stem = t.name.substr(0, at);
            emit(stem + a, 0, rows - nb);
            emit(stem + b, rows - nb, nb);
            return true;
        };
        if (cut("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", hc) ||
            cut("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", hc) ||
            cut("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", n_z) ||
            cut("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", rows / 2))
            continue;
        w.tensor(t.name, ne, t.type, std::vector<uint8_t>(p, p + t.n_bytes()));
    }
    return vjtest::write_temp(w.build(), "q4exp_e2e_split");
}

struct Run {
    std::vector<int32_t> tokens;
    std::vector<float> logits;  // after the last step
    std::string error;
};

// The reference applies each RMSNorm gamma before its Q8 quantisation; the engine's default load-time gamma absorption
// folds it into the weights instead, which rounds differently and flips greedy tokens of this random model after a few
// steps. The oracle is therefore compared with absorption off (the engine's documented opt-out). This is a strict
// gamma-off control only; it does NOT show that default (absorbed) execution is correct (see test_rmsnorm_absorb).
// Batched prefill/verify is NOT overridden: the engine must pick the per-token path from the backend's capability.
struct GammaOffControl {
    GammaOffControl() { ::setenv("VEGAJET_NO_RMSNORM_ABSORB", "1", 1); }
    ~GammaOffControl() { ::unsetenv("VEGAJET_NO_RMSNORM_ABSORB"); }
};

Run engine_run(const std::string& path, uint32_t tp, const std::vector<int32_t>& prompt, uint32_t n_gen) {
    Run run;
    const GammaOffControl per_token;
    auto be = std::make_shared<ve::InterpBackend>(tp, 4 * kGiB);
    if (std::getenv("VJ_Q4E2E_TRACE")) {  // per-op output summaries (sum, first 3) for diagnosis against VJ_Q4REF_TRACE
        namespace vm = vegajet::vm;
        ve::InterpBackend* bp = be.get();
        be->trace = [bp](uint32_t rank, size_t i, const vm::VjVmOpDesc& d) {
            if (rank) return;
            uint64_t va = 0, n = 0;
            switch (d.opcode) {
                case vm::HcNorm: va = d.ptr2, n = uint64_t(d.rows) * d.cols; break;
                case vm::HcReduce: va = d.ptr2, n = d.cols; break;
                case vm::HcPost: va = d.ptr0, n = uint64_t(d.rows) * d.cols; break;
                case vm::HcActScale: va = d.ptr1, n = d.cols; break;
                case vm::MoeExpertCombine: va = d.ptr3, n = d.cols; break;
                case vm::GemvF32: va = d.ptr2, n = d.rows; break;
                case vm::GatedNorm: va = d.ptr3, n = uint64_t(d.rows) * d.cols; break;
                case vm::PleGate: va = d.ptr4, n = uint64_t(d.rows) * d.cols; break;
                case vm::PleConv: va = d.ptr4, n = d.rows; break;
                case vm::FlashDecodeGqa: break;
                default:
                    if ((d.opcode == vm::GemvQ8Dp4a || d.opcode == vm::GemvQ4A8 || d.opcode == vm::GemvQ4Dot8) &&
                        !(d.flags & vm::ExpertIndexed))
                        va = d.ptr4, n = d.rows;
            }
            if (!va || !n) {
                std::printf("  op %4zu %-18s\n", i, vegajet::vminterp::opcode_name(d.opcode));
                return;
            }
            const float* x = reinterpret_cast<const float*>(bp->memory().raw(va, n * 4));
            double s = 0;
            for (uint64_t j = 0; j < n; ++j) s += x[j];
            std::printf("  op %4zu %-18s n %6llu sum %12.6f  %.4f %.4f %.4f .. %.4f %.4f %.4f\n", i,
                        vegajet::vminterp::opcode_name(d.opcode), (unsigned long long)n, s, x[0], n > 1 ? x[1] : 0.f,
                        n > 2 ? x[2] : 0.f, n > 2 ? x[n - 3] : 0.f, n > 1 ? x[n - 2] : 0.f, x[n - 1]);
            if ((d.opcode == vm::HcNorm || d.opcode == vm::HcPost) && d.rows > 1) {
                const float* in = reinterpret_cast<const float*>(bp->memory().raw(d.ptr0, n * 4));
                for (uint32_t r = 0; r < d.rows; ++r) {
                    double si = 0, so = 0;
                    for (uint32_t c = 0; c < d.cols; ++c) si += in[uint64_t(r) * d.cols + c], so += x[uint64_t(r) * d.cols + c];
                    std::printf("       row %u in-sum %10.4f out-sum %10.4f  in0 %.4f\n", r, si, so, in[uint64_t(r) * d.cols]);
                }
            }
        };
    }
    auto rec = std::make_shared<std::vector<int32_t>>();
    ve::Options vo;
    vo.tp = tp;
    vo.dp = 1;
    vo.ctx = 64;
    vo.tokenize = [&prompt](const vegajet::serve::GenerateRequest&) { return prompt; };
    vo.detokenize = [rec](int32_t t) {
        rec->push_back(t);
        return std::string();
    };
    vegajet::universal::ExecutorOptions o;
    o.artifact = path;
    o.vram_budget_bytes = 30 * kGiB;
    o.tp = tp;
    o.ctx = 64;
    o.engine_factory = ve::make_factory(vo, be);
    std::string err;
    auto ex = vegajet::universal::open_executor(o, &err);
    if (!ex || !ex->ok() || !ex->engine()) {
        run.error = "open_executor: " + err + (ex && !ex->ok() ? " (" + ex->refusal().describe() + ")" : "");
        return run;
    }
    const auto* eng = dynamic_cast<const ve::VmEngine*>(ex->engine());
    if (!eng) {
        run.error = "the attached engine is not a VmEngine";
        return run;
    }
    if (g_iq && ex->formats().expert != vegajet::quant::NativeFormat::VJ_IQ_PACKED) {
        run.error = std::string("IQ experts were repacked to ") + vegajet::quant::native_format_name(ex->formats().expert);
        return run;
    }
    ve::InterpBackend::Workspace ws;
    ws.act_bytes = 1ull << 20;
    be->attach(eng->replicas()[0]->st, ws);
    vegajet::serve::GenerateRequest rq;
    rq.max_tokens = n_gen;
    const auto res = ex->generate_fn()(rq, [](std::string_view) { return true; });
    if (!res.error.empty()) {
        run.error = "generate: " + res.error + (be->error().empty() ? "" : " / " + be->error());
        return run;
    }
    run.tokens = *rec;
    // A run that reports no error must still have executed: not an error finish with an empty reason, at least one
    // interpreted token, the requested number of tokens (the fixture prompt is chosen so that no EOS cuts it short)
    // and a readable, non-empty logits vector. An empty result is a failure, never a vacuous pass.
    const std::string fin = vegajet::serve::finish_reason_name(res.finish);
    if (res.finish == vegajet::serve::FinishReason::Error) {
        run.error = "generate finished with an error and an empty reason";
        return run;
    }
    if (be->stats().tokens == 0 || run.tokens.size() != n_gen) {
        run.error = "generate returned " + std::to_string(run.tokens.size()) + " of " + std::to_string(n_gen) +
                    " tokens (finish " + fin + ", " + std::to_string(be->stats().tokens) + " interpreted tokens)";
        return run;
    }
    const auto& st = eng->replicas()[0]->st[0];
    if (!st.logits_va || !st.logits_n) {
        run.error = "the engine describes no logits region";
        return run;
    }
    // vocabulary-sharded head: gather every rank's slice by its row offset
    const auto& reps0 = eng->replicas()[0]->st;
    const bool sharded = reps0.size() > 1 && st.head_sharded;
    uint64_t vocab = st.logits_n;
    if (sharded) {
        vocab = 0;
        for (const auto& rs : reps0) vocab = std::max<uint64_t>(vocab, uint64_t(rs.head_row0) + rs.logits_n);
    }
    run.logits.assign(vocab, std::numeric_limits<float>::quiet_NaN());
    for (size_t t = 0; t < (sharded ? reps0.size() : 1u); ++t) {
        const auto& rs = reps0[t];
        std::string dwhy;
        std::vector<float> part(rs.logits_n);
        if (!be->download(uint32_t(t), part.data(), rs.logits_va, part.size() * 4, &dwhy) ||
            (sharded ? rs.head_row0 : 0) + part.size() > run.logits.size()) {
            run.error = "logits read-back failed on rank " + std::to_string(t) + ": " + dwhy + " (" +
                        std::to_string(part.size() * 4) + " B, " + std::to_string(be->stats().tokens) +
                        " interpreted tokens, finish " + fin + ")";
            run.logits.clear();
            return run;
        }
        std::copy(part.begin(), part.end(), run.logits.begin() + static_cast<std::ptrdiff_t>(sharded ? rs.head_row0 : 0));
    }
    for (float v : run.logits)
        if (std::isnan(v)) {
            run.error = "gathered logits have unwritten rows";
            run.logits.clear();
            return run;
        }
    return run;
}

// Fixture 1 (Q8_0 everywhere): the engine's greedy tokens equal the reference's and the final logits stay within
// 10 % of its peak (int8 activation quantisation at FF 512). Fixture 2 (Q6_K down projections, 256-value disk blocks):
// the engine requantises them to the lossless 8-bit tier while the reference reads Q6_K exactly, which flips
// near-ties of this random model after a few tokens, so the reference fixes only the first token there; the TP=2 /
// TP=3 runs, whose 5/5/6 FF slices cut inside the Q6_K blocks, must reproduce TP=1 (tokens exact, logits to FP32
// re-association of the AllReduce).
int run_fixture(bool q6, bool trace) {
    g_q6 = q6;
    const std::string fx = q6 ? "Q6_K down" : g_iq ? "IQ experts" : "Q8_0";
    std::string err;
    const std::string path = build_model(&err);
    check(!path.empty(), "the synthetic qwen4exp GGUF describes and is written", fx + ": " + err);
    if (path.empty()) return 1;
    const std::vector<int32_t> prompt = trace ? std::vector<int32_t>{11, 22, 33, 44} : std::vector<int32_t>{11, 22, 33, 44, 5, 66};
    const uint32_t n_gen = trace ? 1 : 8;  // 5 = PLE EOS: cuts the n-gram context
    vegajet::qwen4exp::Qwen4ExpRef ref;
    vegajet::qwen4exp::RefOptions ro;
    ro.threads = 1;
    ro.kv_f16 = false;
    ro.load_mtp = false;
    ro.gpu_q8 = true;
    const bool ref_ok = ref.open(path, ro);
    check(ref_ok, "the reference forward opens the synthetic file", fx + ": " + ref.error());
    if (!ref_ok) return 1;
    std::vector<int32_t> want;
    std::vector<float> want_logits;
    {
        ref.reset();
        std::vector<float> lg;
        for (int32_t t : prompt) lg = ref.step(t);
        for (uint32_t i = 0; i < n_gen; ++i) {
            const int32_t nx = int32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
            want.push_back(nx);
            // the engine stops once it has emitted the last token (no step for it), so its final logits are those that
            // produced that token
            want_logits = lg;
            if (i + 1 < n_gen) lg = ref.step(nx);
        }
    }
    std::string ws;
    for (int32_t t : want) ws += std::to_string(t) + " ";
    std::printf("%s reference greedy: %s\n", fx.c_str(), ws.c_str());

    Run base;
    for (uint32_t tp : trace ? std::vector<uint32_t>{1u} : std::vector<uint32_t>{1u, 2u, 3u}) {
        const Run r = engine_run(path, tp, prompt, n_gen);
        const std::string tag = fx + " TP=" + std::to_string(tp);
        check(r.error.empty(), "the engine generates through InterpBackend", tag + ": " + r.error);
        if (!r.error.empty()) continue;
        std::string got;
        for (int32_t t : r.tokens) got += std::to_string(t) + " ";
        double md = 0, mx = 0;
        if (r.logits.size() == want_logits.size())
            for (size_t i = 0; i < r.logits.size(); ++i) {
                md = std::max(md, double(std::fabs(r.logits[i] - want_logits[i])));
                mx = std::max(mx, double(std::fabs(want_logits[i])));
            }
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s: max |d| %.4g of max |logit| %.4g (%zu logits)", tag.c_str(), md, mx, r.logits.size());
        if (g_iq) {
            // the reference q8-quantizes IQ4_NL activations (its gpu_q8 K-quant path) where the engine's VJ_IQ_PACKED
            // GEMV keeps them FP32, and this synthetic net amplifies that rounding layer over layer (layer 0's FFN
            // output agrees to 0.3-0.7 %): the op itself is checked bit-exact against the ggml decoders in
            // test_vm_interp_iq; here the TP / split agreement below is the exact check
            std::printf("  %s (IQ experts: got '%s', reference '%s')\n", buf, got.c_str(), ws.c_str());
        } else if (!q6) {
            check(r.tokens == want, "greedy tokens equal the qwen4exp reference", tag + ": got '" + got + "' want '" + ws + "'");
            check(r.logits.size() == want_logits.size() && md <= 0.10 * std::max(mx, 1.0),
                  "final logits within 10% of the reference's peak (int8 activation quantisation)", buf);
        } else {
            check(!r.tokens.empty() && r.tokens[0] == want[0], "the first token equals the reference", tag + ": got '" + got + "'");
            std::printf("  %s\n", buf);
        }
        if (tp == 1) {
            base = r;
        } else {
            double td = 0, tm = 0;  // the AllReduce re-associates the FF partial sums: rounding only
            if (r.logits.size() == base.logits.size())
                for (size_t i = 0; i < r.logits.size(); ++i) {
                    td = std::max(td, double(std::fabs(r.logits[i] - base.logits[i])));
                    tm = std::max(tm, double(std::fabs(base.logits[i])));
                }
            std::snprintf(buf, sizeof buf, "%s: max |d| %.3g vs TP=1", tag.c_str(), td);
            check(!base.tokens.empty() && !base.logits.empty() && r.tokens == base.tokens &&
                      r.logits.size() == base.logits.size() && td <= 1e-3 * std::max(tm, 1.0),
                  "TP=2 / TP=3 reproduce TP=1 (identical tokens, logits within FP32 re-association)", buf);
        }
    }
    if (!q6 && !trace && !base.tokens.empty()) {  // the split layout of the same weights gives the same answer
        const std::string sp = split_model(path);
        check(!sp.empty(), "the split-layout copy of the fixture is written");
        for (uint32_t tp : {1u, 3u}) {
            if (sp.empty()) break;
            const Run r = engine_run(sp, tp, prompt, n_gen);
            const std::string tag = fx + " split TP=" + std::to_string(tp);
            double td = 0;
            if (r.logits.size() == base.logits.size())
                for (size_t i = 0; i < r.logits.size(); ++i) td = std::max(td, double(std::fabs(r.logits[i] - base.logits[i])));
            char buf[160];
            std::snprintf(buf, sizeof buf, "%s: %s max |d| %.3g vs fused TP=1", tag.c_str(), r.error.c_str(), td);
            check(r.error.empty() && r.tokens == base.tokens && r.logits.size() == base.logits.size() && td <= 1e-3,
                  "the split hc / qkv / beta-alpha layout reproduces the fused one", buf);
        }
        if (!sp.empty()) std::remove(sp.c_str());
    }
    if (!std::getenv("VJ_Q4E2E_KEEP")) std::remove(path.c_str());
    else std::printf("kept %s\n", path.c_str());
    return 0;
}

}  // namespace

int main() {
    const bool trace = std::getenv("VJ_Q4E2E_TRACE") != nullptr;
    g_iq = trace && std::getenv("VJ_Q4E2E_IQ") != nullptr;  // trace the IQ-expert fixture instead
    if (!trace) {
    {   // explicit capability and direct refusal: the interpreter has no batched (M>1) dispatch
        ve::InterpBackend ib(1, 1 * kGiB);
        ve::MockBackend mb(1, 1 * kGiB, [](const std::vector<int32_t>&) { return int32_t(0); });
        check(!ib.supports_batch_dispatch(), "InterpBackend advertises no batch dispatch capability");
        check(!mb.supports_batch_dispatch(), "Backend default batch dispatch capability is false (MockBackend)");
        std::string why;
        const bool sub_ok = ib.submit_batch_dispatches(0, std::vector<ve::BatchDispatch>(1), &why);
        check(!sub_ok && why.find("no batched") != std::string::npos,
              "direct submit_batch_dispatches on InterpBackend is refused with an explicit reason", why);
    }
    }
    if (!trace) {  // default environment, prompt >= 4 tokens: per-token fallback must produce tokens
        std::string err;
        const std::string np = build_model(&err);
        check(!np.empty(), "the synthetic qwen4exp GGUF for the default-fallback check is written", err);
        if (!np.empty()) {
            const Run nr = engine_run(np, 1, {11, 22, 33, 44, 5, 66}, 8);
            check(nr.error.empty() && nr.tokens.size() == 8,
                  "default prefill (no VEGAJET_BATCH_* override) falls back to per-token on InterpBackend", nr.error);
            const auto full = engine_run(np, 2, std::vector<int32_t>(64, 11), 1);
            check(full.tokens.empty() && full.error.find("no generation room") != std::string::npos,
                  "no request override: a full context is refused before prefill", full.error);
            std::remove(np.c_str());
        }
        const auto narrow = build_model(&err, 8);
        check(!narrow.empty(), "tiny indexer bound fixture is written", err);
        if (!narrow.empty()) {
            const auto refused = engine_run(narrow, 2, {11, 22}, 1);
            check(refused.tokens.empty() && refused.error.find("outside exact dense bound") != std::string::npos,
                  "effective context floor exceeds writerless indexer bound", refused.error);
            std::remove(narrow.c_str());
        }
    }
    run_fixture(false, trace);
    if (!trace) run_fixture(true, trace);
    if (!trace) {
        g_iq = true;
        run_fixture(false, trace);
        g_iq = false;
    }
    if (g_fail) {
        std::printf("test_interp_qwen4exp_e2e: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_interp_qwen4exp_e2e: all checks passed\n");
    return 0;
}
