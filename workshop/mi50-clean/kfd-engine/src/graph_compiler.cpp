#include "graph_compiler.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>

namespace vegajet {
namespace compiler {

// ============================================================================
// Minimal Zero-Dependency FIPS 180-4 SHA-256
// ============================================================================
std::string sha256_hex(const void* data, size_t len) {
    static constexpr uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };

    uint32_t h[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };

    const auto* bytes = static_cast<const uint8_t*>(data);
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    size_t padded = ((len + 9u + 63u) / 64u) * 64u;
    std::vector<uint8_t> msg(padded, 0u);
    if (len > 0) std::memcpy(msg.data(), bytes, len);
    msg[len] = 0x80u;
    for (int i = 0; i < 8; ++i) msg[padded - 1u - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);

    for (size_t chunk = 0; chunk < padded; chunk += 64u) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[chunk + i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(msg[chunk + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(msg[chunk + i * 4 + 2]) << 8)  |
                   (static_cast<uint32_t>(msg[chunk + i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19)  ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char buf[65];
    for (int i = 0; i < 8; ++i) std::snprintf(buf + i * 8, 9, "%08x", h[i]);
    return std::string(buf, 64);
}

uint32_t VjIrGraph::add_tensor(const std::string& nm, bool is_ext, uint32_t m_mult,
                               uint32_t cols, uint32_t elem_b, VjDType dt) {
    VjTensorSym t;
    t.id = static_cast<uint32_t>(tensors.size());
    t.name = nm;
    t.is_weight_or_io = is_ext;
    t.dim_m_mult = m_mult;
    t.cols = cols;
    t.elem_bytes = elem_b;
    t.dtype = dt;
    tensors.push_back(std::move(t));
    return static_cast<uint32_t>(tensors.size() - 1u);
}

uint32_t VjIrGraph::add_node(VjIrOpKind op, const std::string& tag,
                             std::vector<uint32_t> ins, std::vector<uint32_t> outs,
                             uint32_t rows, uint32_t cols, uint32_t aux0, float eps) {
    VjIrNode n;
    n.id      = static_cast<uint32_t>(nodes.size());
    n.op      = op;
    n.tag     = tag;
    n.inputs  = std::move(ins);
    n.outputs = std::move(outs);
    n.rows    = rows;
    n.cols    = cols;
    n.aux0    = aux0;
    n.eps     = eps;
    nodes.push_back(std::move(n));
    return static_cast<uint32_t>(nodes.size() - 1u);
}

// ============================================================================
// Load-Time Fusion PassManager
//   Pass 1: [AllReduce ->] ResidualAdd -> RMSNorm -> Quantize  => FusedArResRmsQuant (1 Wave64 DPP pass)
//   Pass 2: Linear(QKV) -> QkNorm -> RoPE -> PagedKvWrite      => FusedQkvQkNormRopeKv
//   Pass 3: MoERouter -> SharedExpert -> MoEFFN                => FusedMonoMoeBlock (weight-major MonoMoE)
// ============================================================================
FusionStats VjGraphCompiler::run_fusion_passes(VjIrGraph& g) {
    FusionStats st;
    st.ops_before = static_cast<uint32_t>(g.nodes.size());

    const size_t N = g.nodes.size();
    for (size_t i = 0; i < N; ++i) {
        if (g.nodes[i].eliminated) continue;

        // Pass 1a: AllReduce -> ResidualAdd -> RMSNorm -> Quantize
        if (i + 3 < N &&
            g.nodes[i].op     == VjIrOpKind::AllReduce &&
            g.nodes[i + 1].op == VjIrOpKind::ResidualAdd &&
            g.nodes[i + 2].op == VjIrOpKind::RMSNorm &&
            g.nodes[i + 3].op == VjIrOpKind::Quantize) {
            auto& fused = g.nodes[i];
            fused.op    = VjIrOpKind::FusedArResRmsQuant;
            fused.tag  += "+Res+RMS+Quant";
            // Inputs: [x_ar_in, residual_in, rms_weight]
            uint32_t x_in   = fused.inputs.empty() ? 0u : fused.inputs[0];
            uint32_t res_in = (g.nodes[i + 1].inputs.size() >= 2u) ? g.nodes[i + 1].inputs[1] : x_in;
            uint32_t w_rms  = (g.nodes[i + 2].inputs.size() >= 2u) ? g.nodes[i + 2].inputs[1] : 0u;
            fused.inputs    = {x_in, res_in, w_rms};
            // Outputs: [q8_out, d_out, updated_residual]
            fused.outputs   = g.nodes[i + 3].outputs;
            if (!g.nodes[i + 1].outputs.empty()) fused.outputs.push_back(g.nodes[i + 1].outputs[0]);
            fused.cols      = g.nodes[i + 2].cols;
            fused.eps       = g.nodes[i + 2].eps;
            g.nodes[i + 1].eliminated = true;
            g.nodes[i + 2].eliminated = true;
            g.nodes[i + 3].eliminated = true;
            ++st.fused_ar_res_rms_quant;
            i += 3;
            continue;
        }

        // Pass 1b: ResidualAdd -> RMSNorm -> Quantize (single-GPU / post-embed path)
        if (i + 2 < N &&
            g.nodes[i].op     == VjIrOpKind::ResidualAdd &&
            g.nodes[i + 1].op == VjIrOpKind::RMSNorm &&
            g.nodes[i + 2].op == VjIrOpKind::Quantize) {
            auto& fused = g.nodes[i];
            fused.op    = VjIrOpKind::FusedArResRmsQuant;
            fused.tag  += "+RMS+Quant";
            uint32_t x_in   = fused.inputs.empty() ? 0u : fused.inputs[0];
            uint32_t res_in = (fused.inputs.size() >= 2u) ? fused.inputs[1] : x_in;
            uint32_t w_rms  = (g.nodes[i + 1].inputs.size() >= 2u) ? g.nodes[i + 1].inputs[1] : 0u;
            uint32_t res_out = fused.outputs.empty() ? res_in : fused.outputs[0];
            fused.inputs    = {x_in, res_in, w_rms};
            fused.outputs   = g.nodes[i + 2].outputs;
            fused.outputs.push_back(res_out);
            fused.cols      = g.nodes[i + 1].cols;
            fused.eps       = g.nodes[i + 1].eps;
            g.nodes[i + 1].eliminated = true;
            g.nodes[i + 2].eliminated = true;
            ++st.fused_ar_res_rms_quant;
            i += 2;
            continue;
        }

        // Pass 2: Linear(QKV) -> QkNorm -> RoPE -> PagedKvWrite
        if (i + 3 < N &&
            g.nodes[i].op     == VjIrOpKind::Linear &&
            g.nodes[i + 1].op == VjIrOpKind::QkNorm &&
            g.nodes[i + 2].op == VjIrOpKind::RoPE &&
            g.nodes[i + 3].op == VjIrOpKind::PagedKvWrite) {
            auto& fused = g.nodes[i];
            fused.op    = VjIrOpKind::FusedQkvQkNormRopeKv;
            fused.tag  += "+QkNorm+RoPE+KvWrite";
            for (uint32_t t : g.nodes[i + 1].inputs) if (std::find(fused.inputs.begin(), fused.inputs.end(), t) == fused.inputs.end()) fused.inputs.push_back(t);
            fused.outputs = g.nodes[i + 3].outputs;
            fused.aux0    = g.nodes[i + 2].aux0;
            g.nodes[i + 1].eliminated = true;
            g.nodes[i + 2].eliminated = true;
            g.nodes[i + 3].eliminated = true;
            ++st.fused_qkv_rope_kv;
            i += 3;
            continue;
        }

        // Pass 3: MoERouter -> SharedExpert -> MoEFFN => FusedMonoMoeBlock (weight-major MonoMoE!)
        if (i + 2 < N &&
            g.nodes[i].op     == VjIrOpKind::MoERouter &&
            g.nodes[i + 1].op == VjIrOpKind::SharedExpert &&
            g.nodes[i + 2].op == VjIrOpKind::MoEFFN) {
            auto& fused = g.nodes[i];
            fused.op    = VjIrOpKind::FusedMonoMoeBlock;
            fused.tag  += "+Shared+MonoMoE";
            for (uint32_t t : g.nodes[i + 1].inputs) if (std::find(fused.inputs.begin(), fused.inputs.end(), t) == fused.inputs.end()) fused.inputs.push_back(t);
            for (uint32_t t : g.nodes[i + 2].inputs) if (std::find(fused.inputs.begin(), fused.inputs.end(), t) == fused.inputs.end()) fused.inputs.push_back(t);
            fused.outputs = g.nodes[i + 2].outputs;
            g.nodes[i + 1].eliminated = true;
            g.nodes[i + 2].eliminated = true;
            ++st.fused_mono_moe;
            i += 2;
            continue;
        }
    }

    // Compact eliminated nodes
    std::vector<VjIrNode> kept;
    kept.reserve(N);
    for (auto& n : g.nodes) {
        if (!n.eliminated) {
            n.id = static_cast<uint32_t>(kept.size());
            kept.push_back(std::move(n));
        }
    }
    g.nodes.swap(kept);
    st.ops_after = static_cast<uint32_t>(g.nodes.size());
    return st;
}

// ============================================================================
// Symbolic-Shape Workspace Lifetime Interval Packing (ONE static 2 MiB-aligned VRAM arena)
// ============================================================================
WorkspacePlan VjGraphCompiler::plan_workspace(VjIrGraph& g, uint32_t batch_M) {
    WorkspacePlan wp;
    const uint32_t T = static_cast<uint32_t>(g.tensors.size());
    std::vector<int32_t> first_use(T, -1);
    std::vector<int32_t> last_use(T, -1);

    for (size_t op_i = 0; op_i < g.nodes.size(); ++op_i) {
        const auto& n = g.nodes[op_i];
        auto touch = [&](uint32_t tid) {
            if (tid >= T) return;
            if (first_use[tid] < 0) first_use[tid] = static_cast<int32_t>(op_i);
            last_use[tid] = static_cast<int32_t>(op_i);
        };
        for (uint32_t tid : n.inputs)  touch(tid);
        for (uint32_t tid : n.outputs) touch(tid);
    }

    struct Interval {
        uint32_t tid;
        int32_t  start;
        int32_t  end;
        uint64_t bytes;
    };
    std::vector<Interval> ivs;
    for (uint32_t tid = 0; tid < T; ++tid) {
        auto& sym = g.tensors[tid];
        if (sym.is_weight_or_io || first_use[tid] < 0) continue;
        const uint64_t mult = (sym.dim_m_mult == 0u) ? 1ULL : (static_cast<uint64_t>(batch_M) * sym.dim_m_mult);
        const uint64_t raw  = mult * sym.cols * sym.elem_bytes;
        const uint64_t aln  = (raw + 255ULL) & ~255ULL;
        sym.alloc_bytes     = aln;
        wp.naive_sum_bytes += aln;
        ++wp.num_live_tensors;
        ivs.push_back(Interval{tid, first_use[tid], last_use[tid], aln});
    }

    // Sort by start time ascending, then size descending (classic optimal greedy interval packing)
    std::sort(ivs.begin(), ivs.end(), [](const Interval& a, const Interval& b) {
        if (a.start != b.start) return a.start < b.start;
        return a.bytes > b.bytes;
    });

    struct Placed {
        uint64_t off;
        uint64_t end_off;
        int32_t  live_start;
        int32_t  live_end;
    };
    std::vector<Placed> placed;
    uint64_t max_end = 0;

    for (const auto& iv : ivs) {
        // Collect all active overlapping byte ranges
        std::vector<std::pair<uint64_t, uint64_t>> busy;
        for (const auto& p : placed) {
            if (!(p.live_end < iv.start || p.live_start > iv.end)) {
                busy.emplace_back(p.off, p.end_off);
            }
        }
        std::sort(busy.begin(), busy.end());

        // First-fit free gap inside static arena
        uint64_t cand = 0;
        for (const auto& b : busy) {
            if (cand + iv.bytes <= b.first) break;
            if (b.second > cand) cand = (b.second + 255ULL) & ~255ULL;
        }
        g.tensors[iv.tid].arena_offset = cand;
        placed.push_back(Placed{cand, cand + iv.bytes, iv.start, iv.end});
        max_end = std::max(max_end, cand + iv.bytes);
    }

    wp.packed_bytes   = max_end;
    constexpr uint64_t k2M = 2ULL * 1024ULL * 1024ULL;
    wp.arena_2m_bytes = (max_end == 0ULL) ? k2M : (((max_end + k2M - 1ULL) / k2M) * k2M);
    return wp;
}

std::string VjGraphCompiler::fingerprint_graph(const VjIrGraph& g, uint32_t batch_M, const std::string& arch) {
    std::ostringstream oss;
    oss << arch << "|M=" << batch_M << "|G=" << g.name << "|";
    for (const auto& n : g.nodes) {
        oss << static_cast<uint32_t>(n.op) << ":" << n.rows << "x" << n.cols << ":" << n.aux0 << ";";
    }
    std::string s = oss.str();
    return sha256_hex(s.data(), s.size());
}

CompiledGraphArtifact VjGraphCompiler::compile(VjIrGraph& g,
                                               uint32_t batch_M,
                                               uint64_t workspace_base_va,
                                               uint32_t m_hit_threshold,
                                               const std::string& jit_cache_dir) {
    CompiledGraphArtifact art;
    art.fusion     = run_fusion_passes(g);
    art.workspace  = plan_workspace(g, batch_M);
    art.sha256_hex = fingerprint_graph(g, batch_M, "gfx906");

    // Check optional SHA-256 JIT specialization cache (zero-latency fallback to persistent bytecode VM .hsaco)
    art.hsaco_path = "build/vegajet_megakernel_vm.hsaco";
    if (!jit_cache_dir.empty()) {
        std::filesystem::path cached = std::filesystem::path(jit_cache_dir) / (art.sha256_hex.substr(0, 16) + ".hsaco");
        std::error_code ec;
        if (std::filesystem::exists(cached, ec)) {
            art.jit_cache_hit = true;
            art.hsaco_path    = cached.string();
        }
    }

    auto resolve_va = [&](uint32_t tid) -> uint64_t {
        if (tid >= g.tensors.size()) return 0ULL;
        const auto& t = g.tensors[tid];
        return t.is_weight_or_io ? t.external_va : (workspace_base_va + t.arena_offset);
    };

    // Dynamic per-descriptor glc/slc toggled by M_hit:
    //   M <= m_hit_threshold -> streaming glc=1 slc=1 weight reads
    //   M >  m_hit_threshold -> L2-cached weight reads for weight reuse!
    const uint32_t base_flags = ((batch_M <= m_hit_threshold) ? kVmFlagNonTemporalW : 0u)
                              | kVmFlagSurgicalGlc | kVmFlagBarrierAfter;

    for (const auto& n : g.nodes) {
        VjVmOpDesc d{};
        d.flags = base_flags;
        d.rows  = n.rows;
        d.cols  = n.cols;
        d.aux0  = n.aux0;
        d.eps   = n.eps;

        if (n.op == VjIrOpKind::FusedArResRmsQuant) {
            d.opcode = VM_OP_RES_RMS_QUANT;
            d.ptr0   = (n.inputs.size() > 0) ? resolve_va(n.inputs[0]) : 0ULL;   // x_in
            d.ptr1   = (n.inputs.size() > 1) ? resolve_va(n.inputs[1]) : 0ULL;   // res_in
            d.ptr2   = (n.inputs.size() > 2) ? resolve_va(n.inputs[2]) : 0ULL;   // rms_w
            d.ptr3   = (n.outputs.size() > 0) ? resolve_va(n.outputs[0]) : 0ULL; // out_q8
            d.ptr4   = (n.outputs.size() > 1) ? resolve_va(n.outputs[1]) : 0ULL; // out_d
            // If a 3rd output (updated residual) exists, store its VA in aux0/ptr1 in-place when aliased
            art.bytecode.push_back(d);
        } else if (n.op == VjIrOpKind::Linear) {
            d.opcode = VM_OP_LINEAR_Q8_DP4A;
            // inputs: [w_qs, w_ds, x_q8, x_d], outputs: [y_out]
            d.ptr0   = (n.inputs.size() > 0) ? resolve_va(n.inputs[0]) : 0ULL;
            d.ptr1   = (n.inputs.size() > 1) ? resolve_va(n.inputs[1]) : 0ULL;
            d.ptr2   = (n.inputs.size() > 2) ? resolve_va(n.inputs[2]) : 0ULL;
            d.ptr3   = (n.inputs.size() > 3) ? resolve_va(n.inputs[3]) : 0ULL;
            d.ptr4   = (n.outputs.size() > 0) ? resolve_va(n.outputs[0]) : 0ULL;
            art.bytecode.push_back(d);
        } else if (n.op == VjIrOpKind::ActMul) {
            d.opcode = VM_OP_ACT_MUL_QUANT;
            // inputs: [gate, up], outputs: [out_q8, out_d]
            d.ptr0   = (n.inputs.size() > 0) ? resolve_va(n.inputs[0]) : 0ULL;
            d.ptr1   = (n.inputs.size() > 1) ? resolve_va(n.inputs[1]) : 0ULL;
            d.ptr2   = (n.outputs.size() > 0) ? resolve_va(n.outputs[0]) : 0ULL;
            d.ptr3   = (n.outputs.size() > 1) ? resolve_va(n.outputs[1]) : 0ULL;
            art.bytecode.push_back(d);
        } else if (n.op == VjIrOpKind::QkNorm || n.op == VjIrOpKind::FusedQkvQkNormRopeKv) {
            d.opcode = VM_OP_QKNORM_ROPE;
            d.ptr0   = (n.inputs.size() > 0) ? resolve_va(n.inputs[0]) : 0ULL;
            d.ptr1   = (n.inputs.size() > 1) ? resolve_va(n.inputs[1]) : 0ULL;
            d.ptr2   = (n.outputs.size() > 0) ? resolve_va(n.outputs[0]) : 0ULL;
            art.bytecode.push_back(d);
        }
    }
    return art;
}

} // namespace compiler
} // namespace vegajet
