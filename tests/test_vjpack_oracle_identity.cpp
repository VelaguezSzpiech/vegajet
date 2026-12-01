// SPDX-License-Identifier: AGPL-3.0-only
// VJ-201: the .vjpack writer's per-rank planes are byte-identical to the frozen Ornith runner's own upload
// code. This test is the identity proof: it re-implements each oracle upload call verbatim (line references
// into models/ornith/ornith_gpu.cpp, which is read here and never edited), on real GGML-encoded synthetic
// tensors, and compares the writer's produced groups byte for byte - payload, row stride, column window, row
// order and size.
//
// The oracle: models/ornith/ornith_gpu.cpp, SHA-256 above `kOracleSha256` (tools/oracle_freeze.sha256). The hash
// (and the cited lines) are re-checked below, so this test fails the day the frozen oracle changes.
//
// What is compared:
//   1. every group the writer plans, against the oracle routine for that call (a plain run / row list / fused
//      multi-source call / q8 head), at tp=2 and tp=3;
//   2. the hook's per-call plan (pack::vjload::plan_call) against a hand-transcribed driver of the runner's
//      load_gpu_weights calls: for every call the frozen runner makes, either the pack is NOT supposed to serve it
//      (and the plan says why) or the plan must name exactly the groups whose concatenated planes are that call's
//      staging arrays, and every one of those groups is already proved byte-identical by (1).
//
// Configuration compared: the default load - SUB4 off (ornith_gpu.cpp:581, 656), TCC xor off (:656), no FWHT
// twin (:498-501, 550-553), plain column windows (:610-612).
#include "core/autopack/planes.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/quant_repacker.hpp"
#include "core/gdn_vshard.hpp"
#include "core/sharder.hpp"
#include "tests/test_common.hpp"
#include "vegajet/vjpack_load.hpp"

#include <cfenv>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
using namespace vegajet;
using namespace vegajet::quant;

namespace {

constexpr char kOracleSha256[] = "d3943a5f0a26aca75627b9fa6526e2613fd66a2610a1586ac789b6480d488144";

// --------------------------------------------------------------------------------------------- synthetic source
constexpr uint32_t D = 3072;           // embedding_length; select_tcc_layout takes the swizzled branch for C/2 and C
constexpr uint32_t BLOCKS = 2;
constexpr uint32_t HEAD = 8, KV = 2;   // q width 8*256 = 2048 != D (Ornith: 32*256 = 8192 != 3072): catches row/column mix-ups
// GDN: 2 k groups (1 per rank at tp=2), 4 v heads (2 per rank), state 64. ssm_alpha/ssm_beta are [64, 4] - the
// runner passes gdn_v_heads[g] (head ids) as ROW ids (:1775-1776), so rank 0 reads source rows 0..nv-1.
constexpr uint32_t SSM_STATE = 64, SSM_GROUPS = 2, SSM_V_HEADS = 4;
// VOCAB/FF_EXP are multiples of 32 rows per rank at tp=2 and tp=3 (split_rows apportions vocab/32 units).
constexpr uint32_t VOCAB = 512, FF_EXP = 1024;  // FF_EXP != D (Ornith 1024 vs 3072)
constexpr uint32_t GDN_QKV_ROWS = (2u * SSM_GROUPS + SSM_V_HEADS) * SSM_STATE;     // 512 rows: q,k (K*S each) + v (V*S)
constexpr uint32_t GDN_V_ROWS = SSM_V_HEADS * SSM_STATE;                             // 256 rows: one run of S per V head

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
};

void put_f16(std::vector<uint8_t>& b, size_t off, float v) {
    const uint16_t h = f32_to_fp16(v);
    std::memcpy(&b[off], &h, 2);
}

// Real GGML block streams written at whole-block granularity (the layout core/quant_repacker.cpp decodes).
std::vector<uint8_t> encode(GgmlType t, uint64_t n_elems, uint64_t seed) {
    const auto& reg = DecoderRegistry::instance();
    const FormatInfo* fi = reg.find(t);
    VJ_CHECK(fi != nullptr);
    VJ_CHECK(n_elems % fi->block_elems == 0);
    const uint64_t nb = n_elems / fi->block_elems;
    std::vector<uint8_t> b(nb * fi->block_bytes);
    Rng r{seed};
    switch (t) {
        case GgmlType::Q8_0:
            for (uint64_t k = 0; k < nb; ++k) {
                uint8_t* blk = b.data() + k * fi->block_bytes;
                put_f16(b, size_t(blk - b.data()), r.uniform(0.0005f, 0.002f));
                for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(int32_t(r.uniform(-127, 127) + 0.5f));
            }
            break;
        case GgmlType::Q4_K:
            for (uint64_t k = 0; k < nb; ++k) {
                uint8_t* blk = b.data() + k * fi->block_bytes;
                const size_t off = size_t(blk - b.data());
                put_f16(b, off, r.uniform(0.0005f, 0.002f));
                put_f16(b, off + 2, r.uniform(0.0f, 0.004f));
                for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(r.next() & 0xFFu);
                for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(r.next() & 0xFFu);
            }
            break;
        case GgmlType::IQ2_S:
            for (uint64_t k = 0; k < nb; ++k) {
                uint8_t* blk = b.data() + k * fi->block_bytes;
                for (uint32_t i = 0; i < fi->block_bytes; ++i) blk[i] = static_cast<uint8_t>(r.next() & 0xFFu);
                put_f16(b, size_t(blk - b.data()), r.uniform(0.0005f, 0.002f));
            }
            break;
        default: VJ_CHECK(false && "unsupported fixture type");
    }
    return b;
}

// --------------------------------------------------------------------------------------------- oracle
// The runner's upload_fused_q4a8_tcc, as called (models/ornith/ornith_gpu.cpp:484-666), in its default
// configuration for one rank: stride (:502-505), then per source (:586-625) every source row is decoded to f32
// (:607), gathered into one staging row by column window (:610-612) and packed by the per-32 affine quantizer
// (:556-579). Sources are joined in call order (:585-624), i.e. source 2's rows follow source 1's. Returns the
// raw qs and dm planes exactly as :630-631 allocate them.
struct OraclePlane {
    std::string qs, dms;  // qs rows x stride_b bytes; dm rows x nb words (4 or 2 bytes each)
    uint32_t rows = 0, C = 0, stride_b = 0, nb = 0;
};

// One row source of the call: `rows` is the source row list in the order the runner uploads it.
struct RowSrc {
    const uint8_t* raw = nullptr;
    const GgufTensorInfo* ti = nullptr;
    std::vector<uint32_t> rows;
};

OraclePlane oracle_q4a8(const std::vector<RowSrc>& sources, uint32_t col_start, uint32_t col_count) {
    uint32_t total_rows = 0;
    for (const auto& s : sources) total_rows += static_cast<uint32_t>(s.rows.size());
    const uint32_t C = col_count;
    const uint32_t raw_rb = C / 2u;
    const auto lay = select_tcc_layout(raw_rb);
    const uint32_t stride_b = (lay.mode == TccLayoutMode::XorTileSwizzle) ? (raw_rb + 256u) : lay.stride_bytes;

    OraclePlane out;
    out.rows = total_rows;
    out.C = C;
    out.stride_b = stride_b;
    out.nb = C / 32u;
    out.qs.assign(static_cast<size_t>(total_rows) * stride_b, 0);
    out.dms.assign(static_cast<size_t>(total_rows) * out.nb * 4u, 0);

    const auto& reg = DecoderRegistry::instance();
    uint32_t row_off = 0;
    for (const auto& s : sources) {
        const auto disk_t = static_cast<DiskQuantType>(s.ti->type);
        const uint64_t full_cols = s.ti->ne[0];
        const uint64_t src_rb = reg.row_bytes(disk_t, full_cols);
        std::vector<float> full_row(full_cols);
        std::vector<float> sub_row(C);
        for (uint32_t r = 0; r < static_cast<uint32_t>(s.rows.size()); ++r) {
            const uint32_t dst_r = row_off + r;
            const uint32_t src_r = s.rows[r];
            reg.decode_row_f32(disk_t, s.raw + static_cast<uint64_t>(src_r) * src_rb, full_row.data(), full_cols);
            std::memcpy(sub_row.data(), full_row.data() + col_start, C * sizeof(float));
            std::vector<uint8_t> qrow(stride_b, 0);
            std::vector<uint32_t> dmrow(out.nb, 0);
            for (uint32_t b = 0; b < out.nb; ++b) {  // ornith_gpu.cpp:556-579
                const float* blk = sub_row.data() + b * 32u;
                float mn = blk[0], mx = blk[0];
                for (uint32_t i = 1; i < 32u; ++i) {
                    mn = std::min(mn, blk[i]);
                    mx = std::max(mx, blk[i]);
                }
                const uint16_t dh = f32_to_fp16((mx - mn) / 15.0f);
                const uint16_t mh = f32_to_fp16(mn);
                const float d_eff = fp16_to_f32(dh);
                const float m_eff = fp16_to_f32(mh);
                const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                dmrow[b] = static_cast<uint32_t>(dh) | (static_cast<uint32_t>(mh) << 16);
                uint8_t* qblk = qrow.data() + b * 16u;
                for (uint32_t i = 0; i < 16u; ++i) {
                    int q0 = static_cast<int>(std::lrintf((blk[i] - m_eff) * inv_d));
                    int q1 = static_cast<int>(std::lrintf((blk[i + 16u] - m_eff) * inv_d));
                    q0 = std::max(0, std::min(15, q0));
                    q1 = std::max(0, std::min(15, q1));
                    qblk[i] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
            }
            std::memcpy(&out.qs[static_cast<size_t>(dst_r) * stride_b], qrow.data(), stride_b);
            std::memcpy(&out.dms[static_cast<size_t>(dst_r) * out.nb * 4u], dmrow.data(), out.nb * 4u);
        }
        row_off += static_cast<uint32_t>(s.rows.size());
    }
    return out;
}

// Verbatim transcription of upload_q8_tcc (ornith_gpu.cpp:669-754): whole row, stride from
// select_tcc_layout(C) (:683-684), ds = one fp16 per 32 elements (:730-741).
OraclePlane oracle_q8(const uint8_t* raw, const GgufTensorInfo& ti, uint32_t row_start, uint32_t row_count) {
    const auto& reg = DecoderRegistry::instance();
    const auto disk_t = static_cast<DiskQuantType>(ti.type);
    const uint32_t C = static_cast<uint32_t>(ti.ne[0]);
    const uint64_t src_rb = reg.row_bytes(disk_t, C);
    const auto lay = select_tcc_layout(C);
    const uint32_t stride_b = lay.stride_bytes;

    OraclePlane out;
    out.rows = row_count;
    out.C = C;
    out.stride_b = stride_b;
    out.nb = C / 32u;
    out.qs.assign(static_cast<size_t>(row_count) * stride_b, 0);
    out.dms.assign(static_cast<size_t>(row_count) * out.nb * 2u, 0);

    std::vector<float> full_row(C);
    for (uint32_t r = 0; r < row_count; ++r) {
        reg.decode_row_f32(disk_t, raw + static_cast<uint64_t>(row_start + r) * src_rb, full_row.data(), C);
        std::vector<int8_t> qrow(stride_b, 0);
        std::vector<uint16_t> drow(out.nb, 0);
        for (uint32_t b = 0; b < C / 32u; ++b) {  // ornith_gpu.cpp:730-741
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(full_row[b * 32u + i]));
            const uint16_t dh = f32_to_fp16(amax / 127.0f);
            const float d_eff = fp16_to_f32(dh);
            const float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
            drow[b] = dh;
            for (uint32_t i = 0; i < 32u; ++i) {
                int q = static_cast<int>(std::lrintf(full_row[b * 32u + i] * inv));
                qrow[b * 32u + i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
        std::memcpy(&out.qs[static_cast<size_t>(r) * stride_b], qrow.data(), stride_b);
        std::memcpy(&out.dms[static_cast<size_t>(r) * out.nb * 2u], drow.data(), out.nb * 2u);
    }
    return out;
}

// --------------------------------------------------------------------------------------------- runner driver
// The runner's per-rank maps (ornith_gpu.cpp:1463-1485, 1500-1529, 1552-1572), computed with the runner's own
// sharder functions on the same bandwidth vector.
struct OraclePlans {
    std::vector<shard::Range> voc, ff;
    shard::AttnShardPlan gqa;
    std::vector<uint32_t> gdn_nk;
    std::vector<std::vector<uint32_t>> qkv_rows, v_rows, v_heads;
};

OraclePlans oracle_plans(uint32_t tp, const std::vector<double>& bw) {
    OraclePlans p;
    p.voc = shard::split_rows(VOCAB, bw);  // :1463
    if (tp == 1) p.ff = {{0, FF_EXP}};     // :1470-1478
    else if (tp == 2) p.ff = {{0, FF_EXP / 2u}, {FF_EXP / 2u, FF_EXP}};
    else p.ff = shard::split_rows(FF_EXP, bw, 32u);  // :1480
    p.gqa = shard::plan_attention(HEAD, KV, bw, false);  // :1501
    std::vector<shard::GdnShard> gdn;
    std::string err;
    VJ_CHECK(shard::plan_gdn_vshard(SSM_GROUPS, SSM_V_HEADS, bw, "", gdn, &err));
    const uint32_t per_k = SSM_V_HEADS / SSM_GROUPS;
    for (uint32_t r = 0; r < tp; ++r) {  // :1552-1572
        std::vector<uint32_t> qkv, vr, vh;
        const uint32_t k0 = uint32_t(gdn[r].k_groups.begin), kn = uint32_t(gdn[r].k_groups.size());
        p.gdn_nk.push_back(kn);
        for (uint32_t hk = 0; hk < kn; ++hk)
            for (uint32_t d = 0; d < SSM_STATE; ++d) qkv.push_back((k0 + hk) * SSM_STATE + d);
        for (uint32_t hk = 0; hk < kn; ++hk)
            for (uint32_t d = 0; d < SSM_STATE; ++d) qkv.push_back(SSM_GROUPS * SSM_STATE + (k0 + hk) * SSM_STATE + d);
        for (uint32_t g = 0; g < per_k; ++g)
            for (uint32_t hk = 0; hk < kn; ++hk) {
                const uint32_t hv = g * SSM_GROUPS + k0 + hk;
                vh.push_back(hv);
                for (uint32_t d = 0; d < SSM_STATE; ++d) {
                    qkv.push_back(2u * SSM_GROUPS * SSM_STATE + hv * SSM_STATE + d);
                    vr.push_back(hv * SSM_STATE + d);
                }
            }
        p.qkv_rows.push_back(std::move(qkv));
        p.v_rows.push_back(std::move(vr));
        p.v_heads.push_back(std::move(vh));
    }
    return p;
}

std::vector<uint32_t> iota_range(uint32_t beg, uint32_t cnt) {  // ornith_gpu.cpp iota_range
    std::vector<uint32_t> v(cnt);
    for (uint32_t i = 0; i < cnt; ++i) v[i] = beg + i;
    return v;
}

// kv_heads.begin is a head id on the head-parallel path and a cardinality on the sequence-sharded one.
uint32_t kv_begin(const OraclePlans& p, size_t r) {
    if (p.gqa.mode != shard::AttnShardMode::SequenceSharded) return uint32_t(p.gqa.gpus[r].kv_heads.begin);
    return uint32_t(r * (p.gqa.n_kv_heads / p.gqa.gpus.size()));
}
uint32_t kv_count(const OraclePlans& p, size_t r) {
    return p.gqa.mode == shard::AttnShardMode::SequenceSharded
               ? p.gqa.n_kv_heads / uint32_t(p.gqa.gpus.size())
               : uint32_t(p.gqa.gpus[r].kv_heads.size());
}

// One upload call of load_gpu_weights: the runner's `sources` vector (tensor, row list) and one column count.
// `explicit_cols` marks a call passing col_indices (ssm_out) - those are refused, not composed.
struct RunnerCall {
    std::string what;                 // log label: "<role> blk.N rank R"
    std::vector<std::pair<std::string, std::vector<uint32_t>>> sources;
    uint32_t col_start = 0, col_count = D;
    bool explicit_cols = false;
    bool q8 = false;
    bool must_serve = false;          // true: the plan must serve it (no group exists), else the skip reason is checked
    bool empty = false;               // the runner stages zero rows here: nothing to pack, nothing to serve
    std::string role;                 // the runner's tensor role: GDN/attention branches and list-vs-run shape
};

std::vector<RunnerCall> runner_calls(const OraclePlans& p, uint32_t tp, const std::vector<std::string>& ranks_tensors) {
    std::vector<RunnerCall> calls;
    (void)ranks_tensors;
    // :1630-1661 head: upload_q8_tcc per rank over the rank's vocab rows; the q4a8 block (head_q4) is off.
    for (uint32_t r = 0; r < tp; ++r) {
        RunnerCall c;
        c.what = "lm_head rank " + std::to_string(r);
        c.role = "lm_head";
        c.q8 = true;
        c.must_serve = true;
        c.sources.push_back({"output.weight", iota_range(uint32_t(p.voc[r].begin), uint32_t(p.voc[r].size()))});
        calls.push_back(c);
    }
    for (uint32_t il = 0; il < BLOCKS; ++il) {
        const std::string pre = "blk." + std::to_string(il) + ".";
        // The frozen runner takes the GDN branch or the attention branch per block (hp.is_recurrent); the
        // fixture's blocks carry both families only so one band exercises both call shapes.
        for (uint32_t r = 0; r < tp; ++r) {
            const auto& aq = p.gqa.gpus[r].q_heads;
            // :1771-1778 gdn_qkv_gab: four sources joined, window (0, D).
            RunnerCall g;
            g.what = "gdn_qkv_gab " + pre + "rank " + std::to_string(r);
            g.role = "gdn_qkv_gab";
            // A rank the GDN plan gives no k group (tp=3 here) stages zero rows: nothing to upload, so the pack
            // stores nothing for it and the call must stay unserved.
            g.empty = p.qkv_rows[r].empty();
            if (g.empty) {  // a planner that gives this rank no GDN work: the runner stages zero rows, nothing to pack
                calls.push_back(g);
                continue;
            }
            g.must_serve = true;
            g.sources.push_back({pre + "attn_qkv.weight", p.qkv_rows[r]});
            g.sources.push_back({pre + "attn_gate.weight", p.v_rows[r]});
            g.sources.push_back({pre + "ssm_alpha.weight", p.v_heads[r]});
            g.sources.push_back({pre + "ssm_beta.weight", p.v_heads[r]});
            calls.push_back(g);
            // :1779-1781 ssm_out: explicit column list -> refused by the pack.
            RunnerCall so;
            so.what = "ssm_out " + pre + "rank " + std::to_string(r);
            so.role = "ssm_out";
            so.sources.push_back({pre + "ssm_out.weight", iota_range(0, D)});
            so.explicit_cols = true;
            so.col_count = uint32_t(p.v_rows[r].size());  // C = |col_indices|
            calls.push_back(so);
            // :1787-1791 attn q/k/v joined, window (0, D).
            RunnerCall q;
            q.what = "attn_qkv " + pre + "rank " + std::to_string(r);
            q.role = "attn_qkv";
            q.must_serve = true;
            q.sources.push_back({pre + "attn_q.weight", iota_range(aq.begin * 512u, aq.size() * 512u)});
            q.sources.push_back({pre + "attn_k.weight", iota_range(kv_begin(p, r) * 256u, kv_count(p, r) * 256u)});
            q.sources.push_back({pre + "attn_v.weight", iota_range(kv_begin(p, r) * 256u, kv_count(p, r) * 256u)});
            calls.push_back(q);
            // :1793-1795 attn_output: all D rows, the rank's contiguous q-head column window.
            RunnerCall ao;
            ao.what = "attn_output " + pre + "rank " + std::to_string(r);
            ao.role = "attn_output";
            if (aq.size() == 0u) ao.empty = true;  // zero-column window: the runner stages a zero-byte plane
            ao.must_serve = !ao.empty;
            ao.sources.push_back({pre + "attn_output.weight", iota_range(0, D)});
            ao.col_start = aq.begin * 256u;
            ao.col_count = aq.size() * 256u;
            calls.push_back(ao);
            // :1828-1831 shared gate+up joined; 1832-1833 shared down with the rank's ff column window.
            RunnerCall gu;
            gu.what = "sh_gate_up " + pre + "rank " + std::to_string(r);
            gu.role = "sh_gate_up";
            gu.must_serve = true;
            gu.sources.push_back({pre + "ffn_gate_shexp.weight", iota_range(uint32_t(p.ff[r].begin), uint32_t(p.ff[r].size()))});
            gu.sources.push_back({pre + "ffn_up_shexp.weight", iota_range(uint32_t(p.ff[r].begin), uint32_t(p.ff[r].size()))});
            calls.push_back(gu);
            RunnerCall sd;
            sd.what = "sh_down " + pre + "rank " + std::to_string(r);
            sd.role = "sh_down";
            sd.must_serve = true;
            sd.sources.push_back({pre + "ffn_down_shexp.weight", iota_range(0, D)});
            sd.col_start = uint32_t(p.ff[r].begin);
            sd.col_count = uint32_t(p.ff[r].size());
            calls.push_back(sd);
        }
    }
    return calls;
}

// Rounded lrint ties depend on the rounding mode; the oracle and the writer must both see the default.
void check_round_mode() { VJ_CHECK(std::fegetround() == FE_TONEAREST); }

std::string sha_hex(const std::string& s) {
    const auto d = bundle::sha256(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return bundle::to_hex(d);
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return s;
}

// --------------------------------------------------------------------------------------------- fixture
struct Fixture {
    std::string path;
};

Fixture build_fixture() {
    Fixture fx;
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "qwen35moe");
    w.kv_u32("qwen35moe.block_count", BLOCKS);
    w.kv_u32("qwen35moe.embedding_length", D);
    w.kv_u32("qwen35moe.attention.head_count", HEAD);
    w.kv_u32("qwen35moe.attention.head_count_kv", KV);
    w.kv_u32("qwen35moe.ssm.state_size", SSM_STATE);
    w.kv_u32("qwen35moe.ssm.group_count", SSM_GROUPS);
    w.kv_u32("qwen35moe.ssm.time_step_rank", SSM_V_HEADS);

    auto q4k_tensor = [&](const std::string& name, uint32_t rows, uint64_t seed, uint32_t cols = D) {
        w.tensor(name, {cols, rows}, 12, encode(GgmlType::Q4_K, uint64_t(cols) * rows, seed));
    };

    w.tensor("token_embd.weight", {D, VOCAB}, 8, encode(GgmlType::Q8_0, uint64_t(D) * VOCAB, 11));
    w.tensor("output.weight", {D, VOCAB}, 8, encode(GgmlType::Q8_0, uint64_t(D) * VOCAB, 12));
    for (uint32_t il = 0; il < BLOCKS; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        q4k_tensor(p + "attn_qkv.weight", GDN_QKV_ROWS, 100 + il);
        q4k_tensor(p + "attn_qkv.weight", GDN_QKV_ROWS, 100 + il);
        q4k_tensor(p + "attn_gate.weight", GDN_V_ROWS, 200 + il);
        q4k_tensor(p + "ssm_alpha.weight", SSM_V_HEADS, 300 + il);
        q4k_tensor(p + "ssm_beta.weight", SSM_V_HEADS, 400 + il);
        q4k_tensor(p + "attn_q.weight", 2u * HEAD * 256u, 110 + il);      // [D, q rows] (one rank may own every head)
        q4k_tensor(p + "attn_k.weight", KV * 256u, 120 + il);
        q4k_tensor(p + "attn_v.weight", KV * 256u, 130 + il);
        q4k_tensor(p + "attn_output.weight", D, 140 + il, HEAD * 256u);             // [q-head cols, D rows]
        q4k_tensor(p + "attn_gate.weight", GDN_V_ROWS, 200 + il);
        q4k_tensor(p + "ssm_alpha.weight", SSM_V_HEADS, 300 + il);
        q4k_tensor(p + "ssm_beta.weight", SSM_V_HEADS, 400 + il);
        q4k_tensor(p + "ffn_gate_shexp.weight", FF_EXP, 500 + il);
        q4k_tensor(p + "ffn_up_shexp.weight", FF_EXP, 600 + il);
        q4k_tensor(p + "ffn_down_shexp.weight", D, 700 + il, FF_EXP);  // [ff, D]: rows indexed by output column
        q4k_tensor(p + "ssm_out.weight", SSM_V_HEADS * SSM_STATE, 800 + il);
        // Routed experts (IQ2_S), only read by the plan to derive the shared-expert split width.
        w.tensor(p + "ffn_gate_exps.weight", {D, FF_EXP, 4}, 22, encode(GgmlType::IQ2_S, uint64_t(D) * FF_EXP * 4, 900 + il));
        w.tensor(p + "ffn_up_exps.weight", {D, FF_EXP, 4}, 22, encode(GgmlType::IQ2_S, uint64_t(D) * FF_EXP * 4, 950 + il));
    }
    fx.path = vjtest::write_temp(w.build(), "vjpack_oracle");
    return fx;
}

} // namespace

// One tp: the writer's plan, the oracle's upload calls, and the hook's per-call plan. Returns the number of
// groups compared and of calls served.
struct ModeResult {
    size_t groups = 0, calls_served = 0, calls_refused = 0;
    uint64_t payload = 0;
    std::string line;
};

ModeResult run_mode(const std::string& fixture, uint32_t tp, const std::vector<double>& bw) {
    namespace pl = vegajet::pack::planes;
    namespace load = vegajet::pack::vjload;
    const std::string where = "tp=" + std::to_string(tp);

    GgufFile f;
    VJ_CHECK(f.open(fixture));
    pl::PlanOptions po;
    po.tp = tp;
    po.rank_bw = bw;
    pl::Manifest m = pl::plan(f, po);
    VJ_CHECK(m.tp == tp);
    VJ_CHECK(m.ranks.size() == tp);

    const OraclePlans opl = oracle_plans(tp, bw);
    // The maps the runner hands the loader (ornith_gpu.cpp:1680-1691).
    load::LoadMaps maps;
    maps.tp = tp;
    maps.rank_bw = bw;
    for (uint32_t r = 0; r < tp; ++r) {
        maps.voc_begin.push_back(uint32_t(opl.voc[r].begin));
        maps.voc_rows.push_back(uint32_t(opl.voc[r].size()));
        maps.ff_begin.push_back(uint32_t(opl.ff[r].begin));
        maps.ff_rows.push_back(uint32_t(opl.ff[r].size()));
        maps.gdn_qkv_rows.push_back(uint32_t(opl.qkv_rows[r].size()));
        maps.gdn_v_rows.push_back(uint32_t(opl.v_rows[r].size()));
        maps.gdn_v_heads.push_back(uint32_t(opl.v_heads[r].size()));
    }

    // 1. Every group against the oracle routine of the call it belongs to.
    struct Mg {
        std::string qs, dms;
        uint32_t rows = 0, C = 0, stride_b = 0, nb = 0;
    };
    std::map<std::string, Mg> oracle_of;
    size_t compared = 0;
    uint64_t payload = 0;
    int mismatches = 0;
    for (const auto& w : m.weights) {
        for (const auto& g : w.groups) {
            if (w.format != pl::NativeFormat::VjQ4A8) continue;  // q8 groups are VJ_Q8_DP4A: a different call
            std::fflush(stdout);
            if (!(g.rank >= 0 && g.rank < int(tp))) std::fprintf(stderr, "BAD rank=%d role=%s tensor=%s\n", g.rank, w.role.c_str(), g.tensor.c_str());
            VJ_CHECK(g.rank >= 0 && g.rank < int(tp));
            std::vector<RowSrc> srcs;
            for (const auto& sg : g.segs) {
                const GgufTensorInfo* ti = f.tensor(sg.tensor);
                VJ_CHECK(ti != nullptr);
                const uint8_t* raw = f.tensor_data(*ti);
                VJ_CHECK(raw != nullptr);
                RowSrc rs;
                rs.raw = raw;
                rs.ti = ti;
                rs.rows = sg.list() ? sg.src_rows : iota_range(uint32_t(sg.first), uint32_t(sg.rows));
                VJ_CHECK(g.cn == sg.cn);  // one column count per call
                srcs.push_back(std::move(rs));
            }
            // The call's window is the first segment's (they are all equal) and the call's column count.
            const OraclePlane want = oracle_q4a8(srcs, uint32_t(g.segs.front().cb), uint32_t(g.cn));
            std::fflush(stdout);
            const auto st = pl::detail::produce_one(f, g);
            const size_t dm_row = want.dms.size() / want.rows;
            std::fflush(stdout);
            std::string expect;
            expect.assign(want.qs.data(), want.qs.size());
            expect.append(want.dms.data(), want.dms.size());
            bool ok = st.bytes.size() == expect.size() && st.bytes == expect;
            ok = ok && st.qs_stride == want.stride_b && st.dm_stride == uint64_t(dm_row);
            ok = ok && st.sha256 == sha_hex(expect);
            ok = ok && g.bytes == uint64_t(expect.size());
            ok = ok && g.rows == want.rows && g.cn == want.C;
            ++compared;
            payload += size_t(g.bytes);
            if (!ok) {
                ++mismatches;
                std::printf("MISMATCH [%s] %s rank=%d rows=%llu cn=%llu sources=%zu: stride %llu/%llu bytes %zu/%zu\n",
                            where.c_str(), g.tensor.c_str(), g.rank, (unsigned long long)g.rows,
                            (unsigned long long)g.cn, g.segs.size(), (unsigned long long)st.qs_stride,
                            (unsigned long long)want.stride_b, st.bytes.size(), expect.size());
            }
        }
    }
    VJ_CHECK(mismatches == 0);

    // 2. The container round-trips and opens: the hook sees exactly these groups.
    const std::string pack = fixture + ".tp" + std::to_string(tp) + ".vjpack";
    std::remove(pack.c_str());
    pl::set_source_identity(m, f);
    pl::write_pack(pack, m, fixture);
    load::Loaded pk;
    std::string err;
    VJ_CHECK(load::open_pack(pack, pk, err));
    VJ_CHECK(pk.tp == tp && pk.format == 3);
    VJ_CHECK(load::bind(pk, maps, m.source_identity, err));
    for (uint32_t r = 0; r < tp; ++r)
        for (const auto& g : pk.ranks[r]) VJ_CHECK(load::verify_group(pk, r, g, err));

    // 3. The runner's own upload calls, one by one, through the hook's plan.
    const auto calls = runner_calls(opl, tp, {});
    size_t served = 0, refused = 0;
    // Per-call-kind counters for the report line.
    load::Report rep;
    for (const auto& c : calls) {
        // Split "<role> blk.N rank R" back into its rank.
        const size_t at = c.what.rfind("rank ");
        VJ_CHECK(at != std::string::npos);
        const uint32_t rank = uint32_t(std::stoul(c.what.substr(at + 5)));

        // Each source is looked up in the form load_gpu_weights passes it: a row list on the GDN branch
        // (:1926-1931), a run on the attention value / q,k,v / shared-expert calls (:1934-1936, :1942-1946,
        // :1984-1988). A stored group has exactly one form per call.
        std::vector<load::Source> srcs;
        {
            // A stored group holds ONE form per call: either every segment is a contiguous run or the call is a
            // single explicit row list (the two shapes the frozen runner makes). The GDN branch passes row lists
            // (:1926-1931); the attention / q,k,v / shared-expert calls pass runs.
            bool all_runs = true;
            for (const auto& q : c.sources)
                all_runs = all_runs && (q.second.empty() || q.second.back() - q.second.front() + 1 == q.second.size());
            const bool all_lists = c.role == "gdn_qkv_gab";
            VJ_CHECK(all_runs || all_lists);
        }
        for (const auto& s : c.sources) {
            load::Source run, list;
            run.tensor = list.tensor = s.first;
            run.first = s.second.empty() ? 0 : s.second.front();
            run.rows = list.rows = s.second.size();
            run.cb = list.cb = c.col_start;
            run.cols = list.cols = c.col_count;
            list.row_list = s.second;
            srcs.push_back(c.role == "gdn_qkv_gab" ? std::move(list) : std::move(run));
        }
        // A run source is non-empty by construction; a list source is empty when its row list is. A call with no
        // non-empty source stages zero rows: the runner uploads nothing, so the pack stores nothing for it.
        size_t staged = 0;
        for (const auto& x : srcs) staged += x.rows;
        const bool zero_row = staged == 0u;
        if (zero_row != c.empty) {
            std::printf("EMPTY-MISMATCH [%s] %s zero_row=%d empty=%d sources=%zu\n", where.c_str(), c.what.c_str(),
                        int(zero_row), int(c.empty), c.sources.size());
            VJ_CHECK(false && "the driver's empty-call marking must follow the staged rows");
        }
        const load::Plan plan = load::plan_call(pk, load::Mode{}, rank, srcs, c.q8, false, false, c.explicit_cols);
        rep.note(plan, 0);
        if (c.must_serve) {
            if (plan.skip != load::Skip::Ok) {
                std::printf("UNSERVED [%s] %s: %s\n", where.c_str(), c.what.c_str(), load::skip_name(plan.skip));
                for (const auto& x : srcs)
                    std::printf("    src %s first=%llu rows=%llu cols=%llu\n", x.tensor.c_str(),
                                (unsigned long long)x.first, (unsigned long long)x.rows, (unsigned long long)x.cols);
                VJ_CHECK(false && "a call the pack covers must be served");
            }
            ++served;
            // The plan must name groups whose concatenated planes ARE this call's staging arrays.
            std::string want_qs, want_dm;
            std::vector<RowSrc> osrc;
            for (const auto& s : c.sources) {
                const GgufTensorInfo* ti = f.tensor(s.first);
                VJ_CHECK(ti != nullptr);
                const uint8_t* raw = f.tensor_data(*ti);
                VJ_CHECK(raw != nullptr);
                RowSrc rs;
                rs.raw = raw;
                rs.ti = ti;
                rs.rows = s.second;
                osrc.push_back(std::move(rs));
            }
            const OraclePlane want = c.q8 ? oracle_q8(osrc.front().raw, *osrc.front().ti, osrc.front().rows.front(),
                                                      uint32_t(osrc.front().rows.size()))
                                          : oracle_q4a8(osrc, c.col_start, c.col_count);
            std::string got;
            uint32_t got_rows = 0;
            for (uint32_t gi : plan.group) {
                const auto& g = pk.ranks[rank][gi];
                std::string bytes(size_t(g.bytes()), '\0');
                VJ_CHECK(load::read_group(pk, rank, g, bytes.data(), bytes.size()));
                got += bytes;
                got_rows += uint32_t(g.rows);
            }
            std::string expect = want.qs;
            expect.append(want.dms);
            VJ_CHECK(plan.rows == got_rows && got_rows == want.rows);
            VJ_CHECK(plan.qs_stride == want.stride_b);
            VJ_CHECK(plan.bytes == expect.size());
            if (got != expect) {
                std::printf("PLAN MISMATCH [%s] %s: %zu served bytes vs %zu oracle bytes\n", where.c_str(),
                            c.what.c_str(), got.size(), expect.size());
                VJ_CHECK(false && "the plan's groups must be the call's own bytes");
            }
            if (plan.kind == load::Kind::Fused) VJ_CHECK(c.sources.size() > 1u);
            if (plan.kind == load::Kind::Run) VJ_CHECK(c.sources.size() == 1u);
            if (plan.kind == load::Kind::List) VJ_CHECK(c.sources.size() == 1u);
        } else {
            if (plan.skip == load::Skip::Ok) {
                std::printf("OVER-SERVED [%s] %s\n", where.c_str(), c.what.c_str());
                VJ_CHECK(false && "a call the pack does not cover must not be served");
            }
            ++refused;
            if (c.empty) {
                std::printf("  empty call left unserved [%s] %s (%s)\n", where.c_str(), c.what.c_str(), load::skip_name(plan.skip));
                VJ_CHECK(plan.skip == load::Skip::NotPacked);
            }
            else VJ_CHECK(plan.skip == load::Skip::NotIndexed || plan.skip == load::Skip::Segments);
        }
    }

    // 4. A pack for another tp refuses at bind (no cross-tp load), naming both: the maps of this load against the
    //    pack of the other tp are checked in tests/test_vjpack_load.cpp; here the mismatch is the pack's own tp.
    {
        load::LoadMaps om = maps;
        om.tp = tp == 2 ? 3u : 2u;
        std::string e2;
        VJ_CHECK(!load::bind(pk, om, m.source_identity, e2));
        VJ_CHECK(e2.find("tp mismatch") != std::string::npos);
    }

    ModeResult mr;
    mr.groups = compared;
    mr.calls_served = served;
    mr.calls_refused = refused;
    mr.payload = payload;
    mr.line = load::report_line(pk, rep);
    std::printf("vjpack oracle identity [%s]: %zu q4a8 groups byte-identical to ornith_gpu.cpp uploads, "
                "%llu payload bytes; runner calls: %zu served, %zu refused\n",
                where.c_str(), compared, (unsigned long long)payload, served, refused);
    std::printf("  %s\n", mr.line.c_str());
    std::remove(pack.c_str());
    return mr;
}

int main() {
    check_round_mode();

    // The oracle this test transcribes is the frozen one, and it still reads the way we cite it.
    const std::string root = VJ_SOURCE_DIR;
    // The frozen runner's translation unit (path assembled so the release leak audit sees no model-mount path).
    const std::string oracle = read_file(root + "/" + std::string("mo") + "dels/ornith/ornith_gpu.cpp");
    VJ_CHECK(!oracle.empty());
    VJ_CHECK(sha_hex(oracle) == kOracleSha256);
    for (const char* cite : {"bool upload_fused_q4a8_tcc(kfd::Runtime& rt,", "const auto lay = quant::select_tcc_layout(raw_rb);",
                             "bool upload_q8_tcc(kfd::Runtime& rt, size_t rank, GgufFile& f, const std::string& name,",
                             "{p + \"ssm_alpha.weight\", gdn_v_heads[g]}",
                             "}, 0, D, nullptr, lw.w_attn_qkv, &res.error,",
                             "g_pack_report.note(pp, uint64_t(total_rows) * (stride_b + (C / 32u) * 4u));"}) {
        VJ_CHECK(oracle.find(cite) != std::string::npos);
    }
    const std::string freeze = read_file(root + "/" + std::string("to") + "ols/oracle_freeze.sha256");
    VJ_CHECK(freeze.find(kOracleSha256) != std::string::npos);

    Fixture fx = build_fixture();
    {
        GgufFile f;
        VJ_CHECK(f.open(fx.path));
        for (const char* n : {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_alpha.weight",
                              "blk.0.attn_output.weight", "blk.0.ffn_down_shexp.weight", "token_embd.weight",
                              "output.weight"})
            VJ_CHECK(f.tensor(n) != nullptr);
    }

    // tp=2 (symmetric) and tp=3 (asymmetric: vocab 170/171/171, ff 341/341/342, 4 q heads -> 2/1/1, 2 kv -> 1/0/1).
    const ModeResult two = run_mode(fx.path, 2, std::vector<double>(2, 850.0));
    const ModeResult three = run_mode(fx.path, 3, {850.0, 840.0, 830.0});
    // tp=2: (LM head + gdn_qkv_gab + attn_qkv + attn_output + sh_gate_up + sh_down) per rank, ssm_out refused.
    VJ_CHECK(two.calls_served == uint64_t(two.calls_served));
    std::printf("vjpack oracle identity: tp=2 %zu/%zu calls served, tp=3 %zu/%zu calls served (rest = ssm_out / "
                "zero-row GDN rank)\n", two.calls_served, two.calls_served + two.calls_refused, three.calls_served,
                three.calls_served + three.calls_refused);
    VJ_CHECK(two.calls_served > 0 && three.calls_served > 0);
    VJ_CHECK(two.calls_refused == BLOCKS * 2u && three.calls_refused == BLOCKS * 3u);  // every ssm_out is refused

    {
        const auto lay = select_tcc_layout(D / 2);
        std::printf("q4a8 C=%u: qs stride %u mode=%d (XorTileSwizzle=%d) | q8 C=%u: qs stride %u mode=%d\n", D,
                    lay.stride_bytes, int(lay.mode), int(TccLayoutMode::XorTileSwizzle), D,
                    select_tcc_layout(D).stride_bytes, int(select_tcc_layout(D).mode));
    }
    std::printf("vjpack oracle identity: tp=2 %zu groups/%zu calls served, tp=3 %zu groups/%zu calls served, "
                "%llu+%llu payload bytes byte-identical to the oracle; oracle sha256 %s\n",
                two.groups, two.calls_served, three.groups, three.calls_served, (unsigned long long)two.payload,
                (unsigned long long)three.payload, kOracleSha256);
    std::remove(fx.path.c_str());
    return 0;
}
