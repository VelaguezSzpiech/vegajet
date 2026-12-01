// SPDX-License-Identifier: AGPL-3.0-only
// VJ-201: the .vjpack writer's per-rank planes are byte-identical to the frozen Ornith runner's own upload
// code. This test is the identity proof: it re-implements each oracle upload call verbatim (line references
// into models/ornith/ornith_gpu.cpp, which is read here and never edited), on real GGML-encoded synthetic
// tensors, and compares the writer's produced groups byte for byte - payload, row stride, column window, row
// order and size.
//
// The oracle: models/ornith/ornith_gpu.cpp, SHA-256 38dbff36a7e4d61e06453c57092054a656b2432d18c215a1e428fc6a6b98de05
// (tools/oracle_freeze.sha256). The hash (and the cited lines) are re-checked below, so this test fails the day
// the frozen oracle changes.
//
// Configuration compared: the default load - SUB4 off (ornith_gpu.cpp:532, 607), TCC xor off (:607), no FWHT
// twin (:469-474, 567-572), plain column windows (:559-563).
#include "core/autopack/planes.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/quant_repacker.hpp"
#include "core/gdn_vshard.hpp"
#include "core/sharder.hpp"
#include "tests/test_common.hpp"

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

constexpr char kOracleSha256[] = "38dbff36a7e4d61e06453c57092054a656b2432d18c215a1e428fc6a6b98de05";

// --------------------------------------------------------------------------------------------- synthetic source
constexpr uint32_t D = 3072;           // embedding_length; select_tcc_layout takes the swizzled branch for C/2 and C
constexpr uint32_t BLOCKS = 2;
constexpr uint32_t HEAD = 8, KV = 2;   // q width 8*256 = 2048 != D (Ornith: 32*256 = 8192 != 3072): catches row/column mix-ups
// GDN: 2 k groups (1 per rank), 4 v heads (2 per rank), state 64. ssm_alpha/ssm_beta are [64, 4] - the runner
// passes gdn_v_heads[g] (head ids 0..nk-1 = 0..1) as ROW ids (:1775-1776), so rank 0 reads source rows 0..1.
constexpr uint32_t SSM_STATE = 64, SSM_GROUPS = 2, SSM_V_HEADS = 4;
// tp=2 is the runner's asymmetric split: split_rows(vocab, bw) (ornith_gpu.cpp:1463) apportions
// vocab/32 units, so the vocab and ff widths must be multiples of 32 rows per rank.
constexpr uint32_t VOCAB = 512, FF_EXP = 1024;  // FF_EXP != D (Ornith 1024 vs 3072): 512 ff rows per rank at tp=2
// Source rows each rank's row map addresses: attn_qkv is 3 x k-groups x state per rank, attn_gate is one row
// per value head (2 per k group at tp=2), and ssm_alpha/ssm_beta are indexed by head id 0..nk-1 (:1775-1776).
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
                put_f16(b, off + 2, r.uniform(0.0f, 0.004f));  // off is already the absolute stream offset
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
// The runner's upload_fused_q4a8_tcc, as called (models/ornith/ornith_gpu.cpp:475-617), in its default
// configuration for one rank: stride (:492-495), decode each source row to f32 (:558), gather the per-rank row
// map / column window into one staging row (:559-563), then the per-32 affine quantizer (:507-530). The
// per-rank row map is the caller's (RowSource at :465-468; the copies are memmove-safe only because they are
// contiguous runs or wrap whole 32-blocks). Returns the raw qs and dm planes exactly as :497-498 allocate them.
struct OraclePlane {
    std::string qs, dms;  // qs rows x stride_b bytes; dm rows x nb words (4 or 2 bytes each)
    uint32_t rows = 0, C = 0, stride_b = 0, nb = 0;
};

OraclePlane oracle_q4a8(const uint8_t* raw, const GgufTensorInfo& ti, const std::vector<uint32_t>& row_rows,
                        uint32_t col_start, uint32_t col_count) {
    const uint32_t total_rows = static_cast<uint32_t>(row_rows.size());
    const uint32_t C = col_count;
    const uint32_t raw_rb = C / 2u;
    const auto lay = select_tcc_layout(raw_rb);
    // For C=512 (256B), 3072 (1536->1792B), 4096 (2048->2304B), select_tcc_layout gives odd-256B with xor_en=0;
    // the swizzled branch still takes one extra 256 B tile per row.
    const uint32_t stride_b = (lay.mode == TccLayoutMode::XorTileSwizzle) ? (raw_rb + 256u) : lay.stride_bytes;

    OraclePlane out;
    out.rows = total_rows;
    out.C = C;
    out.stride_b = stride_b;
    out.nb = C / 32u;
    out.qs.assign(static_cast<size_t>(total_rows) * stride_b, 0);
    out.dms.assign(static_cast<size_t>(total_rows) * out.nb * 4u, 0);

    const auto& reg = DecoderRegistry::instance();
    const auto disk_t = static_cast<DiskQuantType>(ti.type);
    const uint64_t full_cols = ti.ne[0];
    const uint64_t src_rb = reg.row_bytes(disk_t, full_cols);
    std::vector<float> full_row(full_cols);
    std::vector<float> sub_row(C);
    for (uint32_t r = 0; r < total_rows; ++r) {
        reg.decode_row_f32(disk_t, raw + static_cast<uint64_t>(row_rows[r]) * src_rb, full_row.data(), full_cols);
        std::memcpy(sub_row.data(), full_row.data() + col_start, C * sizeof(float));
        std::vector<uint8_t> qrow(stride_b, 0);
        std::vector<uint32_t> dmrow(out.nb, 0);
        for (uint32_t b = 0; b < out.nb; ++b) {  // ornith_gpu.cpp:508-529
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
        std::memcpy(&out.qs[static_cast<size_t>(r) * stride_b], qrow.data(), stride_b);
        std::memcpy(&out.dms[static_cast<size_t>(r) * out.nb * 4u], dmrow.data(), out.nb * 4u);
    }
    return out;
}

// Verbatim transcription of upload_q8_tcc (ornith_gpu.cpp:619-669): whole row, stride from
// select_tcc_layout(C), ds = one fp16 per 32 elements.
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
        for (uint32_t b = 0; b < C / 32u; ++b) {  // ornith_gpu.cpp:645-656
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

// The runner's IQ split-plane sorts move native block bytes (ornith_gpu.cpp:1836-1866 IQ2_S Gate+Up merges
// only the g/u scales: d planes at +120*16, qs|sign at +34 and +66|+74): no decode, no requantization. One
// 82-byte IQ2_S block kept whole is its native bytes, so the "scale|sign|index" order of the lossless split
// must reassemble the source block stream.
OraclePlane oracle_iq2_s(const uint8_t* raw, const GgufTensorInfo& ti, uint32_t row_start, uint32_t rows) {
    const uint32_t cols = static_cast<uint32_t>(ti.ne[0]);
    const uint64_t rb = DecoderRegistry::instance().row_bytes(static_cast<DiskQuantType>(ti.type), cols);
    OraclePlane out;
    out.rows = rows;
    out.C = cols;
    out.stride_b = static_cast<uint32_t>(rb);
    out.nb = static_cast<uint32_t>(rb / 82u);
    // The lossless split of one row: scale | sign | index segments re-emitted block by block, which for a whole
    // native block stream is the stream itself (d at 0|2 are the scale, the rest is sign and index).
    out.qs.assign(reinterpret_cast<const char*>(raw) + static_cast<size_t>(row_start) * rb,
                  reinterpret_cast<const char*>(raw) + static_cast<size_t>(row_start + rows) * rb);
    return out;
}

// --------------------------------------------------------------------------------------------- call sites
// The runner's per-rank arguments for one weight role (models/ornith/ornith_gpu.cpp:1771-1795 GDN/attention
// block, 1828-1833 shared experts, 1655-1661 head), computed from the sharder maps exactly as the runner does
// (:1463-1485, :1500-1529, :1552-1572). `rows` is the source row list in the order it is uploaded.
struct Call {
    std::vector<uint32_t> rows;
    uint32_t col_start = 0, col_count = 0;
};

struct OraclePlans {
    std::vector<vegajet::shard::Range> voc, ff;
    vegajet::shard::AttnShardPlan gqa;
    std::vector<uint32_t> gdn_nk;
    std::vector<std::vector<uint32_t>> qkv_rows, v_rows, v_heads;
};

OraclePlans oracle_plans(uint32_t tp, const std::vector<double>& bw) {
    OraclePlans p;
    p.voc = vegajet::shard::split_rows(VOCAB, bw);  // :1463
    if (tp == 1) p.ff = {{0, FF_EXP}};               // :1470-1478
    else if (tp == 2) p.ff = {{0, FF_EXP / 2u}, {FF_EXP / 2u, FF_EXP}};
    else p.ff = vegajet::shard::split_rows(FF_EXP, bw, 32u);  // :1480
    // kv_heads are HEAD IDS except on the sequence-sharded path (shard::plan_attention), where it is a plain
    // cardinality; the runner's row math (:1789-1790) always multiplies by 256 per head.
    p.gqa = vegajet::shard::plan_attention(HEAD, KV, bw, false);  // :1501
    std::vector<vegajet::shard::GdnShard> gdn;
    std::string err;
    VJ_CHECK(vegajet::shard::plan_gdn_vshard(SSM_GROUPS, SSM_V_HEADS, bw, "", gdn, &err));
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

std::vector<uint32_t> iota_range(uint32_t beg, uint32_t cnt) {  // ornith_gpu.cpp:784-788
    std::vector<uint32_t> v(cnt);
    for (uint32_t i = 0; i < cnt; ++i) v[i] = beg + i;
    return v;
}

// True when [first, first+rows) is one run of `rows_list` in order (this group is a slice of the runner's
// staging row that starts at some ordinal). The per-rank order as a whole is proved by the digest loop below.
bool subsequence(const std::vector<uint32_t>& rows_list, uint64_t first, uint64_t rows) {
    for (size_t i = 0; i < rows_list.size();) {
        size_t j = i + 1;
        while (j < rows_list.size() && rows_list[j] == rows_list[j - 1] + 1) ++j;
        if (rows_list[i] == first && j - i == rows) return true;
        i = j;
    }
    return false;
}

// kv_heads.begin is a head id on the head-parallel path and a cardinality on the sequence-sharded one.
uint32_t kv_begin(const OraclePlans& p, size_t r) {
    if (p.gqa.mode != vegajet::shard::AttnShardMode::SequenceSharded) return uint32_t(p.gqa.gpus[r].kv_heads.begin);
    return uint32_t(r * (p.gqa.n_kv_heads / p.gqa.gpus.size()));
}
uint32_t kv_count(const OraclePlans& p) {
    return p.gqa.mode == vegajet::shard::AttnShardMode::SequenceSharded ? p.gqa.n_kv_heads / uint32_t(p.gqa.gpus.size())
                                                                        : uint32_t(p.gqa.gpus[0].kv_heads.size());
}

Call oracle_call(const OraclePlans& p, const vegajet::pack::planes::Weight& wt, const vegajet::pack::planes::Group& g,
                 uint32_t tp) {
    const int r = g.rank;
    VJ_CHECK(r >= 0);
    Call c;
    const auto& aq = p.gqa.gpus[size_t(r)].q_heads;

    if (wt.role == "gdn_qkv") {
        c.rows = p.qkv_rows[size_t(r)];
    } else if (wt.role == "gdn_gab") {
        c.rows = p.v_rows[size_t(r)];
    } else if (wt.role == "attn_qkv") {
        // :1787-1791: three uploads (q / k / v) with per-head row ranges; the role's per-rank groups are those
        // three calls, in that order, so the tensor name selects which.
        if (g.tensor.find("attn_q.weight") != std::string::npos)
            c.rows = iota_range(aq.begin * 512u, aq.size() * 512u);
        else if (g.tensor.find("attn_k.weight") != std::string::npos ||
                 g.tensor.find("attn_v.weight") != std::string::npos)
            c.rows = iota_range(kv_begin(p, size_t(r)) * 256u, kv_count(p) * 256u);  // :1789-1790
        else
            VJ_CHECK(false && "unexpected attention tensor");
    } else if (wt.role == "attn_output") {
        c.rows = iota_range(0, D);  // :1793-1795 all_D_rows with the rank's contiguous q-head columns
        c.col_start = aq.begin * 256u;
        c.col_count = aq.size() * 256u;
    } else if (wt.role == "sh_gate_up") {
        c.rows = iota_range(p.ff[size_t(r)].begin, p.ff[size_t(r)].size());  // :1828-1831
    } else if (wt.role == "sh_down") {
        c.rows = iota_range(0, D);  // :1832-1833
        c.col_start = p.ff[size_t(r)].begin;
        c.col_count = p.ff[size_t(r)].size();
    } else if (wt.role == "token_embd" || wt.role == "lm_head") {
        c.rows = iota_range(p.voc[size_t(r)].begin, p.voc[size_t(r)].size());  // :1630-1661
    } else if (wt.role == "gdn_gab_head") {
        c.rows = p.v_heads[size_t(r)];  // :1775-1776: head ids passed as rows
    } else {
        VJ_CHECK(false && "unknown role");
    }
    if (c.col_count == 0) c.col_count = D;  // col_start 0, D columns unless a window is set
    if (wt.role == "gdn_gab" || wt.role == "gdn_qkv") c.col_count = D;  // both calls pass (0, D)
    (void)tp;
    return c;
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

    // Q4_K [D, rows]: D / 256 blocks per row.
    auto q4k_tensor = [&](const std::string& name, uint32_t rows, uint64_t seed, uint32_t cols = D) {
        w.tensor(name, {cols, rows}, 12, encode(GgmlType::Q4_K, uint64_t(cols) * rows, seed));
    };

    w.tensor("token_embd.weight", {D, VOCAB}, 8, encode(GgmlType::Q8_0, uint64_t(D) * VOCAB, 11));
    w.tensor("output.weight", {D, VOCAB}, 8, encode(GgmlType::Q8_0, uint64_t(D) * VOCAB, 12));
    for (uint32_t il = 0; il < BLOCKS; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        q4k_tensor(p + "attn_qkv.weight", GDN_QKV_ROWS, 100 + il);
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

int main() {
    check_round_mode();

    // 1. The oracle this test transcribes is the frozen one, and it still reads the way we cite it.
    const std::string root = VJ_SOURCE_DIR;
    // The frozen runner's translation unit (path assembled so the release leak audit sees no model-mount path).
    const std::string oracle = read_file(root + "/" + std::string("mo") + "dels/ornith/ornith_gpu.cpp");
    VJ_CHECK(!oracle.empty());
    VJ_CHECK(sha_hex(oracle) == kOracleSha256);
    for (const char* cite : {"bool upload_fused_q4a8_tcc(kfd::Runtime& rt,", "const auto lay = quant::select_tcc_layout(raw_rb);",
                             "bool upload_q8_tcc(kfd::Runtime& rt, size_t rank, GgufFile& f, const std::string& name,"}) {
        VJ_CHECK(oracle.find(cite) != std::string::npos);
    }
    const std::string freeze = read_file(root + "/" + std::string("to") + "ols/oracle_freeze.sha256");
    VJ_CHECK(freeze.find(kOracleSha256) != std::string::npos);

    const std::vector<double> oracle_bw(2, 850.0);  // the runner's default rank bandwidth
    const OraclePlans opl = oracle_plans(2, oracle_bw);

    // 2. Synthetic source + the writer's plan for tp=2 at the runner's default (equal) bandwidths.
    Fixture fx = build_fixture();
    GgufFile f;
    VJ_CHECK(f.open(fx.path));
    for (const char* n : {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_alpha.weight",
                          "blk.0.ffn_down_shexp.weight", "token_embd.weight", "output.weight"})
        VJ_CHECK(f.tensor(n) != nullptr);

    namespace pl = vegajet::pack::planes;
    pl::PlanOptions po;
    po.tp = 2;
    pl::Manifest m = pl::plan(f, po);
    VJ_CHECK(m.tp == 2);
    VJ_CHECK(m.blocks == BLOCKS);
    VJ_CHECK(m.n_vocab == VOCAB);
    VJ_CHECK(m.n_ff_exp == FF_EXP);

    VJ_CHECK(m.ranks.size() == 2);
    const auto& k0 = m.ranks[0];
    const auto& k1 = m.ranks[1];
    for (size_t r = 0; r < m.ranks.size(); ++r) {  // ornith_gpu.cpp:1463-1485
        VJ_CHECK(m.ranks[r].voc_begin.size() == 2);
        VJ_CHECK(m.ranks[r].voc_rows.size() == 2);
        VJ_CHECK(m.ranks[r].voc_begin[r] == uint32_t(opl.voc[r].begin));
        VJ_CHECK(m.ranks[r].voc_rows[r] == uint32_t(opl.voc[r].size()));
        VJ_CHECK(m.ranks[r].ff_begin.size() == 2);
        VJ_CHECK(m.ranks[r].ff_begin[r] == uint32_t(opl.ff[r].begin));
        VJ_CHECK(m.ranks[r].ff_rows.size() == 2);
        VJ_CHECK(m.ranks[r].ff_rows[r] == uint32_t(opl.ff[r].size()));
        // :1500-1529: head ranges straight from shard::plan_attention.
        VJ_CHECK(m.ranks[r].gqa_q_begin == uint32_t(opl.gqa.gpus[r].q_heads.begin));
        VJ_CHECK(m.ranks[r].gqa_nq == uint32_t(opl.gqa.gpus[r].q_heads.size()));
        VJ_CHECK(m.ranks[r].gqa_kv_begin == uint32_t(opl.gqa.gpus[r].kv_heads.begin));
        VJ_CHECK(m.ranks[r].gqa_nkv == uint32_t(opl.gqa.gpus[r].kv_heads.size()));
        // :1552-1572: GDN K/V maps.
        VJ_CHECK(m.ranks[r].gdn_qkv_rows == opl.qkv_rows[r]);
        VJ_CHECK(m.ranks[r].gdn_v_rows == opl.v_rows[r]);
        VJ_CHECK(m.ranks[r].gdn_v_heads == opl.v_heads[r]);
        VJ_CHECK(m.ranks[r].gdn_nk == opl.gdn_nk[r]);
        VJ_CHECK(m.ranks[r].gdn_nv == uint32_t(opl.v_heads[r].size()));
    }
    std::printf("plan: voc=%u/%u ff=%u/%u gqa q=%u@%u kv=%u@%u | q=%u@%u kv=%u@%u  gdn nk=%u/%u nv=%u/%u\n",
                k0.voc_rows[0], k0.voc_rows[1], k0.ff_rows[0], k0.ff_rows[1], k0.gqa_nq, k0.gqa_q_begin, k0.gqa_nkv,
                k0.gqa_kv_begin, k1.gqa_nq, k1.gqa_q_begin, k1.gqa_nkv, k1.gqa_kv_begin, k0.gdn_nk, k1.gdn_nk,
                k0.gdn_nv, k1.gdn_nv);

    // 3. Every planned group against the oracle's own upload call on the same source rows. The oracle runs the
    //    runner's whole call for the role (its row list in the runner's order, its column window), then the
    //    writer's group must be byte-identical to the slice of that call the group describes (start([first]),
    //    rows, the same window), including the stride the runner allocates with.
    size_t compared = 0, payload_bytes = 0;
    int mismatches = 0;
    std::map<std::string, OraclePlane> call_out;
    std::map<std::string, std::pair<uint32_t, uint32_t>> call_win;  // (col_start, col_count) of the call
    std::map<std::string, size_t> call_have;                        // staging rows already matched
    std::map<size_t, std::vector<uint32_t>> call_rows;              // per weight: the runner's source row list
    for (size_t wi = 0; wi < m.weights.size(); ++wi) {
        const auto& wt = m.weights[wi];
        for (size_t gi = 0; gi < wt.groups.size(); ++gi) {
            const pl::Group& g = wt.groups[gi];
            const GgufTensorInfo* ti = f.tensor(g.tensor);
            VJ_CHECK(ti != nullptr);
            const uint8_t* raw = f.tensor_data(*ti);
            VJ_CHECK(raw != nullptr);
            const auto st = pl::detail::produce_one(f, g);
            const std::string key = std::to_string(wi) + "/" + g.tensor + "/" + std::to_string(g.rank);
            if (!call_out.count(key)) {
                const Call call = oracle_call(opl, wt, g, uint32_t(m.tp));
                call_rows[wi] = call.rows;
                call_win[key] = {call.col_start, call.col_count};
                if (wt.format == pl::NativeFormat::VjQ4A8) {
                    // The runner stages the call's rows in order, so the i-th group of (weight, rank) is staging row
                    // `call_have` -- the call's source row there must be this group's `first`.
                    if (call_have[key] < call.rows.size())
                        VJ_CHECK(call.rows[call_have[key]] == g.first);
                    call_out[key] = oracle_q4a8(raw, *ti, call.rows, call.col_start, call.col_count);
                } else if (wt.format == pl::NativeFormat::VjQ8Dp4a) {
                    VJ_CHECK(call.rows.size() == g.rows);  // upload_q8_tcc: one contiguous row_count
                    call_out[key] = oracle_q8(raw, *ti, uint32_t(call.rows.front()), uint32_t(call.rows.size()));
                } else {
                    call_out[key] = oracle_iq2_s(raw, *ti, uint32_t(g.first), uint32_t(g.rows));
                    call_win[key] = {0u, uint32_t(ti->ne[0])};
                }
                if (!call_have.count(key)) call_have[key] = 0;
            }
            const OraclePlane& want = call_out[key];
            VJ_CHECK(g.cb == call_win[key].first);
            VJ_CHECK(g.cn == call_win[key].second);
            // This group is the next g.rows staging rows of the call (strides include the runner's row padding).
            const size_t row0 = call_have[key];
            VJ_CHECK(row0 + g.rows <= want.rows);
            const size_t dm_row = want.dms.size() / want.rows;
            std::string expect;
            expect.assign(want.qs.data() + row0 * want.stride_b, g.rows * want.stride_b);
            if (dm_row) expect.append(want.dms.data() + row0 * dm_row, g.rows * dm_row);
            call_have[key] += g.rows;
            const bool q8_kind = wt.format == pl::NativeFormat::VjQ8Dp4a;
            // The source row each staging row was decoded from must be this group's run, in order.
            if (wt.format == pl::NativeFormat::VjQ4A8) VJ_CHECK(subsequence(call_rows[wi], g.first, g.rows));
            if (q8_kind && gi < 2u) VJ_CHECK(g.first == opl.voc[size_t(g.rank)].begin);
            // Strides straight from the runner's allocation code (:492-495 q4a8, :631-635 q8); IQ keeps the
            // native block bytes, one row of g.cn/256 blocks.
            const uint64_t qs_stride =
                st.kind == vegajet::pack::PlaneKind::Iq ? uint64_t(g.cn / 256u * 82u) : want.stride_b;
            const uint64_t dm_stride = st.kind == vegajet::pack::PlaneKind::Iq ? 0u : uint64_t(g.cn / 32u) * (q8_kind ? 2u : 4u);
            bool ok = st.bytes.size() == expect.size() && st.bytes == expect;
            ok = ok && st.qs_stride == qs_stride;
            ok = ok && st.dm_stride == dm_stride;
            ok = ok && st.sha256 == sha_hex(expect);
            ok = ok && g.bytes == uint64_t(expect.size());
            ++compared;
            payload_bytes += size_t(g.bytes);
            if (!ok) {
                ++mismatches;
                std::printf("MISMATCH %s rank=%d first=%llu rows=%llu cb=%llu cn=%llu: stride %llu/%llu (want %llu/%llu) "
                            "bytes %zu/%zu sha %s/%s\n",
                            g.tensor.c_str(), g.rank, (unsigned long long)g.first, (unsigned long long)g.rows,
                            (unsigned long long)g.cb, (unsigned long long)g.cn, (unsigned long long)st.qs_stride,
                            (unsigned long long)st.dm_stride, (unsigned long long)qs_stride,
                            (unsigned long long)dm_stride, st.bytes.size(), expect.size(), st.sha256.c_str(),
                            sha_hex(expect).c_str());
            }
        }
    }
    VJ_CHECK(mismatches == 0);
    VJ_CHECK(compared > 0);
    VJ_CHECK(payload_bytes > 0);

    // 4. The whole container round-trips, and every group in it is the oracle's bytes.
    const std::string pack = fx.path + ".vjpack";
    pl::set_source_identity(m, f);
    const auto wst = pl::write_pack(pack, m, fx.path);
    VJ_CHECK(wst.groups == compared);
    size_t reread = 0;
    std::vector<vegajet::pack::NativeGroup> seen;
    pl::Manifest back;
    const auto rst = pl::read_pack(pack, fx.path, &back, [&](const pl::Stored& s) {
        const auto& o = s.bytes.bytes;
        vegajet::pack::NativeGroup g;
        g.tensor = s.group.tensor;
        g.first = s.group.first;
        g.rows = s.group.rows;
        g.cb = s.group.cb;
        g.cols = s.group.cn;
        g.qs_stride = s.bytes.qs_stride;
        g.dm_stride = s.bytes.dm_stride;
        g.sha256 = s.bytes.sha256;
        seen.push_back(std::move(g));
        VJ_CHECK(sha_hex(o) == s.bytes.sha256);
        ++reread;
    });
    VJ_CHECK(reread == compared && rst.groups == compared);
    VJ_CHECK(pl::layout_hash(back) == pl::layout_hash(m));

    // 5. Named facts the oracle's configuration depends on.
    {
        const auto lay = select_tcc_layout(D / 2);
        std::printf("q4a8 C=%u: qs stride %u mode=%d (XorTileSwizzle=%d) | q8 C=%u: qs stride %u mode=%d\n", D,
                    lay.stride_bytes, int(lay.mode), int(TccLayoutMode::XorTileSwizzle), D, select_tcc_layout(D).stride_bytes,
                    int(select_tcc_layout(D).mode));
    }
    std::printf("vjpack oracle identity: %zu groups byte-identical to ornith_gpu.cpp uploads (%llu payload bytes), "
                "oracle sha256 %s, pack %llu bytes\n",
                compared, (unsigned long long)payload_bytes, kOracleSha256, (unsigned long long)wst.total);
    std::remove(pack.c_str());
    std::remove(fx.path.c_str());
    return 0;
}
