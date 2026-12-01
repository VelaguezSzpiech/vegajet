// SPDX-License-Identifier: AGPL-3.0-only
// VJ-201 load-time pack hook: CPU tests for the decision logic the frozen Ornith runner calls into
// (core/vjpack_load.cpp, include/vegajet/vjpack_load.hpp). Nothing here opens a device.
//
// The fixture is the identity test's synthetic qwen35moe GGUF (tests/test_vjpack_oracle_identity.cpp) written to a
// pack by the production writer, so every refusal below is exercised on a pack the writer really publishes.
#include "core/autopack/cache.hpp"
#include "core/autopack/planes.hpp"
#include "core/quant_repacker.hpp"
#include "core/gdn_vshard.hpp"
#include "core/sharder.hpp"
#include "tests/test_common.hpp"
#include "vegajet/vjpack_load.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace vegajet;

namespace {

namespace pl = vegajet::pack::planes;
namespace load = vegajet::pack::vjload;

// Same geometry as tests/test_vjpack_oracle_identity.cpp: D=3072 (both TCC layout branches exercised), 2 blocks,
// 12 q / 4 kv heads, GDN 2 k groups / 4 v heads / state 64, 512 vocab rows, 3072 shared-expert rows.
constexpr uint32_t D = 3072;
constexpr uint32_t BLOCKS = 2;
constexpr uint32_t HEAD = 12, KV = 4;
constexpr uint32_t SSM_STATE = 64, SSM_GROUPS = 2, SSM_V_HEADS = 4;
constexpr uint32_t VOCAB = 512, FF_EXP = 3072;
constexpr uint32_t GDN_QKV_ROWS = (2u * SSM_GROUPS + SSM_V_HEADS) * SSM_STATE;
constexpr uint32_t GDN_V_ROWS = SSM_V_HEADS * SSM_STATE;

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f; }
};

std::vector<uint8_t> encode(GgmlType t, uint64_t n_elems, uint64_t seed) {
    const auto& reg = quant::DecoderRegistry::instance();
    const quant::FormatInfo* fi = reg.find(t);
    VJ_CHECK(fi != nullptr);
    VJ_CHECK(n_elems % fi->block_elems == 0);
    std::vector<uint8_t> b(size_t(n_elems / fi->block_elems) * fi->block_bytes);
    Rng r{seed};
    for (size_t i = 0; i < b.size(); ++i) b[i] = uint8_t(r.next() >> 24);
    if (t == GgmlType::Q8_0) {  // finite scales: a NaN/Inf d would quantize differently in the two repack passes
        for (size_t blk = 0; blk < b.size() / fi->block_bytes; ++blk) {
            const uint16_t h = quant::f32_to_fp16(0.01f + 0.02f * float(r.next() % 64u) / 64.0f);
            std::memcpy(&b[blk * fi->block_bytes], &h, 2);
        }
    }
    return b;
}

std::string build_model() {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "qwen35moe");
    w.kv_u32("qwen35moe.block_count", BLOCKS);
    w.kv_u32("qwen35moe.embedding_length", D);
    w.kv_u32("qwen35moe.attention.head_count", HEAD);
    w.kv_u32("qwen35moe.attention.head_count_kv", KV);
    w.kv_u32("qwen35moe.ssm.state_size", SSM_STATE);
    w.kv_u32("qwen35moe.ssm.group_count", SSM_GROUPS);
    w.kv_u32("qwen35moe.ssm.time_step_rank", SSM_V_HEADS);
    auto q4k = [&](const std::string& name, uint32_t rows, uint64_t seed, uint32_t cols = D) {
        w.tensor(name, {cols, rows}, 12, encode(GgmlType::Q4_K, uint64_t(cols) * rows, seed));
    };
    w.tensor("token_embd.weight", {D, VOCAB}, 8, encode(GgmlType::Q8_0, uint64_t(D) * VOCAB, 11));
    w.tensor("output.weight", {D, VOCAB}, 8, encode(GgmlType::Q8_0, uint64_t(D) * VOCAB, 12));
    for (uint32_t il = 0; il < BLOCKS; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        q4k(p + "attn_qkv.weight", GDN_QKV_ROWS, 100 + il);
        q4k(p + "attn_gate.weight", GDN_V_ROWS, 200 + il);
        q4k(p + "ssm_alpha.weight", SSM_V_HEADS, 300 + il);
        q4k(p + "ssm_beta.weight", SSM_V_HEADS, 400 + il);
        q4k(p + "ffn_gate_shexp.weight", FF_EXP, 500 + il);
        q4k(p + "ffn_up_shexp.weight", FF_EXP, 600 + il);
        q4k(p + "ffn_down_shexp.weight", D, 700 + il, FF_EXP);
        q4k(p + "ssm_out.weight", SSM_V_HEADS * SSM_STATE, 800 + il);
        w.tensor(p + "ffn_gate_exps.weight", {D, FF_EXP, 4}, 22, encode(GgmlType::IQ2_S, uint64_t(D) * FF_EXP * 4, 900 + il));
        w.tensor(p + "ffn_up_exps.weight", {D, FF_EXP, 4}, 22, encode(GgmlType::IQ2_S, uint64_t(D) * FF_EXP * 4, 950 + il));
    }
    return vjtest::write_temp(w.build(), "vjpack_load_model");
}

// The maps the runner computes at load (ornith_gpu.cpp:1463-1485, :1500-1529, :1552-1572) for `tp` ranks at `bw`.
load::LoadMaps runner_maps(uint32_t tp, const std::vector<double>& bw) {
    load::LoadMaps m;
    m.tp = tp;
    m.rank_bw = bw;
    const auto voc = shard::split_rows(VOCAB, bw);
    std::vector<shard::Range> ff;
    if (tp == 1) ff = {{0, FF_EXP}};
    else if (tp == 2) ff = {{0, FF_EXP / 2u}, {FF_EXP / 2u, FF_EXP}};
    else ff = shard::split_rows(FF_EXP, bw, 32u);
    const auto gqa = shard::plan_attention(HEAD, KV, bw, false);
    std::vector<shard::GdnShard> gdn;
    std::string err;
    VJ_CHECK(shard::plan_gdn_vshard(SSM_GROUPS, SSM_V_HEADS, bw, "", gdn, &err));
    const uint32_t per_k = SSM_V_HEADS / SSM_GROUPS;
    for (uint32_t r = 0; r < tp; ++r) {
        m.voc_begin.push_back(uint32_t(voc[r].begin));
        m.voc_rows.push_back(uint32_t(voc[r].size()));
        m.ff_begin.push_back(uint32_t(ff[r].begin));
        m.ff_rows.push_back(uint32_t(ff[r].size()));
        std::vector<uint32_t> qkv, vr, vh;
        const uint32_t k0 = uint32_t(gdn[r].k_groups.begin), kn = uint32_t(gdn[r].k_groups.size());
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
        m.gdn_nk += kn;
        m.gdn_nv += uint32_t(vh.size());
        m.gdn_qkv_rows.push_back(uint32_t(qkv.size()));
        m.gdn_v_rows.push_back(uint32_t(vr.size()));
    }
    if (tp) {
        const auto& g0 = gqa.gpus[0];
        m.gqa_nq = uint32_t(gqa.gpus[0].q_heads.size());
        m.gqa_nkv = uint32_t(gqa.gpus[0].kv_heads.size());
        m.gqa_q_begin = uint32_t(g0.q_heads.begin);
        m.gqa_kv_begin = uint32_t(g0.kv_heads.begin);
    }
    return m;
}

struct Pack {
    std::string model, path, identity;
    pl::Manifest manifest;
};

Pack make_pack(uint32_t tp, const std::vector<double>& bw) {
    Pack p;
    p.model = build_model();
    GgufFile f;
    VJ_CHECK(f.open(p.model));
    pl::PlanOptions po;
    po.tp = tp;
    po.rank_bw = bw;
    p.manifest = pl::plan(f, po);
    pl::set_source_identity(p.manifest, f);
    p.identity = p.manifest.source_identity;
    p.path = p.model + ".pack";
    pl::write_pack(p.path, p.manifest, p.model);
    return p;
}

bool contains(const std::string& hay, const std::string& needle) {
    return hay.find(needle) != std::string::npos;
}

int failures = 0;
void expect(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

// A call whose group the pack carries: attn_qkv of block 0 for rank r (the runner's gdn_qkv rows, window (0, D)).
load::Plan qkv_call(const load::Loaded& pk, const load::Mode& mode, uint32_t rank) {
    const load::Loaded::Group* g = nullptr;
    for (const auto& x : pk.ranks[rank])
        if (x.tensor.find("attn_qkv.weight") != std::string::npos) g = &x;
    VJ_CHECK(g != nullptr);
    return load::plan_call(pk, mode, rank, g->tensor, g->first, g->rows, g->cb, g->cols, false, false, false);
}

} // namespace

int main() {
    // 1. Selection: unset by default, --pack wins over the environment, blank environment means unset.
    expect(load::resolve_pack_path(nullptr, "").empty(), "unset env/flag selects no pack");
    expect(load::resolve_pack_path("", "").empty(), "empty env selects no pack");
    expect(load::resolve_pack_path("  \t", "").empty(), "blank env selects no pack");
    expect(load::resolve_pack_path("a.vjpack", "") == "a.vjpack", "env selects the pack");
    expect(load::resolve_pack_path("a.vjpack", "b.vjpack") == "b.vjpack", "--pack overrides the environment");

    // 2. Configuration gate.
    load::Mode mode;
    expect(load::usable(mode), "default configuration uses the pack");
    for (int which = 0; which < 3; ++which) {
        load::Mode m;
        if (which == 0) m.sub4 = true;
        if (which == 1) m.tcc_xor = true;
        if (which == 2) m.dot8_ab = true;
        expect(!load::usable(m), "SUB4 / TCC-xor / --dot8-ab bypass the pack");
    }

    const std::vector<double> bw(2, 850.0);
    const Pack p = make_pack(2, bw);
    std::printf("fixture: %s, pack %s (%u ranks)\n", p.model.c_str(), p.path.c_str(), p.manifest.tp);

    // 3. A pack that matches this load opens and binds.
    load::Loaded pk;
    std::string err;
    VJ_CHECK(load::open_pack(p.path, pk, err));
    expect(pk.tp == 2 && pk.ranks.size() == 2, "open_pack reads both rank blobs");
    expect(pk.model_hash == p.identity, "open_pack reads the model identity the writer recorded");
    const load::LoadMaps maps = runner_maps(2, bw);
    { const bool b = load::bind(pk, maps, p.identity, err); if (!b) std::printf("bind: %s\n", err.c_str()); expect(b, "matching pack binds"); }
    expect(err.empty(), "bind leaves no error on success");

    // 4. tp mismatch refuses, naming both.
    {
        load::LoadMaps tp3 = runner_maps(3, std::vector<double>(3, 850.0));
        err.clear();
        expect(!load::bind(pk, tp3, p.identity, err), "wrong tp refuses");
        expect(contains(err, "tp mismatch") && contains(err, "TP=2") && contains(err, "TP=3"), "tp refusal names both tps");
        std::printf("  refuse(tp): %s\n", err.c_str());
    }

    // 5. Row-split mismatch at the same tp refuses, naming both splits: the same pack opened against a runner whose
    //    vocab/ff maps differ (what a different measured split would look like).
    {
        load::LoadMaps other = runner_maps(2, bw);
        other.voc_begin[0] += 32;  // the runner sharded by another bandwidth vector: a different rows-per-rank
        other.voc_rows[0] -= 32;
        other.voc_begin[1] += 32;
        other.voc_rows[1] -= 32;
        other.gdn_v_rows[0] = 128;  // and the GDN value map moved with it
        VJ_CHECK(other.voc_rows != maps.voc_rows);  // the fixture really produces a different split
        err.clear();
        expect(!load::bind(pk, other, p.identity, err), "wrong split refuses");
        expect(contains(err, "row split mismatch") && contains(err, "pack ") && contains(err, "runner "),
               "split refusal names both splits");
        std::printf("  refuse(split): %s\n", err.c_str());
    }

    // 6. Wrong model digest refuses, naming both.
    {
        std::string bogus(64, 'a');
        err.clear();
        expect(!load::bind(pk, maps, bogus, err), "wrong digest refuses");
        expect(contains(err, "model digest mismatch") && contains(err, p.identity) && contains(err, bogus),
               "digest refusal names both digests");
        std::printf("  refuse(digest): %s\n", err.c_str());
    }

    // 7. Corrupted group (payload byte flipped): the directory still opens, the group digest no longer matches.
    {
        const auto& g = pk.ranks[1].front();
        const uint64_t at = load::abs_offset(pk, 1, g);
        {
            std::ifstream in(p.path, std::ios::binary);
            std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            in.close();
            VJ_CHECK(at + pk.payload_bytes(g) <= bytes.size());
            const std::string good = bytes.substr(size_t(at), size_t(pk.payload_bytes(g)));
            VJ_CHECK(load::group_digest(good) == g.sha256);  // a clean pack passes the hook's own check
            bytes[size_t(at) + 17] = char(bytes[size_t(at) + 17] ^ 0x5a);
            const std::string corrupt_path = p.path + ".corrupt";
            std::ofstream out(corrupt_path, std::ios::binary);
            out.write(bytes.data(), std::streamsize(bytes.size()));
        }
        const std::string corrupt_path = p.path + ".corrupt";
        load::Loaded cp;
        VJ_CHECK(load::open_pack(corrupt_path, cp, err));
        std::string perr;
        expect(!load::verify_group(cp, 1, cp.ranks[1].front(), perr), "corrupted group fails its digest");
        expect(contains(perr, "SHA-256 mismatch") && contains(perr, "corrupted group"),
               "corrupt refusal names the digest check");
        std::printf("  refuse(corrupt): %s\n", perr.c_str());
        std::string ok_err;
        expect(load::verify_group(pk, 0, pk.ranks[0].front(), ok_err), "clean groups pass their digest");
        std::remove(corrupt_path.c_str());
    }

    // 8. Call planning: a packed call is served with the runner's own strides and layout size.
    {
        const load::Plan q = qkv_call(pk, mode, 0);
        expect(q.skip == load::Skip::Ok, "attn_qkv call is served from the pack");
        const uint32_t stride_q4 = quant::select_tcc_layout(D / 2u).stride_bytes;
        expect(q.qs_stride == stride_q4 && q.dm_stride == (D / 32u) * 4u, "served call keeps the q4a8 strides");
        expect(load::vram_bytes(q) == uint64_t(q.rows) * (stride_q4 + (D / 32u) * 4u), "served call keeps the VRAM size");
        const load::Plan lm = load::plan_call(pk, mode, 1, "output.weight", maps.voc_begin[1], maps.voc_rows[1], 0, D,
                                              true, false, false);
        expect(lm.skip == load::Skip::Ok && lm.q8, "LM-head call is served as VJ_Q8_DP4A");
        expect(lm.qs_stride == quant::select_tcc_layout(D).stride_bytes && lm.dm_stride == (D / 32u) * 2u,
               "LM-head call keeps the q8 strides");
        // Not in the pack / not a contiguous run / rotated twin / indexed list / sidecar configuration.
        expect(load::plan_call(pk, mode, 0, "blk.0.attn_output.weight", 0, D, 0, D, false, false, false).skip ==
                   load::Skip::NotPacked,
               "a tensor the pack does not carry repacks from the source");
        expect(load::plan_call(pk, mode, 0, "attn_qkv.weight", 0, 8, 0, D, false, false, false).skip ==
                   load::Skip::NotPacked,
               "a row run the pack does not carry repacks from the source");
        expect(load::plan_call(pk, mode, 0, "output.weight", maps.voc_begin[1], maps.voc_rows[1], 0, D, false, false,
                               false).skip == load::Skip::NotPacked,
               "a q4a8 lookup of a q8 group repacks from the source");
        const load::Plan fw = load::plan_call(pk, mode, 0, pk.ranks[0].front().tensor, pk.ranks[0].front().first,
                                              pk.ranks[0].front().rows, pk.ranks[0].front().cb,
                                              pk.ranks[0].front().cols, false, true, false);
        expect(fw.skip == load::Skip::Fwht, "the FWHT twin bypasses the pack");
        load::Mode sm = mode, xm = mode, dmode = mode;
        sm.sub4 = xm.tcc_xor = dmode.dot8_ab = true;
        expect(qkv_call(pk, sm, 0).skip == load::Skip::Sub4, "SUB4 bypasses the pack");
        expect(qkv_call(pk, xm, 0).skip == load::Skip::TccXor, "TCC xor bypasses the pack");
        expect(qkv_call(pk, dmode, 0).skip == load::Skip::Dot8Ab, "--dot8-ab bypasses the pack");
    }

    // 9. The load log line names the pack, the group count and both byte totals.
    {
        load::Report rep;
        rep.note(qkv_call(pk, mode, 0), 0);
        rep.note(load::plan_call(pk, mode, 0, "blk.0.attn_output.weight", 0, D, 0, D, false, false, false), 1234);
        const std::string line = load::report_line(pk, rep);
        expect(contains(line, "pack=" + p.path) && contains(line, "groups_used=1/2") && contains(line, "repacked="),
               "report line names the pack and both totals");
        std::printf("  log: %s\n", line.c_str());
    }

    std::remove(p.path.c_str());
    std::remove(p.model.c_str());
    if (failures) {
        std::printf("vjpack load: %d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("vjpack load: selection, tp/split/digest refusals, group digest, call planning PASS\n");
    return 0;
}