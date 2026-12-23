// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU regression for the Recipe D DSpark (mtp.0/1/2) weight-upload path.
//
// Recipe D's pack converts several MTP matrices to VJ_Q4_DOT8 / VJ_Q3_DOT8, including
// mtp.2.markov_head.head.weight (the converter's leaf-"head" rule). The lowered DSpark plan reads that tensor
// through GemvF32, so the uploader requests a non-projection FP32 image. This test builds a synthetic converted
// pack with the Recipe D MTP names/formats and checks:
//   1. mtp.2.markov_head.head.weight (exact Recipe D 129280x256 geometry) decodes its VJ_Q4_DOT8 planes to the
//      exact FP32 matrix the GemvF32 consumer expects, for whole rows, row slices and column slices, through both
//      its HF name and its blk.42.mtp_markov_head.weight alias;
//   2. the remaining converted MTP projections (wq_b / wo_b / shared experts on all three stages, Q3 routed
//      experts) still serve their settled two-plane images verbatim;
//   3. non-projection FP32 decode also works for converted VJ_Q3_DOT8 and VJ_Q2_DOT8 payloads.
// When VJ_DS41_PACK names a real converted pack, every converted mtp.* entry is additionally audited (2 rows each)
// through the exact consumer classification, so no other sub-4-bit MTP tensor can regress this path.
#include "core/quant_repacker.hpp"
#include "core/sharder.hpp"
#include "core/vjpack_manifest.hpp"
#include "core/vm_weight_upload.hpp"
#include "core/ds41_dspark_markov.hpp"
#include "models/ds41_names.hpp"
#include "ops/kernels/vj_dspark_straight_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

using namespace vegajet;
namespace mf = vegajet::vjpack::manifest;
namespace quant = vegajet::quant;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

struct PackBuilder {
    std::string dir;
    mf::Index idx;
    std::vector<uint8_t> payload;

    explicit PackBuilder(const std::string& path) : dir(path) {}

    const mf::IndexEntry& add(const std::string& name, uint64_t rows, uint64_t cols, uint32_t group,
                              uint32_t format, uint32_t disk_type, bool converted, bool drafter,
                              const std::vector<uint8_t>& bytes) {
        mf::IndexEntry e;
        e.name = name;
        e.offset = payload.size();
        e.bytes = bytes.size();
        e.rows = rows;
        e.cols = cols;
        e.group = group;
        e.format = format;
        e.disk_type = disk_type;
        e.converted = converted;
        e.drafter = drafter;
        payload.insert(payload.end(), bytes.begin(), bytes.end());
        idx.entries.push_back(std::move(e));
        return idx.entries.back();
    }

    const mf::IndexEntry& add_q4(const std::string& name, uint64_t rows, uint64_t cols, uint32_t seed) {
        std::vector<float> f(static_cast<size_t>(rows * cols));
        for (uint64_t i = 0; i < f.size(); ++i) {
            const int v = static_cast<int>((i * 37u + seed * 13u) % 15u) - 7;
            f[static_cast<size_t>(i)] = static_cast<float>(v) * (1.0f + 0.0625f * float((i + seed) % 3u));
        }
        const quant::PackedVjQ4Dot8 p = quant::pack_f32_to_vj_q4_dot8(f.data(), static_cast<uint32_t>(rows),
                                                                     static_cast<uint32_t>(cols), false);
        std::vector<uint8_t> b(p.qs.size() * 4u + p.ds.size() * 2u);
        std::memcpy(b.data(), p.qs.data(), p.qs.size() * 4u);
        std::memcpy(b.data() + p.qs.size() * 4u, p.ds.data(), p.ds.size() * 2u);
        return add(name, rows, cols, 32, static_cast<uint32_t>(quant::NativeFormat::VJ_Q4_DOT8),
                   static_cast<uint32_t>(GgmlType::BF16), true, true, b);
    }

    const mf::IndexEntry& add_sub4(const std::string& name, uint64_t rows, uint64_t cols, uint32_t group,
                                   quant::NativeFormat fmt, uint32_t seed) {
        std::vector<float> f(static_cast<size_t>(rows * cols));
        for (uint64_t i = 0; i < f.size(); ++i)
            f[static_cast<size_t>(i)] = static_cast<float>(int((i * 29u + seed * 7u) % 41u) - 20) * 0.03125f;
        const quant::PackedVjSub4 p = quant::pack_f32_to_vj_sub4(f.data(), static_cast<uint32_t>(rows),
                                                               static_cast<uint32_t>(cols), fmt, group);
        std::vector<uint8_t> b(p.qs.size() * 4u + p.dm.size() * 4u);
        std::memcpy(b.data(), p.qs.data(), p.qs.size() * 4u);  // includes the four trailing zero guard words
        std::memcpy(b.data() + p.qs.size() * 4u, p.dm.data(), p.dm.size() * 4u);
        return add(name, rows, cols, group, static_cast<uint32_t>(fmt),
                   static_cast<uint32_t>(GgmlType::BF16), true, true, b);
    }

    bool write() const {
        const std::string shard = "pack-0000.vjdata";
        {
            std::ofstream f(dir + "/" + shard, std::ios::binary);
            f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
            if (!f) return false;
        }
        mf::Index idx_copy = idx;
        idx_copy.data_bytes = payload.size();
        std::string e;
        if (!idx_copy.save(dir, &e)) { std::printf("index save: %s\n", e.c_str()); return false; }
        mf::Manifest man;
        man.arch = "ds41-dspark-upload-test";
        man.n_layer = 40;
        man.n_embd = 4;
        man.data_shards = {shard};
        man.data_bytes = payload.size();
        man.block_quant.present = true;
        man.block_quant.block[0] = 32;
        man.block_quant.block[1] = 32;
        mf::Pattern pat;
        pat.pattern = "mtp.N.markov_head.head.weight";
        pat.role = "dense";
        pat.src_dtype = "BF16";
        pat.format = "VJ_Q4_DOT8";
        pat.group = 32;
        pat.rows = 129280;
        pat.cols = 256;
        pat.count = 1;
        pat.bytes_each = 129280ull * (256u / 2u + 256u / 32u * 2u);
        pat.drafter = true;
        man.patterns.push_back(pat);
        if (!man.save(dir, &e)) { std::printf("manifest save: %s\n", e.c_str()); return false; }
        return true;
    }
};

void test_synthetic_recipe_d_mtp() {
    char tmpl[] = "vj_dspark_upload_XXXXXX";
    char* dirp = ::mkdtemp(tmpl);
    CHECK(dirp != nullptr);
    if (!dirp) return;
    const std::string dir = dirp;
    PackBuilder pb(dir);

    // Exact Recipe D Markov geometry. Distinct odd/even rows catch a shifted slice.
    const uint64_t mk_rows = 129280, mk_cols = 256;
    std::vector<float> row(mk_cols);
    for (uint64_t c = 0; c < mk_cols; ++c) row[c] = static_cast<float>(int((c * 11u) % 15u) - 7) * 0.125f;
    const quant::PackedVjQ4Dot8 rowp = quant::pack_f32_to_vj_q4_dot8(row.data(), 1, 256, false);
    for (float& x : row) x = 1.f - 2.f * x;
    const auto oddp = quant::pack_f32_to_vj_q4_dot8(row.data(), 1, 256, false);
    const uint64_t qrow_b = rowp.qs.size() * 4u, drow_b = rowp.ds.size() * 2u;
    std::vector<uint8_t> mk_payload(static_cast<size_t>(mk_rows * (qrow_b + drow_b)));
    for (uint64_t r = 0; r < mk_rows; ++r) {
        const auto& src = r & 1u ? oddp : rowp;
        std::memcpy(mk_payload.data() + r * qrow_b, src.qs.data(), qrow_b);
        std::memcpy(mk_payload.data() + mk_rows * qrow_b + r * drow_b, src.ds.data(), drow_b);
    }
    pb.add("mtp.2.markov_head.head.weight", mk_rows, mk_cols, 32,
           static_cast<uint32_t>(quant::NativeFormat::VJ_Q4_DOT8),
           static_cast<uint32_t>(GgmlType::BF16), true, true, mk_payload);
    quant::PackedVjQ4Dot8 row_exp;
    row_exp.rows = 1; row_exp.cols = 256; row_exp.fwht64 = false; row_exp.qs = rowp.qs; row_exp.ds = rowp.ds;
    std::vector<float> even(256), odd(256);
    quant::dequantize_vj_q4_dot8(row_exp, even.data());
    row_exp.qs = oddp.qs; row_exp.ds = oddp.ds;
    quant::dequantize_vj_q4_dot8(row_exp, odd.data());
    auto expect = [&](uint64_t rowid) { return (rowid & 1u ? odd : even).data(); };

    // The other converted Recipe D MTP projections (small geometries, exact names/formats/aliases).
    std::vector<std::pair<std::string, std::string>> q4_proj;
    uint32_t seed = 1;
    for (int stage = 0; stage < 3; ++stage) {
        const std::string hf = "mtp." + std::to_string(stage) + ".";
        const std::string blk = "blk." + std::to_string(40 + stage) + ".";
        const std::pair<const char*, const char*> roles[] = {
            {"attn.wq_b.weight", "attn_q_b.weight"},
            {"attn.wo_b.weight", "attn_o_b.weight"},
            {"ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight"},
            {"ffn.shared_experts.w2.weight", "ffn_down_shexp.weight"},
            {"ffn.shared_experts.w3.weight", "ffn_up_shexp.weight"},
        };
        for (const auto& r : roles) {
            const uint64_t rows = 16, cols = (std::string(r.first).find("w2") != std::string::npos) ? 96 : 64;
            pb.add_q4(hf + r.first, rows, cols, seed++);
            q4_proj.push_back({hf + r.first, blk + r.second});
        }
    }
    // Converted Q3 routed-expert slab (Recipe D pruned non-contiguous source id, like mtp.0.ffn.experts.75.w1).
    pb.add_sub4("mtp.0.ffn.experts.75.w1.weight", 64, 128, 64, quant::NativeFormat::VJ_Q3_DOT8, seed++);
    // Non-projection decode coverage for the other sub-4 formats.
    pb.add_sub4("mtp.0.q3_vec.weight", 8, 128, 64, quant::NativeFormat::VJ_Q3_DOT8, seed++);
    pb.add_sub4("mtp.0.q2_vec.weight", 8, 128, 64, quant::NativeFormat::VJ_Q2_DOT8, seed++);

    CHECK(pb.write());
    vmengine::WeightStreamer ws;
    std::string err;
    CHECK(ws.open(dir, &err));
    if (!err.empty() && !ws.pack_mode()) std::printf("open: %s\n", err.c_str());
    CHECK(ws.pack_mode());

    // 1. mtp.2.markov_head.head.weight: non-projection GemvF32 upload -> exact FP32 rows.
    for (const std::string& label : {std::string("mtp.2.markov_head.head.weight"),
                                      std::string("blk.42.mtp_markov_head.weight")}) {
        vmengine::TensorImage img;
        std::string why;
        const bool ok = ws.image(label, quant::NativeFormat::VJ_Q4_DOT8, false, 0, mk_rows, &img, &why);
        CHECK(ok);
        if (!ok) { std::printf("  %s: %s\n", label.c_str(), why.c_str()); continue; }
        CHECK(img.plane_off.size() == 1 && img.plane_off[0] == 0);
        CHECK(img.bytes.size() == mk_rows * mk_cols * sizeof(float));
        if (img.bytes.size() == mk_rows * mk_cols * sizeof(float)) {
            const float* got = reinterpret_cast<const float*>(img.bytes.data());
            bool same = true;
            for (uint64_t r = 0; r < mk_rows && same; r += 4099)  // sparse row sweep + first/last
                same = std::memcmp(got + r * mk_cols, expect(r), mk_cols * sizeof(float)) == 0;
            same = same && std::memcmp(got, expect(0), mk_cols * sizeof(float)) == 0 &&
                   std::memcmp(got + (mk_rows - 1) * mk_cols, expect(mk_rows - 1), mk_cols * sizeof(float)) == 0;
            CHECK(same);
            if (label == "blk.42.mtp_markov_head.weight") {
                // The engine takes the same row split as the local output.weight.
                // Compare every decoded byte with the replicated FP32 reference.
                const auto shards = shard::split_rows(mk_rows, {0.35, 0.30, 0.35}, shard::kRowUnit);
                CHECK(shards.size() == 3);
                for (const auto& range : shards) {
                    vmengine::TensorImage local;
                    CHECK(ws.image(label, quant::NativeFormat::VJ_Q4_DOT8, false, range.begin, range.end, &local, &why));
                    const size_t want = range.size() * mk_cols * sizeof(float);
                    CHECK(local.bytes.size() == want);
                    if (local.bytes.size() != want) continue;
                    const float* original = got + range.begin * mk_cols;
                    CHECK(!std::memcmp(local.bytes.data(), original, want));
                    const auto fmt = vjdsparkv2::pack_markov(local.bytes);
                    const size_t count = want / 4;
                    CHECK(fmt == vjdsparkv2::kQ8Exact);
                    CHECK(local.bytes.size() == vjdsparkv2::markov_bytes(count, fmt));
                    if (fmt != vjdsparkv2::kQ8Exact) continue;
                    bool exact = true;
                    for (size_t j = 0; j < count; ++j) {
                        float scale;
                        std::memcpy(&scale, local.bytes.data()+count+4*(j/32), 4);
                        const int q = static_cast<int8_t>(local.bytes[j]);
                        const float decoded = q == -128 ? -0.f : q*scale;
                        if (std::memcmp(&decoded, original+j, 4)) { exact = false; break; }
                    }
                    CHECK(exact);
                }
            }
        }
        // row slice [3, 7): two contiguous disk reads per plane, decoded to FP32
        vmengine::TensorImage sub;
        CHECK(ws.image(label, quant::NativeFormat::VJ_Q4_DOT8, false, 3, 7, &sub, &why));
        CHECK(sub.bytes.size() == 4 * mk_cols * sizeof(float));
        if (sub.bytes.size() == 4 * mk_cols * sizeof(float)) {
            const float* got = reinterpret_cast<const float*>(sub.bytes.data());
            bool same = true;
            for (uint64_t r = 0; r < 4; ++r)
                same = same && std::memcmp(got + r * mk_cols, expect(3 + r), mk_cols * sizeof(float)) == 0;
            CHECK(same);
        }
        // column slice [32, 96) (whole 32-column units)
        vmengine::TensorImage csub;
        CHECK(ws.image(label, quant::NativeFormat::VJ_Q4_DOT8, false, 0, 2, &csub, &why, 32, 96));
        CHECK(csub.bytes.size() == 2 * 64 * sizeof(float));
        if (csub.bytes.size() == 2 * 64 * sizeof(float)) {
            const float* got = reinterpret_cast<const float*>(csub.bytes.data());
            bool same = true;
            for (uint64_t r = 0; r < 2; ++r)
                same = same && std::memcmp(got + r * 64, expect(r) + 32, 64 * sizeof(float)) == 0;
            CHECK(same);
        }
        // wrong geometry / unsupported row range fails cleanly (no out-of-bounds read)
        vmengine::TensorImage bad;
        CHECK(!ws.image(label, quant::NativeFormat::VJ_Q4_DOT8, false, mk_rows, mk_rows + 1, &bad, &why));
    }

    // 2. Converted MTP projections keep serving their settled two-plane images verbatim.
    for (const auto& nm : q4_proj) {
        const mf::IndexEntry* e = ws.pack_index().find(nm.first);
        CHECK(e != nullptr);
        if (!e) continue;
        for (const std::string& label : {nm.first, nm.second}) {
            vmengine::TensorImage img;
            std::string why;
            const bool ok = ws.image(label, quant::NativeFormat::VJ_Q4_DOT8, true, 0, e->rows, &img, &why);
            CHECK(ok);
            if (!ok) { std::printf("  %s: %s\n", label.c_str(), why.c_str()); continue; }
            CHECK(img.plane_off.size() == 2 && img.plane_off[0] == 0 &&
                  img.plane_off[1] == e->rows * (e->cols / 2u));
            CHECK(img.bytes.size() == e->bytes);
        }
    }
    {
        vmengine::TensorImage ex;
        std::string why;
        CHECK(ws.image("mtp.0.ffn.experts.75.w1.weight", quant::NativeFormat::VJ_Q3_DOT8, true, 0, 64, &ex, &why));
        const mf::IndexEntry* e = ws.pack_index().find("mtp.0.ffn.experts.75.w1.weight");
        CHECK(e && ex.bytes.size() == e->bytes && ex.plane_off.size() == 2);
        vmengine::TensorImage bank;
        CHECK(ws.image_experts("blk.40.ffn_gate_exps.weight", quant::NativeFormat::VJ_Q3_DOT8, 1, 64, 0, 64, &bank, &why));
        CHECK(bank.bytes.size() == ex.bytes.size());
        // Exercise the straight kernel's shared packed Q3 arithmetic against
        // the independent CPU dequantizer, on the bytes delivered by the loader.
        if (bank.plane_off.size() == 2 && bank.plane_off[1] == 64u * (128u/32) * 12 + 16) {
            quant::PackedVjSub4 p;
            p.rows = 64; p.cols = 128; p.group = 64; p.format = quant::NativeFormat::VJ_Q3_DOT8;
            p.qs.resize(bank.plane_off[1] / 4);
            p.dm.resize((bank.bytes.size() - bank.plane_off[1]) / 4);
            std::memcpy(p.qs.data(), bank.bytes.data(), p.qs.size()*4);
            std::memcpy(p.dm.data(), bank.bytes.data() + bank.plane_off[1], p.dm.size()*4);
            std::vector<float> dense(p.rows * p.cols);
            quant::dequantize_vj_sub4(p, dense.data());
            const auto nibble = [](uint32_t u) { return int((u & 15u) ^ 8u) - 8; };
            const auto dot8 = [&](uint32_t w, uint32_t x, int acc) {
                for (unsigned j = 0; j < 8; ++j) acc += nibble(w >> (4*j)) * nibble(x >> (4*j));
                return acc;
            };
            float maxerr = 0.f, corruption_error = 0.f;
            for (unsigned r = 0; r < p.rows; ++r) {
                float expected = 0.f, actual = 0.f, corrupt = 0.f;
                for (unsigned b = 0; b < p.cols/32; ++b) {
                    uint32_t x[4]{};
                    int sum = 0;
                    constexpr float xs = 0.125f;
                    for (unsigned c = 0; c < 32; ++c) {
                        int q = int((r + 3*c + b) % 15u) - 7;
                        x[c/8] |= (uint32_t(q) & 15u) << (4*(c%8));
                        sum += q;
                        expected = std::fma(dense[r*p.cols + b*32 + c], float(q)*xs, expected);
                    }
                    const uint32_t dm = p.dm[r*(p.cols/64) + b/2];
                    const auto* w = p.qs.data() + (r * (p.cols/32) + b)*3;
                    const auto dot = [&](uint32_t h) {
                        return float(vjdsparkstraight::q3_block_dot(w[0], w[1], h, x[0], x[1], x[2], x[3], dot8));
                    };
                    const float sc = quant::fp16_to_f32(dm), z = quant::fp16_to_f32(dm >> 16);
                    actual = std::fma(sc, xs*dot(w[2]) - z*(xs*sum), actual);
                    corrupt = std::fma(sc, xs*dot(w[2] ^ 0x80u) - z*(xs*sum), corrupt);
                }
                maxerr = std::max(maxerr, std::abs(actual - expected));
                corruption_error = std::max(corruption_error, std::abs(corrupt - expected));
            }
            std::printf("DSpark Q3/A4 affine dot max abs %.8g, corrupted plane %.8g\n", maxerr, corruption_error);
            CHECK(maxerr <= 1e-4f && corruption_error > 1e-4f);
        } else CHECK(false && "Q3/A4 bank must preserve the code-plane guard");
    }

    // 3. Converted Q3 / Q2 payloads decoded to FP32 for non-projection consumers.
    for (const auto& tc : {std::pair<const char*, quant::NativeFormat>{"mtp.0.q3_vec.weight", quant::NativeFormat::VJ_Q3_DOT8},
                           std::pair<const char*, quant::NativeFormat>{"mtp.0.q2_vec.weight", quant::NativeFormat::VJ_Q2_DOT8}}) {
        const mf::IndexEntry* e = ws.pack_index().find(tc.first);
        CHECK(e != nullptr);
        vmengine::TensorImage img;
        std::string why;
        CHECK(ws.image(tc.first, tc.second, false, 0, e ? e->rows : 0, &img, &why));
        CHECK(img.plane_off.size() == 1 && img.plane_off[0] == 0);
        CHECK(e && img.bytes.size() == e->rows * e->cols * sizeof(float));
        // Compare against the independent PackedVjSub4 dequantiser on the same payload slice.
        if (e && img.bytes.size() == e->rows * e->cols * sizeof(float)) {
            quant::PackedVjSub4 p;
            p.format = tc.second; p.rows = static_cast<uint32_t>(e->rows); p.cols = static_cast<uint32_t>(e->cols);
            p.group = e->group; p.tcc_xor = false;
            const uint32_t bits = quant::sub4_bits(tc.second);
            p.qs.resize(static_cast<size_t>(e->rows * e->cols / 32 * bits + 4));
            p.dm.resize(static_cast<size_t>(e->rows * e->cols / e->group));
            std::vector<uint8_t> bytes(static_cast<size_t>(e->bytes));
            CHECK(ws.read_range(tc.first, 0, e->bytes, &bytes, &why));
            std::memcpy(p.qs.data(), bytes.data(), p.qs.size() * 4u);
            std::memcpy(p.dm.data(), bytes.data() + p.qs.size() * 4u, p.dm.size() * 4u);
            std::vector<float> expect(static_cast<size_t>(e->rows * e->cols));
            quant::dequantize_vj_sub4(p, expect.data());
            CHECK(std::memcmp(img.bytes.data(), expect.data(), expect.size() * sizeof(float)) == 0);
        }
    }

    // 4. Optional audit of a real pack: every converted mtp.* tensor must upload through its consumer class.
    const char* envp = std::getenv("VJ_DS41_PACK");
    const std::string real = envp && *envp && ::access((std::string(envp) + "/pack.json").c_str(), R_OK) == 0 ? envp : "";
    if (!real.empty()) {
        vmengine::WeightStreamer rws;
        std::string rw;
        if (rws.open(real, &rw) && rws.pack_mode()) {
            uint32_t audited = 0;
            for (const mf::IndexEntry& e : rws.pack_index().entries) {
                if (!e.converted || e.name.rfind("mtp.", 0) != 0) continue;
                ds41::Name n;
                const bool known = ds41::classify(e.name, n);
                const bool projection = !(known && n.role == "mtp_markov_head.weight");
                vmengine::TensorImage img;
                std::string iw;
                const uint64_t take = std::min<uint64_t>(e.rows, 2);
                const bool ok = rws.image(e.name, static_cast<quant::NativeFormat>(e.format), projection, 0, take, &img, &iw);
                CHECK(ok);
                if (!ok) std::printf("  real pack audit %s: %s\n", e.name.c_str(), iw.c_str());
                if (ok && !projection)
                    CHECK(img.bytes.size() == take * e.cols * sizeof(float) && img.plane_off.size() == 1);
                ++audited;
            }
            std::printf("test_ds41_dspark_weight_upload: real pack audit %u converted mtp.* tensor(s) (%s)\n",
                        audited, real.c_str());
        }
    }

    ::unlink((dir + "/pack.json").c_str());
    ::unlink((dir + "/pack.idx").c_str());
    ::unlink((dir + "/pack-0000.vjdata").c_str());
    ::rmdir(dir.c_str());
}

}  // namespace

int main() {
    test_synthetic_recipe_d_mtp();
    if (fails) { std::printf("test_ds41_dspark_weight_upload: FAILED %d\n", fails); return 1; }
    std::puts("test_ds41_dspark_weight_upload: OK");
    return 0;
}
