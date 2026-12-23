// SPDX-License-Identifier: AGPL-3.0-only
// Synthetic pack -> real engine upload/bind -> CPU replay of TP=3 Engram.
#include "core/universal_executor.hpp"
#include "core/vjpack_manifest.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_ds41_engram_gather.hpp"
#include "ops/kernels/vj_ds41_engram_math.hpp"
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#include "ops/kernels/vj_ds41_trunk_gemv_b.hip"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace vegajet;
namespace ve = vmengine;
namespace tb = vjds41trunk_b;
namespace eg = engram_gather;
namespace mf = vjpack::manifest;
namespace vp = vmplan;
constexpr uint32_t kDim = 160, kRows = 5 * kDim, kCols = kDim, kLayers = 15;
constexpr std::array<int, 2> kEngramLayers{1, 14};

void require(bool ok, const char* expr, int line, const std::string& why = {}) {
    if (!ok) throw std::runtime_error("line " + std::to_string(line) + ": " + expr + " (" + why + ")");
}
#define CHECK(x) require(bool(x), #x, __LINE__)
#define CHECK_W(x) require(bool(x), #x, __LINE__, why)

std::string prefix(int layer) { return "blk." + std::to_string(layer) + "."; }

vp::Ds41Spec spec(uint32_t dim, uint32_t cols, bool shard) {
    vp::Ds41Spec s;
    s.cfg.n_layers = kLayers;
    s.cfg.rope_theta = 10000; s.cfg.rope_factor = 16; s.cfg.original_seq_len = 65536;
    s.cfg.beta_fast = 32; s.cfg.beta_slow = 1; s.cfg.norm_eps = 1e-20;
    s.hidden = dim; s.heads = 64; s.head_dim = 512; s.rope = 64;
    s.q_lora = 1280; s.o_lora = 1024; s.o_groups = 8; s.window = 128;
    s.hc = 4; s.hc_iters = 20; s.hc_eps = 1e-6f;
    s.top_k = 6; s.n_experts = 384; s.norm_topk_prob = true;
    s.swiglu_limit = 10.0f; s.route_scale = 1.5f;
    s.vocab = 96; s.engram_cols = cols / 32; s.engram_head_dim = 32;
    s.toggles.dspark = false;
    s.toggles.trunk_gemv = s.toggles.zero_vm_blocks = true;
    s.toggles.qkv_w4 = s.toggles.trunk_all_w4 = true;
    s.toggles.shard_engram_kv = shard;
    for (uint32_t i = 0; i < kLayers; ++i) {
        vp::Ds41LayerSpec l;
        l.id = int(i);
        l.engram = i == 1 || i == 14;
        if (l.engram) {
            auto& w = l.t["engram_kv.weight"];
            w.rows = 5 * dim; w.cols = cols; w.dtype = "F8_E4M3";
        }
        s.layers.push_back(l);
        s.selection_backbone.push_back(l.id);
    }
    return s;
}

void check_live_geometry() {
    const auto env = [](const char* name) -> const char* {
        return std::strcmp(name, "VJ_DS41_SHARD_ENGRAM_KV") == 0 || std::strcmp(name, "VJ_DS41_TRUNK_ULTRA") == 0 ? "1" : nullptr;
    };
    const auto unset = [](const char*) -> const char* { return nullptr; };
    CHECK(vp::ds41_toggles_from_env(env).shard_engram_kv && vp::ds41_toggles_from_env(env).trunk_ultra);
    CHECK(!vp::ds41_toggles_from_env(unset).shard_engram_kv && !vp::ds41_toggles_from_env(unset).trunk_ultra);
    for (bool on : {false, true}) {
        const auto s = spec(5120, 6144, on);
        for (uint32_t tp : {1u, 2u, 3u, 4u}) {
            const auto p = vp::lower_ds41(s, vp::Ds41Recipe::DTrunkW4, tp);
            const auto audit = vp::audit_trunk_gemv_b(s, p, vp::Ds41Recipe::DTrunkW4, tp);
            const bool shard = on && tp == 3;
            unsigned gathered = 0, calls = 0;
            for (size_t i = 0; i < p.launches.size(); ++i) {
                if (p.launches[i].tag != vmds41::kTagEngramGather) continue;
                ++gathered;
                CHECK(i && i + 1 < p.launches.size());
                CHECK(p.launches[i - 1].io.front().find("ekv_local<") == 0);
                CHECK(p.launches[i].ops.front() == vm::ArTile && p.launches[i].io.front() == "ekv<ekv_local");
                CHECK(p.launches[i + 1].tag == vmds41::kTagEngram);
            }
            for (const auto& c : audit.calls) {
                if (c.role != "engram_kv.weight") continue;
                ++calls;
                CHECK(c.replicated == !shard && c.cols == 6144 && c.rows == (shard ? 8544 : 25600));
                CHECK(c.opcode == (c.layer == 1 ? "W4A8" : "Q8"));
                CHECK(c.bytes == c.rows * (c.cols / (c.layer == 1 ? 2 : 1) + c.cols / 16));
            }
            CHECK(gathered == (shard ? 2u : 0u) && calls == 2);
        }
    }
    auto s = spec(5120, 6144, true);
    s.toggles.trunk_gemv = s.toggles.zero_vm_blocks = false;
    const auto p = vp::lower_ds41(s, vp::Ds41Recipe::DTrunkW4, 3);
    unsigned quantized = 0;
    for (size_t i = 1; i < p.launches.size(); ++i) {
        const auto& l = p.launches[i];
        if (l.tag != vmds41::kTagTrunkGemv || !l.attrs.count("engram_full_rows")) continue;
        CHECK(!l.attrs.count("fuse_q") && l.io.front() == "ekv_local<enq,ens");
        CHECK(p.launches[i - 1].ops.front() == vm::QuantizeF32);
        ++quantized;
    }
    CHECK(quantized == 2);
}

struct Fixture {
    std::string path;
    blueprint::Description desc;
    std::vector<universal::TensorSpec> tensors;
    mf::Index idx;
    std::vector<uint8_t> payload;

    void add(const std::string& name, uint32_t rows, uint32_t cols, quant::DiskQuantType type,
             const std::vector<uint8_t>& bytes, bool matrix = true) {
        mf::IndexEntry e;
        e.name = name; e.rows = rows; e.cols = cols; e.disk_type = static_cast<uint32_t>(type);
        e.offset = payload.size(); e.bytes = bytes.size();
        idx.entries.push_back(e);
        payload.insert(payload.end(), bytes.begin(), bytes.end());
        universal::TensorSpec t;
        t.name = name; t.disk_type = e.disk_type; t.role = universal::classify_tensor(name);
        t.shape = {cols};
        if (matrix) t.shape.push_back(rows);
        tensors.push_back(t);
        blueprint::TensorSpec b;
        b.name = name; b.shapes.push_back(t.shape); desc.tensors.push_back(b);
    }

    Fixture() {
        char tmp[] = "engram-kv-XXXXXX";
        CHECK(::mkdtemp(tmp));
        path = tmp;
        auto& d = desc.dims;
        desc.arch = "deepseek_v4"; desc.blueprint = "vj-sub4-pack";
        d.n_layers = kLayers; d.d_model = kDim; d.vocab = 96; d.hc_streams = 4;
        d.kv_lora = d.head_dim = d.v_head_dim = 32; d.qk_rope = d.rope_dims = 32;
        d.n_q_heads = d.n_kv_heads = 1; d.swa_window = 128;
        desc.mixer.assign(kLayers, blueprint::Mixer::Mla);
        desc.ffn.assign(kLayers, blueprint::Ffn::Dense);
        desc.sliding.assign(kLayers, true);
        desc.sparse_indexer.assign(kLayers, false);
        add("token_embd.weight", d.vocab, kDim, quant::DiskQuantType::Q8_0, std::vector<uint8_t>(d.vocab * kDim / 32 * 34));
        for (int l : kEngramLayers) {
            auto w = prefix(l) + "engram_kv.weight";
            const auto sc = prefix(l) + "engram_kv.scale";
            const uint32_t br = l == 1 ? 32u : 128u;
            const uint32_t scale_rows = (kRows + br - 1u) / br;
            std::vector<uint8_t> fp8(kRows * kCols), scales(scale_rows * (kCols / 32));
            uint32_t rng = 134109u + uint32_t(l);
            for (auto& b : fp8) {
                rng = 1664525u * rng + 1013904223u;
                b = uint8_t(16u + (rng >> 25) % 46u) | uint8_t((rng >> 17) & 128u);
            }
            for (size_t i = 0; i < scales.size(); ++i) scales[i] = uint8_t(125u + (i * 13u) % 5u);
            add(w, kRows, kCols, quant::DiskQuantType::F8_E4M3, fp8);
            auto& t = tensors.back();
            t.scale_name = sc; t.scale_block_rows = br; t.scale_block_cols = 32;
            t.qkv_w4_weight = l == 1;
            add(sc, scale_rows, kCols / 32, quant::DiskQuantType::I8, scales);
            tensors.pop_back(); // companion is consumed by the weight streamer, not a resident tensor
            desc.tensors.pop_back();
            std::vector<uint8_t> bf16(kDim * 4 * 2);
            for (size_t i = 0; i < bf16.size(); i += 2) { bf16[i] = 128; bf16[i + 1] = 63; } // 1.0
            for (const char* r : {"engram_q.weight", "engram_k.weight"})
                add(prefix(l) + r, 1, 4 * kDim, quant::DiskQuantType::BF16, bf16, false);
        }
        const std::string shard = "pack-0000.vjdata";
        std::ofstream f(path + "/" + shard, std::ios::binary);
        f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        f.close();
        CHECK(f.good());
        idx.data_bytes = payload.size();
        std::string why;
        CHECK_W(idx.save(path, &why));
        mf::Manifest man;
        man.arch = desc.arch; man.n_layer = kLayers; man.n_embd = kDim;
        man.data_shards = {shard}; man.data_bytes = idx.data_bytes;
        man.block_quant.present = true;
        man.block_quant.block[0] = man.block_quant.block[1] = 32;
        for (const auto& e : idx.entries) {
            mf::Pattern p;
            p.pattern = e.name; p.role = "dense"; p.src_dtype = ggml_type_name(e.disk_type);
            p.format = "verbatim"; p.rows = e.rows; p.cols = e.cols; p.count = 1; p.bytes_each = e.bytes;
            man.patterns.push_back(p);
        }
        CHECK_W(man.save(path, &why));
    }
    ~Fixture() { std::filesystem::remove_all(path); }
};

struct Bound {
    std::shared_ptr<ve::MockBackend> be;
    std::unique_ptr<ve::VmEngine> engine;
};

Bound bind(const Fixture& f, bool shard) {
    const auto s = spec(kDim, kCols, shard);
    auto plan = vp::lower_ds41(s, vp::Ds41Recipe::DTrunkW4, 3);
    plan.launches.erase(std::remove_if(plan.launches.begin(), plan.launches.end(), [](const auto& l) {
        return l.tag != vmds41::kTagEngram && l.tag != vmds41::kTagEngramGather &&
               !(l.tag == vmds41::kTagTrunkGemv && l.roles.front() == "engram_kv.weight");
    }), plan.launches.end());
    // Test fixture supplies x/hc directly, not the external Engram I/O table. Keep the
    // exact dispatch tags and operand graph downstream of the host input.
    plan.host_writes = {"$x", "$hc"};
    for (auto& l : plan.launches) {
        if (l.tag == vmds41::kTagTrunkGemv) l.io.front().replace(l.io.front().find('<') + 1, std::string::npos, "$x");
        if (l.tag == vmds41::kTagEngram) l.kernel = vp::Kernel::Ds41Aux;
    }
    plan.missing.clear();
    plan.trunk_ultra = shard;  // test Ultra single against the replicated design B
    ops::ModelDesc model;
    model.arch = f.desc.arch; model.d_model = kDim; model.vocab = f.desc.dims.vocab;
    model.mixer.assign(kLayers, ops::MixerKind::Mla);
    model.ffn.assign(kLayers, ops::FfnKind::Dense);
    universal::FormatDecision formats;
    formats.dense = quant::NativeFormat::VJ_Q8_DP4A;
    formats.expert = quant::NativeFormat::VJ_Q3_DOT8;
    auto ex = universal::make_pack_executor(f.path, f.desc, model, f.tensors, formats, 128ull << 20);
    CHECK(ex);
    ve::Options o;
    o.tp = 3; o.dp = 1; o.ctx = 128; o.upload_weights = true; o.hot_chunks = 0;
    o.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    o.detokenize = [](int32_t) { return std::string(); };
    o.plan_override = std::make_shared<const vp::TokenPlan>(std::move(plan));
    Bound b;
    b.be = std::make_shared<ve::MockBackend>(3, 64ull << 20, [](const auto&) { return 0; });
    std::string why;
    b.engine = ve::VmEngine::create(*ex, b.be, o, &why);
    CHECK_W(b.engine);
    return b;
}

const auto& state(const Bound& b, uint32_t rank) { return b.engine->replicas().front()->st[rank]; }

size_t launch(const Bound& b, uint32_t rank, int layer, const std::string& sym) {
    const auto& st = state(b, rank);
    for (size_t i = 0; i < st.standalone.size(); ++i)
        if (st.standalone[i].layer == layer && st.standalone[i].symbol == sym) return i;
    CHECK(false);
    return 0;
}

template <typename T> T args(const std::vector<uint8_t>& bytes) {
    CHECK(bytes.size() == sizeof(T));
    T a;
    std::memcpy(&a, bytes.data(), sizeof a);
    return a;
}

std::vector<float> gemv(const Bound& b, uint32_t rank, size_t li, const std::vector<float>& x, uint32_t r0, uint32_t r1,
                        uint32_t fmt) {
    const auto& st = state(b, rank);
    const auto& d = st.standalone[li];
    auto a = args<tb::TrunkGemvBArgs>((*st.standalone_args)[li]);
    const auto wi = std::find_if(st.weights.begin(), st.weights.end(), [&](const auto& w) {
        return w.name == prefix(d.layer) + "engram_kv.weight";
    });
    CHECK(wi != st.weights.end() && wi->row0 == r0 && wi->rows == r1 - r0);
    CHECK(a.w == wi->va && a.ws == wi->scale_va && a.rows == wi->rows && a.cols == kCols && a.format == fmt);
    CHECK(a.flags == tb::kFlagFuseQ && d.grid_x % d.wg_x == 0);
    const size_t p0 = a.rows * (fmt == tb::kW4A8 ? kCols / 2 : kCols);
    const size_t p1 = a.rows * kCols / 16;
    CHECK(a.ws - a.w == p0 && wi->image_bytes == p0 + p1);
    std::vector<uint8_t> image(p0 + p1);
    std::string why;
    CHECK_W(b.be->download(rank, image.data(), a.w, image.size(), &why));
    std::vector<float> y(a.rows);
    a.w = reinterpret_cast<uint64_t>(image.data()); a.ws = a.w + p0;
    a.x = reinterpret_cast<uint64_t>(x.data()); a.y = reinterpret_cast<uint64_t>(y.data());
    tb::vj_ds41_trunk_gemv_b_cpu(a, d.grid_x / d.wg_x, d.wg_x / 32u);
    return y;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<float> gate(const std::vector<float>& ekv) {
    std::vector<float> h(4 * kDim);
    for (uint32_t c = 0; c < 4; ++c) {
        float sx = 0, sk = 0, sd = 0;
        for (uint32_t i = 0; i < kDim; ++i) {
            const uint32_t j = c * kDim + i;
            const float x = h[j] = float(int((13u * j) % 37u) - 18) / 17.f;
            const float k = ekv[j];
            sx = std::fma(x, x, sx); sk = std::fma(k, k, sk); sd = std::fma(x, k, sd);
        }
        const float g = vj_ds41::engram_gate(vj_ds41::engram_dot(sd, sx, sk, kDim, 1e-20f));
        for (uint32_t i = 0; i < kDim; ++i)
            h[c * kDim + i] = vj_ds41::engram_delta(h[c * kDim + i], g, ekv[4 * kDim + i]);
    }
    return h;
}

void verify(const Bound& base, const Bound& sh, int layer) {
    std::vector<float> x(kCols);
    for (uint32_t i = 0; i < kCols; ++i) x[i] = float(int((i * 53u) % 137u) - 64) / 57.0f;
    const uint32_t fmt = layer == 1 ? tb::kW4A8 : tb::kQ8;
    const auto expected = gemv(base, 0, launch(base, 0, layer, "vj_ds41_trunk_gemv_b"), x, 0, kRows, fmt);
    const auto expected_hc = gate(expected);
    std::array<std::vector<float>, 3> local;
    for (uint32_t r = 0; r < 3; ++r) {
        const auto& st = state(sh, r);
        CHECK(st.standalone.size() == 6 && st.launches.size() == state(sh, 0).launches.size());
        const size_t t = launch(sh, r, layer, "vj_ds41_trunk_gemv_b_ultra");
        const size_t g = launch(sh, r, layer, "vj_ds41_engram_gather");
        const size_t e = launch(sh, r, layer, "vj_ds41_engram");
        CHECK(t + 1 == g && g + 1 == e);
        local[r] = gemv(sh, r, t, x, eg::cut(kRows, r), eg::cut(kRows, r + 1), fmt);
        const auto& da = (*st.standalone_args)[g];
        const auto a = args<eg::Args>(da);
        const auto& d = st.standalone[g];
        CHECK(a.ar.n == 3 && a.ar.me == r && a.ar.epoch == 1 && a.ar.rows == eg::stride(kRows));
        CHECK(a.full_rows == kRows && a.ar.reserved[0] == 0 && a.status == st.io + offsetof(ve::IoBlock, status));
        const uint32_t epoch_off = offsetof(eg::Args, ar) + offsetof(vmar::ArTileDesc, epoch);
        CHECK(d.bar0_epoch_off == epoch_off && d.bar0_ar_tiles == 2 && d.bar0_va == a.ar.out);
        CHECK(d.grid_x == 512 && d.wg_x == 256 && d.grid_x % d.wg_x == 0);
        const auto& tl = st.launches[d.launch];
        CHECK(tl.direct_kernarg == da.data() && tl.grid_x == d.grid_x && tl.system_collective && tl.bar0_collective);
        std::array<uint8_t, sizeof(eg::Args) + sizeof(uint32_t)> device{};
        std::string why;
        CHECK_W(sh.be->download(r, device.data(), d.kernarg_va, device.size(), &why));
        CHECK(std::memcmp(device.data(), da.data(), da.size()) == 0);
        uint32_t hidden_grid = 0;
        std::memcpy(&hidden_grid, device.data() + da.size(), sizeof hidden_grid);
        CHECK(hidden_grid == d.grid_x / d.wg_x);
        bool mirror = false;
        for (size_t i = 0; i < st.ar_epoch_mirror_host.size(); ++i) {
            if (st.ar_epoch_mirror_host[i].first != g) continue;
            CHECK(st.ar_epoch_mirror_host[i].second == epoch_off && st.ar_epoch_mirror[i] == d.kernarg_va + epoch_off);
            mirror = true;
        }
        CHECK(mirror && !st.straight_all_ar);
        CHECK(a.ar.partial == args<tb::TrunkGemvBArgs>((*st.standalone_args)[t]).y);
        uint64_t gate_ekv = 0;
        std::memcpy(&gate_ekv, (*st.standalone_args)[e].data() + 8, 8);
        CHECK(a.ar.out == gate_ekv && a.ar.partial != a.ar.out);
        for (uint32_t c = 0; c < 3; ++c) {
            const auto& peer = state(sh, c);
            CHECK(a.ar.peer_rx[c] == peer.rx + peer.rx_bytes && a.ar.peer_flag[c] == peer.flag);
        }
        CHECK(st.standalone[t].grid_x == state(sh, 0).standalone[t].grid_x);
        CHECK(st.standalone[t].wg_x == 128);
    }
    // CPU model of the exact mailbox slots and padded tile payloads. Both banks
    // are used with different data across the two epochs; each destination must
    // reconstruct all the FP32 bits (not an FP16 or summed approximation).
    for (uint32_t epoch : {1u, 2u}) {
        for (uint32_t rank = 0; rank < 3; ++rank) {
            std::vector<float> rx(eg::rx_bytes(kRows) / sizeof(float), -999.0f);
            std::vector<float> y(kRows, -999.0f);
            for (uint32_t src = 0; src < 3; ++src) {
                if (src == rank) continue;
                const auto off = eg::rx_offset(kRows, epoch, src) / sizeof(float);
                std::copy(local[src].begin(), local[src].end(), rx.begin() + off);
            }
            for (uint32_t src = 0; src < 3; ++src) {
                const auto off = eg::rx_offset(kRows, epoch, src) / sizeof(float);
                const auto* p = src == rank ? local[src].data() : rx.data() + off;
                std::copy_n(p, local[src].size(), y.begin() + eg::cut(kRows, src));
            }
            if (epoch == 2) { // deliberate single-rank corruption: both exact oracles must detect it
                CHECK(!same(expected, y) && !same(expected_hc, gate(y)));
            } else {
                CHECK(same(expected, y));
                const auto h = gate(y);
                CHECK(same(expected_hc, h));
                CHECK(std::max_element(h.begin(), h.end()) - h.begin() ==
                      std::max_element(expected_hc.begin(), expected_hc.end()) - expected_hc.begin());
            }
        }
        local[2].back() += 1.0f;
    }
}

void check_gather_guards() {
    vmds41::EngramGatherIn in;
    in.local = 0x1000; in.out = 0x3000; in.status = 0x5000;
    in.local_bytes = 4ull * eg::stride(kRows); in.out_bytes = 4ull * kRows;
    in.full_rows = kRows; in.tp = 3; in.rank = 1; in.epoch = 7;
    in.rx_bytes = eg::rx_bytes(kRows);
    for (uint32_t r = 0; r < 3; ++r) { in.peer_rx[r] = 0x6000 + 0x10000 * r; in.peer_flag[r] = 0x8000 + 0x10000 * r; }
    vmling::Dispatch d;
    std::string why;
    CHECK_W(vmds41::pack_engram_gather(in, &d, nullptr, &why));
    --in.rx_bytes;
    CHECK(!vmds41::pack_engram_gather(in, &d, nullptr, &why));
    ++in.rx_bytes;
    const auto out = in.out;
    in.out = in.local + 4;
    CHECK(!vmds41::pack_engram_gather(in, &d, nullptr, &why));
    in.out = out;
    in.full_rows = 3u * 65u * 256u;
    CHECK(!vmds41::pack_engram_gather(in, &d, nullptr, &why));
}

void ultra_dual() {
    std::string why;
    vmds41::TrunkGemvDualIn in;
    in.rows_a = 1280; in.rows_b = 512; in.cols = 5120;
    in.w_a = in.ws_a = in.w_b = in.ws_b = in.x = in.xs = in.y_a = in.y_b = 4096;
    in.x_bytes = 5120; in.xs_bytes = 640; in.y_a_bytes = 5120; in.y_b_bytes = 2048;
    vmling::Dispatch b, u;
    for (auto fmt : {vmds41::kTrunkQ8, vmds41::kTrunkW4A8}) {
        in.fmt = fmt;
        in.ultra = false; CHECK_W(vmds41::pack_trunk_gemv_dual(in, &b, &why));
        in.ultra = true; CHECK_W(vmds41::pack_trunk_gemv_dual(in, &u, &why));
        CHECK(b.symbol == "vj_ds41_trunk_gemv_dual" && u.symbol == "vj_ds41_trunk_gemv_dual_ultra");
        CHECK(b.wg_x == 256 && u.wg_x == 128 && b.grid_x / b.wg_x == 224 && u.grid_x / u.wg_x == 448);
        const auto ub = args<tb::TrunkGemvDualArgs>(u.args);
        CHECK(ub.grid_a == 320 && ub.grid_b == 128);
        auto original = args<tb::TrunkGemvDualArgs>(b.args);
        original.grid_a *= 2; original.grid_b *= 2;
        CHECK(std::memcmp(&original, &ub, sizeof(ub)) == 0); // all ABI fields except geometry are untouched
    }
    in.rows_a = 163; in.rows_b = 47; in.cols = 1536; // partial row tiles and more than one K chunk
    std::vector<int8_t> x(in.cols);
    std::vector<float> xs(in.cols / 32u);
    for (size_t j = 0; j < x.size(); ++j) x[j] = int8_t(int((j * 17u) % 255u) - 127);
    for (size_t j = 0; j < xs.size(); ++j) xs[j] = float(j + 1u) / 3072.0f;
    in.x = reinterpret_cast<uint64_t>(x.data()); in.xs = reinterpret_cast<uint64_t>(xs.data());
    in.x_bytes = x.size(); in.xs_bytes = xs.size() * sizeof(float);
    in.y_a_bytes = in.rows_a * sizeof(float); in.y_b_bytes = in.rows_b * sizeof(float);
    const auto weight_codes = [](size_t count, uint32_t seed) {
        std::vector<uint8_t> p(count);
        for (auto& v : p) { seed = 1664525u * seed + 1013904223u; v = uint8_t(seed >> 24); }
        return p;
    };
    for (auto fmt : {vmds41::kTrunkQ8, vmds41::kTrunkW4A8}) {
        in.fmt = fmt;
        const uint32_t row_bytes = fmt == vmds41::kTrunkW4A8 ? in.cols / 2u : in.cols;
        const auto wa = weight_codes(in.rows_a * row_bytes, 17), wb = weight_codes(in.rows_b * row_bytes, 191);
        const std::vector<uint16_t> sa(in.rows_a * in.cols / 32u, 0x3733u), sb(in.rows_b * in.cols / 32u, 0x3013u);
        in.w_a = reinterpret_cast<uint64_t>(wa.data()); in.ws_a = reinterpret_cast<uint64_t>(sa.data());
        in.w_b = reinterpret_cast<uint64_t>(wb.data()); in.ws_b = reinterpret_cast<uint64_t>(sb.data());
        std::vector<float> ba(in.rows_a, 13.f), bb(in.rows_b, 13.f), ua(in.rows_a, -13.f), ub(in.rows_b, -13.f);
        in.y_a = reinterpret_cast<uint64_t>(ba.data()); in.y_b = reinterpret_cast<uint64_t>(bb.data());
        in.ultra = false; CHECK_W(vmds41::pack_trunk_gemv_dual(in, &b, &why));
        in.y_a = reinterpret_cast<uint64_t>(ua.data()); in.y_b = reinterpret_cast<uint64_t>(ub.data());
        in.ultra = true; CHECK_W(vmds41::pack_trunk_gemv_dual(in, &u, &why));
        tb::vj_ds41_trunk_gemv_dual_cpu(args<tb::TrunkGemvDualArgs>(b.args), b.wg_x / 32u);
        tb::vj_ds41_trunk_gemv_dual_cpu(args<tb::TrunkGemvDualArgs>(u.args), u.wg_x / 32u);
        CHECK(same(ba, ua) && same(bb, ub));
    }
}
} // namespace

int main() try {
    check_live_geometry();
    check_gather_guards();
    const Fixture f;
    const auto base = bind(f, false), sh = bind(f, true);
    for (int l : kEngramLayers) verify(base, sh, l);
    ultra_dual();
    std::puts("TP3 Engram: W4A8/Q8 uploaded slices, bound packets, FP32 gather and gate parity; narrow trunk geometry");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
