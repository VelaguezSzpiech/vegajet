// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_dispatch_hot.hpp"
#include "core/universal_executor.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "core/ds41_verify_pass.hpp"
#include "core/ds41_dump_hidden.hpp"
#include "core/dfly2_drafter.hpp"
#include <unistd.h>
#include "core/ds41_ep3_moe.hpp"
#include "core/vm_split_policy.hpp"
#include "core/vj_preflight_guards.hpp"
#include "models/ds41_names.hpp"
#include "ops/kernels/vj_ds41_fitq_ep3.hip"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
// The device source declares a standalone ABI twin.
#define vjds41spec test_device_spec
#include "ops/kernels/vj_ds41_k7_moe.hip"
#undef vjds41spec
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace vegajet;
namespace ve = vegajet::vmengine;
namespace ep = vegajet::ds41::ep3;
namespace mf = vegajet::vjpack::manifest;
using S = ep::Scratch;
using U = uint32_t;
using V = uint64_t;
static unsigned checks;
static std::string why;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        ++checks;                                                                                                      \
        if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + ": " #x " " + why);                              \
    } while (0)
template <class T> T get(const std::vector<uint8_t>& v) {
    T a{};
    CHECK(sizeof a == v.size());
    std::memcpy(&a, v.data(), sizeof a);
    return a;
}
template <class T> std::vector<uint8_t> bytes(const T& a) {
    const auto* p = reinterpret_cast<const uint8_t*>(&a);
    return {p, p + sizeof a};
}
static void setup_banks(const char* path, ve::WeightStreamer& ws);
void banks() {
    namespace fs = std::filesystem;
    char path[] = "ep3-test-XXXXXX";
    CHECK(mkdtemp(path));
    struct Cleanup {
        const char* dir;
        ~Cleanup() { fs::remove_all(dir); }
    } cleanup{path};
    mf::Manifest man;
    mf::Index idx;
    man.arch = "deepseek_v4";
    man.n_layer = 1;
    man.n_embd = 5120;
    man.data_shards = {"sparse.vjdata"};
    mf::FormatTotal fmt{};
    fmt.format = mf::fitq_name(mf::VJ_FMT_FITQ_T3);
    fmt.group = mf::kFitqSigned128;
    std::ofstream out(std::string(path) + "/sparse.vjdata", std::ios::binary);
    for (U id = 0; id < 7; ++id)
        for (std::string role : {"gate", "up", "down"}) {
            bool d = role == "down";
            mf::IndexEntry e{};
            e.name = vegajet::ds41::hf_name_of("layers.0.", "ffn_" + role + "_exps.weight", id);
            e.rows = d ? 5120 : 2304;
            e.cols = d ? 2304 : 5120;
            e.offset = idx.data_bytes;
            e.group = fmt.group;
            e.converted = true;
            e.format = mf::VJ_FMT_FITQ_T3;
            std::memcpy(&e.disk_type, &mf::kFitqT3Unit, 4);
            e.bytes = mf::fitq_t3_bytes(e.rows, e.cols);
            idx.entries.push_back(e);
            idx.data_bytes += e.bytes;
            fmt.bytes += e.bytes;
            ++fmt.tensors;
            out.seekp(e.offset);
            out.put(char(id + 1 + (role=="up" ? 16 : d ? 32 : 0)));
            out.seekp(idx.data_bytes - 2 * e.rows);
            std::vector<uint16_t> scales(e.rows, 0x3c00); // FP16 1.0, including in the host wire model
            out.write(reinterpret_cast<const char*>(scales.data()), 2 * scales.size());
        }
    // Zero BF16 shared projections and router complete the scalar K7 binding.
    for (std::string role : {"gate_shexp", "up_shexp", "down_shexp", "gate_inp"}) {
        mf::IndexEntry e{};
        e.name = "blk.0.ffn_" + role + ".weight";
        e.rows = role == "gate_inp" ? 7 : role == "down_shexp" ? 5120 : 2304;
        e.cols = role == "down_shexp" ? 2304 : 5120;
        e.disk_type = U(quant::DiskQuantType::BF16);
        e.offset = idx.data_bytes;
        e.bytes = 2 * e.rows * e.cols;
        idx.data_bytes += e.bytes;
        idx.entries.push_back(e);
    }
    out.seekp(idx.data_bytes - 1);
    out.put(0);
    out.close();
    man.data_bytes = idx.data_bytes;
    man.formats.push_back(fmt);
    man.patterns.push_back(
        {"layers.0.ffn.experts.0.w1.weight", "expert", "BF16", "BF16", 0, 2304, 5120, 1, 2304 * 5120 * 2});
    CHECK(man.save(path, &why));
    CHECK(idx.save(path, &why));
    ve::WeightStreamer ws;
    CHECK(ws.open(path, &why));
    setup_banks(path, ws);
    auto lm = ep::plan_layer(0, 7);
    for (std::string role : {"gate", "up", "down"}) {
        const auto name = "blk.0.ffn_" + role + "_exps.weight";
        bool d = role == "down";
        U rows = d ? 5120 : 2304, k = d ? 2304 : 5120;
        auto split = vmsplit::expert_axis(3, rows);
        CHECK(split.mode == vmsplit::Mode::Rows && split.pieces.empty() && split.k_family == vmsplit::KFamily::None);
        CHECK(ep::bank_shape(d, rows, k) && !ep::bank_shape(d, k, rows) && !ep::bank_shape(d, rows, 768));
        ve::TensorImage img;
        const auto stride = mf::fitq_t3_bytes(rows, k);
        for (U r = 0; r < 3; ++r) {
            U n = lm.count[r], first = lm.start[r];
            CHECK(split.ranges[r].begin == 0 && split.ranges[r].end == rows);
            CHECK(ws.fitq_bank_ep3(name, first, n, 7, &img, &why));
            CHECK(img.bytes.size() == n * stride + (d ? 1856 : 0));
            for (U j = 0; j < n; ++j)
                CHECK(img.bytes[j * stride] == first + j + 1 + (role=="up" ? 16 : d ? 32 : 0));
            if (d) {
                V offset = n * stride;
                for (U j = 0; j < 4; ++j) {
                    std::mt19937 rng(j % 2 ? mf::kFitqSeedOut : mf::kFitqSeedIn);
                    for (U i = 0; i < ((j == 0 || j == 3) ? 160u : 72u); ++i) {
                        U word;
                        std::memcpy(&word, img.bytes.data() + offset, 4);
                        offset += 4;
                        CHECK(word == rng());
                    }
                }
                CHECK(offset == img.bytes.size());
            }
            ve::WeightRec rec{};
            rec.experts = n;
            rec.expert_w_stride = rec.expert_s_stride = stride;
            ve::RankState::Ds41Ep3Layer meta{first, n, 7};
            CHECK(meta.matches(meta, rec, rec));
            auto other = meta;
            ++other.e0;
            CHECK(!meta.matches(other, rec, rec));
            auto src = rec;
            src.experts = 7;
            CHECK(!meta.matches(meta, src, rec));
            src = rec;
            ++src.expert_w_stride;
            CHECK(!meta.matches(meta, src, rec));
        }
        CHECK(!ws.fitq_bank_ep3(name, UINT64_MAX, 2, 7, &img, &why));
        CHECK(!ws.fitq_bank_ep3(name, 1, UINT64_MAX, 7, &img, &why));
        CHECK(!ws.fitq_bank_ep3(name, 6, 2, 7, &img, &why));
        CHECK(!ws.fitq_bank_ep3(name, 0, 1, 8, &img, &why));
        why.clear();
    }
}
void ownership() {
    auto lm = ep::plan_layer(0, 224);
    const U ids[] = {0, 75, 150, 151, 152, 153, 75, UINT32_MAX, 224};
    for (U j = 0; j < 9; ++j) {
        U owners = 0;
        for (U r = 0; r < 3; ++r) {
            U id = fitq_ep3::local_id(ids[j], lm.start[r], lm.count[r], 224);
            if (id != lm.count[r]) {
                ++owners;
                CHECK(id + lm.start[r] == ids[j]);
                CHECK(lm.owner_rank(ids[j]) == r);
            }
        }
        CHECK(owners == U(j < 7));
    }
    const U dup[] = {0, 75, 150, 75, UINT32_MAX, 153};
    float sum = 0;
    for (U r = 0; r < 3; ++r) {
        float y[6]{};
        for (U j = 0; j < 6; ++j)
            if (fitq_ep3::local_id(dup[j], lm.start[r], lm.count[r], 224) < lm.count[r])
                y[j] = float((j + 1) * (dup[j] + 1));
        sum += ds41k7::k7_combine7(y[0], y[1], y[2], y[3], y[4], y[5], float(r + 1));
    }
    CHECK(sum == 1 + 2 * 76 + 3 * 151 + 4 * 76 + 6 * 154 + 6);
}
namespace vegajet::vmengine {
struct Ds41VerifyPacketsTest {
    // Exercise the real setup loop, including per-rank threaded chunk uploads.
    struct Recorder final : MockBackend {
        Recorder() : MockBackend(3, 8ull << 30, [](const auto&) { return 0; }) {}
        bool refuse = false;
        U requests[3]{};
        struct Upload { V va; std::vector<uint8_t> data; };
        std::vector<Upload> writes[3];
        bool peer_buffers(U rank, V bytes, V, V* rx, V* flag) override {
            ++requests[rank];
            if (refuse && rank == 2) return false;
            *rx = (rank + 1ull) << 34;
            *flag = *rx + bytes;
            return true;
        }
        bool upload(U rank, V va, const void* src, size_t n, std::string*) override {
            const auto* p = static_cast<const uint8_t*>(src);
            writes[rank].push_back({va, {p, p+n}});
            return true;
        }
    };
    // A signed down/head probe on the actual staged images. In the first T3
    // ring only byte zero is nonzero (33+id). For q[8]=-q[0]=127 the common
    // code bias cancels. Row zero's third word has low byte 16*(id+1)
    // before centering; all other rows cancel. H128 therefore broadcasts
    // that one value with the output signs. No decoder in the reference.
    static void signed_tokens(const Recorder& be, const Replica& rep, bool ep3) {
        constexpr U M=12;
        U scalar[3][M]{}, grouped[3][M]{};
        const U signs=std::mt19937(mf::kFitqSeedOut)();
        U other=1;
        while (other<32 && !(((signs>>other)^signs)&1)) ++other;
        CHECK(other<32);
        for (U rank=0; rank<3; ++rank) {
            const auto& args=*rep.st[rank].standalone_args;
            const auto p=ep3 ? get<fitq_ep3::Project>(args[5]) :
                fitq_ep3::Project{get<fitq_hdr::RoutedArgs>(args[5]),0,7};
            const auto& g=p.local.gemv;
            auto read=[&](V va, void* dst, size_t n) {
                for (const auto& w : be.writes[rank]) {
                    if (va<w.va || va+n>w.va+w.data.size()) continue;
                    std::memcpy(dst,w.data.data()+(va-w.va),n);
                    return;
                }
                throw std::runtime_error("unwritten signed probe VA");
            };
            U word;
            read(get<fitq_hdr::InverseArgs>(args[6]).signs_out,&word,sizeof word);
            CHECK(word==signs);
            for (U m=0; m<M; ++m) {
                float lanes[2][6]{};
                const int q=m%2 ? -127 : 127;
                for (U j=0; j<6; ++j) {
                    U id=(m+j)%7, local=fitq_ep3::local_id(id,p.first,p.local.experts,p.total);
                    if (local==p.local.experts || (!ep3 && rank)) continue; // TP: only K slice zero is active
                    const V offset=local*p.local.stride;
                    U ring[24]; uint16_t scale;
                    read(g.codes+offset,ring,sizeof ring);
                    read(g.s_row+offset,&scale,sizeof scale);
                    CHECK(scale==0x3c00 && g.unit==mf::kFitqT3Unit);
                    const fitq_hdr::Row rows[]={fitq_hdr::decode_m1<12>(ring[23],ring[0],ring[1],0),
                                                fitq_hdr::ring_decode_t3(ring,0)};
                    for (U mode=0; mode<2; ++mode) {
                        int dot=fitq_hdr::block(rows[mode],U(-q)&255,0,U(q)&255,0);
                        CHECK(dot==q*16*int(id+1));
                        lanes[mode][j]=fitq_hdr::epilogue(dot,{1.f,0},g.unit,vmar::ar_f16_to_f32(scale));
                    }
                }
                for (U mode=0; mode<2; ++mode) {
                    auto a=lanes[mode];
                    float y=ds41k7::k7_combine7(a[0],a[1],a[2],a[3],a[4],a[5],0.f)/std::sqrt(128.f);
                    auto logit=[&](U i) { return fitq_hdr::sign(y,reinterpret_cast<V>(&word),i); };
                    (mode ? grouped : scalar)[rank][m]=vmar::ar_pack_pair(logit(0),logit(other));
                }
            }
        }
        float out[2*M]{};
        vmar::ArTileDesc ar{};
        ar.n=3; ar.rows=ar.tile_rows=2*M; ar.epoch=2;
        ar.reserved[0]=vmar::kArFlagFp16Wire;
        ar.rx=reinterpret_cast<V>(grouped); ar.out=reinterpret_cast<V>(out);
        vmar::ar_reduce_tile(ar,0,0,1);
        for (U m=0; m<M; ++m) {
            auto score=[&](U i) { return ds41k7::k7_wire_reduce3(scalar[0][m],scalar[1][m],scalar[2][m],i); };
            const U expected=(signs^m)&1;
            CHECK(score(expected)>score(1-expected));
            CHECK(out[2*m+expected]>out[2*m+1-expected]);
            CHECK(out[2*m]==score(0) && out[2*m+1]==score(1));
        }
        std::swap(grouped[0][0],grouped[0][1]);
        vmar::ar_reduce_tile(ar,0,0,1);
        CHECK(out[0]!=ds41k7::k7_wire_reduce3(scalar[0][0],scalar[1][0],scalar[2][0],0));
    }
    using Bindings = std::vector<std::vector<std::vector<uint8_t>>>;
    static Bindings setup(const universal::Executor& ex, WeightStreamer& ws, bool ep3, bool refuse=false) {
        auto be = std::make_shared<Recorder>();
        be->refuse = refuse;
        VmEngine engine;
        engine.be_ = be;
        engine.opt_.tp = 3;
        engine.opt_.ctx = 128;
        engine.opt_.upload_weights = true;
        engine.plan_.n_layers = 1;
        // Host values stand in for FFN norm and router outputs. No dispatch.
        for (U j=0; j<9; ++j) {
            auto& l = engine.plan_.launches.emplace_back();
            l.layer = 0;
            l.kernel = vmplan::Kernel::Ds41K7;
            l.tag = j<7 ? vmds41::kTagFitq : j==7 ? vmds41::kTagK7Gu : vmds41::kTagK7Down;
            l.attrs = {{"fitq_format",mf::VJ_FMT_FITQ_T3},{"fitq_signed",1},{"fitq_fwht",mf::kFitqFwhtH128},
                       {"n_experts",7},{"top_k",6},{"swiglu_limit",10},{"dim",5120}};
            l.ops = {j==8 ? vm::ArTile : vm::ActMulQ8};
            l.roles = {""};
            if (j<7) {
                l.attrs["fitq_stage"] = j;
                const char* deps[] = {"", ",fq0", ",fq0", ",fq1,fq2", ",fq3", ",fq4", ",fq5"};
                l.io = {"fq" + std::to_string(j) + "<$x,$res" + deps[j]};
            } else if (j==7) {
                l.attrs["fuse_q"] = 1;
                l.io = {"keq,kes,kesum<$x,$res"};
            } else l.io = {"!fo<$x,keq,kes,kesum,$res,$x,fq6"};
        }
        Replica rep;
        rep.ranks = {0,1,2};
        const bool ok = engine.setup_replica(ex, rep, &why);
        if (refuse) {
            CHECK(!ok && why.find("coherent UC peer flags required on rank 2") != std::string::npos);
            CHECK(be->requests[0]==1 && be->requests[1]==1 && be->requests[2]==2);
            for (const auto& writes : be->writes) CHECK(writes.empty());
            why.clear();
            return {};
        }
        CHECK(ok);
        Bindings bindings;
        const auto lm = ep::plan_layer(0,7);
        for (U rank=0; rank<3; ++rank) {
            const auto& s = rep.st[rank];
            CHECK(s.rx_uc && be->requests[rank]==1);
            CHECK(s.standalone_args && s.standalone_args->size()==9);
            const auto& args = *s.standalone_args;
            bindings.push_back(args);
            U banks = 0;
            for (const auto& rec : s.weights) {
                if (rec.name.find("_exps.weight")==std::string::npos) continue;
                ++banks;
                TensorImage img;
                const bool down=rec.name=="blk.0.ffn_down_exps.weight";
                const U stage=down ? 5 : rec.name=="blk.0.ffn_gate_exps.weight" ? 1 : 2;
                if (ep3) {
                    CHECK(ws.fitq_bank_ep3(rec.name,lm.start[rank],lm.count[rank],7,&img,&why));
                    const auto p=get<fitq_ep3::Project>(args[stage]);
                    CHECK(p.first==lm.start[rank] && p.total==7 && p.local.experts==lm.count[rank]);
                    CHECK(p.local.gemv.codes==rec.va && p.local.stride==rec.expert_w_stride);
                    if (down) CHECK(get<fitq_act::Args>(args[0]).signs_in==rec.va+img.bytes.size()-ep::kSignBytes);
                } else {
                    const V begin=rank*768, end=begin+768;
                    CHECK(ws.fitq_bank(rec.name,7,down ? 0 : begin,down ? 5120 : end,
                                       down ? begin : 0,down ? end : 5120,&img,&why));
                    CHECK(get<fitq_hdr::RoutedArgs>(args[stage]).gemv.codes==rec.va);
                }
                CHECK(rec.experts==(ep3 ? lm.count[rank] : 7u) && rec.image_bytes==img.bytes.size());
                CHECK(rec.va >= be->arena(rank).slab.va && rec.va+rec.bytes <= be->arena(rank).slab.va+be->arena(rank).slab.size);
                V offset=0;
                for (const auto& wr : be->writes[rank]) {
                    if (wr.va < rec.va || wr.va >= rec.va+rec.bytes) continue;
                    CHECK(wr.va==rec.va+offset && wr.data.size()<=img.bytes.size()-offset);
                    CHECK(!std::memcmp(wr.data.data(),img.bytes.data()+offset,wr.data.size()));
                    offset+=wr.data.size();
                }
                CHECK(offset==img.bytes.size());
            }
            CHECK(banks==3);
        }
        signed_tokens(*be,rep,ep3);
        return bindings;
    }
    struct Capture final : MockBackend {
        Capture() : MockBackend(3, 1ull << 20, [](const auto&) { return 0; }) {}
        unsigned requests = 0;
        bool decline = true;
        std::vector<BatchDispatch> submitted[3];
        bool computes() const override { return true; }
        bool peer_buffers(U rank, V bytes, V, V* rx, V* flag) override {
            ++requests;
            if (decline || bytes > 4096) return false;
            *rx = 0x100000ull + rank * 65536;
            *flag = *rx + bytes;
            return true;
        }
        bool upload(U, V, const void*, size_t, std::string*) override { return true; }
        bool timeout = false;
        U waited = 0, fail_wait = 3, downloads = 0;
        bool wait(U rank, std::string* err) override {
            waited |= 1u << rank;
            if (rank == fail_wait) {
                if (err) *err = "injected wait failure";
                return false;
            }
            return true;
        }
        bool download(U rank, void* dst, V va, size_t n, std::string*) override {
            ++downloads;
            std::memset(dst, 0, n);
            if (timeout && rank == 2 && va == 0x40000000 && n == sizeof(IoBlock)) {
                IoBlock io{};
                io.status = 2;
                std::memcpy(dst, &io, sizeof io);
            }
            return true;
        }
        bool submit_batch_dispatches_verify(U rank, const std::vector<BatchDispatch>& ds, std::string*) override {
            submitted[rank].insert(submitted[rank].end(), ds.begin(), ds.end());
            return true;
        }
    };
    static void run(vmplan::TokenPlan plan, std::vector<RankState>& ranks) {
        auto be = std::make_shared<Capture>();
        RankState imported;
        for (U rank = 0; rank < 3; ++rank) {
            auto& s = ranks[rank];
            const auto admit = [&](const RankState* src) {
                return ep::admit_window(*be, rank, imported, src, 8192, 4096, 1024);
            };
            be->decline = true;
            CHECK(!admit(nullptr) && be->requests == 4*rank+2);
            CHECK(!admit(&s));
            be->decline = false;
            CHECK(admit(nullptr) && imported.rx_uc && imported.rx_bytes == 4096);
            s.rx_uc = true;
            CHECK(admit(&s) && be->requests == 4*rank+4);
        }
        VmEngine engine;
        engine.be_ = be;
        // Expand the abbreviated builder fixture to seven routed launches + GU + down.
        plan.launches.insert(plan.launches.begin(), 5, plan.launches.front());
        for (auto& l : plan.launches) {
            l.kernel = vmplan::Kernel::Ds41Aux;
            l.ops = {vm::ArTile}; l.roles = {""};
        }
        plan.launches[7].tag = vmds41::kTagK7Gu;
        plan.launches[8].tag = vmds41::kTagK7Down;
        engine.plan_ = plan;
        char file[] = "ep3-verify-XXXXXX";
        engine.emb_fd_ = mkstemp(file);
        CHECK(engine.emb_fd_ >= 0);
        unlink(file);
        CHECK(ftruncate(engine.emb_fd_, 4) == 0);
        engine.emb_rows_ = engine.emb_cols_ = 1; engine.emb_rb_ = 4; engine.emb_type_ = 0;
        Replica r;
        r.ranks = {0,1,2}; r.st.swap(ranks);
        for (auto& s : r.st) {
            s.ds41_verify = s.hy4_verify = s.hy4_hybrid = s.batch_eligible = s.head_sharded = true;
            s.batch_toks_va = 0x20000;
            s.values_bytes = s.ds41_verify_layout.bytes_per_token = 0x200000;
            s.standalone.insert(s.standalone.begin(), 5, {});
            s.standalone_args->insert(s.standalone_args->begin(), 5, {});
            auto& layout = s.ds41_verify_layout.launches;
            layout.insert(layout.begin(), 5, {});
            for (U i = 0; i < 9; ++i) {
                s.standalone[i].launch = i;
                s.op_launch.push_back(i);
                s.prog_host.emplace_back().opcode = vm::ArTile;
            }
        }
        setenv("VJ_DS41_VERIFY_HOST_FAST", "1", 1);
        setenv("VJ_DS41_VERIFY_TEMPLATE_CACHE", "1", 1);
        U last[3]{};
        for (U pass = 0; pass < 5; ++pass) {
            be->timeout = pass == 3;
            if (pass == 4) be->fail_wait = 1;
            be->downloads = 0;
            be->waited = 0;
            if (pass == 2) CHECK(engine.reset_sequence(r, &why));
            for (auto& ds : be->submitted) ds.clear();
            int32_t tokens[2]{}, preds[2]{};
            Ds41VerifyPass info;
            const bool ok = engine.prefill_chunk(r, tokens, pass % 2 ? 2 : 0, 2, &why, preds, true, false, 0, &info);
            CHECK(ok == (pass < 3));
            CHECK(be->waited == 7);
            if (pass == 4) {
                CHECK(why.find("injected wait failure") != std::string::npos && !be->downloads);
                why.clear();
            } else if (!ok) {
                CHECK(why.find("rank 2 kernel status 2") != std::string::npos);
                why.clear();
            }
            CHECK(info.full_template_hit == (pass != 0));
            for (U t = 0; t < 3; ++t) {
                const auto& ds = be->submitted[t];
                CHECK(ds.size() == 12);
                const auto& d = ds.back();
                vjds41split::ArArgs ar{};
                std::memcpy(&ar, d.kernarg, sizeof ar);
                CHECK(d.bar0_collective && d.bar0_epoch == ar.epoch && ar.epoch > last[t]);
                last[t] = ar.epoch;
            }
        }
    }
};
}

static void setup_banks(const char* path, ve::WeightStreamer& ws) {
    setenv("VJ_DS41_FITQ_T3", "1", 1);
    blueprint::Description desc;
    desc.arch = "deepseek_v4";
    desc.blueprint = "vj-sub4-pack";
    auto& d = desc.dims;
    d.n_layers=1; d.d_model=5120; d.expert_ff=d.shared_ff=2304; d.n_experts=7; d.top_k=6;
    desc.mixer={blueprint::Mixer::Mla}; desc.ffn={blueprint::Ffn::Moe};
    ops::ModelDesc model;
    model.arch=desc.arch; model.d_model=d.d_model; model.moe.n_experts=7; model.moe.expert_ff=2304;
    model.mixer={ops::MixerKind::Mla}; model.ffn={ops::FfnKind::Moe};
    std::vector<universal::TensorSpec> tensors;
    for (std::string role : {"gate_exps","up_exps","down_exps","gate_shexp","up_shexp","down_shexp","gate_inp"}) {
        auto& t=tensors.emplace_back();
        t.name="blk.0.ffn_"+role+".weight";
        t.role=universal::classify_tensor(t.name);
        t.disk_type=U(quant::DiskQuantType::BF16);
        t.experts=role.find("_exps")!=std::string::npos ? 7 : 0;
        const bool down=role.find("down")==0;
        t.shape={down ? 2304u : 5120u, (down ? 5120u : role=="gate_inp" ? 7u : 2304u)*(t.experts ? 7u : 1u)};
    }
    universal::FormatDecision formats;
    formats.dense=quant::NativeFormat::VJ_Q4_DOT8;
    formats.expert=quant::NativeFormat::VJ_Q3_DOT8;
    auto ex=universal::make_pack_executor(path,desc,model,tensors,formats,1ull<<30);
    CHECK(ex);
    using Test=ve::Ds41VerifyPacketsTest;
    Test::setup(*ex,ws,true,true);
    Test::setup(*ex,ws,true);
    unsetenv("VJ_DS41_MOE_EP3");
    const auto baseline=Test::setup(*ex,ws,false);
    setenv("VJ_DS41_MOE_EP3","0",1);
    CHECK(Test::setup(*ex,ws,false)==baseline);
    setenv("VJ_DS41_MOE_EP3","1",1);
}

// Synthetic two-logit oracle with exactly representable slot contributions.
// Compare scalar and grouped wire reductions independently to unsharded top-1.
void wire_tokens() {
    const auto lm = ep::plan_layer(0,224);
    const U ids[6] = {0,75,150,75,151,223};
    U wire[3][12]{};
    float grouped[24]{};
    vmar::ArTileDesc d{};
    d.n=3; d.rows=d.tile_rows=24; d.epoch=2;
    d.reserved[0]=vmar::kArFlagFp16Wire;
    d.rx=reinterpret_cast<V>(wire); d.out=reinterpret_cast<V>(grouped);
    for (U m=0; m<12; ++m) {
        for (U r=0; r<3; ++r) {
            float slots[6]{};
            for (U j=0; j<6; ++j)
                if (fitq_ep3::local_id(ids[j],lm.start[r],lm.count[r],224)<lm.count[r])
                    slots[j]=float(j+1);
            const float score=ds41k7::k7_combine7(slots[0],slots[1],slots[2],slots[3],slots[4],slots[5],1.f);
            CHECK(vmar::ar_finite_half(score));
            wire[r][m]=vmar::ar_pack_pair(m%2 ? 0.f : score,m%2 ? score : 0.f);
        }
    }
    vmar::ar_reduce_tile(d,0,0,1);
    for (U m=0; m<12; ++m) {
        float scalar[2]{};
        for (U c=0; c<2; ++c) {
            const float expected=c==m%2 ? 24.f : 0.f;
            scalar[c]=ds41k7::k7_wire_reduce3(wire[0][m],wire[1][m],wire[2][m],c);
            CHECK(scalar[c]==expected && grouped[2*m+c]==expected);
        }
        CHECK(U(scalar[1]>scalar[0])==m%2 && U(grouped[2*m+1]>grouped[2*m])==m%2);
    }
    std::swap(wire[0][0],wire[0][1]);
    vmar::ar_reduce_tile(d,0,0,1);
    CHECK(grouped[0]!=24.f);
}

void wire_faults() {
    using namespace vmar;
    const float overflow = ds41k7::k7_combine7(10000,10000,10000,10000,10000,10000,10000);
    CHECK(overflow == 70000.f);
    // Model the producer-wave vote and the single LDS verdict read by all waves.
    for (float value : {1.f, overflow}) {
        U sticky=1, flag=4;
        bool reject=false;
        for (U pair=0; pair<44; ++pair)
            reject |= !ar_finite_pair(ar_pack_pair(1.f,pair==43 ? value : 0.f));
        U shared_ok=99, publications=0;
        // Serialize leader before readers to model the LDS barrier. Only
        // wave zero sees overflow; no other wave may publish or return true.
        for (U tid=0; tid<1024; ++tid) {
            const bool ok=bar0::publish_verdict(tid,shared_ok,&sticky,tid<64 && reject,[&] {
                ++publications;
                flag=5;
                return true;
            });
            CHECK(ok==(value!=overflow));
        }
        CHECK(sticky==(value==overflow ? 3u : 1u) && flag==(value==overflow ? 4u : 5u));
        CHECK(publications==(value==overflow ? 0u : 1u));
    }
    CHECK(ar_finite_pair(ar_pack_pair(-65504.f,65504.f)));
    for (float bad : {overflow, -overflow, 65520.f, INFINITY, NAN}) {
        CHECK(!ar_finite_pair(ar_pack_pair(1.f,bad)));
        CHECK(!ar_finite_pair(ar_pack_pair(bad,1.f)));
        // Grouped W4 owns single rows, not pairs. Inject into the final row of M=12.
        U rejected = 0;
        for (U i=0; i<12*5120; ++i)
            rejected += !ar_finite_half(i == 12*5120-1 ? bad : 0.f);
        CHECK(rejected == 1);
    }
    CHECK(!ar_finite_pair(0x7e000000) && !ar_finite_pair(0xfe01));
    U flags[3*kPeerFlagU32Stride]{}, status = 0;
    ArTileDesc d{};
    d.n=3; d.rows=5120; d.tile_rows=88; d.epoch=5; d.flag=reinterpret_cast<V>(flags);
    flags[0]=flags[kPeerFlagU32Stride]=5;
    flags[2*kPeerFlagU32Stride]=4;
    CHECK(!ar_wait_tile(d,0,&status) && status == 2);
    CHECK(ar_spin_abort(&status,63) && !ar_wait_tile(d,1,&status));
    flags[2*kPeerFlagU32Stride]=6;
    CHECK(ar_wait_tile(d,0,&status) && status == 2);
}

void packets() {
    constexpr V b = 0x10000000;
    vmplan::TokenPlan plan;
    plan.launches.resize(4);
    for (auto& l : plan.launches) {
        l.layer = 0;
        l.attrs["fitq_format"] = mf::VJ_FMT_FITQ_T3;
        l.attrs["fitq_signed"] = 1;
    }
    std::vector<ve::RankState> ranks(3);
    for (U r = 0; r < 3; ++r) {
        auto& s = ranks[r];
        s.rx = 0x30000000 + r * 0x1000000;
        s.rx_bytes = 0x200000;
        s.flag = s.rx + 0x300000;
        s.ds41_verify_boundary_rx = s.rx + 0x400000;
    }
    auto lm = ep::plan_layer(0, 224);
    for (U r = 0; r < 3; ++r) {
        auto& s = ranks[r];
        auto first = lm.start[r], n = lm.count[r];
        s.ds41_ep3_layers[0] = {first, n, 224};
        s.io = 0x40000000;
        s.ds41_ep3_scratch = b;
        s.batch_M = 12;
        s.batch_values = 0x50000000;
        s.ds41_verify_v3_scratch = 0x60000000;
        s.ds41_verify_v3_scratch_bytes = 12 * 5120 * 4;
        s.standalone.resize(4);
        s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>(4);
        s.ds41_verify_layout.launches.resize(4);
        for (U i = 0; i < 4; ++i)
            s.standalone[i].launch = i;
        const auto val = [&](V i, V size) {
            V va = i * 0x20000;
            for (auto& l : s.ds41_verify_layout.launches)
                l.push_back({va, size, va});
            return va;
        };
        vjds41spec::K7GuFusedArgs g{};
        vjds41spec::K7DownArgs d{};
        g.dim = 5120;
        d.inter = g.inter = 768;
        g.q3_stride = 2240;
        d.q3_stride = 336;
        g.w4_stride = 2880;
        d.w4_stride = 432;
        d.status = g.status = s.io + offsetof(ve::IoBlock, status);
        d.experts = g.experts = 224;
        g.swiglu_limit = 10;
        g.gate_img = 1ull << 32;
        g.up_img = 2ull << 32;
        g.sh_gate_img = 4ull << 32;
        g.sh_up_img = 5ull << 32;
        d.sh_down_img = 6ull << 32;
        d.down_img = b;
        g.expert_stride = mf::fitq_t3_bytes(2304, 5120);
        d.expert_stride = mf::fitq_t3_bytes(5120, 2304);
        g.x = val(1, 20480);
        d.idx = g.idx = val(2, 24);
        d.eaq = g.eaq = val(3, 5376);
        d.eas = g.eas = val(4, 672);
        d.easum = g.easum = val(5, 672);
        d.w = val(6, 24);
        d.ar.out = val(7, 20480);
        d.hc = val(8, 81920);
        d.post = val(9, 16);
        d.comb = val(10, 64);
        d.ar.me = r;
        d.ar.n = 3;
        d.ar.rx = s.rx;
        d.ar.flag = s.flag;
        for (U i = 0; i < 3; ++i) {
            d.ar.peer_rx[i] = ranks[i].rx;
            d.ar.peer_flag[i] = ranks[i].flag;
        }
        auto& args = *s.standalone_args;
        args[2] = bytes(g);
        args[3] = bytes(d);
        vmling::Dispatch desc;
        vmds41::FitqRoute route{g.gate_img, g.up_img, 3ull << 32, g.x, g.idx, b, n, 1};
        CHECK(vmds41::pack_fitq_ep3(5, route, first, 224, &desc, &why));
        args[0] = desc.args;
        s.standalone[0].symbol = desc.symbol;
        V ko = 1;
        for (auto sym : {"vj_ds41_fitq_act_bridge", "vj_ds41_fitq_ep3_project", "vj_ds41_fitq_inverse_hdr",
                         "vj_ds41_fitq_ep3_bridge", "vj_ds41_fitq_w4_pack", "vj_ds41_fitq_w4_gu", "vj_ds41_fitq_w4_act",
                         "vj_ds41_fitq_w4_combine", vmds41::verify_ar_symbol()})
            s.ds41_verify_k[sym] = ko++;
        for (U m = 1; m <= 12; ++m) {
            std::vector<vmling::VerifyStep> v;
            const auto prev = s.epoch;
            CHECK(ve::ds41hot::ds41_k7_batch_steps(plan, ranks, s, 2, 3, m, true, &v, &why, false, nullptr, true));
            CHECK(v.size() == 12);
            U order[] = {1, 2, 2, 3, 4, 2, 3, 5, 6, 7, 8, 9};
            for (U j = 0; j < 12; ++j)
                CHECK(v[j].kernel_object == order[j] && v[j].barrier && v[j].system_collective == (j == 11));
            const auto x = get<fitq_act::Args>(v[0].args), a = get<fitq_act::Args>(v[4].args);
            const auto gu = get<fitq_hdr::InverseArgs>(v[3].args), dn = get<fitq_hdr::InverseArgs>(v[6].args);
            V signs = route.down + n * d.expert_stride;
            CHECK(x.signs_in == signs && x.dim == 5120 && x.out == b + S::input && v[0].grid_y == m);
            CHECK(gu.signs_out == signs + 640 && gu.signs_up == gu.signs_out && gu.rows == 2304);
            CHECK(gu.y == b + S::gate && gu.up == b + S::up && gu.out == a.x && a.x == b + S::act);
            CHECK(a.signs_in == signs + 928 && a.dim == 2304 && a.out == b + S::frames && v[4].wg_x == 384);
            CHECK(dn.signs_out == signs + 1216 && dn.rows == 5120 && dn.y == b + S::dy && dn.out == b);
            for (U j : {1u, 2u, 5u}) {
                const auto p = get<fitq_ep3::Project>(v[j].args);
                auto h = p.local.gemv;
                CHECK(p.first == first && p.local.experts == n && p.total == 224 &&
                      p.local.ids == s.batch_values + 12 * g.idx);
                CHECK(ep::bank_shape(j == 5, h.rows, h.k) && v[j].grid_y == 6 * m && v[j].grid_x == h.rows * 16);
                CHECK(h.out == b + (j == 1 ? S::gate : j == 2 ? S::up : S::dy));
                CHECK(h.out + 6 * m * h.rows * 4 <= b + (j == 1 ? S::up : j == 2 ? S::act : S::gate));
                CHECK(h.act_buf == (j == 5 ? a.out : x.out) && h.act_buf % 16 == 8);
                for (U slot = 0; slot < 6 * m; ++slot) {
                    const U off = fitq_ep3::frame_offset(slot, j == 5);
                    CHECK(off == (j == 5 ? slot * 2320 : (slot / 6) * 5136));
                    CHECK(h.act_buf + off + 8 + h.k <= b + (j == 5 ? S::shared : S::frames - 8));
                }
            }
            auto sh = get<fitq_verify::W4Gu>(v[7].args);
            auto c = get<vjds41spec::K7DownArgs>(v[10].args);
            auto ar = get<vjds41split::ArArgs>(v[11].args);
            CHECK(sh.work == b + S::shared && sh.work + fitq_verify::w4_gu + 2 * 12 * 768 * 4 <= b + S::bytes &&
                  sh.x == x.x);
            CHECK(c.w == s.batch_values + 12 * d.w && c.idx == s.batch_values + 12 * d.idx && c.experts == 224 &&
                  c.pad == m);
            CHECK(c.inter == 768 && c.down_img == b && c.ar.out == ar.partial && c.sh_down_img == d.sh_down_img);
            CHECK(ar.write_out && ar.status && ar.status == c.status);
            CHECK(ar.M == m && ar.hc == s.batch_values + 12 * d.hc && ar.post == s.batch_values + 12 * d.post &&
                  ar.comb == s.batch_values + 12 * d.comb);
            CHECK(ar.epoch == prev + 1 && ar.epoch == v.back().bar0_epoch && ar.out == s.batch_values + 12 * d.ar.out);
            preflight_guards::Bar0DispatchCheck check{
                v.back().kernel_object, v.back().bar0_va, v.back().bar0_tiles, ar.epoch, 0, true, true};
            CHECK(preflight_guards::check_bar0_batch_safety(&check, 1, v.size(), prev).ok);
            CHECK(!preflight_guards::check_bar0_batch_safety(&check, 1, v.size(), ar.epoch).ok);
            using Cache = ve::Ds41VerifyTemplateCache;
            Cache::Run run;
            run.packets.resize(1);
            auto& bd = run.packets[0];
            bd.bar0_epoch = ar.epoch;
            bd.kernarg_bytes = sizeof ar;
            std::memcpy(bd.kernarg, &ar, sizeof ar);
            Cache::Patch patch{Cache::Patch::Bar0, 0, offsetof(vjds41split::ArArgs, epoch)};
            patch.mirror_epoch = true;
            run.patches.push_back(patch);
            std::vector<ve::BatchDispatch> replay;
            ve::ds41hot::ds41_replay_run(run, plan, s, m, 0, nullptr, replay);
            CHECK(replay[0].bar0_epoch == ar.epoch + 1);
            auto words = ve::ds41hot::ds41_compile_words(run.patches, replay);
            ve::ds41hot::ds41_replay_full(words, run.patches, replay, plan, s, m, 0, nullptr);
            CHECK(replay[0].bar0_epoch == ar.epoch + 2);
            std::memcpy(&ar, replay[0].kernarg, sizeof ar);
            CHECK(ar.epoch == s.epoch && ar.epoch == replay[0].bar0_epoch);
        }
        ++s.ds41_ep3_layers[0].e0;
        std::vector<vmling::VerifyStep> v;
        CHECK(!ve::ds41hot::ds41_k7_batch_steps(plan, ranks, s, 2, 3, 12, true, &v, &why, true, nullptr, true));
        --s.ds41_ep3_layers[0].e0;
        why.clear();
        route.scratch = UINT64_MAX - 15;
        CHECK(!vmds41::pack_fitq_ep3(5, route, first, 224, &desc, &why));
        why.clear();
    }
    ve::Ds41VerifyPacketsTest::run(plan, ranks);
}
int main() {
    wire_tokens();
    wire_faults();
    unsetenv("VJ_DS41_MOE_EP3");
    CHECK(!vmds41::moe_ep3_on());
    vmling::Dispatch base[7], zero[7];
    for (U i = 0; i < 2; ++i) {
        if (i) setenv("VJ_DS41_MOE_EP3", "0", 1);
        CHECK(!vmds41::moe_ep3_on());
        for (U j = 0; j < 7; ++j) {
            auto& out = i ? zero[j] : base[j];
            CHECK(vmds41::pack_fitq_route(j, {16, 32, 48, 64, 80, 96, 224, 1}, &out, &why));
            CHECK(base[j].args == out.args && base[j].symbol == out.symbol && base[j].grid_x == out.grid_x &&
                  base[j].grid_y == out.grid_y);
        }
        CHECK(get<fitq_hdr::RoutedArgs>(base[5].args).gemv.k == 768);
    }
    setenv("VJ_DS41_MOE_EP3", "1", 1);
    CHECK(vmds41::moe_ep3_on());
    banks();
    ownership();
    packets();
    std::cout << "PASS checks=" << checks << " banks=3 ranks=3 M=1..12 scratch=" << S::bytes << "\n";
}
