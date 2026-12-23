// SPDX-License-Identifier: AGPL-3.0-only
// Included by the rank ledger to reuse its Recipe D fixture and admission knobs.
// Keep the first tile of large uploads, not 90 GiB of mock VRAM.
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
struct SparseUpload final : Backend {
    using Backend::Backend;
    std::vector<ve::BatchDispatch> routes[3];
    bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) override {
        if (bytes == 96) return MockBackend::download(rank,dst,va,bytes,why);
        std::memset(dst,0,bytes); // no physical head results on a host queue
        return true;
    }
    bool submit_batch_dispatches_verify_chunk(uint32_t rank, const std::vector<ve::BatchDispatch>& ds,
                                               uint64_t, std::string* why) override {
        if (!preflight_batch_dispatches_verify(ds,1,why)) return false;
        std::set<uint64_t> objects;
        for (auto& pair : state()[rank].kernels)
            if (pair.first.rfind("vj_ds41_fitq_",0) == 0) objects.insert(pair.second);
        for (const auto& d : ds) if (objects.count(d.kernel_object)) routes[rank].push_back(d);
        return true;
    }
    bool upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) override {
        const auto& slab = arena(rank).slab;
        if (!va || va < slab.va || bytes > slab.size || va-slab.va > slab.size-bytes) return false;
        return MockBackend::upload(rank, va, src, bytes > MiB ? 96 : bytes, why);
    }
};

void packets(const std::vector<kfd::TokenLaunch>& graph) {
    std::array<kfd::AqlDispatchPacket,128> ring{};
    uint64_t rd = 0, wr = 0, doorbell = 0;
    kfd::KfdAqlQueue q{};
    q.ring_packets = ring.size(); q.ring_buf.host_ptr = ring.data();
    q.read_ptr = &rd; q.write_ptr = &wr; q.doorbell = &doorbell;
    std::string why;
    require(kfd::aql_submit_token(q,graph,0,&why), why);
    CHECK(wr == graph.size()+1);
    for (size_t j = 0; j < graph.size(); ++j) {
        const auto& packet = ring[j]; const auto& launch = graph[j];
        CHECK(packet.kernel_object == launch.kernel_object && packet.kernarg_address == launch.kernarg);
        CHECK(packet.grid_size_x == launch.grid_x && packet.grid_size_y == launch.grid_y);
        CHECK(packet.workgroup_size_x == launch.workgroup_x && (packet.header & 0x100));
    }
}

void route_graph(const std::vector<ve::BatchDispatch>& batch, ve::RankState& s) {
    const bool grouped=s.ds41_verify_k.count("vj_ds41_fitq_groups");
    const unsigned per_layer=grouped ? 12 : 12*9; // excludes generic split AR
    CHECK(batch.size() == 40*per_layer);
    const char* symbols[] = {"vj_ds41_fitq_act_bridge", "vj_ds41_fitq_t3_routed_hdr", "vj_ds41_fitq_t3_routed_hdr",
        "vj_ds41_fitq_inverse_hdr", "vj_ds41_fitq_act_bridge", "vj_ds41_fitq_t3_routed_hdr",
        "vj_ds41_fitq_inverse_hdr", "vj_ds41_fitq_shared_gu", "vj_ds41_fitq_combine"};
    unsigned seen = 0;
    for (size_t i = 0; i < s.standalone.size(); ++i) {
        const auto& first = s.standalone[i];
        if (first.symbol != symbols[0]) continue;
        CHECK(first.layer == int(seen++) && i+9 <= s.standalone.size());
        std::vector<kfd::TokenLaunch> decode, verify;
        const auto* rows = batch.data() + (seen-1)*per_layer;
        for (size_t j = 0; j < 9; ++j) {
            const auto& sd = s.standalone[i+j];
            CHECK(sd.symbol == symbols[j] && sd.layer == first.layer && sd.launch == first.launch+j);
            const auto& tl = s.launches.at(sd.launch);
            CHECK(tl.kernel_object && tl.kernarg && tl.direct_kernarg && tl.direct_bytes == sd.kernarg_bytes);
            CHECK(tl.grid_y == (j && j <= 6 ? 6u : 1u) && tl.grid_x % tl.workgroup_x == 0);
            CHECK(bool(sd.bar0_ar_tiles) == (j == 8));
            decode.push_back(tl);
        }
        packets(decode);
        if (grouped) {
            fitq_verify::Prep prep{};
            CHECK(rows[0].kernarg_bytes==sizeof prep);
            std::memcpy(&prep,rows[0].kernarg,sizeof prep);
            CHECK(prep.m==12 && prep.groups && prep.ids);
            const char* names[]={"vj_ds41_fitq_groups",symbols[0],"vj_ds41_fitq_t3_verify_m",
                "vj_ds41_fitq_t3_verify_m",symbols[3],symbols[4],"vj_ds41_fitq_t3_verify_m",symbols[6],
                "vj_ds41_fitq_w4_pack","vj_ds41_fitq_w4_gu","vj_ds41_fitq_w4_act","vj_ds41_fitq_w4_combine"};
            for (unsigned j=0;j<std::size(names);++j) {
                const auto& st=rows[j];
                CHECK(st.barrier && st.kernel_object==s.ds41_verify_k.at(names[j]));
                CHECK(st.grid_y==(j==0 || j==11 ? 1u : j==9 ? 2u : j==1 || j>=8 ? 12u : 72u));
                CHECK(st.wg_x && st.grid_x && st.grid_x%st.wg_x==0);
                if (j==2 || j==3 || j==6) {
                    fitq_hdr::RoutedArgs r{};
                    CHECK(st.kernarg_bytes==sizeof r);
                    std::memcpy(&r,st.kernarg,sizeof r);
                    CHECK(fitq_hdr::valid(r.gemv) && r.ids==prep.groups && r.experts==prep.experts);
                    CHECK(st.wg_x==256 && st.grid_x==r.gemv.rows*16);
                }
                auto tl=decode[0];
                tl.kernel_object=st.kernel_object; tl.grid_x=st.grid_x; tl.grid_y=st.grid_y; tl.workgroup_x=st.wg_x;
                tl.direct_bytes=st.kernarg_bytes; tl.direct_kernarg=st.kernarg;
                tl.kernarg=reinterpret_cast<uint64_t>(tl.direct_kernarg);
                verify.push_back(tl);
            }
        } else for (unsigned m = 0; m < 12; ++m) for (size_t j = 0; j < 9; ++j) {
            const auto& st = rows[9*m+j];
            auto tl = decode[j];
            CHECK(st.barrier && st.kernel_object == tl.kernel_object && st.grid_x == tl.grid_x &&
                  st.grid_y == tl.grid_y && st.wg_x == tl.workgroup_x && st.kernarg_bytes == tl.direct_bytes);
            if (j == 1 || j == 2 || j == 5) {
                fitq_hdr::RoutedArgs r{};
                CHECK(st.kernarg_bytes == sizeof r);
                std::memcpy(&r,st.kernarg,sizeof r);
                CHECK(fitq_hdr::valid(r.gemv) && r.ids && r.experts >= 6);
                CHECK(r.stride == mf::fitq_t3_bytes(r.gemv.rows,r.gemv.k));
                CHECK(fitq_hdr::select_slot(r,5,r.experts-1).codes == r.gemv.codes+(r.experts-1)*r.stride);
                CHECK(fitq_hdr::select_slot(r,5,-1).codes == r.gemv.codes);
                if (m) CHECK(std::memcmp(st.kernarg,rows[j].kernarg,sizeof r)); // rebased router ids
            }
            tl.direct_kernarg = st.kernarg;
            tl.kernarg = reinterpret_cast<uint64_t>(tl.direct_kernarg);
            verify.push_back(tl);
        }
        packets(verify);
        i += 8;
    }
    CHECK(seen == 40);
}

int fitq_e2e(const bringup::Result& base, const Schedule& schedule, const char* packed) {
    std::string why;
    ve::WeightStreamer src;
    require(src.open(packed,&why),why);
    CHECK(src.fitq_signed());
    // Expand real encoded tiles into a sparse shape carrier. Each rank reads
    // its own first tile; fill all scale planes, leaving other codes sparse.
    std::map<std::string,ve::TensorImage> images;
    for (auto role : {"gate", "up", "down"}) {
        const std::string key = std::string("ffn_")+role+"_exps.weight";
        require(src.fitq_bank("blk.2."+key,1,0,128,0,128,&images[key],&why),why);
    }
    Fixture tmp;
    resize(base,schedule,tmp.dir,true);
    ve::WeightStreamer dst;
    require(dst.open(tmp.dir,&why),why);
    std::fstream payload(std::string(tmp.dir)+"/sparse.vjdata",std::ios::binary|std::ios::in|std::ios::out);
    unsigned entries = 0;
    for (const auto& e : dst.pack_index().entries) if (e.format == mf::VJ_FMT_FITQ_T3) {
        vegajet::ds41::Name n;
        CHECK(vegajet::ds41::classify(e.name,n));
        const auto& data = images.at(n.role).bytes;
        const Bytes step = (e.rows == 5120 ? 1 : e.cols/16)*48*96;
        for (int t = 0; t < 3; ++t) {
            payload.seekp(e.offset+t*step);
            payload.write(reinterpret_cast<const char*>(data.data()),96);
        }
        payload.seekp(e.offset+e.bytes-2*e.rows);
        for (unsigned j = 0; j < e.rows/128; ++j) payload.write(reinterpret_cast<const char*>(data.data()+6144),256);
        ++entries;
    }
    payload.close(); CHECK(payload && entries == 3*6248);
    ::setenv("VJ_DS41_FITQ_T3","1",1);
    ::setenv("VJ_DS41_FITQ_VERIFY_BATCH","1",1);
    bringup::Result r;
    lower(tmp.dir,schedule,r,false);
    auto ex = bringup::build_executor(r,{},&why);
    require(bool(ex),why);
    auto be = std::make_shared<SparseUpload>(arena);
    ve::Options vo;
    vo.tp = 3; vo.dp = 1; vo.ctx = 1048576; vo.max_batch_slots = 1; vo.upload_weights = true;
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    vo.ds41_engram_tables = r.engram_tables_path;
    vo.ds41_engram_sources = r.engram_sources;
    for (auto& table : vo.ds41_engram_sources) {
        table.shard_path = std::string(tmp.dir)+"/engram-"+std::to_string(table.layer);
        table.weight_offset = 0;
        table.scale_offset = table.rows * 256;
        std::ofstream(table.shard_path,std::ios::binary).close();
        fs::resize_file(table.shard_path,table.rows * 264 + 8192);
    }
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    auto engine = ve::VmEngine::create(*ex,be,vo,&why);
    require(bool(engine),why);
    auto& states = engine->replicas().at(0)->st;
    CHECK(states.size() == 3);
    require(ve::Ds41VerifyPacketsTest::run(*engine,&why),why);
    for (unsigned t = 0; t < 3; ++t) {
        auto& s = states[t];
        CHECK(s.ds41_verify && s.hybrid_verify_rows == 12 && s.batch_M == 12 && s.uploaded_bytes);
        CHECK(be->arena(t).used()+outside <= 302*(1ull<<30)/10);
        unsigned count = 0;
        for (auto& w : s.weights) if (w.layer >= 0 && w.layer < 40 && w.name.find("_exps.") != std::string::npos) {
            const auto& data = images.at(w.name.substr(w.name.find('.',4)+1)).bytes;
            uint8_t tile[96];
            CHECK(!w.row_il && be->download(t,tile,w.va,96,&why) && !std::memcmp(tile,data.data(),96));
            count += w.experts;
        }
        CHECK(count == entries);
        CHECK(s.ds41_verify_k.count("vj_ds41_fitq_groups"));
        route_graph(be->routes[t],s);
        std::cout << "rank=" << t << " used_plus_outside=" << be->arena(t).used()+outside << " M=12\n";
    }
    return 0;
}
