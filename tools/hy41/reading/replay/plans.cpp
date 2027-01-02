// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only release planner. Read GGUF metadata, allocate virtual addresses,
// compare independently compiled prefill descriptors for cold and replay starts.
#include "tools/hy41_prompt.cpp"
#include <stdexcept>
#include <set>
#include <cstdio>

namespace vegajet::hy41 {
static void expect(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

struct ReplayPlanTest {
    Loader loader;
    WeightOrder order;
    Prompt::Impl p{};
    uint64_t cursor[kCards]{};
    uint64_t plans = 0, descriptors = 0, arguments = 0;
    uint32_t context = 0;
    uint64_t bump(uint32_t c, uint64_t len, const std::string& name, pre::RegionKind kind) {
        expect(c < kCards && len && len < (1ull << 34), "invalid planned allocation");
        uint64_t result = cursor[c];
        uint64_t size = (len + 3u) & ~3ull;
        cursor[c] += ((size + 255u) & ~255ull) + 256u;
        p.bounds[c].add(result, size, name, kind);
        return result;
    }

    ReplayPlanTest(const char* model, uint32_t ctx) : context(ctx) {
        use_way(31u);
        rp::g_far_context = true;
        p.way = 31u; p.N = 128u;
        auto& host = p.h;
        host.context = ctx;
        host.order = &order;
        host.loader = &loader;
        bool ok = loader.open(model);
        expect(ok && loader.tensors() > 900, "GGUF metadata " + loader.error);
        for (uint32_t c = 0; c < kCards; ++c) cursor[c] = uint64_t(c + 1u) << 40;
        ExpertPack pack{};
        pack.want = [](uint32_t) { return true; };
        pack.gu = [](auto...) { std::abort(); };
        pack.pair = [](auto...) { std::abort(); };
        pack.down = [](auto...) { std::abort(); };
        ok = loader.plan([&](uint32_t c, uint64_t n, const std::string& name) {
            return bump(c,n,name,pre::RegionKind::Weight);
        },p.w,{0,1,2},kLayers,kJoinShared|kJoinUpDown|kRouterBf16,kWhole,&pack);
        expect(ok, "GGUF plan " + loader.error);
        const auto ext = other_set(p.N);
        for (uint32_t c = 0; c < kCards; ++c) {
            auto own = [&](const char* n, uint64_t count) {
                return bump(c, count, n, pre::RegionKind::Buffer);
            };
            auto& base = p.b[c];
            base = pre::alloc_model(own, c, p.N, ctx, kLayers, false,
                    ctx <= 262144u ? far::kFar8 : far::kFar5, true);
            base.inbox = p.peers[c] = bump(c,box_bytes(p.N),"inbox",pre::RegionKind::OwnInbox);
            base.status = own("status",4096u);
            auto& alt = p.b2[c];
            alt = base;
            alt.emb = own("emb2",ext[0]);
            alt.rope_s = own("rope_s2",ext[1]);
            alt.rope_w = own("rope_w2",ext[2]);
            alt.pool_rope = own("pool2",ext[3]);
            for (auto& r : alt.en_rows) r = own("en_rows2",ext[4]);
            if (wide_routers(ctx)) p.routers[c] = bump(c, (kLayers - 1u) * kRouterF32,
                                                        "wide routers",pre::RegionKind::Weight);
            p.view.push_back(prefill_view(p.w[c],p.routers[c]));
            ok = repack_places(order,p.w[c],c);
            expect(ok, order.error);
        }
        expect(order.loaded(Order::file),"unknown initial order");
        for (uint32_t c = 0; c < kCards; ++c)
            for (uint32_t r = 0; r < kCards; ++r)
                if (r != c) p.bounds[c].add(p.peers[r],box_bytes(p.N),"peer",pre::RegionKind::PeerInbox);
        for (auto& rows : p.rows) {
            rows.emb.resize(ext[0]/4);
            rows.rope_s.resize(ext[1]/4);
            rows.rope_w.resize(ext[2]/4);
            rows.pool.resize(ext[3]/4);
            for (auto& en : rows.en) en.resize(ext[4]/4);
        }
    }

    static void emit(const void* ptr,size_t n) {
        expect(std::fwrite(ptr,1,n,stdout)==n,"short descriptor write");
    }
    static void word(uint64_t value) { emit(&value,sizeof value); }
    static void label(const char* str) {
        word(std::strlen(str)); emit(str,std::strlen(str));
    }
    void test(uint32_t n,uint32_t cut,uint32_t batch,bool pace,uint32_t tag) {
        const uint32_t i=batch;
#ifdef HY41_REPLAY_PLAN
        const replay::Schedule schedule(n,p.N,cut,context);
        const auto tile=schedule.tile(i);
        const uint32_t pos=tile.begin, bank=tile.buffer, real=tile.real;
        const bool more=tile.more;
        expect(tile.padded==replay::batch_rows(p.N,real),"bad replay size");
#else
        // Cold baseline follows the unmodified reader entered at zero.
        const uint32_t pos=i*p.N, bank=i&1u;
        const uint32_t real=std::min(n,(i+1u)*p.N)-i*p.N;
        const bool more=i+1u<(n+p.N-1u)/p.N;
#endif
        p.parts=pace;
        Prompt::Impl::Lists list;
        p.build(list,bank,pos,real,tag,more);
        expect(list.error.empty(),list.error);
        expect(!list.segs.empty() && list.tag==tag,"native segmentation or relay tag");
        word(context);word(n);word(cut);word(pos);word(real);word(bank);word(more);
        word(list.tag);word(list.next);word(pace);word(list.segs.size());
        for(uint32_t c=0;c<kCards;++c) {
            uint64_t cursor=0;
            for(const auto& part:list.segs) {
                expect(part.begin[c]==cursor && part.end[c]>cursor &&
                       part.end[c]-cursor==part.per_card[c],"native window coverage");
                word(part.begin[c]);word(part.end[c]);word(part.per_card[c]);
                cursor=part.end[c];
            }
            expect(cursor==list.of[c].size(),"incomplete rank list");
            word(cursor);
            for(const auto& q:list.of[c]) {
                expect(q.bytes<=sizeof(q.ka),"kernel argument range");
                label(q.kernel.c_str());label(q.what);
                word(q.layer);word(q.gx);word(q.gy);word(q.block);word(q.barrier);word(q.bytes);
                emit(q.ka,q.bytes);
                ++descriptors;
                arguments+=q.bytes;
            }
        }
        ++plans;
    }
};
} // namespace vegajet::hy41

int main(int argc,char** argv) try {
    using namespace vegajet::hy41;
    expect(argc==2,"first model shard required");
    uint64_t plans=0,desc=0,arguments=0;
    for(uint32_t ctx:{262144u,524288u,1048576u}) {
        ReplayPlanTest t(argv[1],ctx);
        std::set<uint32_t> lengths={513,576,577,640,1024,2047,2048,2049,2050,2111,2112,2113,
            2175,2176,2177,2561,2624,2625,2633,2688,2689,3497,8191,8192,8193,32768,32769,
            65535,65536,65537,190463,190464,190465,200000,258048,ctx-4096,ctx-2,ctx-1};
        if(ctx==1048576u) {
            lengths.insert({655359,655360,655361,980144});
            for(uint32_t tail=1;tail<=128u;++tail) lengths.insert(980096u+tail);
        }
        for(const auto n:lengths) {
            const uint32_t i=(n-1u)/128u;
            // Last-batch resume, including paired tails beyond striping.
            t.test(n,i*128u,i,true,1u);
            // A longer continuation may start with a non-terminal batch.
            if(n==2633 || n==3497 || n==8193 || n==200000 || n==980144 || n==ctx-1u) {
                uint32_t from=std::min(i-1u,20u);
                for(auto at:{from,from+1u,i-1u,i})
                    t.test(n,from*128u,at,false,pre::kRelayTagMost-100000u);
            }
        }
        plans+=t.plans;desc+=t.descriptors;arguments+=t.arguments;
    }
    expect(!std::fflush(stdout),"flush descriptor stream");
    std::fprintf(stderr,"PASS plans=%llu descriptors=%llu arguments=%llu\n",
                 (unsigned long long)plans,(unsigned long long)desc,(unsigned long long)arguments);
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());return 2;
}
