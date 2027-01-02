// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only release planner. Read GGUF metadata, allocate virtual addresses,
// invoke the actual reader builder and check the proposed terminal cut.
#define HY41_R03_CPU_TEST
#include "tools/hy41_prompt.cpp"
#include <stdexcept>
#include <string_view>

namespace vegajet::hy41 {
static void expect(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

struct ReaderPlanTest {
    Loader loader;
    WeightOrder order;
    Prompt::Impl p{};
    uint64_t cursor[kCards]{};
    uint64_t plans = 0, descriptors = 0, discarded = 0, checks = 0, bytes = 0, valid = 0, invalid = 0;
    uint64_t moved_fences = 0;
    uint32_t context = 0;
    uint64_t bump(uint32_t c, uint64_t len, const std::string& name, pre::RegionKind kind) {
        expect(c < kCards && len && len < (1ull << 34), "invalid planned allocation");
        uint64_t result = cursor[c];
        uint64_t size = (len + 3u) & ~3ull;
        cursor[c] += ((size + 255u) & ~255ull) + 256u;
        p.bounds[c].add(result, size, name, kind);
        return result;
    }

    ReaderPlanTest(const char* model, uint32_t ctx) : context(ctx) {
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

    static bool equal(const pre::Launch& a, const pre::Launch& b) {
        return a.kernel == b.kernel && a.layer == b.layer && a.gx == b.gx && a.gy == b.gy &&
               a.block == b.block && a.barrier == b.barrier && a.bytes == b.bytes &&
               !std::strcmp(a.what, b.what) && a.bytes <= sizeof(a.ka) && !std::memcmp(a.ka,b.ka,a.bytes);
    }

    // Validate the ordinal of every completed receive across ranks, even if
    // the individual rank lists have different numbers of local operations.
    static bool aligned(const Prompt::Impl::Lists& x) {
        std::array<size_t,kCards> ord{}, cursor{};
        for (const auto& seg : x.segs) {
            for (uint32_t c=0;c<kCards;++c) {
                if (seg.begin[c]!=cursor[c] || seg.end[c]<=cursor[c] ||
                    seg.end[c]>x.of[c].size() || seg.per_card[c]!=seg.end[c]-cursor[c])
                    return false;
                while (cursor[c]<seg.end[c])
                    ord[c] += x.of[c][cursor[c]++].kernel == rp::cut_kernel();
                if (c && ord[c]!=ord[0]) return false;
            }
        }
        for (uint32_t c=0;c<kCards;++c)
            if (cursor[c]!=x.of[c].size() || !ord[c]) return false;
        return true;
    }

    void misalign(const Prompt::Impl::Lists& x, uint32_t limit) {
        // Move only one rank in an adjacent pair of otherwise legal windows.
        // Retain both local limits and a real relay receive as the endpoint.
        constexpr unsigned c=2;
        for (size_t i=1;i<x.segs.size();++i) {
            const auto first=x.segs[i-1].begin[c], last=x.segs[i].end[c];
            for (auto k=first+1;k<last;++k) {
                if (k==x.segs[i].begin[c] || k-first>limit || last-k>limit ||
                    x.of[c][k-1].kernel!=rp::cut_kernel()) continue;
                auto plant=x;
                auto& left=plant.segs[i-1];
                auto& right=plant.segs[i];
                left.end[c]=right.begin[c]=k;
                left.per_card[c]=k-first;
                right.per_card[c]=last-k;
                expect(left.max_launches()<=limit && right.max_launches()<=limit &&
                       !aligned(plant), "independent relay ordinal mismatch accepted");
                ++invalid;
                ++moved_fences;
                return;
            }
        }
    }

    // Independent of the native trim predicate. This checks actual kernel
    // extents, even when a mutated command retains its old descriptive label.
    size_t disposable(uint32_t c, const pre::ModelBuffers& b, const pre::Launch& q) {
        const auto extents = pre::prefill_extents(q);
        if (extents.empty()) return 0;
        size_t writes = 0;
        for (const auto& e : extents) if (e.write) {
            const auto& m = p.bounds[c].regions;
            auto it = m.upper_bound(e.va);
            if (it==m.begin()) return 0;
            --it;
            const auto& r = it->second;
            if (!e.bytes || e.bytes > r.bytes || e.va - it->first > r.bytes - e.bytes ||
                r.kind == pre::RegionKind::Weight || it->first == b.sel ||
                r.name == "window" || r.name == "sparse" || r.name == "raw" ||
                r.name == "keys" || r.name == "screen" || r.name == "far packed") return 0;
            ++writes;
        }
        return writes;
    }

    // Rebuild an independent list through the release planner, examine the
    // dependency extents before joining the interleaved gate/up stride.
    void check_prefix(uint32_t c, uint32_t pos, uint32_t real, uint32_t tag,
                      const pre::ModelBuffers& b, const reader_cut::List& normal,
                      const reader_cut::List& retained) {
        auto release = rp::prefill_list(c,pos,real<=64 ? 64 : 128,kLayers,
                         loader.meta.router_scale,tag,false,real,p.view[c],b,p.peers,false);
        expect(normal.size() == release.size() && retained.size() < release.size(),
               "unrecognized full planner");
        bool saw_merge = false;
        size_t writes = 0;
        for (size_t j = 0; j < release.size(); ++j) {
            auto& q = release[j];
            if (q.layer + 1u == kLayers && q.kernel == "vj_hy41_pre_far_merge") {
                expect(!saw_merge && j+1u == retained.size(), "wrong terminal selection boundary");
                saw_merge = true;
            }
            if (j >= retained.size()) {
                const auto n = disposable(c,b,q);
                expect(n!=0, "missing or persistent discarded writes for " + q.kernel);
                writes += n;
                ++discarded;
            }
            if (std::string_view(q.what) == "expert up") expect(p.join_strides(c,q),"expert stride");
            expect(equal(q,normal[j]),"different release descriptor " + std::to_string(j));
            if (j < retained.size()) {
                expect(equal(q,retained[j]),"retained descriptor drift at " + std::to_string(j));
                expect(order.launch(c,q.kernel.c_str(),q.ka,q.bytes,Order::file),"weight ordering");
                bytes += q.bytes;
                ++descriptors;
            }
        }
        expect(saw_merge && writes, "unverified final suffix");
        checks += writes;
    }

    // A changed scope, new suffix, broken relay or shifted write must block
    // this optimization before any rank list is resized.
    void reject(const Prompt::Impl::Lists& src, const std::vector<pre::ModelBuffers>& b,
                uint32_t pos, uint32_t real) {
        const auto attempt = [&](auto inject, const char* cause) {
            auto x = src;
            inject(x);
            std::array<size_t,kCards> before;
            for (uint32_t c=0;c<kCards;++c) before[c]=x.of[c].size();
            uint32_t kept=0, dropped=0;
            expect(!reader_cut::trim(x,b,p.view,pos,real,p.parts,kept,dropped),
                   std::string("failed to reject ")+cause);
            for (uint32_t c=0;c<kCards;++c)
                expect(before[c]==x.of[c].size() && !kept && !dropped, "partial rank mutation");
            ++invalid;
        };
        attempt([](auto& x){ x.error = "original failure"; }, "upstream failure");
        attempt([](auto& x){ x.next++; }, "next tag");
        attempt([](auto& x){ x.segs.clear(); }, "missing windows");
        attempt([](auto& x){ --x.segs.back().end[1]; }, "truncated window");
        attempt([](auto& x){ x.of[2].back().kernel = "unknown"; }, "replacement argmax");
        attempt([](auto& x){ x.of[2].pop_back(); }, "missing argmax");
        for (uint32_t c=0;c<kCards;++c) {
            auto mutate = [&](const char* what, auto change) {
                attempt([&](auto& x) {
                    for (auto& q : x.of[c]) if (q.layer==kLayers-1u && !std::strcmp(q.what,what)) {
                        change(q);
                        return;
                    }
                    throw std::runtime_error("unknown plant");
                },what);
            };
            mutate("far merge",[](auto& q) { ++q.gy; });
            mutate("far merge",[](auto& q) { q.bytes=0; });
            mutate("far merge",[](auto& q) { q.ka[8]^=1; });
            mutate("far pack",[](auto& q) { q.ka[8]^=1; });
            mutate("far keys",[](auto& q) { q.ka[16]^=1; });
            mutate("exchange ffn",[](auto& q) { q.kernel="different"; });
            mutate("combine",[](auto& q) { q.what="extra state write"; });
            // These are rejected by the independently compiled proof over
            // the sealed graph. Do not attribute them to the host predicate.
            const auto& list = src.of[c];
            const auto last = std::find_if(list.rbegin(),list.rend(),[](const auto& q) {
                return q.layer==kLayers-1u && std::string_view(q.what)=="combine";
            });
            expect(last!=list.rend() && last->kernel=="vj_hy41_pre_combine_v2"
                   && last->bytes==sizeof(pre::MoeKA) && disposable(c,b[c],*last)==1,
                   "missing reference combine");
            auto replaced = *last;
            replaced.kernel = "vj_hy41_pre_combine";
            expect(!equal(*last,replaced) && !disposable(c,b[c],replaced),
                   "same-label kernel substitution accepted");
            ++invalid;
            // Legacy combine accepts the old geometry after dividing Y by
            // eight. Its output range is disposable, but its identity differs.
            replaced.gy/=8u;
            expect(disposable(c,b[c],replaced)==1 && !equal(*last,replaced),
                   "valid-geometry replacement accepted");
            ++invalid;
            for (auto dest : {b[c].sparse[kLayers-1], b[c].keys[kLayers-1],
                              b[c].packed[kLayers-1], b[c].sel, UINT64_MAX}) {
                replaced = *last;
                pre::MoeKA changed{};
                std::memcpy(&changed,replaced.ka,sizeof changed);
                expect(changed.out==b[c].ffn.lp && dest!=0, "invalid mutation");
                changed.out=dest;
                std::memcpy(replaced.ka,&changed,sizeof changed);
                expect(!equal(*last,replaced) && !disposable(c,b[c],replaced),
                       "same-label redirected write accepted");
                ++invalid;
            }
        }
    }

    void trial(uint32_t n, bool paced, uint32_t tag, bool corrupt) {
        const uint32_t i=(n-1u)/128u, s=i%2u, pos=i*128u, real=n-pos;
        const auto& b = s ? p.b2 : p.b;
        expect(reader_cut::eligible(n,context,p.way,p.N,0,true), "eligible prompt blocked");
        p.parts = paced;
        Prompt::Impl::Lists normal, candidate;
        p.build(normal,s,pos,real,tag,false);
        p.build(candidate,s,pos,real,tag,false);
        expect(normal.error.empty() && candidate.error.empty(),normal.error + " " + candidate.error);
        if (corrupt) reject(normal,b,pos,real);
        uint32_t kept=0, dropped=0;
        expect(reader_cut::trim(candidate,b,p.view,pos,real,p.parts,kept,dropped),
               "unexpected terminal graph n=" + std::to_string(n));
        expect(kept && dropped && normal.next == candidate.next, "preserve tags");
        expect(aligned(normal) && aligned(candidate), "unequal receive ordinals at a TP3 fence");
        if (corrupt) misalign(candidate,real>64u ? 100u : 200u);
        for (uint32_t c=0;c<kCards;++c) {
            const auto& list = candidate.of[c];
            expect(kept==list.size() && kept+dropped==normal.of[c].size(), "prefix accounting");
            check_prefix(c,pos,real,tag,b[c],normal.of[c],list);
            size_t prev=0;
            for (const auto& seg : candidate.segs) {
                expect(seg.begin[c]==prev && seg.end[c]>prev && seg.end[c]<=kept &&
                       seg.per_card[c]==seg.end[c]-prev && seg.max_launches() <=
                          (paced ? (real>64u ? 100u : 200u) : rp::kSegTargetLaunches), "window bounds");
                prev = seg.end[c];
                if (prev != kept) expect(list[prev-1u].kernel == rp::cut_kernel(), "partial relay");
            }
            expect(prev == kept,"last fence");
            auto successor = rp::next_prefill_tag(tag,list);
            expect(pre::next_ex_tag(pre::next_ex_tag(successor)) == normal.next, "skipped relay count");
        }
        ++plans;
        valid += kept + dropped;
        std::printf("context=%u prompt=%u width=%u real=%u paced=%d bank=%u tag=%u kept=%u omitted=%u windows=%zu/%zu\n",
                    context,n,real<=64?64:128,real,int(paced),s,tag,kept,dropped,
                    candidate.segs.size(),normal.segs.size());
    }

    void scope() {
        for (auto n : {0u,512u,2048u,context,context+1u}) {
            expect(!reader_cut::eligible(n,context,31,128,0,true), "bad endpoint admitted");
            ++invalid;
        }
        for (auto [way,rows,restart,reset] : {std::array<uint32_t,4>{31,64,0,1},
                                           {26,128,0,1},{31,128,64,1},{31,128,0,0}}) {
            expect(!reader_cut::eligible(2633,context,way,rows,restart,reset), "bad scope admitted");
            ++invalid;
        }
        expect(!reader_cut::eligible(2633,256000,31,128,0,true), "unknown context admitted");
        ++invalid;
    }
};
} // namespace vegajet::hy41

int main(int argc, char** argv) try {
    using namespace vegajet::hy41;
    expect(argc == 2, "supply the first GGUF shard");
    uint64_t plans=0, bytes=0, desc=0, skipped=0, writes=0, rejected=0;
    for (uint32_t ctx : {262144u,524288u,1048576u}) {
        ReaderPlanTest t(argv[1],ctx);
        t.scope();
        std::set<uint32_t> lengths = {2049,2050,2051,2052,2111,2112,2113,2175,2176,2177,
              2633,3497,8191,8192,8193,65535,65536,65537,190463,190464,190465,190467,
              190468,190472,190476,200000,250000,258048,ctx-4096u,ctx-2u,ctx-1u};
        if (ctx>655361u) lengths.insert({655359,655360,655361,980144,1044480});
        for (unsigned r=0;r<128;++r) lengths.insert(190464u+r);
        for (auto n : lengths) for (bool paced : {false,true})
            t.trial(n, paced, paced ? pre::kRelayTagMost-100000u : 1u,
                    paced && (n==2049 || n==2633 || n==2176));
        expect(t.moved_fences,"no legal cross-rank detour found for this context");
        std::printf("context=%u interior_fence_mutations=%llu\n",ctx,
                    (unsigned long long)t.moved_fences);
        plans+=t.plans; bytes+=t.bytes; desc+=t.descriptors; skipped+=t.discarded;
        writes+=t.checks; rejected+=t.invalid;
    }
    std::printf("PASS plans=%llu retained=%llu argument_bytes=%llu omitted=%llu writes=%llu rejects=%llu\n",
                (unsigned long long)plans,(unsigned long long)desc,(unsigned long long)bytes,
                (unsigned long long)skipped,(unsigned long long)writes,(unsigned long long)rejected);
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
