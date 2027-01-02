// SPDX-License-Identifier: AGPL-3.0-only
// Host-only G policy and checkpoint replay. The real prototype consumes a
// private stdin pipe and serializes deterministic state at its original cuts.
// No model executable, device, private files, HTTP, or queue operations here.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/hy41_sessions.hpp"
#include "core/hy41_serve.hpp"
#include "native_state.hpp"

using namespace vegajet::hy41;
using Span = Sessions::Span;
using Ids = Sessions::Ids;
using Bytes = Sessions::Bytes;
using Request = Serve::Request;
using Part = document::Part;
constexpr uint32_t slots_count = 8;
constexpr uint64_t ram = 768ull << 20;
constexpr auto running = [] { return false; };

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Verify the pre-existing G document geometry against the independently
// constructed unified native arena. Normalize different DMA split points.
using Segment = std::pair<uint64_t,uint64_t>;
struct ArenaRow { StepBuffers b{}; far::Buffers far{}; };
static std::vector<Segment> normalize(std::vector<Segment> chunks, uint64_t end) {
    std::sort(chunks.begin(),chunks.end());
    std::vector<Segment> result;
    for (auto [off,n] : chunks) {
        check(n && n <= document::chunk && n <= end && off <= end-n, "out-of-bounds DMA");
        if (!result.empty()) {
            auto& prev = result.back();
            check(prev.first + prev.second <= off, "overlapping DMA");
            if (prev.first + prev.second == off) {
                prev.second += n;
                continue;
            }
        }
        result.emplace_back(off,n);
    }
    return result;
}

static size_t check_geometry(uint32_t ctx) {
    const slots::NativeState state(ctx);
    const auto fmt = slots::format_for(ctx);
    ArenaRow row;
    constexpr uint64_t base = 4096;
    row.b.capacity = row.far.context = ctx;
    row.far.format = fmt;
    state.bind(row.b,row.far,base,state.bytes());
    size_t tests = 0;
    for (uint32_t cut : {512u,1024u,1280u,2560u,2688u,3456u,190336u,190464u,
                         190592u,190720u,190848u,262016u,1048448u}) {
        if (cut >= ctx) continue;
        for (uint32_t c=0; c<kCards; ++c) {
            std::vector<Segment> g,native;
            check(document::plan(cut,ctx,fmt,[&](Span s) {
                if (s.cards & (1u<<c)) {
                    const auto va = Sessions::base(row,s);
                    check(va >= base, "G resolved a null allocation");
                    g.emplace_back(va-base+s.offset,s.bytes);
                }
                return true;
            }),"G rejected valid aligned cut");
            check(state.chunks(cut,c,[&](slots::NativeSpan s) {
                native.emplace_back(s.offset,s.bytes);
                return true;
            }),"native rejected valid aligned cut");
            const auto planned = normalize(g,state.bytes());
            const auto actual = normalize(native,state.bytes());
            if (planned != actual) {
                uint64_t expected_bytes=0,actual_bytes=0;
                for (auto item : planned) expected_bytes += item.second;
                for (auto item : actual) actual_bytes += item.second;
                std::fprintf(stderr,
                    "ctx=%u cut=%u rank=%u G=%llu native=%llu delta=%lld bytes\n",
                    ctx,cut,c,(unsigned long long)expected_bytes,(unsigned long long)actual_bytes,
                    (long long)actual_bytes-(long long)expected_bytes);
                throw std::runtime_error("G and native DMA coverage differ");
            }
            ++tests;
        }
    }
    return tests;
}

// All measured prompts fit below the first stripe. Compute the expected
// byte ranges independently of the checkpoint emitter and its expander.
static uint32_t extent(Part p,uint32_t l,uint32_t n,uint32_t fmt) {
    if (!is_sparse(l)) return p == Part::window ? kWindowRing*kCacheRowBytes : 0u;
    switch (p) {
        case Part::window: return 0;
        case Part::raw: return kRawRing*512u;
        case Part::near: return kTopPositions*kCacheRowBytes;
        case Part::keys: return n/kPool*kIdxDim*kIndexKeyBytes;
        case Part::screen: return n/kPool*kScreenBytes;
        case Part::packed: return n > kTopPositions ? (n-kTopPositions)/kPool*far::record(fmt) : 0;
    }
    throw std::runtime_error("unknown checkpoint part");
}

static bool separate(Part part) {
    return part == Part::raw || part == Part::screen;
}

struct Oracle {
    const uint32_t n,fmt;
    uint64_t seed = 41;
    bool seen[kCards][kLayers][6]{};
    uint64_t bytes = 0;
    std::vector<unsigned char> expected;

    Oracle(Ids ids,uint32_t f):n(ids.size()),fmt(f) {
        check(n <= 3456 && n%128==0,"oracle range");
        for (auto id : ids) seed = seed * 1664525u + id + 1013904223u;
    }

    // Per-block values vary with the entire prefix and the exact coordinates.
    // Raw and screen contents deliberately differ between all three ranks.
    void fill(uint32_t c, Span s, unsigned char* dst) {
        const auto part = static_cast<uint32_t>(s.part);
        check(n && s.layer<kLayers && part<6 && c<kCards,"invalid coordinates");
        check(s.cards==7 && !s.offset && s.bytes &&
              s.bytes == extent(s.part,s.layer,n,fmt),"invalid span");
        check(!seen[c][s.layer][part],"duplicate page");
        seen[c][s.layer][part] = true;
        bytes += s.bytes;
        const uint64_t tag = seed ^ (uint64_t(s.layer)<<48) ^ (uint64_t(part)<<40) ^
                             (separate(s.part) ? (uint64_t(c)<<32) : 0);
        check(s.bytes%sizeof(tag)==0,"unaligned page");
        for (uint32_t i=0; i<s.bytes; i+=sizeof(tag)) {
            const uint64_t word = tag + i;
            std::memcpy(dst+i,&word,sizeof word);
        }
    }
    bool verify(uint32_t c, Span s, Bytes data) {
        check(data.size()==s.bytes,"truncated payload");
        expected.resize(s.bytes);
        fill(c,s,expected.data());
        check(!std::memcmp(data.data(),expected.data(),data.size()),"restored bytes differ");
        return true;
    }
    uint64_t finish() const {
        if (!n) {
            check(bytes==0, "miss uploaded data");
            return 0;
        }
        uint64_t packed = 4ull*n;
        for (uint32_t l=0; l<kLayers; ++l) for (uint32_t p=0; p<6; ++p) {
            const auto part = static_cast<Part>(p);
            const auto size = extent(part,l,n,fmt);
            for (uint32_t c=0; c<kCards; ++c)
                check(seen[c][l][p]==bool(size),"missing page");
            if (size) packed += (1ull+size)*(separate(part) ? kCards : 1);
        }
        return packed;
    }
};

struct ExpectedEntry {
    std::vector<uint32_t> ids;
    std::string scope;
    uint64_t bytes;
};

// Independently model strict-prefix selection, explicit export scopes,
// bounded sharing and LRU. This oracle never calls Sessions::boundary.
struct Expected {
    std::vector<ExpectedEntry> mru;
    uint64_t used = 0;
    size_t evictions = 0;
    size_t lookup(const Request& req) {
        size_t rows = 0, pos = 0;
        for (size_t i=0; i<mru.size(); ++i) {
            const auto& e = mru[i];
            const size_t n = e.ids.size();
            if (n <= rows || n >= req.tokens.size()) continue;
            if (e.scope != req.session && (req.group.empty() || e.scope!=req.group ||
                                            n>req.shared)) continue;
            if (!std::equal(e.ids.begin(),e.ids.end(),req.tokens.begin())) continue;
            rows = n;
            pos = i;
        }
        if (rows) std::rotate(mru.begin(),mru.begin()+pos,mru.begin()+pos+1);
        return rows;
    }
    void add(Ids ids,const std::string& scope,uint64_t n) {
        while (used+n > ram || mru.size()>=slots_count) {
            check(!mru.empty(),"RAM too small");
            ++evictions;
            used -= mru.back().bytes;
            mru.pop_back();
        }
        mru.insert(mru.begin(),ExpectedEntry{{ids.begin(),ids.end()},scope,n});
        used += n;
    }
};

static void expect_miss(Sessions& cache,const Request& req) {
    bool called = false;
    auto hit = cache.restore(req.tokens,req.session,req.group,req.shared,
        [&](auto...) { called=true; return false; },running);
    check(!hit.rows && std::string(hit.source)=="miss" && !called,"false miss or upload");
}

// Use the original parser on the same GEN wire records as the G adapter.
static std::map<std::string,Request> load() {
    const int in = dup(STDIN_FILENO), out = dup(STDERR_FILENO);
    Serve serve;
    check(serve.open(std::to_string(in)+":"+std::to_string(out)),"GEN pipe open");
    std::map<std::string,Request> cases;
    Request req;
    while (serve.next(req,262144,running)) {
        check(req.gen==8 && !req.drafts && req.fresh && !req.ram,"unexpected mode");
        serve.held = req.tokens;
        serve.snap = req.tokens.size()-1;
        serve.begin(req);
        check(serve.held.empty() && !serve.snap,"leaked live prefix");
        check(cases.emplace(req.id,req).second,"duplicate request");
    }
    close(in); close(out);
    check(cases.size()==27,"incomplete wire replay");
    return cases;
}

static void play(const std::map<std::string,Request>& cases,uint32_t ctx,
                 bool reverse,bool isolated_first) {
    const auto fmt = slots::format_for(ctx);
    const Sessions::Config cfg{ctx,fmt,slots_count,ram,0,std::string(64,'a'),{},{}};
    Sessions actual(cfg);
    Expected oracle;
    std::vector<std::string> order{"A0","B0","A1","B1","A2","rewind","edit","branch","isolated"};
    if (reverse) std::reverse(order.begin(),order.begin()+7);
    if (isolated_first) std::swap(order[7],order[8]);
    const std::map<std::string,uint32_t> history{
        {"A0",0},{"B0",1024},{"A1",1280},{"B1",1280},{"A2",2560},
        {"rewind",1280},{"edit",2560},{"branch",1024},{"isolated",0}
    };
    const std::map<std::string,uint32_t> reversed{
        {"edit",0},{"rewind",1024},{"A2",1280},{"B1",1024},{"A1",1280},
        {"B0",1024},{"A0",1280},{"isolated",0},{"branch",1024}
    };
    for (const auto& tag : order) {
        const auto& off = cases.at("off-"+tag);
        const auto& forced = cases.at("forced-"+tag);
        const auto& req = cases.at("warm-"+tag);
        check(!off.multi && forced.multi && req.multi && off.tokens==req.tokens &&
              forced.tokens==req.tokens,"wrong modes or input identity");
        check(forced.group.empty() && !forced.shared && !req.anchor,"expected forced miss");
        expect_miss(actual,forced);         // unrelated scope, identical IDs
        Sessions cold(cfg);
        expect_miss(cold,req);             // same scope, clean cache
        Request changed = req;
        changed.tokens[0] ^= 1u;
        expect_miss(actual,changed);        // same scope, one edited token
        if (!req.group.empty()) {
            Request cap = forced;
            cap.group = req.group;
            cap.shared = 1023;
            expect_miss(actual,cap);        // common prefix below exported cut
        }
        const auto rows = oracle.lookup(req);
        check(rows==(reverse ? reversed : history).at(tag),"historical cut mismatch");
        if (tag=="branch" || tag=="isolated")
            check(rows==(tag=="branch" ? 1024u : 0u),"cross-session leak");
        Oracle restored(Ids(req.tokens).first(rows),fmt);
        auto hit = actual.restore(req.tokens,req.session,req.group,req.shared,
            [&](uint32_t c,Span s,Bytes data){ return restored.verify(c,s,data); },running);
        check(hit.rows==rows && std::string(hit.source)==(rows ? "session-ram" : "miss"),
              "wrong restore length or source");
        restored.finish();
        // These are G's progress callback conditions for a 128-row reader.
        // Completed non-final cuts precede the next tile and any tail replay.
        uint64_t captured = 0;
        for (uint32_t cut=rows+128; cut<req.tokens.size(); cut+=128) {
            if (cut<512) continue;
            const bool shared = cut == Sessions::boundary(req.shared);
            if (!shared && cut!=Sessions::boundary(req.tokens.size()-1) &&
                cut!=Sessions::boundary(req.anchor)) continue;
            const auto& scope = shared ? req.group : req.session;
            check(!scope.empty(),"empty checkpoint scope");
            const auto ids = Ids(req.tokens).first(cut);
            Oracle saved(ids,fmt);
            check(actual.save(ids,scope,[&](uint32_t c,Span s,unsigned char* dst) {
                saved.fill(c,s,dst);
                return true;
            },running),"capture failed");
            const auto size = saved.finish();
            captured += saved.bytes;
            oracle.add(ids,scope,size);
            check(actual.resident()==oracle.used && actual.count()==oracle.mru.size(),
                  "deduplication or accounting mismatch");
        }
        std::printf("%u,%u,%u,%s,%zu,%u,%zu,%s,%llu,%llu,%zu,%llu,%zu\n",
            ctx,unsigned(reverse),unsigned(isolated_first),tag.c_str(),req.tokens.size(),req.shared,
            rows,hit.source,(unsigned long long)restored.bytes,(unsigned long long)captured,
            actual.count(),(unsigned long long)actual.resident(),oracle.evictions);
    }
}

int main() try {
    auto cases = load();
    puts("context,reverse,isolated_first,tag,prompt,share_cap,rows,source,verified_bytes,capture_bytes,entries,resident,evictions");
    size_t geometry = 0;
    for (uint32_t ctx : {262144u,1048576u}) {
        geometry += check_geometry(ctx);
        play(cases,ctx,false,false);
        play(cases,ctx,false,true);
        play(cases,ctx,true,true);
    }
    std::fprintf(stderr,"PASS %zu native geometry checks, 54 G restore probes, 54 cold and 54 forced misses\n",geometry);
} catch (const std::exception& e) {
    std::fprintf(stderr,"G replay failed: %s\n",e.what());
    return 1;
}
