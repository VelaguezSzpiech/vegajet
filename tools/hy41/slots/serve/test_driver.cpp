// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only integration of the actual private event loop. Synthetic reader,
// completion and transfer endpoints never access a device or weights.
// The trace includes an explicit CPU marker and cannot certify inference.
#ifndef HY41_SLOT_CPU_FIXTURE
#error CPU-only service test
#endif
#include "core/hy41_synth_guard.hpp"
#include "tools/hy41/slots/bounded.hpp"
#include "tools/hy41/slots/serve/stream_cache.hpp"
#include "tools/hy41/slots/serve/stream_service.hpp"
#include <cassert>
#include <chrono>
#include <functional>
#include <memory>
#include <thread>

using namespace vegajet::hy41;
using Clock=std::chrono::steady_clock;
namespace hy41_heat { static void check() {} }
static int vj_quiesce_requested(){ return 0; }
[[noreturn]] static void die(const std::string& msg) { throw std::runtime_error(msg); }
struct Serve {
    static int ease_us(){ return 0; }
    static bool warm(bool){ return false; }
    static int switch_ms(){ return 0; }
    static double brake_ms(){ return 0; }
};
enum class Order { decode };
struct OrderCheck {
    bool loading=false;
    bool may(Order) const { return !loading; }
};
struct Row { float v[kCards]; uint32_t id[kCards],best; };
static uint32_t result(uint32_t token,uint32_t p,float* values,uint32_t* ids) {
    const uint32_t best=(token==120025 || token==120000) ? token : (token+3u+p)%110000u;
    for (uint32_t c=0;c<kCards;++c) {
        const auto v=vocab_range(c);
        const bool win=best>=v.begin && best<v.begin+v.count;
        values[c]=win ? 1.f : -1.f;
        ids[c]=win ? best : v.begin;
    }
    return best;
}
struct RowSet { StepBuffers b; far::Buffers far; };
struct Prompt {
    std::function<void(bool)> settle;
    std::function<void(uint32_t)> breathe;
    struct Times { uint64_t trace_sel[kCards]{}; float rank_v[kCards]{}; uint32_t rank_id[kCards]{}; };
    std::map<uint64_t,uint32_t> select;
    OrderCheck order;
    uint32_t read(const std::vector<uint32_t>& ids,Times& t,uint32_t from,
                  const std::function<bool(uint32_t,double)>& progress) {
        assert(!from && !order.loading);
        const auto n=uint32_t(ids.size());
        order.loading=true;
        settle(true);
        for (uint32_t i=0;i<n;i+=128) {
            breathe(2);
            if (n<10000 || ids.front()==98765u)
                std::this_thread::sleep_for(std::chrono::microseconds(120));
            if (!progress(std::min(n,i+128),0) && i+128<n) {
                order.loading=false;
                settle(false);
                return UINT32_MAX;
            }
        }
        order.loading=false;
        settle(false);
        for (uint32_t c=0;c<kCards;++c) select[t.trace_sel[c]=100+c]=(n-1u)/4u;
        return result(ids.back(),n-1u,t.rank_v,t.rank_id);
    }
};
static void test(uint32_t raw_width,const std::string& pair) {
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    std::printf("CPU_FIXTURE synthetic ranks and addresses only\n");
    using namespace slots;
    struct GateCase { std::vector<uint32_t> tokens; uint32_t gen; };
    const auto context=SlotOwner::context;
    std::vector<GateCase> empty, fixed(raw_width,GateCase{std::vector<uint32_t>(2049,13),12});
    const bool hybrid=raw_width==4;
    const auto admissible=[&]{ return bounded_admission(raw_width,context,far::kFar8,true,empty,hybrid,true); };
    assert(admissible() && bounded_admission(raw_width,context,far::kFar8,true,fixed,hybrid));
    assert(!bounded_admission(raw_width,context,far::kFar8,true,empty,hybrid));
    assert(!bounded_admission(raw_width,context,far::kFar8,true,fixed,hybrid,true));
    assert(!bounded_admission(raw_width,context,far::kFar8,true,empty,!hybrid,true));
    assert(!bounded_admission(raw_width,context,far::kFar8,false,empty,hybrid,true));
    assert(!bounded_admission(raw_width,context,far::kFar5,true,empty,hybrid,true));
    assert(!bounded_admission(raw_width,1048576,far::kFar8,true,empty,hybrid,true));
    fixed[0].gen=24;
    assert(!bounded_admission(raw_width,context,far::kFar8,true,fixed,hybrid));
    fixed[0].gen=12;
    fixed[0].tokens.resize(3498);
    assert(!bounded_admission(raw_width,context,far::kFar8,true,fixed,hybrid));
    for (const char* key:{"VJ_HY41_FAR_ONE","VJ_HY41_EARLY_CHECK","ROOM_COUNT","HY41_BEST",
                          "HY41_OVERLAY_BASE","LD_PRELOAD"}) {
        assert(!std::getenv(key) && !setenv(key,"",1));
        assert(!admissible());
        assert(!unsetenv(key));
    }
    assert(!setenv("HY41_TRACE_COMMITTED","1",1) && !admissible());
    assert(!setenv("HY41_TRACE_COMMITTED","2",1) && admissible());
    assert(!setenv("HY41_RESET_FAR_PADDING","0",1) && !admissible());
    assert(!setenv("HY41_RESET_FAR_PADDING","1",1) && admissible());
    auto slot_wire=std::make_unique<StreamWire>(StreamWire::pipes(pair));
    auto slot_owner=std::make_unique<SlotOwner>(raw_width);
    auto raw_batch=std::make_unique<RawBatch>(raw_width,context,far::kFar8);
    std::unique_ptr<LayerStripes> stripe_store;
    if (raw_width==4) {
        stripe_store=std::make_unique<LayerStripes>();
        uint64_t next=1ull<<38;
        stripe_store->prepare([&](uint32_t,uint32_t,uint32_t,uint64_t n) {
            const auto v=next; next+=n; return v;
        });
    }
    SynthGuard guard;
    std::vector<RowSet> row_set[kCards];
    for (uint32_t c=0;c<kCards;++c) {
        uint64_t next=(1ull+c)<<40;
        if (stripe_store) stripe_store->register_rank(c,[&](uint64_t va,uint64_t n) {
            guard.add(c,va,n); guard.protect_packed(c,va,n);
        },[](uint64_t,uint64_t){});
        const auto get=[&](const char*,uint64_t n) {
            const auto v=next; next+=aligned(n); guard.add(c,v,n); return v;
        };
        RowAlloc rows(get,kSiteRowsMax);
        auto b=alloc_step(std::ref(rows),context,kLayers,false,true);
        b.inbox=get("inbox",kRowsInboxBytes+far::kInboxBytes);
        b.status=b.inbox+kInboxBytes;
        auto f=far::alloc(std::ref(rows),context,far::kFar8,kLayers);
        struct Aux { uint64_t tmp,done,qd,part,inputs; };
        const Aux x{rows("beside tmp",kBesideTmpBytes),rows("beside done",kBesideDoneBytes),
                    rows("lin qd",kLinQd*4ull),rows("lin part",uint64_t(kMaxHeads)*kLinRow*4u),
                    rows("card inputs",sizeof(StepInputs))};
        for (uint32_t s=0;s<raw_width;++s) {
            auto& home=row_set[c].emplace_back(RowSet{rows.row(b,s),rows.row(f,s)});
            if (s) {
                if (stripe_store) stripe_store->bind(c,s,home.b,home.far,get);
                else raw_batch->bind(home.b,home.far,get);
            }
            if (stripe_store) {
                const auto y=rows.row(x,s);
                stripe_store->remember(c,s,home.b,home.far,y.inputs,y.tmp,y.done,y.qd,y.part);
            }
        }
    }
    const std::array<std::vector<RowSet>,kCards> home{row_set[0],row_set[1],row_set[2]};
    Prompt prompt;
    auto& weight_order=prompt.order;
    constexpr uint32_t prompt_rest=0,prompt_rows=128;
    struct List { bool ready=true; } lists_k[kCards][4][4];
    struct Early { bool ok=true; } early[5];
    bool k_seen[kCards][4][5]{};
    uint64_t clear=0,copied=0;
    uint32_t held[kCards]{};
    const auto cool=[](bool){};
    const auto finish=[&](uint32_t c) { assert(held[c]>0 && held[c]<=32); held[c]=0; };
    const auto launch=[&](uint32_t c,const char* name,uint32_t gx,uint32_t gy,uint32_t block,
                          const void* ptr,size_t n) {
        assert(!std::strcmp(name,"vj_hy41_copy") && n==sizeof(CopyKA) && gy==1 && block==256);
        const auto& op=*static_cast<const CopyKA*>(ptr);
        assert(gx==(op.words+255)/256 && gx && c<kCards && !weight_order.loading);
        (op.src ? copied : clear)+=4*op.words;
        ++held[c];
    };
    const auto download=[&](uint32_t c,void* out,uint64_t va,uint64_t n) {
        if (auto p=prompt.select.find(va);p!=prompt.select.end()) {
            assert(n==4*kTopPools);
            auto* pool=static_cast<uint32_t*>(out);
            for (uint32_t i=0;i<kTopPools-1;++i) pool[i]=i;
            pool[kTopPools-1]=p->second;
        } else {
            bool peer=false;
            if (stripe_store) for (uint32_t s=1;s<4;++s) for (uint32_t l=0;l<kLayers;++l) {
                if (!is_sparse(l)) continue;
                const auto base=stripe_store->home(s,l);
                if (va>=base && va<base+LayerStripes::layer_bytes) {
                    assert(va+n<=base+LayerStripes::layer_bytes);
                    peer=true;
                }
            }
            if (!peer) guard.span(c,va,n);
            std::memset(out,0,n);
        }
        return true;
    };
    Row res[kSiteRowsMax];
    std::array<RowTicket,4> old{};
    const auto pass=[&](uint32_t pos,const std::vector<uint32_t>& ids,bool made,Row* output) {
        auto& owner=*slot_owner;
        assert(!weight_order.loading && made && pos==owner.pos(0) && ids.size()==owner.width());
        std::array<RowTicket,4> current{};
        for (uint32_t m=0;m<owner.width();++m) {
            const auto s=owner.slot(m);
            current[m]=owner.ticket(s);
            const auto& q=owner.request(s);
            assert(q.tokens.back()==ids[m] && owner.pos(m)+1==q.tokens.size());
            assert(owner.previous(m,1)==q.tokens[q.tokens.size()-2]);
            assert(owner.previous(m,2)==q.tokens[q.tokens.size()-3]);
            output[m].best=result(ids[m],owner.pos(m),output[m].v,output[m].id);
            if (q.tokens.front()==98764u) std::this_thread::sleep_for(std::chrono::milliseconds(4));
            for (uint32_t c=0;c<kCards;++c) {
                assert(!held[c]);
                auto& row=row_set[c][m];
                const auto& target=home[c][s];
                assert(row.far.sel==home[c][m].far.sel && row.far.stage==target.far.stage);
                for (uint32_t l=0;l<kLayers;++l) {
                    assert(row.b.window[l]==target.b.window[l] && row.b.raw[l]==target.b.raw[l]);
                    assert(row.b.sparse[l]==target.b.sparse[l] && row.far.packed[l]==target.far.packed[l]);
                    assert(row.b.keys[l]==target.b.keys[l] && row.b.screen[l]==target.b.screen[l]);
                }
                prompt.select[row.far.sel]=owner.pos(m)/kPool;
            }
        }
        if (old!=current) {
            for (auto& card:lists_k) for (auto& region:card) for (auto& item:region) assert(!item.ready);
            for (auto& item:early) assert(!item.ok);
            assert(!k_seen[0][0][0]);
        }
        for (auto& card:lists_k) for (auto& region:card) for (auto& item:region) item.ready=true;
        k_seen[0][0][0]=true;
        old=current;
    };
    for (unsigned arm=0;arm<1;++arm) {
#include "tools/hy41/slots/serve/native_serve.inc"
        die("private path absent");
    }
    for (uint32_t c=0;c<kCards;++c) {
        assert(!held[c]);
        for (uint32_t m=0;m<raw_width;++m)
            assert(row_set[c][m].far.stage==home[c][m].far.stage);
    }
    std::fprintf(stderr,"CPU_FIXTURE zero_checked=%llu copies_checked=%llu\n",
                 (unsigned long long)clear,(unsigned long long)copied);
}
int main(int argc,char** argv) {
    if (argc!=3) return 2;
    try {
        std::signal(SIGPIPE,SIG_IGN);
        test(slots::raw_width(argv[1]),argv[2]);
    } catch (const std::exception& e) { std::fprintf(stderr,"CPU_FIXTURE error=%s\n",e.what()); return 3; }
}
