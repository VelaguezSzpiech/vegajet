// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only lifetime checks. Independent per-request serial model and private
// cache labels stand in for the queue fence results. No target model claims.
#include "stream_wire.hpp"
#include <cassert>
#include <csignal>
#include <cstdio>
#include <map>
#include <set>
#include <thread>

using namespace vegajet::hy41;
using namespace vegajet::hy41::slots;
using namespace std::string_literals;
struct Row { float v[kCards]; uint32_t id[kCards], best; };

static StreamRequest request(uint64_t id,uint32_t len,uint32_t budget) {
    StreamRequest q{id,len,budget,{}, {kVocab-1}};
    for (uint32_t i=0;i<len;++i) q.tokens.push_back((id*5431u+i*193u)%kVocab);
    return q;
}
static Row sample(uint64_t id,uint32_t step) {
    Row r;
    for (uint32_t c=0;c<kCards;++c) {
        const auto v=vocab_range(c);
        r.v[c]=float((c+step+id)%kCards);
        r.id[c]=v.begin+uint32_t((17*id+step*3)%(v.count-1));
        if (r.v[c]==2.f) r.best=r.id[c];
    }
    return r;
}
template<class F> void reject(F fn) {
    bool raised=false;
    try { fn(); } catch (const std::exception&) {raised=true;}
    assert(raised);
}

static void stress(unsigned width) {
    SlotOwner owner(width);
    std::map<uint64_t,StreamRequest> oracle;
    std::map<uint64_t,uint32_t> seen;
    std::set<uint64_t> ended, cancelled;
    uint64_t caches[4]{}, versions[4]{}, next_id=0;
    uint32_t maximum=0, moves=0, commits=0, dropped=0, eos=0, passes=0;
    bool cancelled_move=false, cancelled_load=false;
    constexpr uint32_t count=1400;
    auto stop=[&](uint64_t id) {
        if (owner.cancel(id)) cancelled.insert(id);
    };
    auto drain=[&] {
        for (const auto& e:owner.drain()) {
            const auto id=e.ticket.id;
            assert(!ended.contains(id) && oracle.contains(id));
            auto& ref=oracle.at(id);
            if (e.kind==Notice::accept) continue;
            if (e.kind==Notice::move || e.kind==Notice::start) {
                assert(caches[e.ticket.slot]==id && e.ticket.generation>versions[e.ticket.slot]);
                versions[e.ticket.slot]=e.ticket.generation;
                continue;
            }
            if (e.kind==Notice::token) {
                const auto expected=sample(id,seen[id]).best;
                assert(e.token==expected && e.total==seen[id]+1 && !cancelled.contains(id));
                seen[id]++;
                ++commits;
                ref.tokens.push_back(expected);
                continue;
            }
            assert(e.total==seen[id]);
            if (cancelled.contains(id)) { assert(e.kind==Notice::cancelled); ++dropped; }
            else if (ref.tokens.back()==ref.stop[0]) { assert(e.kind==Notice::stop); ++eos; }
            else assert(e.kind==Notice::length && ref.made()==ref.budget);
            assert(ended.insert(id).second);
            assert(!owner.cancel(id));
            oracle.erase(id);
        }
    };
    for (unsigned round=1; ended.size()<count && round<100000; ++round) {
        while (next_id<count && owner.pending()<6) {
            const auto id=++next_id;
            auto q=request(id,2049u+id%1479u,id%16u+7u);
            if (id%11==0) q.stop[0]=sample(id,2).best;
            assert(oracle.emplace(id,q).second && owner.enqueue(std::move(q)));
            if (id%41==0) stop(id);
        }
        drain();
        auto a=owner.next();
        drain();
        switch (a.task) {
        case Task::idle: assert(ended.size()==count); break;
        case Task::prefill: {
            auto id=a.rows[0].id;
            assert(a.target==0 || !owner.occupied(0));
            assert(owner.request(a.target).tokens==oracle.at(id).tokens);
            caches[0]=id;
            caches[a.target]=id;
            if (id%31==0) {stop(id);cancelled_load=true;}
            owner.loaded(a); break;
        }
        case Task::transfer: {
            ++moves;
            auto id=a.rows[0].id;
            assert(!owner.occupied(a.target) && id==caches[0] && a.target && a.target<width);
            assert(owner.request(0).cached()==std::max(oracle.at(id).first,uint32_t(oracle.at(id).tokens.size()-1u)));
            caches[a.target]=caches[0];
            if (moves%9==0) {stop(id);cancelled_move=true;}
            owner.moved(a);
            break;
        }
        case Task::decode: {
            ++passes;
            std::vector<Row> results;
            std::vector<uint32_t> expected;
            maximum=std::max(maximum,a.count);
            unsigned active=0;
            for (unsigned s=0;s<width;++s) active+=owner.occupied(s);
            assert(a.count==active);
            for (unsigned m=0;m<a.count;++m) {
                auto k=a.rows[m];
                assert(owner.slot(m)==k.slot && k.id==caches[k.slot]);
                const auto& tokens=oracle.at(k.id).tokens;
                assert(owner.pos(m)+1==tokens.size());
                expected.push_back(tokens.back());
                for (uint32_t d=1;d<=2;++d)
                    assert(owner.previous(m,d)==tokens[tokens.size()-1-d]);
                if (k.id%17==0 && seen[k.id]==2) stop(k.id);
                results.push_back(sample(k.id,seen[k.id]));
            }
            assert(owner.inputs()==expected);
            owner.commit(a,std::span<const Row>(results));
            break;
        }}
        drain();
    }
    assert(maximum==width && !owner.poisoned() && moves && cancelled_load && cancelled_move &&
           ended.size()==count && oracle.empty() && dropped && eos);
    assert(owner.next().task==Task::idle);
    std::printf("PASS CPU owner width=%u requests=%u moves=%u steps=%u commits=%u cancelled=%u EOS=%u\n",
                width,count,moves,passes,commits,dropped,eos);
}
static void negative() {
    SlotOwner s(2);
    assert(!s.enqueue(request(1,2048,1)));
    assert(!s.enqueue(request(2,262143,2)));
    auto x=request(3,2049,8);
    x.tokens[42]=kVocab;
    assert(!s.enqueue(x));
    assert(s.enqueue(request(4,262143,1)));
    auto load=s.next();
    s.loaded(load);
    const auto one=s.next();
    assert(s.pos(0)==262142);
    const auto r=sample(4,0);
    s.commit(one,std::span<const Row>(&r,1));
    assert(s.next().task==Task::idle);
    reject([&]{ s.commit(one,std::span<const Row>(&r,1)); });
    assert(s.poisoned());
    for (unsigned i=0;i<5;++i) {
        SlotOwner t(2);
        t.enqueue(request(1,2049,8)); t.enqueue(request(2,2052,8));
        t.loaded(t.next());
        auto a=t.next();
        auto row=sample(1,0);
        t.commit(a,std::span<const Row>(&row,1));
        t.loaded(t.next());
        auto both=t.next();
        assert(both.count==2);
        Row rows[]{sample(2,0),sample(1,1)};
        size_t n=2;
        if (i==0) rows[1].v[2]=NAN;
        if (i==1) rows[1].id[1]=0;
        if (i==2) rows[1].best=kVocab;
        if (i==3) ++both.rows[1].generation;
        if (i==4) --n;
        reject([&]{t.commit(both,std::span<const Row>(rows,n));});
        assert(t.poisoned() && t.request(0).made()==0 && t.request(1).made()==1);
        reject([&]{(void)t.next();});
    }
    SlotOwner q(4);
    for (uint64_t i=1;i<=SlotOwner::max_pending;++i) assert(q.enqueue(request(i,2049,1)));
    assert(!q.enqueue(request(20,2049,1)));
    reject([&]{q.enqueue(request(1,2049,1));});
    assert(q.poisoned());
}
static void wire() {
    for (auto line:{"", "NOPE", "STOP 0","STOP -1","STOP 1","GEN 1 08 0 17 1 3 off","GEN 1 1 1 4 1 0 off",
                   "GEN 1 1 0 1, 1 4 off","GEN 1 1 0 1 1 -4 off","GEN 1 1 0 1 1 5 off extra",
                   "GEN 1 1 0 1 1 5 live", "GEN 18446744073709551616 1 0 1 1 4 off"}) {
        SlotOwner q(4);
        reject([&]{StreamWire::command(q,line);});
    }
    int to_engine[2], from_engine[2];
    assert(pipe(to_engine)==0 && pipe(from_engine)==0);
    StreamWire wire(to_engine[0],from_engine[1]);
    SlotOwner q(2);
    const std::string start="GEN 1 1 0 120831,120830 2049";
    assert(write(to_engine[1],start.data(),start.size())==ssize_t(start.size()));
    assert(wire.poll_commands(q,0) && !q.pending());
    std::string end;
    for (unsigned i=0;i<2049;++i) end+=" 1";
    end+=" off\nSTOP 1\n";
    assert(write(to_engine[1],end.data(),end.size())==ssize_t(end.size()));
    assert(wire.poll_commands(q,0) && !q.pending() && q.drain().size()==2);
    wire.send("READY 262144");
    char msg[256];
    const auto n=read(from_engine[0],msg,sizeof msg);
    assert(n==13 && std::string_view(msg,size_t(n))=="READY 262144\n");
    assert(write(to_engine[1],"STOP",4)==4 && close(to_engine[1])==0);
    reject([&]{(void)wire.poll_commands(q,10);});
    close(from_engine[0]); close(from_engine[1]); close(to_engine[0]);
}
int main() {
    stress(2); stress(4); negative(); wire();
    std::puts("PASS stale generations, partial completions, admission, queue and pipe faults");
}
