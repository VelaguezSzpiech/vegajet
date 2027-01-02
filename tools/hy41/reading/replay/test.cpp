// SPDX-License-Identifier: AGPL-3.0-only
// Compile against the disposable host's own PrefixRam and exact replay policy.
#include "core/hy41_prefix.hpp"
#include <cassert>
#include <cstdio>
#include <numeric>
using namespace vegajet::hy41;
using namespace vegajet::hy41::replay;

namespace {
unsigned rejected;
template<class F> void reject(F fn) {
    try {fn();} catch (const std::logic_error&) {++rejected;return;}
    throw std::runtime_error("invalid prefix accepted");
}
uint32_t count_tiles;
void exhaustive() {
    uint64_t requests=0,hits=0;
    for(uint32_t w:{64u,128u})for(uint32_t n=1;n<max_context;++n) {
        ++requests;
        const Plan p(n,w==128?31u:26u,w,512,true);
        const uint32_t cold_i=(n-1)/w,at=cold_i*w,real=n-at;
        const Tile expected{cold_i,at,real,w==128u && real>64?128u:64u,cold_i%2,false};
        assert(p.reader==(n>=512));
        assert(p.boundary==(p.reader?at:0u));
        if(!p.reader)continue;
        const Schedule cold(n,w,0,max_context);
        assert(cold.tile(cold.count-1)==expected);
        const Schedule again(n,w,p.boundary,max_context);
        assert(again.first==cold_i && again.count==cold.count && again.tile(again.first)==expected);
        assert(expected.real>=1 && expected.real<=w && at%kPool==0);
        Transaction t(p);
        t.select(p.boundary,true);
        assert(!t.capture_restored() && !t.progress(n));
        assert(t.finish(true)==p.boundary);
        ++hits;
    }
    std::printf("exhaustive_requests=%llu exact_reader_tails=%llu\n",
                (unsigned long long)requests,(unsigned long long)hits);
}
void turn(uint32_t n,uint32_t start,bool ram) {
    Plan p(n,31,128,512,true);
    Transaction tx(p);
    tx.select(start,start && !ram);
    if(tx.capture_restored()) tx.captured(start);
    const Schedule cold(n,128,0,max_context), resumed(n,128,start,max_context);
    for(uint32_t i=resumed.first;i<resumed.count;++i) {
        const auto tile=resumed.tile(i);
        assert(tile==cold.tile(i));
        // Independent, closed form cold schedule and absolute row partition.
        const uint32_t begin=i*128u,end=std::min(n,begin+128u);
        assert(tile.begin==begin && tile.real==end-begin && tile.buffer==(i%2u));
        assert(tile.more==(end<n) && tile.padded==((end-begin+63u)/64u)*64u);
        if(tx.progress(end)) tx.captured(end);
        ++count_tiles;
    }
    assert(tx.finish(true)==p.boundary);
    reject([&]{(void)tx.finish(true);});
}
void transitions() {
    for(uint32_t n:{513u,576u,577u,1024u,2048u,2049u,2624u,2625u,2633u,2688u,2689u,
                    3497u,32768u,32769u,65535u,190463u,190464u,190465u,200000u,
                    262143u,524287u,655360u,980144u,1048575u}) {
        turn(n,0,false);
        turn(n,cut(n,128),false);
        turn(n,cut(n,128),true);
        if(n>2688u)turn(n,2560u,true);
        if(n>524288u)turn(n,524160u,false);
    }
    Plan p(2633,31,128,512,true);
    assert(p.boundary==2560u && !p.valid_cut(2624u) && !p.valid_cut(2632u));
    IDs prompt(2633);
    std::iota(prompt.begin(),prompt.end(),300u);
    IDs prior=prompt;
    prior.resize(2645,7);
    assert(p.snapshot(prompt,prior,2560)==2560);
    prior[2560]^=1;
    assert(p.snapshot(prompt,prior,2560)==2560);
    prior[2559]^=1;
    assert(!p.snapshot(prompt,prior,2560));
    assert(!p.snapshot(prompt,prompt,2624) && !p.snapshot(prompt,prompt,2632));
    assert(!Plan(2633,31,128,512,false).snapshot(prompt,prompt,2560));
    assert(!Plan(2633,26,128,512,true).snapshot(prompt,prompt,2560));
    assert(!Plan(511,31,128,512,true).snapshot(IDs(511),prior,384));
    assert(Plan(2049,31,128,512,true).snapshot(IDs(2049),IDs(4096),2560)==0);
    reject([&]{Schedule q(2633,128,2624,262144);});
    reject([&]{Schedule q(2633,128,2632,262144);});
    reject([&]{Schedule q(2633,128,2688,262144);});
    reject([&]{Schedule q(2633,128,0,2633);});
    reject([&]{Schedule q(2633,0,0,262144);});
    reject([&]{Schedule q(2633,128,2560,262144);q.tile(19);});
    reject([&]{Transaction t(p);t.select(0,true);});
    reject([&]{Transaction t(p);t.select(2624,false);});
    reject([&]{Transaction t(p);t.select(2560,false);t.progress(2633);});
    reject([&]{Transaction t(p);t.select(2432,false);t.progress(2560);t.finish(true);});
    reject([&]{Transaction t(p);t.select(2560,true);t.captured(2560);});
    reject([&]{Transaction t(p);t.select(0,false);t.progress(256);});
    for(uint32_t cancel_at:{0u,128u,2432u,2560u,2633u}) {
        Transaction t(p);
        t.select(0,false);
        for(unsigned n=128u;n<=cancel_at;n=std::min(n+128u,2633u)) {
            if(t.progress(n)) t.captured(n);
            if(n==cancel_at)break;
        }
        assert(t.finish(false)==0);
    }
    std::printf("paired_suffix_tiles=%u cancelled=5\n",count_tiles);
}
void ram_test() {
    PrefixRam ram;
    IDs tokens(2633);
    std::iota(tokens.begin(),tokens.end(),10u);
    auto bytes=[](uint32_t n){return uint64_t(n)*8;};
    auto fill=[](auto& data){std::iota(data.begin(),data.end(),uint8_t(3));return true;};
    PrefixRam::Entry pending;
    assert(PrefixRam::rows(tokens.size())==2624 && PrefixRam::rows(tokens.size(),128)==2560);
    assert(!PrefixRam::rows(32769,128));
    assert(ram.save("aa",tokens,bytes(2560),fill,128,&pending));
    assert(!ram.find("aa",tokens,bytes));
    assert(pending.tokens.size()==2560 && pending.checksum==pending.hash());
    assert(ram.publish(std::move(pending)));
    const auto* hit=ram.find("aa",tokens,bytes);
    assert(hit && hit->tokens.size()==2560 && hit->bytes.size()==bytes(2560));
    assert(!ram.find("bb",tokens,bytes));
    assert(!ram.find("aa",tokens,bytes,2560));
    auto branch=tokens;
    branch[2560]++;
    assert(ram.find("aa",branch,bytes));
    branch[2559]++;
    assert(!ram.find("aa",branch,bytes));
    assert(!ram.save("bb",tokens,bytes(2560),[](auto&){return false;},128,&pending));
    assert(!ram.find("bb",tokens,bytes) && ram.find("aa",tokens,bytes));
    assert(ram.save("bb",tokens,bytes(2560),fill,128,&pending));
    pending.bytes[0]^=1;
    assert(ram.publish(std::move(pending)));
    assert(!ram.find("bb",tokens,bytes));
    assert(ram.find("aa",tokens,bytes));
    assert(!ram.find("aa",tokens,[](auto){return uint64_t(0);}));
    assert(!ram.find("aa",tokens,bytes));
    std::puts("native_prefix_ram=PASS unpublished, session, malformed, corruption, branch and size");
}
struct Row {
    struct {
        uint64_t window[kLayers]{},raw[kLayers]{},sparse[kLayers]{},keys[kLayers]{},screen[kLayers]{};
    } b;
    struct {
        uint64_t packed[kLayers]{};
        uint32_t format=vegajet::hy41::far::kFar8;
    } far;
};
void mirror_test() {
    std::vector<uint8_t> image(ring_bytes);
    Row row;
    for(uint32_t l=0;l<kLayers;++l) {
        const auto base=uint64_t(l+1)<<38;
        row.b.window[l]=base+1;row.b.raw[l]=base+2;row.b.sparse[l]=base+3;
        row.b.keys[l]=base+4;row.b.screen[l]=base+5;row.far.packed[l]=base+6;
    }
    for(uint32_t n:{512u,1024u,2048u,2560u,32640u,262016u,980096u,1048448u}) {
        uint64_t at=0;
        unsigned seen=0;
        PrefixRam::spans(row,n,[&](uint64_t va,uint64_t size) {
            uint8_t* p=mirrored(image,row.b,va,size);
            if((va&7u)>2u) { assert(!p);return; }
            assert(p==image.data()+at && size==ring_size(seen));
            p[0]=uint8_t(seen);p[size-1]=uint8_t(255-seen);
            at+=size;++seen;
        });
        assert(at==ring_bytes && seen==kLayers);
    }
    reject([&]{mirrored(image,row.b,row.b.raw[0],8);});
    image.pop_back();
    reject([&]{mirrored(image,row.b,row.b.raw[0],ring_size(0));});
    std::printf("ring_image=%llu bytes per rank, exact spans=336\n",(unsigned long long)ring_bytes);
}
}
int main() {
    exhaustive();transitions();ram_test();mirror_test();
    std::printf("PASS CPU only invalid_sequences=%u\n",rejected);
}
