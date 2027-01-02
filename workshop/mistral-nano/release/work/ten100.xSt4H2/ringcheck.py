from pathlib import Path
src=Path('../../src/tests/test_m5n_retained.cpp')
t=src.read_text()
a=t.index('    {\n        vm::PrefixFile file;')
b=t.index('        data.back()=8;',a)
if 'model-a/ring' not in t:
 t=t[:b]+'''        // A valid image from a different producer must fail even with identical tokens and sizes.
        file.binding="model-a/ring";
        vm::SavedPages image;
        image.prefix=base.prefix;
        assert(!file.image(image,false,{{1100,1}}));
        assert(file.image(base,true,{{1100,1}},true));
        file.binding="model-b/ring";
        assert(!file.image(image,false,{{1100,1}}));
        file.binding="model-a/ring";
        assert(file.image(image,false,{{1100,1}}));
        file.binding.clear();
        assert(!file.image(image,false,{{1100,1}}));
        assert(file.image(base,true,{{1100,1}},true));
''' +t[b:];src.write_text(t)
s=t[:t.index('struct Test {')].replace('kKvRow=528, kIkeyRow=132','kKvRow=400, kIkeyRow=128')
s+='''#include "ops/kernels/m5n/vj_m5n_cache_abi.hpp"
constexpr unsigned D=vm::kDim, ring=2048,live_bytes=ring*mk::kKvRow;
struct Test {
    struct Block{
        char mixer='A';
        uint8_t* kv;
        uint8_t* ikey;
        struct {uint32_t nh;uint64_t s_ring,conv_ring;} gdp{};
    };
    struct Rank {
        std::array<uint8_t, mk::kKvRow*4096> kv{};
        std::array<uint8_t, mk::kIkeyRow*4096> ik{};
        Block blocks[1]={{'A',kv.data(),ik.data()}};
        uint8_t draft[2*live_bytes],zeros[live_bytes]{},mtp_cache[11*live_bytes];
        Block mtp={'A',draft,nullptr};
        uint8_t cache_slot[11*slot]{},prev[D*4]{},cache_prev[D*4]{};
        struct{int state_copy;} k{};
        struct{
            void dispatch(int,vm::StateCopyKA a,bool,unsigned n){
                assert(n*4096>=a.bytes);
                std::memcpy((void*)a.dst,(void*)a.src,a.bytes);
            }
        } q;
    };
    static size_t gdp_state(uint32_t){return 0;}
    static size_t gdp_conv(uint32_t){return 0;}
    uint32_t pos=0;
    bool full_fixture=false;
    static void draft_copy(Rank&,void* d,const void* s,unsigned n,bool){std::memcpy(d,s,n);}
'''
s+=t[t.index('    struct Sys {'):t.index('#include "tools/m5n/m5n_retained.inc"')]
s+='#include "safe_retain.inc"\n'
c=Path('safe_cache.inc').read_text()
s+=c[c.index('    void record_state('):c.index('    // Everything the next step')]
s+='''};
int main(){
    static Test e;
    for(unsigned n: {2048u,0u,32u,64u,256u,1024u,2016u,2048u,2080u,246048u,32u}){
        e.pos=n;
        for(auto& s:e.r){
            std::memset(s.draft,0x33,sizeof(s.draft));
            std::memset(s.mtp_cache,0xd5,sizeof(s.mtp_cache));
            std::memset(s.draft,0x5D,std::min(n,ring)*mk::kKvRow);
        }
        e.record_state(9,true);
        for(auto& s:e.r)std::memset(s.draft,0xe9,sizeof(s.draft));
        e.record_state(9,false);
        for(auto& s:e.r)for(unsigned j=0;j<live_bytes;++j){
            assert(s.draft[j]==(j<std::min(n,ring)*mk::kKvRow?0x5D:0));
            assert(s.mtp_cache[9*live_bytes+j]==s.draft[j]);
            assert(s.mtp_cache[8*live_bytes+j]==0xd5 && s.mtp_cache[10*live_bytes+j]==0xd5);
        }
    }
    // Same exact parent tokens, new ring bytes. Only the linear prefix planes are reusable.
    e.lane=9;
    auto& p=e.resident[e.lane];
    p.tokens.resize(2048,5);
    e.snapshot.root=e.capture(p);
    for(auto& s:e.r)std::memset(s.mtp_cache+9*live_bytes,0x6A,live_bytes);
    p.tokens.resize(2080,8);
    auto branch=e.capture(p);
    assert(branch.shared_bytes==3ul*2048*(mk::kKvRow+mk::kIkeyRow));
    std::vector<uint8_t> data(live_bytes);
    for(int k=0;k<3;k++){
        branch.restore(4*k+2,data.data(),data.size(),std::memcpy);
        assert(std::all_of(data.begin(),data.end(),[](auto i){return i==0x6a;}));
    }
    puts("PASS 11 slot-reuse cases, zeroed tails, red zones and three independent MTP plane restores");
}'''
Path('ringcheck.cpp').write_text(s)
