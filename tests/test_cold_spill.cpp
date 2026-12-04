// SPDX-License-Identifier: AGPL-3.0-only
#include "core/hsaco_gate.hpp"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
using namespace vegajet;
namespace {
struct Mp {
    std::vector<uint8_t> v;
    void str(const std::string& s) {
        assert(s.size()<256);
        if(s.size()<32) v.push_back(0xa0|s.size()); else {v.push_back(0xd9);v.push_back(uint8_t(s.size()));}
        v.insert(v.end(),s.begin(),s.end());
    }
    void field(const char* key,uint8_t value) {str(key);v.push_back(value);}
};
void put(std::vector<uint8_t>& v,size_t at,uint64_t value,size_t bytes) {
    for(size_t i=0;i<bytes;++i) v.at(at+i)=uint8_t(value>>(i*8));
}
std::vector<uint8_t> elf(uint8_t scratch,uint8_t sgpr,uint8_t vgpr,bool omit=false,const char* name="cold_test") {
    Mp m; m.v.push_back(0x81);m.str("amdhsa.kernels");m.v.push_back(0x91);m.v.push_back(omit?0x83:0x84);
    m.str(".name");m.str(name);
    if(!omit) m.field(".private_segment_fixed_size",scratch);
    m.field(".sgpr_spill_count",sgpr);m.field(".vgpr_spill_count",vgpr);
    size_t note_size=(20+m.v.size()+3)&~size_t(3), shoff=64+note_size;
    std::vector<uint8_t> v(shoff+128);
    std::memcpy(v.data(),"\177ELF",4);v[4]=2;v[5]=1;put(v,18,224,2);
    put(v,40,shoff,8);put(v,58,64,2);put(v,60,2,2);
    put(v,64,7,4);put(v,68,m.v.size(),4);put(v,72,32,4);std::memcpy(v.data()+76,"AMDGPU",7);
    std::memcpy(v.data()+84,m.v.data(),m.v.size());
    put(v,shoff+64+4,7,4);put(v,shoff+64+24,64,8);put(v,shoff+64+32,note_size,8);
    return v;
}
bool check(const std::vector<uint8_t>& e,std::string& why) {
    why.clear(); return gate::validate_load_no_spill(e.data(),e.size(),&why);
}
}
int main() {
    unsetenv("VJ_ALLOW_SPILLS");std::string why;
    auto clean=elf(0,0,0); assert(check(clean,why));
    for(auto spilling:{elf(16,0,0),elf(0,2,0),elf(0,0,1)}) {
        assert(!check(spilling,why) && why.find("cold_test")!=std::string::npos);
        setenv("VJ_ALLOW_SPILLS","true",1); assert(!check(spilling,why));
        setenv("VJ_ALLOW_SPILLS","1",1); assert(check(spilling,why));
        unsetenv("VJ_ALLOW_SPILLS");
    }
    // Lane-only SGPR spill waiver: only the named frozen-oracle kernel, and only with 0 B scratch and no VGPR spill.
    const char* waived="ornith_vocab_argmax_q4a8_batch16_kernel";
    assert(check(elf(0,100,0,false,waived),why));
    assert(!check(elf(4,100,0,false,waived),why) && why.find(waived)!=std::string::npos);
    assert(!check(elf(0,100,1,false,waived),why));
    assert(!check(elf(16,0,0,false,waived),why));
    assert(!check(elf(0,100,0,false,"ornith_vocab_argmax_q4a8_batch16"),why));
    // Missing/truncated metadata, wrong machine, wrapping section offsets and
    // maximum note lengths must refuse even with the spill override enabled.
    setenv("VJ_ALLOW_SPILLS","1",1);
    assert(!check(elf(0,0,0,true),why));
    auto broken=clean;broken.resize(80);assert(!check(broken,why));
    broken=clean;put(broken,40,UINT64_MAX,8);assert(!check(broken,why));
    broken=clean;put(broken,64,UINT32_MAX,4);assert(!check(broken,why));
    broken=clean;put(broken,18,62,2);assert(!check(broken,why));
    // Claim a second map field after exact metadata end: no silent partial map.
    broken=clean;broken[84]=0x82;assert(!check(broken,why));
    unsetenv("VJ_ALLOW_SPILLS");
    // Build-time gate: an SGPR or VGPR spill fails check_code_object_file (not only the loader), override or not.
    auto gate_fails=[](const std::vector<uint8_t>& e,const char* needle) {
        const std::string p=std::string(std::getenv("TMPDIR")?std::getenv("TMPDIR"):"/tmp")+"/vj_cold_spill_gate.hsaco";
        { std::ofstream f(p,std::ios::binary); f.write(reinterpret_cast<const char*>(e.data()),std::streamsize(e.size())); }
        const auto rep=gate::check_code_object_file(p);
        std::remove(p.c_str());
        bool hit=false; for(const auto& m:rep.failures) hit=hit||m.find(needle)!=std::string::npos;
        return !rep.ok && hit;
    };
    assert(gate_fails(elf(0,2,0),"sgpr_spill_count=2"));
    assert(gate_fails(elf(0,0,1),"vgpr_spill_count=1"));
    assert(!gate_fails(elf(0,100,0,false,waived),"spill_count"));
    std::cout<<"PASS zero-spill ELF preflight, SGPR/VGPR/scratch, strict override, lane-only SGPR waiver, malformed ELF, "
               "build-gate SGPR/VGPR spill\n";
}
