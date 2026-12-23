// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_dfly_launch.hpp"
#include <cassert>
using namespace vegajet;
using namespace ram::dfly;
struct Fake {
    unsigned packets=0,layer=0;
    bool fp=false,drain=false;
    bool drain_requested() const { return drain; }
    std::array<int,3> devices() const { return {}; }
    const char* get_kernel(unsigned,const char* name) { return name; }
    bool enqueue_kernel(unsigned r,const char& symbol,unsigned x,unsigned y,unsigned z,
                        unsigned bx,unsigned by,unsigned bz,const void* args,size_t bytes,bool barrier) {
        bool gu=!(packets%2);
        assert(r==packets/2 && barrier && bx==256 && by==1 && bz==1 && z==1);
        assert(x==(gu?24:6)*bx && y==(gu?inter[layer][r]:hidden)/64);
        assert(std::string(&symbol)==std::string("vj_dfly2_")+(fp?"fp4_":"q2_")+(gu?"gu":"down"));
        assert(bytes==(gu?sizeof(b6::Gu):sizeof(b6::Down)) && args);
        ++packets;
        return true;
    }
};
int main() {
    std::array<Jobs,3> jobs;
    Fake dev;
    for (unsigned l=0;l<3;l++) for (bool fp:{true,false}) {
        dev={0,l,fp};
        for (unsigned r=0;r<3;r++) {
            jobs[r].gu={16,20,24,28,32,36,40,44,48,52,inter[l][r],6};
            jobs[r].down={16,56,60,36,64,48,52,68,inter[l][r],6};
        }
        assert(stage_moe(dev,jobs,l,fp) && dev.packets==6);
        dev.packets=0; jobs[2].down.ids=20;
        assert(!stage_moe(dev,jobs,l,fp) && !dev.packets);
        jobs[2].down.ids=36; dev.drain=true;
        assert(!stage_moe(dev,jobs,l,fp) && !dev.packets);
    }
}
