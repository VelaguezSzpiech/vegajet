// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_engine.hpp"
#include "core/offload/ram_dfly_store.hpp"
#include <charconv>
#include <cstring>
using namespace vegajet::ds41_iq1m;
int main(int argc,char** argv) {
    if ((argc!=7 && argc!=9) || std::strcmp(argv[1],"--iq1m-ram")) {
        std::fprintf(stderr,"usage: ram_iq1m_dry --iq1m-ram SHARD1 PLACEMENT EXTERNAL_BYTES_0 EXTERNAL_BYTES_1 EXTERNAL_BYTES_2 [fp4|q2 DFLY_DIR]\n");
        return 2;
    }
    Sizes reserve{};
    for (unsigned r=0;r<3;r++) {
        auto p=argv[4+r],end=p+std::strlen(p);
        auto result=std::from_chars(p,end,reserve[r]);
        if (result.ec!=std::errc{} || result.ptr!=end) return 2;
    }
    if (argc==9) {
        std::string mode=argv[7];
        if (mode!="fp4" && mode!="q2") return 2;
        vegajet::SafetensorsSet st;
        vegajet::ram::dfly::Store store;
        if (!st.open(argv[8]) || !store.plan(st,mode=="fp4")) return 1;
        for (unsigned r=0;r<3;r++) {
            size_t n=store.bytes()[r];
            if (!reserve[r] || reserve[r]>RamImage::limit-n) return 1;
            std::fprintf(stderr,"DERIVED rank=%u draft=%zu external_without_draft=%zu\n",r,n,reserve[r]);
            reserve[r]+=n;
        }
    }
    GgufShardSet g;
    RamImage image;
    std::string err;
    if (!verified_open(g,argv[2],err) || !image.build(g,argv[3],reserve)) {
        std::fprintf(stderr,"refused: %s\n",err.empty()?"metadata, placement or budget":err.c_str());
        return 1;
    }
    Sizes hot;
    std::vector<vegajet::ram::Slot> slots;
    if (!image.bind({4096,4096,4096},hot,slots)) return 1;
    for (unsigned r=0;r<3;r++) std::printf("DERIVED rank=%u rolling_slots=%zu\n",r,
        size_t(std::count_if(slots.begin(),slots.end(),[r](auto s){return s.rank==r && s.safe_tokens!=SIZE_MAX;})));
}
