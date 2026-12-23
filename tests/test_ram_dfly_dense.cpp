// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_dfly_dense.hpp"
#include <cassert>
#include <cstdio>
#include <map>
using namespace vegajet;
using namespace vegajet::ram::dfly;
struct Audit final : ImageSink {
    struct Part { size_t total=0,used=0; };
    std::map<std::string,Part> parts[3];
    bool put(unsigned r,const std::string& name,size_t off,size_t total,const void* p,size_t bytes) override {
        assert(r<3 && p && bytes && off+bytes<=total);
        auto& dst=parts[r][name];
        assert(off==dst.used && (!off || total==dst.total));
        dst.used+=bytes; dst.total=total;
        if (name=="2.sh2" || name=="2.sh2.s" || name=="eh" || name=="eh.s" || name=="freq" || name=="c.rest") {
            // Position-sensitive byte checksum for independent CPU comparison.
            uint32_t sum=0;
            auto b=static_cast<const unsigned char*>(p);
            for (size_t j=0;j<bytes;j++) sum+=uint32_t(j+1)*b[j];
            std::printf("check %u %s %zu %u\n",r,name.c_str(),off,sum);
        }
        return true;
    }
};
int main(int argc,char** argv) {
    SafetensorsSet st;
    Audit check;
    DenseImage image(st,check);
    assert(!image.layer(3) && !image.layer(0));
    if (argc!=2) return 0;
    assert(st.open(argv[1]));
    for (unsigned i=0;i<3;i++) assert(image.layer(i));
    assert(image.ends());
    for (unsigned r=0;r<3;r++) {
        size_t bytes=0,experts=0;
        for (auto& it:check.parts[r]) {
            assert(it.second.used==it.second.total);
            bytes+=it.second.used;
        }
        for (auto& row:inter) experts+=128*stride(row[r]);
        std::printf("DERIVED rank %u: dense %zu experts %zu total %zu\n",r,bytes,experts,bytes+experts);
    }
}
