// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/cold_executor.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
using namespace vegajet;
using namespace vegajet::offload::cold;
int main() {
    constexpr size_t n=1<<20, repeats=100;
    volatile float sink=0;
    for(auto type:{GgmlType::Q4_K,GgmlType::Q8_0,GgmlType::Q4_0}) {
        const auto t=ggml_type_traits(static_cast<uint32_t>(type));
        std::vector<uint8_t> w(n/t.block_elems*t.block_bytes,0x55);
        uint16_t h=quant::f32_to_fp16(0.001f);
        for(size_t b=0;b<w.size();b+=t.block_bytes) {
            std::memcpy(w.data()+b,&h,2);
            if(type==GgmlType::Q4_K) std::memcpy(w.data()+b+2,&h,2);
        }
        std::vector<float> x(n,0.01f);
        for(auto isa:{Isa::Scalar,Isa::Avx2,Isa::Avx512}) {
            if(!available(isa)) continue;
            sink=dot(type,w.data(),w.size(),x.data(),n,isa);
            auto start=std::chrono::steady_clock::now();
            for(size_t i=0;i<repeats;++i) sink=dot(type,w.data(),w.size(),x.data(),n,isa);
            double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::cout<<t.name<<" ISA="<<int(isa)<<" compressed-weight GB/s="<<double(w.size())*repeats/sec/1e9
                     <<" weight+activation GB/s="<<double(w.size()+n*sizeof(float))*repeats/sec/1e9<<" checksum="<<sink<<"\n";
        }
    }
}
