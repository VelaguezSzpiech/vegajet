// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/cold_executor.hpp"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace vegajet;
using namespace vegajet::offload::cold;
static std::mt19937 rng(208);
static std::vector<uint8_t> weights(GgmlType type,size_t n) {
    auto t=ggml_type_traits(static_cast<uint32_t>(type));
    std::vector<uint8_t> w(n/t.block_elems*t.block_bytes);
    for(auto& v:w) v=uint8_t(rng());
    for(size_t b=0;b<w.size();b+=t.block_bytes) {
        uint16_t h=quant::f32_to_fp16(float(int(rng()%31)-15)/512);
        std::memcpy(w.data()+b,&h,2);
        if(type==GgmlType::Q4_K) { h=quant::f32_to_fp16(0.0005f); std::memcpy(w.data()+b+2,&h,2); }
    }
    return w;
}
template<class F> void invalid(F fn) {
    bool caught=false; try { fn(); } catch(const std::invalid_argument&) {caught=true;} assert(caught);
}
int main() {
    for(auto type:{GgmlType::Q4_K,GgmlType::Q8_0,GgmlType::Q4_0}) {
        for(size_t n:{size_t(256),size_t(512),size_t(4096),size_t(1<<20)}) for(int rep=0;rep<(n>4096?1:30);++rep) {
            auto w=weights(type,n); std::vector<float> x(n),decoded(n);
            for(auto& v:x) v=float(int(rng()%2001)-1000)/1000;
            assert(quant::unpack_quantized(type,w.data(),w.size(),decoded.data(),n,n));
            double reference=0,absolute=0;
            for(size_t i=0;i<n;++i) { reference+=double(decoded[i])*x[i]; absolute+=std::abs(double(decoded[i])*x[i]); }
            for(auto isa:{Isa::Scalar,Isa::Avx2,Isa::Avx512,Isa::Auto}) if(available(isa)) {
                float result=dot(type,w.data(),w.size(),x.data(),n,isa);
                assert(std::abs(result-reference)<=2e-5*absolute+1e-8);
            }
        }
        // Independent FFN oracle uses unpacked rows, not dot/gemv under test.
        const size_t d=256,f=256;
        auto g=weights(type,d*f),u=weights(type,d*f),down=weights(type,d*f);
        Matrix gm{type,g.data(),g.size(),f,d},um{type,u.data(),u.size(),f,d},dm{type,down.data(),down.size(),d,f};
        std::vector<float> x(d,0.001f),ref(d),hidden(f),row(d);
        std::vector<double> hidden_error(f),output_error(d);
        for(size_t i=0;i<f;++i) {
            double a=0,b=0,aa=0,bb=0;
            quant::unpack_quantized(type,g.data()+i*g.size()/f,g.size()/f,row.data(),d,d);
            for(size_t j=0;j<d;++j) { a+=double(row[j])*x[j]; aa+=std::abs(double(row[j])*x[j]); }
            quant::unpack_quantized(type,u.data()+i*u.size()/f,u.size()/f,row.data(),d,d);
            for(size_t j=0;j<d;++j) { b+=double(row[j])*x[j]; bb+=std::abs(double(row[j])*x[j]); }
            double silu=a/(1+std::exp(-a));
            hidden[i]=float(silu*b);
            // Propagate the documented per-dot sum-absolute bound through
            // SwiGLU (silu is 1.1-Lipschitz), then the down projection.
            hidden_error[i]=1.1*2e-5*aa*(std::abs(b)+2e-5*bb)+std::abs(silu)*2e-5*bb+1e-8;
        }
        for(size_t i=0;i<d;++i) {
            quant::unpack_quantized(type,down.data()+i*down.size()/d,down.size()/d,row.data(),f,f);
            double a=0;
            for(size_t j=0;j<f;++j) {
                a+=double(row[j])*hidden[j];
                output_error[i]+=std::abs(row[j])*(hidden_error[j]+2e-5*std::abs(hidden[j]));
            }
            ref[i]=float(a);
        }
        for(auto isa:{Isa::Scalar,Isa::Avx2,Isa::Avx512,Isa::Auto}) if(available(isa)) {
            auto got=ffn(gm,um,dm,x,isa);
            for(size_t i=0;i<d;++i) {
                if (!(std::abs(got[i]-ref[i])<output_error[i]+1e-7))
                    std::cerr<<"FFN mismatch type="<<int(type)<<" isa="<<int(isa)<<" row="<<i<<" got="<<got[i]<<" ref="<<ref[i]<<"\n";
                assert(std::abs(got[i]-ref[i])<output_error[i]+1e-7);
            }
        }
        invalid([&]{dot(type,g.data(),1,x.data(),d);});
        invalid([&]{dot(type,g.data(),g.size(),x.data(),d-1);});
        invalid([&]{auto bad=dm;bad.rows--;ffn(gm,um,bad,x);});
        invalid([&]{auto bad=gm;bad.bytes--;gemv(bad,x.data(),ref.data());});
    }
    if(!available(Isa::Avx512)) std::cout<<"SKIP AVX512: CPU lacks avx512f (target compiled)\n";
    PinnedRing ring(2,4); assert(ring.pinned());
    float data[]={1,2,3,4};
    assert(!ring.return_one([](auto,auto,auto){return true;}));
    for(uint64_t batch=0;batch<100;++batch) {
        assert(ring.push(batch*2,data,4)); assert(ring.push(batch*2+1,data,3));
        assert(!ring.push(999,data,1));
        assert(!ring.return_one([](auto,auto,auto){return false;})); assert(ring.size()==2);
        try {ring.return_one([](auto,auto,auto)->bool{throw std::runtime_error("copy failed");});} catch(const std::runtime_error&) {}
        assert(ring.size()==2);
        for(uint64_t j=0;j<2;++j) assert(ring.return_one([&](uint64_t id,const float* p,size_t n) {
            assert(id==batch*2+j && n==4-j && p[0]==1 && p[n-1]==float(n));return true;
        }));
        assert(!ring.size());
    }
    invalid([&]{ring.push(0,data,5);});
    invalid([]{PinnedRing bad(0,1);});
    std::cout<<"PASS cold scalar/SIMD dots, FFN, pinned FIFO ordering/backpressure\n";
}
