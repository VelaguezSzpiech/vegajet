// SPDX-License-Identifier: AGPL-3.0-only
// Same deterministic inputs for the CPU-only fixture writer and Card-0 test.
#include "fitq_t3.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {
using Clock=std::chrono::steady_clock;
using Bytes=std::vector<uint8_t>;
struct Case { int n,k; bool weighted; };


struct Input {
    std::vector<float> x,h;
    explicit Input(Case c):x(c.n*c.k) {
        uint32_t s=0x9e3779b9u+c.n;
        auto sample=[&] {
            s^=s<<13; s^=s>>17; s^=s<<5;
            return float(int(s&65535)-32768)*0x1p-16f;
        };
        for(auto& v:x) v=sample();
        if(c.weighted) for(int b=0;b<c.k/16;b++) for(int i=0;i<16;i++) for(int j=0;j<=i;j++)
            h.push_back(i==j?1.f+sample():sample()*0.25f);
    }
    void encode(Case c,bool accelerated,Bytes& bytes) const {
        fitq_t3::encode(x,c.n,c.k,c.weighted?&h:nullptr,bytes,nullptr,accelerated);
    }
};

void compare(const Bytes& ref,const Bytes& got) {
    if(got.size()!=ref.size()) throw std::runtime_error("image length mismatch");
    auto diff=std::mismatch(ref.begin(),ref.end(),got.begin());
    if(diff.first!=ref.end()) {
        std::fprintf(stderr,"first mismatch @ byte %td: expected %02x got %02x\n",
                     diff.first-ref.begin(),*diff.first,*diff.second);
        throw std::runtime_error("FITQ bytes differ");
    }
}
}

int main(int argc,char** argv) try {
    int width=768;
    bool weighted=true;
    int arg=1;
    while(arg<argc) {
        if(!std::strcmp(argv[arg],"--wide")) width=2304;
        else if(!std::strcmp(argv[arg],"--plain")) weighted=false;
        else break;
        ++arg;
    }
    Case routed[]={{5120,width,false},{width,5120,weighted}};
#ifdef FITQ_WRITE_REFERENCE
    if(argc!=arg+1) throw std::runtime_error("usage: fitq_gpu_reference [--wide] [--plain] FILE");
    std::ofstream out(argv[arg],std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    for(auto c:routed) {
        Bytes ref;
        Input(c).encode(c,false,ref);
        out.write(reinterpret_cast<const char*>(ref.data()),ref.size());
    }
    out.close();
#else
    std::ifstream cache;
    if(argc==arg+2 && !std::strcmp(argv[arg],"--reference")) {
        cache.open(argv[arg+1],std::ios::binary);
        cache.exceptions(std::ios::badbit|std::ios::failbit);
    } else if(argc!=arg) throw std::runtime_error("usage: bench_fitq_gpu [--wide] [--plain] [--reference FILE]");
#ifdef FITQ_EMULATE
    for(auto c:{Case{128,128,false},Case{128,256,true},Case{256,128,true}}) {
        Input in(c);
        for(int variant=0;variant<3;variant++) {
            if(variant==1) std::fill(in.x.begin(),in.x.end(),0.f);
            if(variant==2) { in.x[0]=4; in.x.back()=-1; }
            Bytes ref,got;
            in.encode(c,false,ref);
            in.encode(c,true,got);
            compare(ref,got);
        }
    }
    std::puts("CPU emulation: 9 edge cases match");
    if(!cache.is_open()) return 0;
#else
    fitq_t3::init_gpu(1);
    // Do not extrapolate cold shortlist construction or module loading
    // 18,744 times. Include a small, live CPU comparison even with a cache.
    Case small{128,128,weighted};
    Input warm(small);
    Bytes cpu,gpu;
    warm.encode(small,false,cpu);
    warm.encode(small,true,gpu);
    compare(cpu,gpu);
#endif
    double total=0;
    for(auto c:routed) {
        Input in(c);
        Bytes ref,got;
        if(cache.is_open()) {
            ref.resize(size_t(c.n)*c.k/8*3+c.n*2);
            cache.read(reinterpret_cast<char*>(ref.data()),ref.size());
        } else in.encode(c,false,ref);
        auto start=Clock::now();
        in.encode(c,true,got);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        compare(ref,got);
        std::printf("%dx%d %s: %zu bytes identical, %.3f ms/matrix\n",c.n,c.k,c.weighted?"VJH1":"plain",got.size(),ms);
        total+=ms*(c.k==5120?2:1);
    }
    if(cache.is_open() && cache.peek()!=EOF) throw std::runtime_error("trailing reference bytes");
#ifndef FITQ_EMULATE
    double minutes=total*6248/60000;
    std::printf("18744 matrices (1 down + 2 gate/up): %.2f min Card-0, %.2f min ideal 3-card; "
                "single-shot encode incl. staging, excl. disk and source decode\n",minutes,minutes/3);
#endif
#endif
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"FITQ test: %s\n",e.what());
    return 1;
}
