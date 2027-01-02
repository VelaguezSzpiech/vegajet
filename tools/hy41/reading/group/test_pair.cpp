// SPDX-License-Identifier: AGPL-3.0-only
// Compile against tests/hy41_emu. Execute each actual HIP work item serially.
// This is a layout and FP32 ordering test, never a measurement of GPU speed.
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>
#include "module.hip"

namespace {
void require(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Aligned {
    size_t n;
    std::unique_ptr<float,decltype(&std::free)> p;
    explicit Aligned(size_t elements) :
        n(elements),p(static_cast<float*>(std::aligned_alloc(64,((n+15u)/16u)*64u)),std::free) {
        require(bool(p),"allocation");
        std::fill_n(p.get(),n,-99.0f);
    }
    uint64_t va(size_t off=0) { return reinterpret_cast<uint64_t>(p.get()+off); }
    float& operator[](size_t i) { return p.get()[i]; }
};

using Ids=std::vector<uint32_t>;
constexpr uint32_t experts=5, rowbytes=512*6*136;
constexpr size_t guard=32;
uint64_t cases=0, words=0, covered=0, saved=0, mutations=0, different=0, oracles=0;
std::mt19937 rng(0x48593431);

void masks() {
    for (unsigned n=1;n<=12;++n) for (unsigned bits=0;bits<1u<<n;++bits) {
        Ids ids(n), owners(n);
        for (unsigned k=0;k<n;++k) ids[k]=(bits>>k)&1u;
        for (unsigned t=0;t<n;++t) {
            const unsigned width=vj_r02_width(ids.data(),t,n);
            require(width<=2 && t+width<=n,"owner bounds");
            for (unsigned k=t;k<t+width;++k) {
                require(ids[k]==ids[t],"unlike expert pair");
                ++owners[k];
            }
            if (t+1<n && ids[t+1]==ids[t] && (!t || ids[t-1]!=ids[t]))
                require(width==2,"missed first pair");
        }
        for (auto k:owners) require(k==1,"overlap or orphan");
        ++covered;
    }
}

void weights(Ids& w,unsigned stride,unsigned base) {
    for (unsigned e=0;e<experts;++e)
        for (unsigned i=0;i<rowbytes;i+=136) {
            const unsigned p=(base+e*stride+i)/4;
            for (unsigned j=0;j<34;++j) w.at(p+j)=rng();
            const auto scale=static_cast<_Float16>((int(rng()%601)-300)/4096.f);
            w[p]=(w[p]&0xffff0000u)|std::bit_cast<uint16_t>(scale);
        }
}

template<bool down>
void grid(VjHy41ExpertArgs a, bool fresh) {
    for (uint32_t i=0;i<a.pad;++i) {
        blockIdx.x=a.pad-1-i;
        for (threadIdx.x=0;threadIdx.x<256;++threadIdx.x) {
            if constexpr (down) {
                if (fresh) vj_hy41_pre_down_iq4xs_v7_t2(a);
                else vj_dn_iq4_v7_body<2>(a);
            } else {
                if (fresh) vj_hy41_pre_up_iq4xs_v7_t2(a);
                else vj_up_iq4_v7_body<2>(a);
            }
        }
    }
}

void compare(Aligned& stock,Aligned& paired,size_t active) {
    require(stock.n==paired.n,"size");
    for (size_t i=0;i<stock.n;++i) {
        const auto a=std::bit_cast<uint32_t>(stock[i]);
        const auto b=std::bit_cast<uint32_t>(paired[i]);
        if (a!=b) {
            std::fprintf(stderr,"case=%llu offset=%zu expected=%08x actual=%08x\n",
                         (unsigned long long)cases,i,a,b);
            throw std::runtime_error("FP32 mismatch");
        }
        if (i<guard || i>=guard+active)
            require(stock[i]==-99.f,"guard or unallocated slot changed");
        else require(std::isfinite(stock[i]),"nonfinite output");
    }
    words+=active;
}

// Independent scalar IQ4_XS unpack and dot product. The device disassembly
// must separately show contracted FP32 multiply-adds, with no change of mode.
// No helper or quantization table is reused from either device implementation.
float scalar(const uint8_t* w,const float* x,unsigned token,unsigned blocks) {
    constexpr int iq[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    float total=0;
    for (unsigned i=0;i<blocks;++i,w+=136,x+=512) {
        const _Float16 d=std::bit_cast<_Float16>(uint16_t(w[0]+256u*w[1]));
        for (unsigned s=0;s<8;++s) {
            const int low=(w[4+s/2]>>(4*(s%2)))&15;
            const int high=(w[2+s/4]>>(2*(s%4)))&3;
            const float scale=float(d)*(low+16*high-32);
            float inner=0;
            for (unsigned j=0;j<4;++j)
                for (unsigned side=0;side<2;++side)
                    for (unsigned k=0;k<4;++k) {
                        const unsigned offset=j*4+k;
                        const auto nibble=(w[8+s*16+offset]>>(side*4))&15;
                        inner=std::fma(float(iq[nibble]),x[(s*32+side*16+offset)*2+token],inner);
                    }
            total=std::fma(scale,inner,total);
        }
    }
    return total;
}

template<bool down>
void oracle(const Ids& tasks,const uint8_t* w,unsigned stride,Aligned& x,
            Aligned& stock,Aligned& paired) {
    constexpr unsigned blocks=down ? 2 : 6, rows=down ? 1536 : 512;
    for (size_t t=0;t<tasks.size();++t)
        for (unsigned row:{0u,1u,63u,255u,256u,rows-1u})
            for (unsigned token=0;token<2;++token) {
                const auto ref=scalar(w+tasks[t]*stride+row*blocks*136u,
                                      x.p.get()+t*blocks*512u,token,blocks);
                const auto j=guard+t*rows*2+(down ? token*rows+row : row*2+token);
                const auto want=std::bit_cast<uint32_t>(ref);
                if (want!=std::bit_cast<uint32_t>(stock[j]) ||
                    want!=std::bit_cast<uint32_t>(paired[j])) {
                    std::fprintf(stderr,"cell=%llu offset=%zu fused=%08x stock=%08x paired=%08x\n",
                                 (unsigned long long)cases,j,want,std::bit_cast<uint32_t>(stock[j]),
                                 std::bit_cast<uint32_t>(paired[j]));
                    throw std::runtime_error("scalar FMA oracle mismatch");
                }
                ++oracles;
            }
}

// A larger, directly rebatched tile reads the same weights but changes the
// order of floating point operations. Preserve a demonstrable negative control.
template<int blocks>
void rebatched(uint64_t weight,Aligned& x) {
    constexpr unsigned cols=blocks*256u;
    Aligned y(cols*4);
    for (unsigned k=0;k<cols;++k)
        for (unsigned j=0;j<4;++j)
            y[k*4+j]=x[(j/2)*cols*2+k*2+(j%2)];
    for (int i=0;i<16;++i) {
        const uint64_t row=weight+i*blocks*136u;
        float a[4]{},b[4]{};
        vj_iq4_row_v7<2,blocks>(row,a,x.va());
        vj_iq4_row_v7<2,blocks>(row,a+2,x.va(cols*2));
        vj_iq4_row_v7<4,blocks>(row,b,y.va());
        for (unsigned j=0;j<4;++j) {
            different+=std::bit_cast<uint32_t>(a[j])!=std::bit_cast<uint32_t>(b[j]);
            ++mutations;
        }
    }
}

template<bool down>
void cell(const Ids& tasks,uint32_t pad,bool count_ptr,unsigned layout) {
    const bool joined=layout==2;
    const bool both=!down && layout!=0;
    const uint32_t stride=rowbytes*(joined ? 2 : 1)+(pad%3)*64;
    const uint32_t upper=joined ? rowbytes : experts*stride;
    const uint32_t stride2=joined ? stride : rowbytes+128;
    Ids w((upper+experts*stride2)/4,0u);
    weights(w,stride,0);
    if (both) weights(w,stride2,upper);
    const uint32_t count=tasks.size(), slots=count+2;
    constexpr uint32_t cols=down?512:1536, rows=down?1536:512;
    Aligned x(slots*2*cols),a(slots*2*rows+2*guard),b(a.n),c(a.n),d(a.n);
    for (size_t j=0;j<x.n;++j) x[j]=float(int(rng()%200001)-100000)/130933.f;
    const uint64_t start=reinterpret_cast<uint64_t>(w.data());
    VjHy41ExpertArgs k{};
    k.gate=start; k.gate_stride=stride; k.up=both ? start+upper : 0;
    k.up_stride=stride2; k.tasks=reinterpret_cast<uint64_t>(tasks.data());
    k.x=x.va(); k.y=a.va(guard); k.y2=c.va(guard);
    k.count=count_ptr?reinterpret_cast<uint64_t>(&count):0;
    k.n_tasks=count_ptr?slots:count; k.pad=pad;
    grid<down>(k,false);
    k.y=b.va(guard); k.y2=d.va(guard);
    grid<down>(k,true);
    const uint8_t* packed = reinterpret_cast<const uint8_t*>(w.data());
    oracle<down>(tasks,packed,stride,x,a,b);
    if (both) oracle<down>(tasks,packed+upper,stride2,x,c,d);
    compare(a,b,size_t(count)*rows*2);
    compare(c,d,both?size_t(count)*rows*2:0);
    if (count>=2) rebatched<down?2:6>(start,x);
    for (uint32_t i=0;i<count;++i)
        if (vj_r02_width(tasks.data(),i,count)==2) saved+=rowbytes*(both?2:1);
    ++cases;
}

} // namespace

int main() try {
    masks();
    unsigned idx=0;
    for (const Ids& ids:std::vector<Ids>{{},{2},{2,2},{0,1},{0,0,1,1,2,2},{4,4,4,4,4},
                                          {4,0,0,1,2,2,1,3,3,0},{0,1,2,3,4,4,1,1,1,1,0,0}}) {
        for (uint32_t pad:{1u,7u,128u}) {
            cell<false>(ids,pad,false,0);
            cell<false>(ids,pad,true,1);
            cell<false>(ids,pad,idx%2,2);
            cell<true>(ids,pad,(idx+1)%2,0);
            ++idx;
        }
    }
    require(different && saved && covered==8190 && cases==96,"unexercised branch");
    std::printf("PASS masks=%llu cells=%llu exact_fp32=%llu scalar_fma=%llu direct_t4_different=%llu/%llu "
                "logical_weight_bytes_elided=%llu\n",(unsigned long long)covered,
                (unsigned long long)cases,(unsigned long long)words,(unsigned long long)oracles,
                (unsigned long long)different,(unsigned long long)mutations,
                (unsigned long long)saved);
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
