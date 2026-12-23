// SPDX-License-Identifier: AGPL-3.0-only
// Compile once per VJ_IQ_TYPE with upstream ggml-quants.c. Exercise the real HIP
// lane body with each basis vector: cancellation cannot hide a swapped trit/sign.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include "ggml-quants.h"
#if (defined(VJ_IQ_OP) && VJ_IQ_OP == 1) || defined(VJ_IQ_TEST_GU)
// Compile Down or -DVJ_IQ_TEST_GU with -Itests/iq_dense_host -Wno-attributes to run the
// complete paired launch. Emulate the one barrier by finishing all stripes.
#define VJ_DENSE_HOST_CHECK
#define __shared__ static
#define __syncthreads() do { if (tid==255) for (unsigned i=0;i<255;++i) init(lut,i); } while (0)
#else
#define VJ_IQ_CPU_CHECK 1
#define __device__
#define __forceinline__ inline
#endif
#define __popc __builtin_popcount
#include "ops/kernels/vj_ds41_iq1m_m1_f32.hip"
#include "ops/kernels/vj_ds41_iq1m_typed.hpp"

#if VJ_IQ_TYPE == 19
using Block=block_iq1_s;
constexpr auto decode=dequantize_row_iq1_s;
#elif VJ_IQ_TYPE == 29
using Block=block_iq1_m;
constexpr auto decode=dequantize_row_iq1_m;
#elif VJ_IQ_TYPE == 16
using Block=block_iq2_xxs;
constexpr auto decode=dequantize_row_iq2_xxs;
#elif VJ_IQ_TYPE == 17
using Block=block_iq2_xs;
constexpr auto decode=dequantize_row_iq2_xs;
#else
using Block=block_iq2_s;
constexpr auto decode=dequantize_row_iq2_s;
#endif
#ifdef VJ_IQ_TEST_GU
// Run the actual paired stream traversal, not just the per-block basis.
static void paired_rows(const Lut&,std::mt19937& rng) {
    constexpr unsigned rows=16,n=20;
    Block weights[2][rows*n];
    alignas(16) float x[5120],w[5120];
    for (auto& f:x) f=(int(rng()%2000001)-1000000)/1000000.f;
    IqSlotDesc desc[2]{};
    desc[1].inter=rows;
    desc[1].gate_ptr=uintptr_t(weights[0]);
    desc[1].up_ptr=uintptr_t(weights[1]);
    float out[2*rows+1];
    const IqGuM1F32Args a{uintptr_t(desc),uintptr_t(x),uintptr_t(out),256*n,2,rows,2.f,kAbiMagic,0};
    double err=0,norm=0;
    for (unsigned trial=0;trial<32;++trial) {
        for (auto& projection:weights) for (auto& b:projection) {
            auto p=reinterpret_cast<unsigned char*>(&b);
            for (unsigned j=0;j<kBlkBytes;++j) p[j]=rng();
#if VJ_IQ_TYPE == 29
            for (unsigned j=0;j<4;++j) p[49+2*j]=(p[49+2*j]&15)|(((0x1c00>>(4*j))&15)<<4);
#else
            p[1]=VJ_IQ_TYPE==19 ? 0x1c : 0x0c;
#endif
        }
        for (auto& v:out) v=123.f;
        for (unsigned g=0;g<=rows/8;++g) {
            blockIdx={g,1};
            for (int i=255;i>=0;--i) { stage=0; threadIdx.x=i; GU(a); }
        }
        for (unsigned r=0;r<rows;++r) {
            assert(out[r]==123.f);
            double dot[2]{};
            for (unsigned k=0;k<2;++k) {
                decode(weights[k]+r*n,w,n*256);
                for (unsigned j=0;j<n*256;++j) dot[k]+=double(w[j])*x[j];
            }
            const double ref=swiglu(float(dot[0]),float(dot[1]),a.clamp);
            const double delta=ref-out[rows+r];
            err+=delta*delta;
            norm+=ref*ref;
        }
        assert(out[rows*2]==123.f);
    }
    const double rel=std::sqrt(err/norm);
    assert(rel<1e-6);
    std::printf("MEASURED PASS GU launch type=%u ggml rel=%.3g\n",VJ_IQ_TYPE,rel);
}
#elif defined(VJ_DENSE_HOST_CHECK)
static void paired_rows(const Lut& lut,std::mt19937& rng) {
    constexpr unsigned max_rows=48;
    IqSlotDesc desc[6]{};
    Block weights[6][max_rows*4];
    alignas(16) float x[6][1024];
    for (unsigned i=0;i<6;++i) {
        desc[i].inter=256*(2+i%3);
        desc[i].weight=(i+1)/32.f;
        desc[i].down_ptr=uintptr_t(weights[i]);
        for (auto& f:x[i]) f=(int(rng()%2049)-1024)/1024.f;
        for (auto& b:weights[i]) {
            auto p=reinterpret_cast<unsigned char*>(&b);
            for (unsigned j=0;j<kBlkBytes;++j) p[j]=rng();
#if VJ_IQ_TYPE == 29
            for (unsigned j=0;j<4;++j) p[49+2*j]=(p[49+2*j]&15)|0x30;
#else
            p[1]=0x30;
#endif
        }
    }
    for (unsigned rows:{1u,7u,8u,9u,16u,24u,47u,48u}) for (unsigned slots=1;slots<=6;++slots)
        for (unsigned add:{0u,1u}) {
            float y[max_rows+1];
            for (auto& f:y) f=1.f;
            IqDownM1F32Args a{uintptr_t(desc),uintptr_t(x),uintptr_t(y),rows,slots,add,1024,kAbiMagic,0};
            for (unsigned g=0;g<(rows+7)/8;++g) {
                blockIdx.x=g;
                for (int tid=255;tid>=0;--tid) {
                    stage=0; threadIdx.x=tid; DOWN(a);
                }
            }
            for (unsigned r=0;r<rows;++r) {
                float total[32]{};
                for (unsigned i=0;i<slots;++i) for (unsigned t=0;t<32;++t) {
                    float acc=0;
                    const unsigned n=desc[i].inter/256;
                    for (unsigned b=0;b<n;++b)
                        acc=eval(reinterpret_cast<Bytes>(weights[i]+r*n+b),lut,t,
                                 load_x(x[i]+256*b+8*t),acc);
                    total[t]=fmaf(desc[i].weight,acc,total[t]);
                }
                for (unsigned d=16;d;d/=2) for (unsigned t=0;t<d;++t) total[t]+=total[t+d];
                assert(y[r]==total[0]+add);
            }
            for (unsigned r=rows;r<=max_rows;++r) assert(y[r]==1.f);
        }
}
#endif
int main() {
#if VJ_IQ_TYPE == 19
    // CPU emulation reads four bytes directly. Check that the device
    // descriptor actually maps each to the corresponding output.
    for (unsigned j=0;j<4;++j) assert(((kTritDescriptor>>(3*j))&7u)==4+j);
#endif
    static_assert(sizeof(Block)==kBlkBytes);
    Lut lut{};
    for (unsigned i=0;i<256;++i) init(lut,i);
    std::mt19937 rng(1214);
#ifdef VJ_DENSE_HOST_CHECK
    paired_rows(lut,rng);
#endif
    double err=0,norm=0;
    unsigned count=0;
    for (unsigned n:{2u,3u,4u,20u}) for (unsigned trial=0;trial<256;++trial) {
        Block blocks[40];
        alignas(16) float x[5120], w[5120];
        for (unsigned b=0;b<n;++b) {
            auto p=reinterpret_cast<unsigned char*>(&blocks[b]);
            for (unsigned j=0;j<kBlkBytes;++j) p[j]=rng();
            uint16_t scale=0x2000+(rng()%0x1800);
#if VJ_IQ_TYPE == 29
            for (unsigned j=0;j<4;++j)
                p[49+2*j]=(p[49+2*j]&15)|(((scale>>(4*j))&15)<<4);
#else
            std::memcpy(p,&scale,2);
#endif
        }
        std::memcpy(blocks+n,blocks,n*sizeof(Block));
        std::memset(blocks,0,n*sizeof(Block));
        decode(blocks+n,w,n*256);
        double ref=0;
        for (unsigned j=0;j<n*256;++j) {
            x[j]=(int(rng()%2049)-1024)/1024.f;
            ref+=double(x[j])*w[j];
        }
        float lanes[32]{};
        for (unsigned t=0;t<32;++t) for (unsigned b=0;b<n;++b) {
            auto p=reinterpret_cast<Bytes>(blocks+n+b);
            unsigned start=b*256+t*8;
            for (unsigned j=0;j<8;++j) {
                X8 one{};
                one.x[j]=1;
                float got=eval(p,lut,t,one,0);
                assert(!std::memcmp(&got,&w[start+j],4));
                float odd=eval(reinterpret_cast<Bytes>(blocks),lut,t,one,0,(n+b)*kBlkBytes);
                assert(!std::memcmp(&odd,&w[start+j],4));
                ++count;
            }
            lanes[t]=eval(p,lut,t,load_x(x+start),lanes[t]);
        }
        for (unsigned d=16;d;d/=2) for (unsigned t=0;t<d;++t) lanes[t]+=lanes[t+d];
        err+=(lanes[0]-ref)*(lanes[0]-ref);
        norm+=ref*ref;
    }
    assert(std::sqrt(err/norm)<1e-6);
    std::printf("MEASURED PASS type=%u ggml bitwise=%u dot_rel=%.3g\n",VJ_IQ_TYPE,count,std::sqrt(err/norm));
}
