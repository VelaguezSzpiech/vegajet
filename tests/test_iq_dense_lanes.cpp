// SPDX-License-Identifier: AGPL-3.0-only
// g++ -I. -Itests/iq_dense_host -Wno-attributes plus ggml headers and ggml-quants.o.
// Repeat with -DVJ_TEST_ROUTER to test the BF16 TU. No HIP runtime.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "ggml-quants.h"
#include "ggml-impl.h"
#define VJ_DENSE_HOST_CHECK
#ifdef VJ_TEST_ROUTER
#include "ops/kernels/vj_ds41_iq1m_dense.hip"
#else
#include "ops/kernels/vj_ds41_iq1m_dense_f32.hip"
#endif

static std::mt19937 rng(1214);
template<unsigned rows=9>
static void run(unsigned cols, bool q5, unsigned reps, bool qa64=false) {
    constexpr unsigned tokens=2;
#ifdef VJ_TEST_ROUTER
    const unsigned stride=2*cols;
    using Args=DenseBf16Args;
#else
    const unsigned stride=cols/256*(q5?176:272);
    using Args=DenseF32Args;
#endif
    const unsigned groups=q5?3:1, xs=groups*cols+4, ys=groups*rows+1;
    std::vector<uint32_t> w(groups*rows*stride/4);
    std::vector<float> x(xs*tokens), y(ys*tokens), ref(groups*rows*cols);
    Args a{};
    a.w_ptr=uintptr_t(w.data()); a.x_f32=uintptr_t(x.data()); a.y_out=uintptr_t(y.data());
    a.rows=rows; a.cols=cols; a.m_tokens=tokens; a.x_stride=xs; a.y_stride=ys; a.abi=kDenseAbiMagic;
#ifndef VJ_TEST_ROUTER
    assert(!qa64 || (!q5 && cols==5120));
    a.n_groups=qa64 ? 0x80000001u : groups;
#endif
    double err=0,norm=0;
    for (unsigned it=0;it<reps;++it) {
        for (auto& u:w) u=rng();
#ifdef VJ_TEST_ROUTER
        for (auto& u:w) u=(u&0x87ff87ffu)|0x38003800u;
        for (unsigned k=0;k<ref.size();++k) {
            ggml_bf16_t v; std::memcpy(&v,(char*)w.data()+2*k,2);
            ref[k]=GGML_BF16_TO_FP32(v);
        }
        auto project=vj_ds41_iq1m_dense_bf16;
#else
        auto p=reinterpret_cast<unsigned char*>(w.data());
        for (unsigned i=0;i<4*w.size();i+=q5?176:34) {
            p[i+1]=0x20+rng()%24;
            if (q5) p[i+3]=0x20+rng()%24;
        }
        if (q5) dequantize_row_q5_K((block_q5_K*)p,ref.data(),ref.size());
        else dequantize_row_q8_0((block_q8_0*)p,ref.data(),ref.size());
        auto project=q5?vj_ds41_iq1m_dense_q5k_f32:vj_ds41_iq1m_dense_q8_0_f32;
#endif
        for (unsigned pass=0;pass<=cols;++pass) {
            const bool dot=pass==cols;
            a.add_to_out=dot;
            for (unsigned k=0;k<x.size();++k)
                x[k]=dot?(int(rng()%2049)-1024)/1024.f:float(k%xs%cols==pass);
            std::fill(y.begin(),y.end(),1.f);
            for (unsigned site=0;site<tokens*groups;++site)
                for (unsigned b=0;b<(qa64 ? (rows+3)/4 : (rows+7)/8);++b) {
                    blockIdx={b,site};
                    for (int tid=255;tid>=0;--tid) {
                        threadIdx.x=tid; stage=0; project(a);
                    }
                }
#ifndef VJ_TEST_ROUTER
            if (q5 && dot) {
                // Reinterpret groups 0 and 1 as gate/up, sharing group 0 input.
                std::vector<float> gu(tokens*ys), up(tokens*ys);
                DenseQ5kGuF32Args g{};
                g.gate_ptr=a.w_ptr; g.up_ptr=a.w_ptr+rows*stride;
                g.x_f32=a.x_f32; g.y_out=uintptr_t(gu.data());
                g.rows=rows; g.cols=cols; g.m_tokens=tokens;
                g.x_stride=xs; g.y_stride=ys; g.abi=kDenseAbiMagic; g.clamp=2;
                Args single=a; single.n_groups=1; single.add_to_out=0;
                std::vector<float> gate(tokens*ys);
                for (unsigned t=0;t<tokens;++t) {
                    // Finish each launch before reusing the shuffle scratch.
                    for (int launch=0;launch<3;launch++) for (int tid=int((rows+7)/8)*256-1;tid>=0;--tid) {
                        blockIdx={unsigned(tid)/256,t}; threadIdx.x=tid%256; stage=0;
                        if (!launch) vj_ds41_iq1m_dense_q5k_gu_f32(g);
                        else {
                            single.w_ptr=launch==1 ? g.gate_ptr : g.up_ptr;
                            single.y_out=uintptr_t(launch==1 ? gate.data() : up.data());
                            project(single);
                        }
                    }
                    for (unsigned i=t*ys;i<t*ys+rows;++i)
                        assert(gu[i]==clamped_swiglu(gate[i],up[i],g.clamp));
                }
            }
#endif
            for (unsigned t=0;t<tokens;++t) {
                assert(y[t*ys+groups*rows]==1.f);
                for (unsigned i=0;i<groups*rows;++i) {
                    float got=y[t*ys+i];
                    if (!dot) { assert(!std::memcmp(&got,&ref[i*cols+pass],4)); continue; }
#ifndef VJ_TEST_ROUTER
                    if (q5) {
                        // Original half-wave accumulation and xor tree, including
                        // the add-to-output epilogue. Exercise non-one-hot inputs.
                        float lane[32]{};
                        for (unsigned j=0;j<32;j++) for (unsigned b=0;b<cols/256;b++)
                            lane[j]=eval_q5k_blk8_f32(p+i*stride,b*176,
                                load_x(x.data()+t*xs+i/rows*cols,b,j),j/4,j%4,lane[j]);
                        for (unsigned d=16;d;d/=2) for (unsigned j=0;j<d;j++) lane[j]+=lane[j+d];
                        float oracle=1.f+lane[0];
                        assert(!std::memcmp(&got,&oracle,sizeof got));
                    } else {
                        // Q8_0 original chain: one 8-value dot per lane,
                        // apply block scale only after the eighth MAC.
                        float lane[32]{};
                        const auto* row=reinterpret_cast<const block_q8_0*>(p+i*stride);
                        for (unsigned j=0;j<32;j++) for (unsigned b=0;b<cols/256;b++) {
                            const auto& v=row[b*8+j/4];
                            float d=0;
                            for (unsigned k=0;k<8;k++)
                                d=std::fma(float(v.qs[8*(j%4)+k]),x[t*xs+b*256+j*8+k],d);
                            lane[j]=std::fma(GGML_FP16_TO_FP32(v.d),d,lane[j]);
                        }
                        for (unsigned d=16;d;d/=2) for (unsigned j=0;j<d;j++) lane[j]+=lane[j+d];
                        const float oracle=1.f+lane[0];
                        assert(!std::memcmp(&got,&oracle,sizeof got));
                    }
#endif
                    double sum=1;
                    for (unsigned j=0;j<cols;++j) sum+=double(x[t*xs+i/rows*cols+j])*ref[i*cols+j];
                    err+=(sum-got)*(sum-got); norm+=sum*sum;
                }
            }
        }
    }
    assert(std::sqrt(err/norm)<1e-6);
    std::printf("MEASURED PASS cols=%u row_bytes=%u bitwise=%u dot_rel=%.3g\n",cols,stride,cols*groups*rows*reps,std::sqrt(err/norm));
}
#ifndef VJ_TEST_ROUTER
// Compare the optional one-wave-per-row grid with the ggml-checked
// legacy grid. Include an extra row, nontrivial strides, and an unclamped pass.
static void full_gu() {
    constexpr unsigned cols=5120, rows=769, xs=cols+4, ys=rows+3, size=rows*(cols/256)*176;
    std::vector<uint32_t> w(2*size/4);
    for (auto& u:w) u=rng();
    for (unsigned i=0;i<w.size();i+=44) w[i]=0x18001800u|(w[i]&0x03ff03ffu);
    std::vector<float> x(2*xs), y(2*ys), ref(2*ys);
    for(auto& v:x) v=(int(rng()%2049)-1024)/1024.f;
    DenseQ5kGuF32Args g{};
    g.gate_ptr=uintptr_t(w.data()); g.up_ptr=g.gate_ptr+size; g.x_f32=uintptr_t(x.data());
    g.rows=rows; g.cols=cols; g.m_tokens=2; g.x_stride=xs; g.y_stride=ys; g.abi=kDenseAbiMagic;
    for(float clamp:{0.f,2.f}) {
        g.clamp=clamp;
        for(unsigned n:{8u,4u}) {
            auto& out=n==8 ? ref : y;
            std::fill(out.begin(),out.end(),n==8 ? 99.f : -99.f);
            g.pad0=n==8 ? 0 : 4; g.y_out=uintptr_t(out.data());
            for(unsigned t=0;t<2;t++) for(unsigned b=0;b<(rows+n-1)/n;b++) {
                blockIdx={b,t};
                for(int i=255;i>=0;i--) {
                    threadIdx.x=i; stage=0; vj_ds41_iq1m_dense_q5k_gu_f32(g);
                }
            }
        }
        for(unsigned t=0;t<2;t++) {
            assert(!std::memcmp(y.data()+t*ys,ref.data()+t*ys,rows*sizeof(float)));
            for(unsigned i=rows;i<ys;i++) assert(y[t*ys+i]==-99.f);
        }
    }
    std::puts("MEASURED PASS full GU bitwise 769 rows, two tokens, two clamps");
}
// Exercise the real short/wide grid, including a ragged final group,
// against ggml one-hot bits and the independent half-wave FP32 order.
static void wide_grid(unsigned cols) {
    constexpr unsigned rows=8193;
    unsigned stride=cols/256*176;
    std::vector<uint32_t> words(rows*stride/4);
    for(auto& u:words) u=rng();
    auto* p=reinterpret_cast<unsigned char*>(words.data());
    for(unsigned b=0;b<rows*stride;b+=176) {
        p[b+1]=0x20+rng()%24;
        p[b+3]=0x20+rng()%24;
    }
    std::vector<float> x(cols), y(rows+1), ref(cols);
    DenseF32Args a{};
    a.w_ptr=uintptr_t(p); a.x_f32=uintptr_t(x.data()); a.y_out=uintptr_t(y.data());
    a.rows=rows; a.cols=cols; a.m_tokens=1; a.n_groups=1; a.abi=kDenseAbiMagic;
    auto launch=[&](unsigned g) {
        blockIdx={g,0};
        for(int i=255;i>=0;i--) { threadIdx.x=i; stage=0; vj_ds41_iq1m_dense_q5k_f32(a); }
    };
    for(unsigned row:{0u,19u,31u,rows-1}) {
        dequantize_row_q5_K(reinterpret_cast<block_q5_K*>(p+row*stride),ref.data(),cols);
        for(unsigned j=0;j<cols;j++) {
            x[j]=1.f; launch(row/(cols==2048 ? 8 : 16)); x[j]=0.f;
            assert(!std::memcmp(&ref[j],&y[row],4));
        }
    }
    a.add_to_out=1;
    for(auto& v:x) v=(int(rng()%2049)-1024)/1024.f;
    std::fill(y.begin(),y.end(),1.f);
    for(unsigned g=0;g<(rows+7)/8;g++) launch(g);
    assert(y[rows]==1.f);
    for(unsigned r=0;r<rows;r++) {
        float lane[32]{};
        for(unsigned l=0;l<32;l++) for(unsigned b=0;b<cols/256;b++)
            lane[l]=eval_q5k_blk8_f32(p+r*stride,176*b,load_x(x.data(),b,l),l/4,l%4,lane[l]);
        for(unsigned d=16;d;d/=2) for(unsigned j=0;j<d;j++) lane[j]+=lane[j+d];
        const float oracle=1.f+lane[0];
        assert(!std::memcmp(&oracle,&y[r],4));
    }
    std::printf("MEASURED PASS wide cols=%u onehot=%u bitwise_rows=%u\n",cols,4*cols,rows);
}
#endif
int main(int argc, char** argv) {
#ifdef VJ_TEST_ROUTER
    (void)argc; (void)argv;
    run(192,false,4); run(512,false,1); run(1280,false,1); run(5120,false,1);
#else
    // Allow time-limited sanitizer runs to split off the full-width grids.
    if (argc==2 && !std::strcmp(argv[1],"wide")) {
        wide_grid(1280); wide_grid(2048); full_gu(); return 0;
    }
    if (argc==1 || (argc==2 && !std::strcmp(argv[1],"qa64"))) {
        run(5120,false,1,true);
        if (argc==2) return 0;
    }
    if (argc==2 && !std::strcmp(argv[1],"ob")) {
        run(3072,true,1); return 0;
    }
    assert(argc==1 || (argc==2 && !std::strcmp(argv[1],"base")));
    // Device peers: quad swaps, half-row mirror then quad reversal,
    // row rotate and bitmask SWAP16, respectively.
    for (unsigned l=0;l<64;l++) {
        assert((l^1)==(l/4*4+(0xb1>>(2*(l%4))&3)));
        assert((l^2)==(l/4*4+(0x4e>>(2*(l%4))&3)));
        assert((l^4)==((l/8*8+7-l%8)^3));
        assert((l^8)==(l/16*16+(l+8)%16));
        assert((l^16)==(l/32*32+((l&31)^(0x401f>>10))));
    }
    // Enumerate each base byte against each upper group's extension byte.
    // Neighboring columns are poisoned to catch shift/mask leakage.
    for (unsigned g=0;g<8;g++) for (unsigned v=0;v<65536;v++) {
        unsigned shift=(g&3)*8, s=v&255, m=s^255, e=v>>8;
        auto column=[&](unsigned x){return ~(255u<<shift)|(x<<shift);};
        Q5Header h{0x3c003c00u,column(s),column(m),column(e)};
        auto factors=q5_factors(h,g);
        const auto pair=pack_pair(h,g&~1u);
        const auto member=g&1 ? paired_factors<1>(pair) : paired_factors<0>(pair);
        assert(member.scale==factors.scale && member.minimum==factors.minimum);
        assert(factors.scale==float(g<4?s%64:e%16+16*(s/64)));
        assert(factors.minimum==float(g<4?m%64:e/16+16*(m/64)));
    }
    run<17>(256,true,1); run(512,true,4); run(512,false,4);
    run(1280,true,1); run(4096,true,1); run<2>(5120,true,1);
    if (argc==1) run(3072,true,1);
    run(256,false,1); run(768,false,1); run(1024,false,1);
    run(1280,false,1); run(5120,false,1);
    if (argc==1) { wide_grid(1280); wide_grid(2048); full_gu(); }
#endif
}
