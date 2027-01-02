// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only: exercise actual device functions with VegaJet's SIMT emulator.
// Build: c++ -std=c++20 -O2 -ffp-contract=off -I. tests/test_q4_long_qsa_emu.cpp -o /tmp/q4-long-test
#define Q4_EMU
#ifndef VJ_TEST_STOCK_QSA
#define VJ_Q4_LONG_QSA 1
#endif
#include "ops/kernels/q4/vj_q4_full_attn.hip"
#include "ops/kernels/q4/vj_q4_attn.hip"
#include "ops/kernels/q4/vj_q4_scan.hip"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
using namespace vegajet::q4;
static uint64_t address(const void* p) { return reinterpret_cast<uint64_t>(p); }
static void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
static void select_case(uint32_t n, unsigned mode) {
    constexpr uint32_t K = kIdxMaxBlocks, M = 2, pad = 0xaaff4411;
    const uint32_t blocks = n/4, pos[M] = {1023,n-1}, sid[M] = {1,0};
    std::vector<float> scratch(M*kQsaMaxBlocks, -1.0f);
    for (uint32_t i=0;i<blocks;++i) {
        float x = mode == 0 ? 1.f : mode == 1 ? float(i % 113u) : float((i*2654435761u) >> 12u) / 98765.f;
        if (mode == 3) x = __builtin_bit_cast(float, 0x3f800000u + (i*37u % 4093u));
        if (mode && (i == blocks-1 || i == 32768 || i == 65536)) x = 1e24f;
        scratch[kQsaMaxBlocks + i] = x;
    }
    std::vector<uint32_t> want(blocks); std::iota(want.begin(), want.end(), 0u);
    std::stable_sort(want.begin(), want.end(), [&](auto i,auto j){return scratch[kQsaMaxBlocks+i]>scratch[kQsaMaxBlocks+j];});
    want.resize(K); std::sort(want.begin(), want.end());
    std::vector<uint32_t> got(M*K+1,pad);
    FullAttnKA a{}; a.positions=address(pos); a.seq_ids=address(sid); a.M=M; a.max_seq=n;
    a.idx_budget=K*4u; a.top_blocks=address(got.data()); AttnSplitKA ka{a,0,address(scratch.data()),0};
    for (int kernel=0;kernel<3;++kernel) {
        std::fill(got.begin(),got.end(),pad);
        if (!kernel) emu::launch(M,1,1,256,[&]{VJ_Q4_QSA_SYMBOL(vj_q4_qsa_select)(ka);});
        if (kernel==1) emu::launch(M,1,1,1024,[&]{vj_q4_qsa_select_wide(ka);});
        if (kernel==2) emu::launch(M,1,1,1024,[&]{VJ_Q4_QSA_SYMBOL(vj_q4_select_cut)(ka);});
        check(std::equal(want.begin(),want.end(),got.begin()+K), "top-k differs from stable reference");
        check(got.back()==pad && std::all_of(got.begin(),got.begin()+K,[&](auto v){return v==pad;}),"mixed row/canary overwritten");
    }
}
// Hit only the high tile of three real score producers, keeping emulator time bounded.
static void score_case() {
    constexpr uint32_t nb=kQsaMaxBlocks, M=2, B=128;
    uint32_t pos[M]={1023, nb*4u-1}, sid[M]={0,1};
    std::vector<uint8_t> pooled(size_t(M)*nb*kPackIdx);
    std::vector<float> q(M*640u,1.f), scratch(M*nb+1,-1.f);
    for(uint32_t i=nb-B;i<nb;++i){
        auto* p=pooled.data()+(nb+i)*kPackIdx;
        std::fill(p,p+128,uint8_t(1+(i%7)));
        const uint16_t scale=0x3c00;
        std::memcpy(p+128,&scale,2);
    }
    FullAttnKA a{}; a.positions=address(pos);a.seq_ids=address(sid);a.idx_qk=address(q.data());
    a.idx_k_pool=address(pooled.data());a.max_seq=4*nb;a.idx_budget=kIdxBudget;a.M=M;
    AttnSplitKA ka{a,0,address(scratch.data()),0};
    for (int kernel=0;kernel<3;++kernel) {
        std::fill(scratch.begin(),scratch.end(),-1.f);
        // Keep real kernel reads/dispatch coordinates and only elide the unrelated preceding tiles.
        uint32_t gx=nb/(kernel==2?128u:64u);
        emu::g_only=int(gx-1);
        emu::launch(gx,M,1,256,[&]{
            if(kernel==0) vj_q4_blocks_packed(ka);
            if(kernel==1) VJ_Q4_QSA_SYMBOL(vj_q4_index_plane)(ka);
            if(kernel==2) VJ_Q4_QSA_SYMBOL(vj_q4_index_dpp)(ka);
        });
        emu::g_only=-1;
        uint32_t start=nb-(kernel==2?128u:64u);
        check(std::all_of(scratch.begin(), scratch.begin()+nb+start,[](float a){return a==-1.f;}),"score row overlap");
        for(uint32_t i=start;i<nb;++i)
            check(scratch[nb+i]==(4*128*(1+i%7))*.0883883476f,"poor high-page address/score");
        check(scratch.back()==-1.f,"score scratch overrun");
    }
}
static void scan_case() {
    constexpr uint32_t K=kIdxMaxBlocks, M=2;
    uint32_t pos[M]={500000u,500011u}, status=0;
    std::vector<uint64_t>a(M*kScanCells+1), b=a;
    std::vector<uint32_t> src(M*K), dst(M*K,0xbaad);
    for(uint32_t i=0;i<M*K;++i) src[i]=i%2 ? kQsaMaxBlocks-1u-i : kQsaMaxBlocks/2u+i;
    ScanShareKA ka{address(pos),address(src.data()),{address(a.data()),address(b.data())},0,address(&status),M,0,M,0xfffc1234u,K,0};
    emu::launch(M,1,1,256,[&]{VJ_Q4_QSA_SYMBOL(vj_q4_scan_share)(ka);});
    check(a==b && a.back()==0, "transport clobber");
    ka.count=0; ka.top_blocks=address(dst.data()); ka.rx=address(a.data());
    emu::launch(M,1,1,256,[&]{VJ_Q4_QSA_SYMBOL(vj_q4_scan_share)(ka);});
    check(dst==src && !status, "block IDs or 32-bit tag truncated");
    ++ka.tag; status=0;
    emu::launch(M,1,1,256,[&]{VJ_Q4_QSA_SYMBOL(vj_q4_scan_share)(ka);});
    check(status==1, "stale transport tag not rejected");
}
int main() {
#ifdef VJ_TEST_STOCK_QSA
    static_assert(kQsaMaxBlocks==65536 && kScanCells==256);
#else
    static_assert(kQsaMaxBlocks==131072 && kScanCells==512);
#endif
    unsigned checks = 0;
    for(auto n:{128000u,131072u,131076u,250000u,262144u,262148u,500000u,524288u}) {
        if (n > kIdxPool * kQsaMaxBlocks) continue;
        for(unsigned mode=0;mode<4;++mode) { select_case(n,mode); checks += 3; }
    }
    score_case(); scan_case();
    std::printf("PASS: %u native QSA comparisons through %u tokens plus high-page score and tagged transport checks (CPU SIMT)\n", checks, kIdxPool*kQsaMaxBlocks);
}
