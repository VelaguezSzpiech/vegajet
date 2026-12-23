// SPDX-License-Identifier: AGPL-3.0-only
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "core/ds41_verify_wire.hpp"
#include "core/ds41_verify_wob_ar_v6.hpp"
#include "core/ds41_verify_mega_fuse.hpp"
#include "core/vm_engine.hpp"
#include <cassert>
#include <cstdio>
namespace sp = vjds41split;
namespace w = ds41wire;
using D = vegajet::vmengine::BatchDispatch;
struct Rank {
    w::Map ds41_verify_k;
    uint64_t ds41_verify_boundary_rx, flag, ds41_verify_boundary_rx_bytes;
    unsigned batch_M=12, hybrid_verify_rows=12;
};
struct Patch { size_t packet, down_packet, offset; };
static void check_nonfinite_tile() {
    alignas(16) float row[128]{};
    row[0] = 127.0f;
    sp::ArArgs a{};
    a.M = 1;
    a.epoch = 2; // bank 0, rank 0, tile 0
    a.partial = reinterpret_cast<uint64_t>(row);
    uint32_t rx[3][sp::kI8BlockU32]{};
    for (unsigned r = 0; r < 3; ++r) a.peer_rx[r] = reinterpret_cast<uint64_t>(rx[r]);
    for (bool fused : {false, true}) {
        auto push = [&](unsigned lane) {
            return fused ? vjwar6::i8::push_rows_i8(a, 0, lane, row) : sp::v5::i8::push_i8(a, 0, lane);
        };
        assert(push(0));
        for (auto& peer : rx) {
            assert(peer[0] == 127 && peer[sp::kI8ScaleU32] == 0x3c00u);
            for (auto& word : peer) word = 0xdeadbeefu;
        }
        for (unsigned col = 0; col < 128; ++col) {
            const float saved = row[col];
            row[col] = vjf::as_f32(0x7fc00001u);
            for (unsigned lane = 0; lane < 32; ++lane) assert(!push(lane));
            row[col] = saved;
        }
        for (auto& peer : rx) for (auto word : peer) assert(word == 0xdeadbeefu);
    }
    puts("PASS mixed finite/NaN: V5 and V6 reject all 128 positions without writing RX");
}
int main() {
    check_nonfinite_tile();
    setenv("VJ_DS41_VERIFY_BAR0_INT8", "1", 1);
    setenv("VJ_DS41_VERIFY_AR_V7", "1", 1);
    setenv("VJ_DS41_VERIFY_M2_ULTRA", "1", 1);
    for (unsigned m = 1; m <= 12; ++m) {
        std::vector<Rank> ranks(3);
        std::vector<std::vector<D>> ds(3);
        for (unsigned t = 0; t < 3; ++t) {
            ranks[t].ds41_verify_boundary_rx = 0x60000000 + (t << 24);
            ranks[t].flag = 0x70000000 + (t << 20);
        }
        for (unsigned t = 0; t < 3; ++t) {
            const uint64_t base = 100*t;
            auto& km = ranks[t].ds41_verify_k;
            const char* dense = m == 1 ? vjsol::dense_m1[0] : m == 2 ? vjsol::dense_m2[0] : m == 3 ? vjultra::dense3[0] :
                m > 6 ? vjburst::dense[0] : vjsol::dense[m > 4][0];
            km[dense] = base+1; km[sp::kArV5I8Kernel] = base+2; km[sp::kCombineV5I8Kernel] = base+3;
            km[m == 1 ? vjwar6::kI8M1Symbol : vjwar6::kI8Symbols[m<=4 ? 0 : m<=6 ? 1 : 2]] = base+4;
            km[sp::kArV5Kernel] = 81; km[sp::kArV5OptKernel] = 82; km[vjsol::prep] = 83;
            km[vjwar6::symbol(m)] = 84;
            for (auto s : vjwar7::symbols) km[s] = 85;
            for (auto s : vjultra::ar) km[s] = 86;
            ranks[t].ds41_verify_boundary_rx_bytes=34560ull*m;
            assert(w::ready(ranks[t],m));
            --ranks[t].ds41_verify_boundary_rx_bytes; assert(!w::ready(ranks[t],m));
            ++ranks[t].ds41_verify_boundary_rx_bytes;
            ranks[t].hybrid_verify_rows=m-1; assert(!w::ready(ranks[t],m)); ranks[t].hybrid_verify_rows=m;
            auto k = vjwar6::kernels(km,m);
            assert(k.any() && k.ar == base+2 && !k.ar_opt && k.fused == base+4 && !k.prep);
            if (m<=6) assert(vjmega::kernels(km,m,0,0).wobar == k.fused);
            for (auto sym : {sp::kArV5I8Kernel, sp::kCombineV5I8Kernel, vjwar6::i8_symbol(m)}) {
                auto bad = km; bad.erase(sym); assert(!w::bindings(bad,m).valid());
                bad[sym]=0; assert(!w::bindings(bad,m).valid());
            }
            vjsol::DualArgs x{};
            x.w_a=0x10000000; x.ws_a=0x18000000; x.x=0x20000000; x.xs=0x21000000; x.y_a=0x30000000;
            x.rows_a=5120; x.cols=3072; x.M=m; x.format=vjdensev3::kW4A4;
            x.x_tok_bytes=1536; x.xs_tok_bytes=768; x.y_a_tok_bytes=20480;
            sp::ArArgs a{}; a.M=m; a.epoch=9; a.me=t; a.partial=x.y_a; a.scratch=0x72000000;
            a.rx=ranks[t].ds41_verify_boundary_rx; a.flag=ranks[t].flag; a.status=0x73000000;
            for (unsigned p=0; p<3; ++p) { a.peer_rx[p]=ranks[p].ds41_verify_boundary_rx; a.peer_flag[p]=ranks[p].flag; }
            D prep{},d{},ar{}; prep.kernel_object=83;
            d.kernel_object=k.dense; d.wg_x=vjsol::threads; d.grid_x=vjsol::grid(x)*d.wg_x;
            d.kernarg_bytes=sizeof x; std::memcpy(d.kernarg,&x,sizeof x);
            ar.kernel_object=k.ar; ar.wg_x=sp::kArV5Threads; ar.grid_x=40*ar.wg_x;
            ar.system_collective=ar.bar0_collective=1; ar.bar0_tiles=40; ar.bar0_epoch=a.epoch; ar.bar0_va=a.partial;
            ar.kernarg_bytes=sizeof a; std::memcpy(ar.kernarg,&a,sizeof a);
            auto& v=ds[t]; v={prep,d,ar};
            std::vector<Patch> patches{{2,0,offsetof(sp::ArArgs,epoch)}};
            auto fold=[&]{ return vjwar6::fuse_run(v,0,&patches,k,m,[](const Patch&){return false;}); };
            v[2].kernel_object=81; assert(!fold()); v[2].kernel_object=82; assert(!fold());
            v[2]=ar; assert(fold()==1 && v.size()==2 && v[0].kernel_object==83 && v[1].kernel_object==base+4);
            assert(patches[0].packet==1 && patches[0].offset==120);
            uint32_t ep=11; std::memcpy(v[1].kernarg+patches[0].offset,&ep,4); v[1].bar0_epoch=ep;
            vjwar6::Args fused{}; std::memcpy(&fused,v[1].kernarg,sizeof fused);
            assert(fused.ar.epoch==ep && !fused.d.flags && fused.d.x==x.x && fused.d.xs==x.xs);
            a.write_out=1; a.epoch=12; ar.bar0_epoch=12; ar.kernel_object=base+3;
            std::memcpy(ar.kernarg,&a,sizeof a); v.push_back(ar);
        }
        auto valid=[&]{ return w::agree(ranks,ds,m,1,1,10); };
        if (!valid()) { std::puts(w::mismatch); return 1; }
        assert(!w::agree(ranks,ds,m,1,1,11));
        for (int i : {1,2}) {
            auto old=ds[1][i]; ds[1][i].kernel_object=81; assert(!valid()); ds[1][i]=old;
            ds[1][i].bar0_epoch++; assert(!valid()); ds[1][i]=old;
            ds[1][i].bar0_tiles--; assert(!valid()); ds[1][i]=old;
            ds[1][i].kernarg[offsetof(sp::ArArgs,M)]++; assert(!valid()); ds[1][i]=old;
        }
        for (unsigned t=0;t<3;++t) {
            ds[t][1].kernel_object=ds[t][2].kernel_object=ranks[t].ds41_verify_k.at(sp::kArV5I8Kernel);
            ds[t][1].kernarg_bytes=sizeof(sp::ArArgs);
            ds[t][1].wg_x=sp::kArV5Threads; ds[t][1].grid_x=40*sp::kArV5Threads;
        }
        assert(valid()); // unfused V5 attention + V5 DOWN
        for (auto sym : {sp::kArV5I8Kernel, sp::kCombineV5I8Kernel, vjwar6::i8_symbol(m)}) {
            auto saved=ranks[2].ds41_verify_k.extract(sym); assert(!valid());
            ranks[2].ds41_verify_k.insert(std::move(saved));
        }
    }
    puts("PASS M1..12 INT8 V5/V6 + Mega selection, prep retained, patch remap, missing bindings and mixed wires");
    assert(!w::admitted(1,false,true,true,true) && w::admitted(1,false,true,true,false));
    assert(!w::admitted(4,true,true,true,false) && !w::admitted(4,false,false,true,false) && !w::admitted(4,false,true,false,false));
    assert(w::room(w::limit-3,2) && !w::room(w::limit-3,3) && !w::room(1,UINT64_MAX));
    uint32_t e=w::limit-2; assert(w::next(e)==w::limit-1 && !w::next(e) && e==w::limit-1);
    e=UINT32_MAX; assert(!w::next(e) && e==UINT32_MAX);
    assert(!vegajet::preflight_guards::bar0_epoch_advances(e,1));
    assert(!vegajet::preflight_guards::bar0_epoch_advances(w::limit-1,w::limit));
    D d{}; d.kernel_object=1; d.system_collective=d.bar0_collective=1; d.bar0_va=4096;
    d.bar0_tiles=40; d.bar0_epoch=w::limit;
    assert(!vegajet::vmengine::bar0_batch_preflight({d},1,nullptr));
    d.bar0_epoch=w::limit-1; assert(vegajet::vmengine::bar0_batch_preflight({d},1,nullptr));
    puts("PASS epoch range/rollover and EP3, scalar FITQ, non-V5, unsplit refusal");
}
