// SPDX-License-Identifier: AGPL-3.0-only
// Run the actual device functions with the CPU SIMT emulator.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <vector>
#include "tools/q4/q4_draft.hpp"
#include "tools/q4/q4_scan.hpp"
#define Q4_EMU
#include "ops/kernels/q4/vj_q4_scan.hip"
#include "ops/kernels/q4/vj_q4_full_attn.hip"
#include "ops/kernels/q4/vj_q4_attn.hip"
#include "ops/kernels/q4/vj_q4_lin_attn.hip"

using namespace vegajet::q4;
static uint64_t addr(const void* p) { return reinterpret_cast<uint64_t>(p); }

static void peer() {
    uint32_t pos = 262143, status = 0;
    uint64_t cells[kScanCells]{};
    std::vector<uint32_t> ids(512);
    ScanShareKA a{addr(&pos), addr(ids.data()), {addr(cells), 0}, 0, addr(&status), 1, 0, 1, 0xfedcba98, 512, 0};
    for (unsigned base = 0; base < 65536; base += 512) {
        std::iota(ids.begin(), ids.end(), base);
        if (base & 512) std::reverse(ids.begin(), ids.end());
        const auto expected = ids;
        a.count = 1;
        emu::launch(1,1,1,256,[&]{ vj_q4_scan_share(a); });
        for (unsigned i = 0; i < kScanCells; ++i)
            assert(cells[i] == ((uint64_t(a.tag)<<32) | (expected[2*i+1]<<16) | expected[2*i]));
        a.rx = addr(cells); a.count = 0;
        std::fill(ids.begin(), ids.end(), ~0u);
        emu::launch(1,1,1,256,[&]{ vj_q4_scan_share(a); });
        assert(!status && ids == expected);
    }
}

static void selection() {
    std::vector<float> scores(kQsaMaxBlocks);
    for (unsigned n : {32768u,32769u,65535u,65536u}) for (int kind = 0; kind < 4; ++kind) {
        uint32_t pos = n*4-1;
        std::fill(scores.begin(), scores.end(), 0.f);
        if (kind == 1) for (unsigned b : {32767u,32768u,65535u}) scores[b] = 2.f;
        if (kind == 2) { // 510 winners, then two of three tied blocks
            std::fill_n(scores.begin(),510,3.f);
            for (unsigned b : {32767u,32768u,65535u}) scores[b] = 1.f;
        }
        if (kind == 3) for (unsigned i = 0; i < n; ++i) scores[i] = float((i*73u)%997u);
        std::vector<uint32_t> ref(n), out(513);
        std::iota(ref.begin(),ref.end(),0u);
        std::stable_sort(ref.begin(),ref.end(),[&](auto x, auto y){ return scores[x] > scores[y]; });
        ref.resize(512); std::sort(ref.begin(),ref.end()); ref.push_back(~0u);
        AttnSplitKA ka{};
        ka.attn.positions = addr(&pos); ka.attn.idx_budget = 2048;
        ka.attn.top_blocks = addr(out.data()); ka.partial = addr(scores.data());
        for (int path = 0; path < 3; ++path) {
            std::fill(out.begin(),out.end(),~0u);
            emu::launch(1,1,1,path ? 1024 : 256,[&]{
                if (!path) vj_q4_qsa_select(ka);
                else if (path == 1) vj_q4_qsa_select_wide(ka);
                else vj_q4_select_cut(ka);
            });
            assert(out == ref);
        }
    }
}

static std::vector<float> recurrent(unsigned chunk) {
    constexpr unsigned rows = 128, dim = 512;
    std::vector<float> x(rows*dim), gates(rows*2), state(2*16384), conv(4*dim), weights(4*dim);
    for (unsigned i = 0; i < x.size(); ++i) x[i] = (int(i*31%97)-48)*.003f;
    for (unsigned i = 0; i < gates.size(); ++i) gates[i] = (int(i%27)-13)*.1f;
    for (unsigned i = 0; i < weights.size(); ++i) weights[i] = (int(i%11)-5)*.1f;
    float dt[] = {.1f,.2f}, decay[] = {-.1f,-.2f};
    uint32_t ids[rows]{}, pos[rows], starts[] = {0,chunk}, pending = 0;
    std::iota(pos,pos+rows,0u);
    for (unsigned i = 0; i < rows; i += chunk) {
        LinAttnStepKA a{addr(x.data()+i*dim),0,addr(gates.data()+i*2),addr(gates.data()+i*2),
            addr(weights.data()),addr(dt),addr(decay),0,addr(conv.data()),addr(state.data()),
            0,0,0,addr(ids),addr(starts),addr(pos+i),0,0,0,0,addr(&pending),chunk,1,2,dim,dim,256,kRmsEps,1,0,0};
        emu::launch(4,1,1,128,[&]{ vj_q4_lin_conv(a); });
        emu::launch(64,1,1,64,[&]{ vj_q4_gdn_lanes(a); });
    }
    x.insert(x.end(),state.begin(),state.end()); x.insert(x.end(),conv.begin(),conv.end());
    return x;
}

static std::vector<uint8_t> pooled(unsigned chunk) {
    // Start with three keys already resident; wrap the ring on the next key.
    constexpr unsigned end = 384;
    std::vector<uint16_t> ring(kRawRing*128);
    std::vector<uint8_t> pool(end/4*kPackIdx);
    std::vector<float> qk(128*640), norm(128,1.f);
    unsigned ids[128]{}, positions[128];
    FullPrepKA a{};
    a.idx_qk = addr(qk.data()); a.idx_q_norm = a.idx_k_norm = addr(norm.data());
    a.idx_k_raw = addr(ring.data()); a.idx_k_pool = addr(pool.data());
    a.positions = addr(positions); a.seq_ids = addr(ids); a.max_seq = end; a.eps = kRmsEps;
    for (unsigned pos = 252; pos < end; pos += a.M) {
        a.M = pos == 252 ? 3 : std::min(chunk,end-pos);
        for (unsigned m = 0; m < a.M; ++m) {
            positions[m] = pos + m;
            for (unsigned j = 0; j < 128; ++j)
                qk[m*640+512+j] = float(int((positions[m]*79+j*17)%137)-68);
        }
        emu::launch(5,a.M,1,256,[&]{ vj_q4_query_packed(a); });
        emu::launch(a.M,1,1,128,[&]{ vj_q4_pool_packed(a); });
    }
    return pool;
}

int main(int argc, char** argv) {
    assert(scratch_rows >= prefill_chunk);
    if (argc == 2) assert(prefill_chunk == unsigned(std::atoi(argv[1])));
    for (unsigned width : {32u,64u}) {
        unsigned total = 0;
        while (total < 128) {
            ExpertWindow w(total,128,width);
            assert(w.first == total && w.count == width && w.count*kTopK + (w.count+3)/4 <= 560);
            total += w.count;
        }
        assert(total == 128);
    }
    peer(); selection();
    std::puts("scan and three QSA selectors PASS");
    const auto baseline = pooled(32);
    assert(pooled(64) == baseline && pooled(128) == baseline);
    std::puts("packed index pooling 32/64/128 bitwise PASS");
    const auto ref = recurrent(32);
    for (unsigned chunk : {64u,128u}) {
        const auto got = recurrent(chunk);
        assert(!std::memcmp(ref.data(),got.data(),ref.size()*sizeof(float)));
    }
    std::puts("conv + GDN 32/64/128 bitwise PASS");
}
