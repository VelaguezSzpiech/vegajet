// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_verify_idx.hpp"
#include "tests/test_common.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#include <vector>
#include <random>

// Shared 40-layer mock backend captures actual engine packets on three ranks,
// including warm cache replays. Also runs the split versus Mega math oracle.
void verify_hc_schedule(unsigned M);

namespace {
using Floats = std::vector<float>;
uint64_t va(Floats& x) { return reinterpret_cast<uint64_t>(x.data()); }
float* row(const vjidx::Args& a, unsigned i, unsigned token) {
    return reinterpret_cast<float*>(a.row(i,token));
}
void replay(unsigned M, unsigned ratio) {
    constexpr unsigned D = 128, H = 4, N = 544, K = 512;
    const unsigned start = 521*ratio-1;
    Floats x(M*D), gate(M*D), gamma(D), keys(N*D), queries(M*H*D), weight(M*H);
    std::mt19937 rng(31+M);
    for (auto v : {&x,&gate,&gamma,&keys,&queries,&weight})
        for (auto& f : *v) f = float(int(rng()%2049)-1024)/512;
    Floats pool(2*D*ratio), ref_pool(pool), lat(M*D,-7), ref_lat(lat);
    Floats q(queries.size()), ref_q(q), score(M*N,-9), ref_score(score);
    Floats append(N*D,-8), ref_append(append);
    static_assert(H*D == 512);
    std::vector<uint8_t> cmp(N*288,0xa5), ref_cmp(cmp), mask(M*N), ref_mask(mask);
    std::vector<int32_t> sel(M*K), ref_sel(sel);
    for (unsigned m = 0; m < M; ++m) {
        const unsigned pos = start+m, n = (pos+1)/ratio;
        vj_ds41_cpu_pool(&x[m*D],&gate[m*D],gamma.data(),ref_pool.data(),&ref_lat[m*D],pos,ratio,D,1e-20f);
        vj_ds41_cpu_fp4_row(&queries[m*H*D],&ref_q[m*H*D],H,D,0,0);
        vj_ds41_cpu_fp4_row(&x[m*D],&ref_append[(pos/ratio)*D],1,D,0,0);
        vj_ds41_cpu_fp4_row(&queries[m*H*D],&ref_cmp[(pos/ratio)*288],1,512,1,288);
        vj_ds41_cpu_idx_score(&ref_q[m*H*D],keys.data(),&weight[m*H],&ref_score[m*N],n,H,D);
        vj_ds41_cpu_idx_select(&ref_score[m*N],&ref_sel[m*K],&ref_mask[m*N],n,1,8,32);
    }
    vjidx::Args p{{va(x),va(gate),va(gamma),va(pool),va(lat)},{4*D,4*D,0,0,4*D},{M,ratio,D},start,ratio};
    vjidx::Args f{{va(queries),va(q)},{4*H*D,4*H*D},{H,D},start,0};
    vjidx::Args key{{va(x),va(append)},{4*D,4*D},{1,D},start,ratio};
    vjidx::Args s{{va(q),va(keys),va(weight),va(score)},{4*H*D,0,4*H,4*N},{0,H,D},start,ratio};
    vjidx::Args t{{va(score),reinterpret_cast<uint64_t>(sel.data()),reinterpret_cast<uint64_t>(mask.data())},
                  {4*N,4*K,N},{0,1,8,32},start,ratio};
    vjidx::Args packed{{va(queries),reinterpret_cast<uint64_t>(cmp.data())},{4*H*D,288},{1,512,1,288},start,ratio};
    for (unsigned m=0; m<M; ++m)
        vj_ds41_cpu_pool(row(p,0,m),row(p,1,m),row(p,2,m),row(p,3,m),row(p,4,m),p.pos0+m,p.param[1],D,1e-20f);
    for (unsigned m=M; m--;) {
        vj_ds41_cpu_fp4_row_fast(row(f,0,m),reinterpret_cast<void*>(f.destination(m)),H,D,0,0);
        if (key.publish(m,M)) vj_ds41_cpu_fp4_row_fast(row(key,0,m),reinterpret_cast<void*>(key.destination(m)),1,D,0,0);
        if (packed.publish(m,M)) vj_ds41_cpu_fp4_row_fast(row(packed,0,m),reinterpret_cast<void*>(packed.destination(m)),1,512,1,288);
    }
    for (unsigned m=M; m--;) {
        vj_ds41_cpu_idx_score(row(s,0,m),row(s,1,m),row(s,2,m),row(s,3,m),s.visible(m),H,D);
        vj_ds41_cpu_idx_select_fast(row(t,0,m),reinterpret_cast<int32_t*>(t.row(1,m)),
                                    reinterpret_cast<uint8_t*>(t.row(2,m)),t.visible(m),1,8,32);
    }
    VJ_CHECK(pool==ref_pool && lat==ref_lat && q==ref_q && append==ref_append);
    VJ_CHECK(score==ref_score && sel==ref_sel && mask==ref_mask && cmp==ref_cmp);
    // Negative control: leaking one future key changes the untouched sentinel.
    s.pos0 += ratio;
    vj_ds41_cpu_idx_score(row(s,0,0),row(s,1,0),row(s,2,0),row(s,3,0),s.visible(0),H,D);
    VJ_CHECK(score!=ref_score);
}
}
int main() {
    for (unsigned m=2; m<=6; ++m) {
        replay(m,1);
        replay(m,8);
        verify_hc_schedule(m);
    }
}
