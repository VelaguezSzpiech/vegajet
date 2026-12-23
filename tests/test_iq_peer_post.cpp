// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_IQ_POST_CPU
#include "ops/kernels/vj_ds41_iq1m_peer_post.hip"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace vjiqpost;
int main() {
    std::mt19937 rnd(19);
    auto sample=[&]{return float(int(rnd()%20001)-10000)*.0001f;};
    std::vector<float> mail(3*stride),x(dim*4),ref(dim*4);
    alignas(16) float p[20];
    uint32_t status=0;
    Args a{uintptr_t(mail.data()),uintptr_t(x.data()),uintptr_t(p),uintptr_t(&status)};
    for (unsigned i=0;i<77;i++) {
        for (auto& f:mail) f=sample();
        for (auto& f:x) f=sample();
        for (auto& f:p) f=sample();
        // Force order dependence: (a+b)+c=1, a+(b+c)=0.
        mail[0]=1e20f; mail[stride]=-1e20f; mail[2*stride]=1;
        for(unsigned r=0;r<3;r++) {
            uint32_t code=(i>>r&1u)<<r;
            std::memcpy(&mail[r*stride+dim],&code,4);
        }
        a.status=i%2?uintptr_t(&status):0; status=123;
        for(unsigned d=0;d<dim;d++) {
            float f=0;
            for(unsigned r=0;r<3;r++) f+=mail[r*stride+d];
            for(unsigned k=0;k<4;k++) {
                float y=0;
                for(unsigned j=0;j<4;j++) y+=x[j*dim+d]*p[4+j*4+k];
                ref[k*dim+d]=y+p[k]*f;
            }
        }
        const float u=sample(),v=sample(),w=sample(),z=sample();
        for(unsigned d=dim;d--;) {
            float collapsed=gather(a,d,u,v,w,z);
            float expected=std::fma(u,ref[d],v*ref[d+dim])+std::fma(w,ref[d+2*dim],z*ref[d+3*dim]);
            assert(!std::memcmp(&collapsed,&expected,sizeof(float)));
        }
        assert(status==(i%2?(i&7):123));
        assert(!std::memcmp(x.data(),ref.data(),x.size()*4));
        x[0]+=1;
        assert(std::memcmp(x.data(),ref.data(),x.size()*4));
    }
    puts("PASS 77 FP32 post sites, rank order, optional status, corrupt output rejected");
}
