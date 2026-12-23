// SPDX-License-Identifier: AGPL-3.0-only
// B6: gather three 640-key contexts in one launch. Read only the target's
// exact published rows. Invalid picks and negative window positions mask out.
#include "vj_dfly2_context.hpp"
#include "vj_ds41_csa_common.hpp"
namespace {
#ifdef VJ_DS41_CSA_CPU_EMU
#define VJ_CTX inline
template<class T> inline T* view(uint64_t a) { return reinterpret_cast<T*>(a); }
#else
#define VJ_CTX __device__ __forceinline__
template<class T> VJ_CTX auto view(uint64_t a) { return reinterpret_cast<T __attribute__((address_space(1)))*>(a); }
#endif
VJ_CTX void gather(vegajet::b6::Context a,unsigned layer,unsigned j,unsigned lane) {
    unsigned p;
    if (j>=512) p=a.pos-128+(j-512);
    else if (a.pos<=512) p=j;
    else p=view<const uint32_t>(a.pick[layer])[j];
    bool ok=p<a.pos;
    unsigned slot=layer*640+j;
    if (!lane) view<uint32_t>(a.valid)[slot]=ok;
    for (unsigned c=lane;c<512;c+=256) {
        float value=0.f;
        if (ok) {
            if (j<512) value=vj_csa::decode_cmp_elem(view<const uint8_t>(a.latent+288ull*p),c,512);
            else value=vj_csa::decode_window_elem(view<const uint8_t>(a.window[layer]+528ull*(p&127)),c,512);
        }
        view<float>(a.keys)[slot*512+c]=value;
    }
}
}
#ifndef VJ_DS41_CSA_CPU_EMU
extern "C" __global__ __launch_bounds__(256,5) void vj_dfly2_context(vegajet::b6::Context a) {
    gather(a,blockIdx.y,blockIdx.x,threadIdx.x);
}
#endif
