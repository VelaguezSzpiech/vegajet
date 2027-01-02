# SPDX-License-Identifier: AGPL-3.0-only
# Generate a standalone numerical slice of the repository's serial-vs-batch replay.
from pathlib import Path
s=Path('../repo/tests/test_ds41_verify_batch_attn.cpp').read_text().split('    // Undo must be the same as serial')[0]
emit=Path('vj_ds41_verify_macro_woa.hiph').read_text().split('#define VJ_DS41_CSA_PART')[0].replace('#pragma once','')
s=s.replace('#include "ops/kernels/vj_ds41_verify_csa_attn_m.hiph"','''
#define __forceinline__ inline
#define __builtin_amdgcn_s_waitcnt(x) ((void)0)
namespace vjverify::dev {template<class T> T* gptr(uint64_t a) {return (T*)a;}}
inline float __uint_as_float(unsigned i){float x;memcpy(&x,&i,4);return x;}
'''+emit+'''
#define VJ_MACRO_WOA
using csa_gcu32 = uint32_t;
#include "vj_ds41_verify_csa_attn_m.hiph"
''')
s=s.replace('    const auto replay = [&] {','''    std::vector<vjverify::v3::Q8Block> packed(M*16*heads);
    vjmacro::Short p{ca,{va(packed.data()),0,heads,1,0}};
    const auto replay = [&] {''').replace('vj_ds41_verify_csa_attn_m(ca);','vj_verify_macro_attn(p);')
s+='''
    using namespace vjverify;
    for (unsigned m=0;m<M;++m) for(unsigned h=0;h<(shard?2u:1u);++h) for(unsigned b=0;b<16;++b){
        auto &x=packed[(m*heads+h)*16+b]; float f[32],mx=0; int total=0;
        for(unsigned j=0;j<32;++j){ unsigned u=ref[m*row_words+h*256+16*b+j/2];
          f[j]=__uint_as_float(j%2?(u&0xffff0000u):u<<16); mx=fmaxf(mx,fabsf(f[j])); }
        for(unsigned j=0;j<32;++j){int code=q8_round(f[j],q8_inv(mx));total+=code;
          CHECK(x.q[perm_nibble(j)]==uint8_t(code));}
        float sc=q8_scale(mx); CHECK(!memcmp(&x.scale,&sc,4) && x.sum==total*8);
    }
    out[0]^=1; CHECK(out!=ref);
    printf("PASS macro serial BF16 + packed Q8 + negative control pos=%u M=%u compressed=%d shard=%d\\n",pos0,M,compressed,shard);
}
}
int main(){ numerical(0,12,false); numerical(119,12,true,1,true,true); }
'''
# Exercise the actual scale table in the overlay, normally bypassed in CPU_EMU.
h=Path('vj_ds41_verify_csa_attn_m.hiph').read_text()
for marker in ['#ifdef VJ_MACRO_WOA\n    // Reuse','    scale_lut[tid] =','        if (win) csa_load_window8_verify']:
    assert '#ifndef VJ_DS41_CSA_CPU_EMU\n'+marker in h
    h=h.replace('#ifndef VJ_DS41_CSA_CPU_EMU\n'+marker,'#if 1\n'+marker)
body=Path('vj_ds41_csa.hip').read_text().split('void csa_load_window8_verify(',1)[1].split('\n}',1)[0]
body=body.replace('const uint64_t words = *reinterpret_cast<csa_gcu64*>(row + lane * 8u);','uint64_t words; memcpy(&words,row + lane * 8u,8);')
s=s.replace('#include "vj_ds41_verify_csa_attn_m.hiph"','void csa_load_window8_verify('+body+'\n}\n'+h)
Path('macro_cpu.cpp').write_text(s)
