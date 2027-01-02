from pathlib import Path
src=Path('../../agents/bcep/probe.cpp').read_text()
s=src.replace('M == 4u || M == 8u || M == 12u', 'M>=2 && M<=12')
s='#include "../tile/fixture.hpp"\n'+s
s=s.replace('    fill_deterministic_partial(h_partial, M, N);','''    // Genuine Q8 activations with 1,024 captured output rows repeated to N.
    static const fixture::Data f("/srv/dev-bulk/builds/m5n/release/work");
    for(unsigned t=0;t<M;++t){
        const auto* x=f.x.data()+t*fixture::X;
        for(unsigned n=0;n<std::min(N,fixture::N);++n){
            float partials[8]={};
            for(unsigned u=0;u<fixture::B;++u){
                int dot=0;
                for(unsigned j=0;j<32;++j)
                    dot+=int(x[32*u+j])*int(f.q[n*fixture::K+32*u+j]);
                float sx;std::memcpy(&sx,x+fixture::K+u*4,4);
                const float scale=sx*fixture::fp16(f.d[n*fixture::B+u]);
                partials[u/12]=std::fma(float(dot),scale,partials[u/12]);
            }
            for(unsigned j=n;j<N;j+=fixture::N) for(unsigned r=0;r<8;++r)
                h_partial[kGuardF+(r*M+t)*N+j]=partials[r];
        }
    }''')
s=s.replace('CPU+base+cand exact guards PASS','capture-oracle+bytewise guards PASS')
Path('probe.cpp').write_text(s)
