// SPDX-License-Identifier: AGPL-3.0-only
// CPU replay of four independent wave folds; table pointers pre-offset
// as at dispatch, output before the last Q8 rounding. See W11 DFly2.read.
#include "ops/kernels/vj_dfly2_attn.hpp"
#include <cassert>
using namespace vegajet::b6;
extern "C" void replay(const float* q,const float* keys,const unsigned* valid,const float* block,
                       const float* phase,const float* sink,const float* relative,const float* block_sink,
                       const float* gate,const float* bias,unsigned slot,unsigned heads,float* dst) {
    for (unsigned m=0;m<(slot?1u:6u);m++) for (unsigned h=0;h<heads;h++) {
        unsigned base=(m*heads+h)*512;
        auto cs=phase+(m+slot)*64;
        float x[512],total[512]{};
        for (unsigned i=0;i<512;i++) {
            float v=q[base+i];
            if (i>=448) v=rotation(v,q[base+(i^1)],cs[i&62],cs[(i&63)|1],i&1);
            x[i]=v*.044194173824159216f;
        }
        for (unsigned pass=0;pass<(slot?2u:1u);pass++) {
            float part[4][512]{},folds[8];
            for (unsigned w=0;w<4;w++) {
                Fold f{pass?block_sink[h]:sink[h],w?0.f:1.f};
                unsigned n=pass?slot+1:(slot?640:646);
                for (unsigned j=w;j<n;j+=4) {
                    bool own=pass || j>=640;
                    if (!own && !valid[j]) continue;
                    auto k=own?block+(pass?j:j-640)*512:keys+j*512;
                    float score[64]{};
                    for (unsigned i=0;i<512;i++) score[i/8]=fmaf(x[i],k[i],score[i/8]);
                    for (unsigned offset=32;offset;offset/=2) for (unsigned i=0;i<offset;i++) score[i]+=score[i+offset];
                    float old,next;
                    f.push(score[0]+(pass?relative[16*h+slot-j]:0),old,next);
                    for (unsigned i=0;i<512;i++) part[w][i]=fmaf(part[w][i],old,next*k[i]);
                }
                folds[2*w]=f.top; folds[2*w+1]=f.den;
            }
            float weights[4];
            float inv=merge(folds,weights);
            if (pass) inv*=tanhf(gate[h]+bias[16*h+slot]);
            for (unsigned i=0;i<512;i++) {
                float sum=0;
                for (unsigned w=0;w<4;w++) sum=fmaf(weights[w],part[w][i],sum);
                total[i]=fmaf(sum,inv,total[i]);
            }
        }
        for (unsigned i=0;i<512;i++) dst[base+i]=i<448?total[i]:rotation(total[i],total[i^1],cs[i&62],-cs[(i&63)|1],i&1);
    }
}
int main() {
    Attention a{16,32,48,64,80,96,112,128,0,0,0,0,1048570,0,24,0};
    assert(a.ready()); ++a.pos; assert(!a.ready()); --a.pos;
    a.slot=1; assert(!a.ready());
    a.relative=16; a.block_sink=32; a.gate=48; a.gate_bias=64;
    assert(a.ready()); a.slot=6; assert(!a.ready());
}
