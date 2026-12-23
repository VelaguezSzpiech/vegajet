// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_CSA_CPU_EMU
#include "ops/kernels/vj_dfly2_context.hip"
#include <cassert>
#include <cstring>
#include <vector>
// Independent W11 dfly2_ctx scalar expressions. Use all finite E4M3 codes
// and unique paired selections/rings, including overwritten and invalid rows.
static float e4(unsigned b) {
    unsigned e=(b>>3)&15,m=b&7;
    float a=e?ldexpf(float(8+m),int(e)-10):float(m)/512;
    return b&128?-a:a;
}
int main() {
    vegajet::b6::Context a{};
    std::vector<uint8_t> global(288ull*1048576),windows(3*128*528);
    uint32_t picks[3][512];
    std::vector<float> keys(3*640*512);
    std::vector<uint32_t> valid(3*640);
    a.latent=uintptr_t(global.data()); a.keys=uintptr_t(keys.data()); a.valid=uintptr_t(valid.data());
    for (unsigned l=0;l<3;l++) {
        a.window[l]=uintptr_t(windows.data()+l*128*528);
        for (unsigned j=0;j<128;j++) for (unsigned c=0;c<528;c++)
            windows[(l*128+j)*528+c]=c<512?uint8_t(((l*13+j+c)%127)|((c&1)<<7)):uint8_t(100+(c+j)%50);
    }
    assert(!a.ready());
    for (unsigned pos:{1,127,128,129,511,512,513,1048575}) {
        a.pos=pos;
        if (pos>512) for (unsigned l=0;l<3;l++) {
            a.pick[l]=uintptr_t(picks[l]);
            for (unsigned j=0;j<512;j++) picks[l][j]=j==2?UINT32_MAX:j==3?pos:pos-1-((j*37+l*5)%pos);
        }
        assert(a.ready());
        for (unsigned l=0;l<3;l++) for (unsigned j=0;j<512;j++) {
            uint32_t p=pos<=512?j:picks[l][j];
            if (p>=pos) continue;
            for (unsigned c=0;c<288;c++) global[p*288+c]=c<256?uint8_t(p*79+c):uint8_t(1+(c+p)%126);
        }
        for (unsigned l=0;l<3;l++) for (unsigned j=0;j<640;j++) {
            for (unsigned t=0;t<256;t++) gather(a,l,j,t);
            int64_t p=j>=512?int64_t(pos)+j-640:pos<=512?j:picks[l][j];
            bool ok=p>=0 && p<pos;
            assert(valid[l*640+j]==ok);
            for (unsigned c=0;c<512;c++) {
                float want=0;
                if (ok && j<512) {
                    const uint8_t* row=global.data()+p*288;
                    unsigned n=(row[c/2]>>((c&1)*4))&15;
                    constexpr float mag[]={0,.5f,1,1.5f,2,3,4,6};
                    want=(n&8?-mag[n&7]:mag[n&7])*e4(row[256+c/16]);
                } else if (ok) {
                    const uint8_t* row=windows.data()+(l*128+p%128)*528;
                    want=ldexpf(e4(row[c]),int(row[512+c/32])-127);
                }
                assert(!std::memcmp(&want,&keys[(l*640+j)*512+c],4));
            }
        }
    }
    a.pos=1048576; assert(!a.ready());
}
