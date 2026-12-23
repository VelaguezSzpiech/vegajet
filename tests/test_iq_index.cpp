#include "core/ds41_iq1m_index.hpp"
#include <cassert>
#include <numeric>
using namespace vegajet::ds41_iq1m;
// Wave64 suffix search vs serial descending bins. Test both sides of
// every nonempty bin, especially plateaus where several bins are empty.
static void digits() {
    unsigned seed=39;
    for (unsigned trial=0;trial<1024;trial++) {
        unsigned hist[256], prefix[64]{};
        for (unsigned d=0;d<256;d++) {
            seed=1664525u*seed+1013904223u;
            hist[d]=trial<256 ? (trial==d?1048576u:0u) : (seed>>28)%5;
            prefix[(255-d)/4]+=hist[d];
        }
        for (unsigned delta=1;delta<64;delta*=2)
            for (unsigned i=64;i-->delta;) prefix[i]+=prefix[i-delta];
        unsigned before=0;
        for (unsigned digit=256;digit--;) {
            if (!hist[digit]) continue;
            for (unsigned r:{1u,hist[digit]}) {
                unsigned remaining=before+r, writers=0;
                for (unsigned t=0;t<64;t++) {
                    unsigned d=255-4*t,a=hist[d],b=hist[d-1],c=hist[d-2];
                    unsigned count=a+b+c+hist[d-3],end=prefix[t];
                    if (remaining<=end-count || remaining>end) continue;
                    unsigned rank=remaining-(end-count);
                    unsigned skip=(rank>a)+(rank>a+b)+(rank>a+b+c);
                    assert(d-skip==digit && rank-(skip==0?0:skip==1?a:skip==2?a+b:a+b+c)==r);
                    writers++;
                }
                assert(writers==1);
            }
            before+=hist[digit];
        }
    }
}
int main() {
    digits();
    IndexState s;
    IndexState::Score a{}; IndexState::Select b{};
    for (unsigned l:{2,8,14,20}) {
        unsigned i=IndexState::source(l), cap=l==20?1048576:524288;
        auto base=s.plane[i].va=(i+1)*100000000ull;
        assert(!s.address(l,1,1) && !s.address(l,0,cap+1));
        assert(s.address(l,0,cap)==base);
        s.published(l,cap);
        assert(!s.address(l,cap,1) && s.address(l,cap-1,1)==base+68ull*(cap-1));
        assert(s.args(l,cap,8,16,a,b) && a.key==base && b.flags==unsigned(l==20));
        assert(!s.args(l,cap-1,8,16,a,b));
    }
    assert(!s.args(24,s.limit,8,16,a,b));
    s.mask_n=s.limit;
    for(unsigned l:{24,28,32,36}) assert(s.args(l,s.limit,8,16,a,b) && b.flags==2);
    assert(!s.address(24,0,1) && !s.address(21,0,1));
    assert(s.address(20,512,1)); s.published(20,513);
    assert(!s.args(24,513,8,16,a,b) && !s.args(20,s.limit,8,16,a,b));
    int32_t ids[512];std::iota(ids,ids+512,1);
    assert(s.valid(ids,513) && !s.valid(ids,512));
    ids[20]=20; assert(!s.valid(ids,513));
    s.reset(); assert(!s.args(20,513,8,16,a,b));
    IndexState::Replicas peers{};
    for (unsigned r=0;r<2;r++) for (unsigned i=0;i<4;i++)
        peers[r][i]=(5+r*4+i)*100000000ull;
    auto bad=peers;
    bad[1][3]=peers[0][1]+68;
    assert(!s.set_peers(bad));
    bad[1][3]=s.plane[0].va;
    assert(!s.set_peers(bad));
    bad[1][3]=UINT64_MAX-3;
    assert(!s.set_peers(bad) && !s.distributed());
    assert(s.set_peers(peers) && s.distributed());
    s.reset(); assert(s.peers==peers && !s.set_peers(peers));
    assert(!s.cut(s.split_min-1,0).rows && !s.cut(s.limit+1,2).rows && !s.cut(s.limit,3).rows);
    for (unsigned n=s.split_min;n<=s.limit;n++) {
        unsigned offset=0;
        for (unsigned r=0;r<3;r++) {
            auto c=s.cut(n,r);
            assert(c.first==offset && c.rows>0 && c.rows<=6*65536);
            assert(c.first%256==0 && (r==2 || c.rows%256==0));
            offset+=c.rows;
        }
        assert(offset==n);
    }
    s.compact=true;
    for (unsigned n=s.limit-7;n<=s.limit;n++) {
        s.published(20,n);
        assert(!s.args(24,n,8,16,a,b));
        std::iota(s.blocks,s.blocks+2049,0);
        s.blocks[2047]=(n-1)/8;
        s.mask_n=n;
        assert(s.args(36,n,8,16,a,b) && a.n==n-s.limit+16384 && b.flags==0);
        assert(a.key==16+s.packed_offset && b.n==a.n);
        std::iota(ids,ids+512,a.n-512);
        ids[511]++; assert(!s.remap(ids,n)); ids[511]--;
        s.blocks[2048]--; assert(!s.remap(ids,n)); s.blocks[2048]++;
        s.blocks[1]=0; assert(!s.remap(ids,n)); s.blocks[1]=1;
        assert(s.remap(ids,n) && unsigned(ids[511])==n-1);
        s.reset(); assert(!s.remap(ids,n) && s.compact);
    }
}
