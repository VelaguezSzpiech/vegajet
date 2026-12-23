// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_ffn_fence.hpp"
#include "core/ds41_iq1m_mri.hpp"
#include <sstream>
#include <cassert>
#include <cstdio>
using vegajet::ds41_iq1m::FfnFence;
struct Mock {
    unsigned rings=0,signals=0,waits=0,armed=0;
    bool fail_submit=false,fail_wait=false;
    void ring_doorbell(unsigned r) { assert(!(armed&(1u<<r))); ++rings; }
    bool submit_batch(unsigned r) {
        assert(!(armed&(1u<<r))); ++signals;
        if(fail_submit) return false;
        armed|=1u<<r; return true;
    }
    bool wait_idle(unsigned r) {
        assert(armed&(1u<<r)); ++waits;
        if(fail_wait) return false;
        armed&=~(1u<<r); return true;
    }
};
int main() {
    vegajet::ds41_iq1m::IqMri m;
    std::ostringstream s;
    uint64_t ticks[]={100,125,100000,100050};
    assert(!m.mark(0,"orphan") && m.mark(0,nullptr) && m.mark(0,"empty"));
    assert(!m.mark(1,"gap") && m.mark(1,nullptr) && m.mark(1,"qb"));
    assert(m.save(s,ticks,6,2) && s.str()=="6 2 0 empty 25 1\n6 2 1 qb 50 2\n");
    ticks[2]=125;
    assert(!m.save(s,ticks,6,2));
    while (m.n<m.limit) assert(m.mark(1,"more"));
    assert(!m.mark(1,"overflow"));
    FfnFence f[3];
    for (unsigned i=0;i<10000;i++) {
        Mock q;
        for (unsigned r=0;r<3;r++) {
            assert(f[r].begin() && !f[r].begin());
            if(i%2) assert(f[r].submit(q,r));
            assert(!f[r].read(q,r));
        }
        for (unsigned r=0;r<3;r++) {
            assert(f[r].download() && !f[r].download());
            assert(f[r].submit(q,r) && !f[r].submit(q,r));
        }
        assert(q.armed==7 && q.signals==3 && !q.waits && q.rings==3*(i%2));
        for(unsigned r=0;r<3;r++) assert(f[r].read(q,r) && !f[r].read(q,r));
        assert(!q.armed && q.waits==3);
    }
    for(unsigned stop=0;stop<4;stop++) {
        Mock q;
        assert(f[1].begin());
        if(stop>=1) assert(f[1].submit(q,1));
        if(stop>=2) assert(f[1].download());
        if(stop>=3) assert(f[1].submit(q,1));
        assert(f[1].drain(q,1) && q.signals==1 && q.waits==1 && !q.armed);
    }
    for(unsigned x=0;x<2;x++) {
        Mock q; q.fail_submit=x; q.fail_wait=!x;
        assert(f[x].begin() && !f[x].drain(q,x));
        assert(!f[x].begin() && !f[x].drain(q,x) && q.signals==1 && q.waits==1-x);
    }
    puts("PASS 10000 TP3 sync cycles, 4 partial drains, sticky submit/wait failures");
}
