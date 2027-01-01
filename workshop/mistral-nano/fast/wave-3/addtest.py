from pathlib import Path
src=Path('wave-3/tests/test_fastlease.cpp').read_text()
dst=Path('integration/tests/test_m5n_fast_lease.cpp')
t=dst.read_text()
t=t[:t.index('int main()')]
t=t.replace('#include <cstdio>', '''#include <cstdio>
#ifdef M5N_FAST_ARENA
#include "tools/m5n/m5n_lane_sched.hpp"
#include "tools/m5n/m5n_resident.hpp"
namespace {
using namespace vegajet::m5n;
''')
s=src[src.index('    struct ReproBe'):src.index('    LaneGate gate;',src.index('    struct ReproBe'))]
t+='void queued_reads(){\n'+s.replace('bool interleave()', 'bool live_lease() const { return true; }\n        bool interleave()').replace('auto est = lease.', 'assert(i==seen_pending.size());\n                auto est = lease.')
t+='''    const std::vector<int> eos{2};
    LaneStats stats;
    auto done=[](size_t,const LaneResult&){};
    LanePool<ReproBe,decltype(done)> pool{be,reqs,eos,done,stats,{}};
    pool.cursor=3;  // admission order is independent of the last active slot
    pool.at.resize(4);
    for (unsigned j=1;j<=4;++j) {
        pool.fill();
        assert(pool.queued==j);
        for(unsigned slot=0;slot<4;++slot) {
            auto& lane=pool.at[slot];
            const auto used=be.lease.usage[slot];
            assert(lane.prompting==(slot<std::min(j,2u)));
            assert(!lane.prompting || (used.unread==p.size()-lane.pos && used.output==4096 && lane.pos>0));
            assert(lane.prompting || (!used.unread && !used.output));
        }
    }
    assert(be.admitted==2 && be.refused==2);
    assert(be.seen_pending[1]<=800000 && be.seen_pending[2]>800000);
    std::puts("PASS FIFO lease accounting. Two admitted, two refused, no unbudgeted lanes.");
}
void shorter_fork(){
    std::array<ResidentPrefix,4> resident{};
    std::vector<int> doc(1047552,7);
    resident[0].save(doc,doc.size());
    const uint64_t count=250150;
    unsigned best=4;
    uint64_t score=0;
    for(unsigned i=0;i<4;++i){
        auto hit=arena::affinity(1ull<<(i?62:61),i,count,resident[i^1].tokens.size());
        if(best==4||hit>score) best=i,score=hit;
    }
    assert(best==2 && !arena::overlaps(best,count,0,doc.size()));
    assert(arena::affinity(0,0,count,0)>arena::affinity(1ull<<62,1,count,doc.size()));
    assert(arena::affinity(1ull<<63,0,1048576,0)>arena::affinity(1ull<<62,2,count,0));
    doc.push_back(1);
    assert(resident[0].match(doc)==1047552);
    std::puts("PASS 250K fork preserves 1M preload.");
}
}
#endif
int main(){
#ifdef M5N_FAST_ARENA
    queued_reads();
    shorter_fork();
#endif
'''+dst.read_text().split('int main(){\n')[1]
dst.write_text(t)
