# Build-only derivative of the upstream synthetic one-row planner fixture.
from pathlib import Path
fixture=Path('source/tests/test_hy41_rows_step.cpp').read_text().split('    uint64_t bad = 0,')[0]
fixture=fixture.replace('int main(int argc, char** argv) {','''#include <cassert>
#include "tools/hy41/slots/native_state.hpp"
int main(int argc, char** argv) {
    const uint32_t card=std::atoi(argv[2]);
    const uint32_t context=131072;''')
fixture=fixture.replace('alloc_step(std::ref(rows), 2048, kLayers)', 'alloc_step(std::ref(rows), context, kLayers, false, true)').replace('vocab_range(0)', 'vocab_range(card)')
fixture=fixture.replace('    const auto build =', '''    const auto f0 = far::alloc(std::ref(rows),context,far::kFar5,kLayers);
    slots::NativeState layout(context,far::kFar5);
    const auto build =''')
fixture=fixture.replace('const StepBuffers b = rows.row(b0, m);','''StepBuffers b = rows.row(b0, m);
        auto f=rows.row(f0,m);
        const uint64_t private_bases[]={0x8100000000,0x8000000000,0x8400000000,0x8200000000};
        if(m!=1)layout.bind(b,f,private_bases[m],layout.bytes());
        for (auto& i:f.inbox) i=0x5a0000000;
        ''').replace('{0, 3, pos, kLayers','{card, 3, far::near_pos(pos), kLayers').replace('nullptr, 0, &replay','nullptr, card, &replay').replace('q8s_step_patch(v, 0,','q8s_step_patch(v, card,').replace('peers, 0, kLayers','peers, card, kLayers')
fixture=fixture.replace('        list.clear(), bar.clear();','''        assert(far::patch(v,w,b,f,card,pos,0,kLayers,true).empty());
        list.clear(), bar.clear();''')
fixture=fixture.replace('        if (on.screen && !std::getenv', '''        std::vector<PatchEnt> patch;
        build_launch_patch(list, patch);
        uint32_t t=42,n=1,ep=12,se=2;
        apply_launch_patch(list,patch,pos,t,n,ep,se);
        if (on.screen && !std::getenv''')
# Keep all logical addresses in one simulated arena (<128 GiB relative addressing).
fixture=fixture.replace('if(m!=1)layout.bind(b,f,private_bases[m],layout.bytes());','if(m!=1)layout.bind(b,f,mem.base+private_bases[m]-0x8000000000,layout.bytes());')
fixture+='''    const uint32_t pos[]={4096,3071,65537,4094};
    for (uint32_t k=2;k<=4;k++) {
        std::vector<Launch> l[4]; std::vector<uint8_t> bar; indep_attn::Lists ls;
        for (uint32_t m=0;m<k;m++){build(m,pos[m],l[m],bar);ls.push_back(&l[m]);}
        RowsOpts o{};o.independent=true;o.attn=true;o.rmc=true;o.rmq=true;
        std::vector<RowLaunch> out;std::string why;
        if(!rows_merge(ls,bar,o,out,&why)) {fprintf(stderr,"%s\\n",why.c_str());return 2;}
        unsigned qk=0,win=0,sp=0;
        for(auto& q:out) if(indep_attn::is_merged(q.x.kernel)) {
            assert(q.barrier && q.rows==k && rows_has_one(q.x));
            if(strstr(q.x.kernel,"rmqi"))qk++; else if(strstr(q.x.kernel,"win"))win++; else sp++;
            for (uint32_t m=0;m<k;++m){
                Launch back; uint64_t counter=1; assert(rows_attn_row(q.x,k,m,back,counter) && !counter);
                auto& x=l[m][q.site]; assert(!strcmp(back.kernel,x.kernel) && back.gx==x.gx && back.gy==x.gy && back.block==x.block && back.bytes==x.bytes && !memcmp(back.ka,x.ka,x.bytes));
            }
        }
        printf("rank=%u K=%u QK=%u window=%u sparse=%u exact scalar ABI\\n",card,k,qk,win,sp);fflush(stdout);
        assert(qk==42 && win==30 && sp==12);
    }
}
'''
Path('build/full_rows.cpp').write_text(fixture)
