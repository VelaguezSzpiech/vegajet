from pathlib import Path
import os
p=Path(os.environ['P'])/'tools/m5n/vj_m5n_engine.cpp'
s=p.read_text()
def repl(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b)
repl('    vjhsa::Kernel group[2], xup[2], fuse8[2], pick, grid[4];','''    vjhsa::Kernel group[2], xup[2], fuse8[2], pick, grid[4];
#ifdef M5N_TURBO_MAX
    vjhsa::Kernel tail_direct, tail_quick, tail_pick, tail_group[2];
#endif''')
repl('    bool reading_prompt=false;','''    bool reading_prompt=false;
#ifdef M5N_TURBO_MAX
#ifndef M5N_INT8_ROWS
#error M5N_TURBO_MAX requires target-only INT8 row exchange
#endif
    static_assert(M5N_TURBO_MAX==80 || M5N_TURBO_MAX==100);
#ifdef M5N_FAST_BENCH
    unsigned tail_permille = 0;
    bool exact_anchor = false;
#else
    static constexpr unsigned tail_permille=M5N_TURBO_MAX;
    static constexpr bool exact_anchor=false;
#endif
    // Each run is a contiguous chain in one conversation. Only the diagnostic
    // anchor arm excludes its first row. The shipped policy may never depend
    // on whether a row was predicted speculatively.
    uint32_t tail_rows() const {
        if(!tail_permille || !lane_step || !use_int8 || reading_prompt)return 0;
        if(!M || M>30 || !lane_rows.runs || lane_rows.m!=M)die("bad compact route shape");
        uint32_t mask=(1u<<M)-1u;
        if(exact_anchor)for(unsigned j=0;j<lane_rows.runs;++j){
            unsigned first=lane_rows.run[j]&255u;
            if(first>=M)die("invalid route anchor");
            mask&=~(1u<<first);
        }
        return mask;
    }
#endif''')
repl('        s.route12 = K("route12", "vj_m5n_direct_route");','''        s.route12 = K("route12", "vj_m5n_direct_route");
#ifdef M5N_TURBO_MAX
        s.tail_direct = K("tail","vj_m5n_direct_route");
        s.tail_quick = K("tailquick","vj_m5n_tail_quick");
        s.tail_pick = K("tailpick","vj_m5n_tail_pick");
        for(unsigned i=0;i<2;++i)
            s.tail_group[i] = K(i?"tailgroup8":"tailgroup4","vj_m5n_tail_group");
#endif''')
a='''            if(total) s.q.dispatch(single ? s.quick_row : parallel ? s.conv_parallel : s.k.stage1_lanes,
                                    ka,!select && !replay_gdp,total);
#ifdef M5N_PACKED
            const bool fused_route = (low_options & 2) && moe && M >= 2 && M <= 8;
            if (fused_route) {'''
b='''#ifdef M5N_TURBO_MAX
            const auto drops=(moe && !draft)?tail_rows():0u;
            if(total && single && drops) {
                struct One { vm::Stage1LanesKA a; unsigned cap; };
                static_assert(sizeof(One)==576);
                s.q.dispatch(s.tail_quick, One{ka,tail_permille},!select && !replay_gdp,total);
            } else
#endif
            if(total) s.q.dispatch(single ? s.quick_row : parallel ? s.conv_parallel : s.k.stage1_lanes,
                                    ka,!select && !replay_gdp,total);
#ifdef M5N_PACKED
#ifdef M5N_TURBO_MAX
            const bool fused_route = drops ? M<=16 : (low_options & 2) && moe && M >= 2 && M <= 8;
            if(drops && !single) {
                const mk::RouterArgs ra{s.lg,b.bias,s.ids,s.rw,3.16f,s.items,s.tokref,s.nitems};
                struct Route { mk::RouterArgs a; unsigned first,second; };
                static_assert(sizeof(Route)==72);
                if(fused_route)
                    s.q.dispatch(s.tail_direct,Route{ra,M,drops|(tail_permille<<16)},false,
                                 1,1,1,64*std::max(M,8u),528*sizeof(unsigned));
                else
                    s.q.dispatch(s.tail_pick,Route{ra,drops,tail_permille},false,M,1,1,64);
            } else if(!drops)
#else
            const bool fused_route = (low_options & 2) && moe && M >= 2 && M <= 8;
#endif
            {
            if (fused_route) {'''
repl(a,b)
a='            if (moe && !single && !fused_route) s.q.dispatch(s.pick, s1.router, false, M, 1, 1, 64);'
repl(a,a+'\n            }')
a='            if (moe && !single && !fused_route) s.q.dispatch(s.group[M > 17], s1.plan, !(gdp && !replay_gdp), 1);'
repl(a,'''#ifdef M5N_TURBO_MAX
            if(drops && !fused_route) {
                struct TailPlan { mk::PlanArgs a; const float* w; };
                static_assert(sizeof(TailPlan)==48);
                s.q.dispatch(s.tail_group[M>17],TailPlan{s1.plan,s.rw},!(gdp && !replay_gdp),1);
            } else
#endif
'''+a)
p.write_text(s)
p=p.parent/'m5n_fast_bench.inc'
s=p.read_text()
repl('        if(op=="transport"){','''#ifdef M5N_TURBO_MAX
        if(op=="mass"){
            unsigned budget,anchor;
            if(!(plan>>budget>>anchor) || (budget!=0 && budget!=80 && budget!=100) ||
               anchor>1 || (anchor && !budget))die("invalid expert budget");
            e.drop_recorded();
            e.flush();
            e.tail_permille=budget;
            e.exact_anchor=anchor;
            std::fprintf(stderr,"FAST_MASS %u %u\\n",budget,anchor);
            continue;
        }
#endif
        if(op=="transport"){''')
p.write_text(s)
p=Path(os.environ['B'])/'validate-plan.py'
s=p.read_text()
repl("    if op=='transport':","""    if op=='mass':
        assert args in [['0','0'],['80','0'],['100','0'],['80','1'],['100','1']]
        continue
    if op=='transport':""")
p.write_text(s)
