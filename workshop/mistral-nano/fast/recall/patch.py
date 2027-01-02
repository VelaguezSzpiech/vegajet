from pathlib import Path
p=Path('tools/m5n/vj_m5n_engine.cpp')
s=p.read_text()
a="""    void coarse_scan(Rank& s,const Block& b,const vm::LaneRows& span,uint32_t first=0){
        const uint32_t M=span.m;"""
b="""#ifdef M5N_FAST_BENCH
    // Correctness control only. Keep the existing selector and remap ABI
    // (2048 IDs per output row) by using a single-row workspace for wider
    // block sets. Scores and attention are unchanged. Never time as a port.
    uint32_t diagnostic_budget=2048;
    unsigned bench_flags=0;
    void diagnostic_scan(Rank& s,const Block& b,const vm::LaneRows& span,uint32_t first) {
        if (capture_index || (diagnostic_budget!=4096 && diagnostic_budget!=8192 && diagnostic_budget!=16384))
            die("diagnostic coarse budget");
        auto* block_ids=reinterpret_cast<uint32_t*>(s.score+131072);
        for(unsigned j=0;j<span.m;++j) {
            const unsigned last=span.runs ? (span.row[j]&vm::kPositionMask) : span.lane_rows+j;
            vm::LaneRows single{};
            single.m=1;
            single.lane_rows=span.runs?span.lane_rows:last;
            if(span.runs) {
                single.runs=1;
                single.run[0]=256;
                single.row[0]=span.row[j];
            }
            auto* iq=s.iqrow+(first+j)*mk::kIdxHeads*mk::kIqueryRow;
            auto* iw=s.iw+(first+j)*mk::kIdxHeads;
            auto* output=s.sel+(first+j)*mk::kAttnTopk;
            const auto budget=std::min(diagnostic_budget,(last+1)/8u);
            if(last<65536 || budget<2048 || budget%8)die("diagnostic coarse bounds");
            for(uint32_t fine=0;fine<2;++fine) {
                const uint32_t cols=fine?8*budget:std::max(32768u,((last/8+128)&~127u));
                const vm::IdxScoreLanesKA query{{b.ikey,iq,iw,s.score,fine,cols},single};
                s.q.dispatch(s.k.block_score,query,true,1,cols/64,1,64);
                const mk::IdxSelectArgs arg{s.score,fine?output:block_ids,cols-1,cols,fine?topk:budget};
                s.q.dispatch(s.k.idx_select,arg,true,1);
            }
            s.q.dispatch(s.k.block_remap,mk::IdxSelectArgs{reinterpret_cast<float*>(block_ids),output,0,0,topk},true,1,8);
        }
    }
#endif
    void coarse_scan(Rank& s,const Block& b,const vm::LaneRows& span,uint32_t first=0){
#ifdef M5N_FAST_BENCH
        if(diagnostic_budget!=2048)return diagnostic_scan(s,b,span,first);
#endif
        const uint32_t M=span.m;"""
assert s.count(a)==1
p.write_text(s.replace(a,b))
p=Path('tools/m5n/m5n_fast_bench.inc');s=p.read_text()
a='        if(op=="load"){'
b='''        if(op=="variant") {
            std::string role,spec;
            if(!(plan>>role>>spec>>e.diagnostic_budget>>e.bench_flags) ||
               (e.diagnostic_budget!=2048 && e.diagnostic_budget!=4096 &&
                e.diagnostic_budget!=8192 && e.diagnostic_budget!=16384) || e.bench_flags>1)
                die("invalid measurement variant");
            std::fprintf(stderr,"FAST_VARIANT %s %s %u %u\\n",role.c_str(),spec.c_str(),e.diagnostic_budget,e.bench_flags);
            continue;
        }
        if(op=="load"){'''
assert a in s
s=s.replace(a,b)
s=s.replace('e.index_mode=exact?Engine::exact:Engine::stacked;', 'e.index_mode=exact?Engine::exact:Engine::stacked;')
p.write_text(s)
