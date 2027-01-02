from pathlib import Path
p=Path("tools/m5n/vj_m5n_engine.cpp")
s=p.read_text()
def repl(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
repl('    vjhsa::Kernel stacked_select;', '''    vjhsa::Kernel stacked_select;
#ifdef M5N_FAST_ARENA
    vjhsa::Kernel long_select;
#endif''')
repl('            k.stacked_select=K("vj_m5n_stacked_select","vj_m5n_stacked_select");','''            k.stacked_select=K("vj_m5n_stacked_select","vj_m5n_stacked_select");
#ifdef M5N_FAST_ARENA
            k.long_select=K("vj_m5n_long_select","vj_m5n_long_select");
#endif''')
repl('    bool lane_step = false;', '''    bool reading_prompt=false;
    bool lane_step = false;''')
repl('    void coarse_scan(Rank& s,const Block& b,const vm::LaneRows& span,uint32_t first=0){\n#ifdef M5N_FAST_BENCH\n        if(diagnostic_budget!=2048)return diagnostic_scan(s,b,span,first);\n#endif', '''    bool parallel_index() const {
#ifdef M5N_FAST_BENCH
        return bench_flags&2;
#elif defined(M5N_FAST_ARENA) && defined(M5N_STACKED_SELECT)
        return true;
#else
        return false;
#endif
    }
    unsigned block_budget() const {
#ifdef M5N_FAST_BENCH
        if(!parallel_index() || ((bench_flags&4) && !reading_prompt) ||
           ((bench_flags&8) && reading_prompt))return 2048;
        return diagnostic_budget;
#else
        return 2048;
#endif
    }
    void coarse_scan(Rank& s,const Block& b,const vm::LaneRows& span,uint32_t first=0){
#ifdef M5N_FAST_BENCH
        if(!parallel_index() && diagnostic_budget!=2048)return diagnostic_scan(s,b,span,first);
        if(capture_index && block_budget()!=2048)die("capture only supports 2048 blocks");
#endif
        // Every selected anchor must be causal, including mixed-length batches.
        // The row table is split at 128K before this call. A contiguous
        // prefill without a row table may cross the same boundary.
        constexpr unsigned boundary=131072;
        if(!span.runs && block_budget()>8192 && span.lane_rows<boundary &&
                span.lane_rows+span.m>boundary){
            auto left=span,right=span;
            left.m=boundary-span.lane_rows;
            right.m-=left.m;
            right.lane_rows=boundary;
            coarse_scan(s,b,left,first);
            coarse_scan(s,b,right,first+left.m);
            return;
        }
        const unsigned begin=span.runs?(span.row[0]&vm::kPositionMask):span.lane_rows;
        const unsigned budget=std::min(block_budget(),begin<boundary?8192u:16384u);''')
repl('const uint32_t cols=fine?16384u:std::max(32768u,((last/8+128)&~127u));','const uint32_t cols=fine?budget*8u:std::max(32768u,((last/8+128)&~127u));')
repl('''            const mk::IdxSelectArgs arg{s.score,fine?output:block_ids,cols-1,cols,topk};
#ifdef M5N_STACKED_SELECT''','''            const mk::IdxSelectArgs arg{s.score,fine?output:block_ids,cols-1,cols,fine?topk:budget};
#if defined(M5N_FAST_ARENA) && defined(M5N_STACKED_SELECT)
            if (parallel_index() && (cols>32768 || arg.topk!=2048)) {
                // Dynamic histogram, 16 padded shards and 18 scalar words.
                s.q.dispatch(s.k.long_select,arg,true,M,1,1,1024,(16*257+18)*sizeof(uint32_t));
            } else
#endif
#ifdef M5N_STACKED_SELECT''')
repl('reinterpret_cast<float*>(block_ids),output,0,0,topk},true,M,8);','reinterpret_cast<float*>(block_ids),output,0,budget,topk},true,M,8);')
at=s.index('vm::arena::split(lane_rows,')
end=s.index('\n                });',at)
s=s[:end]+s[end:].replace('                });','                },block_budget()>8192);',1)
p.write_text(s)
p=Path('tools/m5n/m5n_arena.hpp')
s=p.read_text().replace('uint32_t mask,Emit emit) {','uint32_t mask,Emit emit,bool wide=false) {').replace('auto coarse=[&](uint32_t t){return (rows.row[t]&mask)>=65536;};','''auto coarse=[&](uint32_t t){
        const auto p=rows.row[t]&mask;
        return (p>=65536)+(wide && p>=131072);
    };''').replace('end-first,coarse(first));','end-first,coarse(first)!=0);')
p.write_text(s)
p=Path('tools/m5n/m5n_spec_engine.inc')
s=p.read_text().replace('''        const int first = prefill(ids, chunk, nullptr, offset);''','''        reading_prompt=true;
#ifdef M5N_FAST_BENCH
        const auto previous_mode=index_mode;
        if(bench_flags&16) index_mode=exact;
#endif
        const int first = prefill(ids, chunk, nullptr, offset);
#ifdef M5N_FAST_BENCH
        index_mode=previous_mode;
#endif
        reading_prompt=false;''')
p.write_text(s)
p=Path('tools/m5n/m5n_fast_bench.inc')
s=p.read_text().replace('e.bench_flags>1)', 'e.bench_flags>31)').replace('std::string op,raw_key;', 'std::string op,raw_key,suite;').replace('        if(op=="variant") {','''        if(op=="suite") {
            if(!(plan>>suite) || (suite!="original" && suite!="public"))die("invalid suite");
            suite=suite=="original"?"":"public-";
            raw_key.clear();
            continue;
        }
        if(op=="variant") {''').replace('const auto tail=ids(name+"."+std::to_string(i+1));','const auto tail=ids((op=="recall"?"":suite)+name+"."+std::to_string(i+1));')
p.write_text(s)
p=Path('ops/kernels/m5n/vj_m5n_lanes_large.hip')
s=p.read_text().replace('blocks[t*2048+(j>>3)]','blocks[__umul24(t,a.nmax>>3)+(j>>3)]').replace('k->score)[t*2048+(x>>3)]','k->score)[__umul24(t,k->nmax)+(x>>3)]')
p.write_text(s)
p=Path('ops/kernels/m5n/vj_m5n_packed_score.hip')
s=p.read_text().replace('ids[row * 2048 + (j >> 3)]','ids[__umul24(row, a.nmax >> 3) + (j >> 3)]')
p.write_text(s)
p=Path('tools/m5n/build_engine.sh')
s=p.read_text().replace('stacked_select=stacked_select','stacked_select="stacked_select long_select"').replace('            stacked_select) k=', '            long_select) k=long_select; flags="-DIDX_SHARDS=16 -DIDX_UNROLL=16";;\n            stacked_select) k=')
p.write_text(s)
p=Path('tools/m5n/fast_abi.txt')
p.write_text(p.read_text()+'vj_m5n_long_select=32\n')
