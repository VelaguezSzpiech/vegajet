from pathlib import Path
p=Path("tools/m5n/vj_m5n_engine.cpp")
s=p.read_text().replace('    vjhsa::Kernel long_select;', '    vjhsa::Kernel long_select,vote_blocks,merge_blocks,write_blocks;')
s=s.replace('            k.long_select=K("vj_m5n_long_select","vj_m5n_long_select");','''            k.long_select=K("vj_m5n_long_select","vj_m5n_long_select");
            k.vote_blocks=K("vj_m5n_parallel_select","vj_m5n_vote_blocks");
            k.merge_blocks=K("vj_m5n_parallel_select","vj_m5n_merge_blocks");
            k.write_blocks=K("vj_m5n_parallel_select","vj_m5n_write_blocks");''')
s=s.replace('    unsigned wider_pairs=15;', '''    bool use_slabs()const{
#ifdef M5N_FAST_BENCH
        return bench_flags&256;
#else
        return false;
#endif
    }
    bool use_scalar_radix()const{
#ifdef M5N_FAST_BENCH
        return bench_flags&512;
#else
        return false;
#endif
    }
    unsigned wider_pairs=15;''')
s=s.replace('''            if (parallel_index() && (cols>32768 || arg.topk!=2048)) {''','''            if(use_slabs() && (cols>32768 || arg.topk!=2048)){
                // Disjoint temporary area beyond the scores and block IDs.
                // 4 radix digits, per-slab greater/equal counts, then scatter.
                constexpr unsigned slabs=32;
                static_assert(147456+slabs*256+256<vm::arena::limit);
                auto a=arg;
                for(unsigned pass=0;pass<=5;++pass){
                    a.pos=(M<<8)|pass;
                    s.q.dispatch(pass<4?s.k.vote_blocks:s.k.write_blocks,a,true,M,slabs);
                    if(pass<5)s.q.dispatch(s.k.merge_blocks,a,true,M);
                }
            } else if (parallel_index() && (cols>32768 || arg.topk!=2048)) {''')
s=s.replace('''            // Only full rows of the existing stacked selector, never prefill.
            if (cols<=32768 && lane_step && M<=vm::kLaneMaxRows && index_mode==stacked && topk==2048u)''','''            // Only padded, causal rows of the small selector. A scalar
            // decode can use it with the same score and output strides.
            if (cols<=32768 && (lane_step || (use_scalar_radix() && M==1)) &&
                    M<=vm::kLaneMaxRows && index_mode==stacked && topk==2048u)''')
p.write_text(s)
p=Path('tools/m5n/m5n_fast_bench.inc')
p.write_text(p.read_text().replace('e.bench_flags>255)', 'e.bench_flags>1023)'))
p=Path('tools/m5n/build_engine.sh')
s=p.read_text().replace('stacked_select="stacked_select long_select"','stacked_select="stacked_select long_select parallel_select"')
s=s.replace('            long_select) k=', '            parallel_select) k=parallel_select; flags="-DM5N_SLABS=32 -DM5N_HISTS=4";;\n            long_select) k=')
p.write_text(s)
p=Path('tools/m5n/fast_abi.txt')
p.write_text(p.read_text()+Path('/srv/dev-bulk/builds/m5n/fast/blockradix/abi.txt').read_text())
