from pathlib import Path
p=Path("tools/m5n/m5n_fast_capture.inc")
s=p.read_text().replace('    std::array<std::vector<int>,4> raw_tokens{};', '    std::array<std::vector<int>,4> raw_tokens{},paired_tokens{};')
p.write_text(s)
p=Path('tools/m5n/vj_m5n_engine.cpp')
s=p.read_text().replace('        if(e.save_raw)e.raw_tokens.at(i)=q.ids;', '        if(e.save_raw)e.raw_tokens.at(i)=q.ids;\n        if(e.check_raw)e.paired_tokens.at(i)=q.ids;')
p.write_text(s)
p=Path('tools/m5n/m5n_fast_bench.inc')
s=p.read_text().replace('    std::string op,raw_key,suite;', '    bool replay_splits=false;\n    std::string op,raw_key,suite;').replace('        if(op=="suite") {','''        if(op=="pairs"){
            if(!(plan>>replay_splits))die("invalid replay option");
            continue;
        }
        if(op=="suite") {''')
s=s.replace('''            serve_lanes(e,req,4,{2},32,int(m),false,false,stderr);
            e.save_raw=e.check_raw=false;''','''            auto original=req;
            serve_lanes(e,req,4,{2},32,int(m),false,false,stderr);
            if(m && replay_splits && e.check_raw &&
                    std::any_of(e.seen_split.begin(),e.seen_split.end(),[](bool x){return x;})){
                // Recreate greedy decoding from the checkpoint, inspect the
                // other side of a first split, and require raw reproducibility.
                auto previous=e.raw_tokens;
                e.raw_tokens=e.paired_tokens;
                e.seen_split={};
                restore();
                std::fprintf(stderr,"FAST_ARM reverse %s %u %u 0 %u %u\\n",name.c_str(),stop,c,n,exact);
                serve_lanes(e,original,4,{2},32,0,false,false,stderr);
                for(unsigned i=0;i<c;++i)
                    if(e.paired_tokens[i]!=previous[i])die("raw replay mismatch");
                e.raw_tokens=std::move(previous);
            }
            e.save_raw=e.check_raw=false;''')
p.write_text(s)
