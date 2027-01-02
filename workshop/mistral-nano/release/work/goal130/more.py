from pathlib import Path
src=Path('wire.cpp').read_text()
def repl(a,b):
 global src
 assert src.count(a)==1,(a,src.count(a))
 src=src.replace(a,b)
repl('static bool enable_rows=false, fused=false, int8wire=false;', 'static bool enable_rows=false, fused=false; static int int8wire=0;')
repl('wire8, rowdown[2];','wire8, rowdown[2], down8b[2], lat8;')
repl('        s.rowdown[0]=K(','''        s.lat8=K("i8lat","vj_m5n_latent_i8");
        s.down8b[0]=K("i8down4","vj_m5n_compact_down");
        s.down8b[1]=K("i8down8","vj_m5n_compact_down");
        s.rowdown[0]=K(''')
repl('kLaneCellClasses + (kCompact ? vm::kLaneMaxRows - 8 : 0);','kLaneCellClasses + (kCompact ? 2*(vm::kLaneMaxRows - 8) : 0);')
repl('int8wire?s.wire8:s.row_mix','((int8wire&1) || ((int8wire&4)&&buf==&Rank::part))?s.wire8:s.row_mix')
repl('l_lat = lat_layout(M);\n        count_cells(l_mix);','l_lat = rows_down&&(int8wire&2) ? kLaneCellClasses+(vm::kLaneMaxRows-8)+M-9 : lat_layout(M);\n        count_cells(l_mix);')
repl('rows_down?s.rowdown[M>17]:s.fuse8[M > 17]','rows_down?((int8wire&2)?s.down8b[M>17]:s.rowdown[M>17]):s.fuse8[M > 17]')
repl('s.q.dispatch(s.k.up_lat_fast[1], l, true, M,','s.q.dispatch(rows_down&&(int8wire&2)?s.lat8:s.k.up_lat_fast[1], l, true, M,')
repl('int8wire=turbo&&side;','int8wire=turbo?side:0;')
i=src.index('    void coarse_scan(')
j=src.index('#endif',i)
src=src[:i]+Path('index/capture.inc').read_text()+src[j:]
i=src.index('            if(mode=="final"){')
a=src.index('                    std::ofstream out(name+".f32"',i)
b=src.index('                    size_t got',a)
src=src[:a]+'''                    std::ofstream out;
                    std::ifstream prior;
                    if(width==1) {
                        out.open(name+".f32",std::ios::binary);
                        if(!out)die("create logit capture");
                    } else {
                        prior.open(name+".f32",std::ios::binary);
                        if(!prior)die("load width-one logits");
                    }
                    std::vector<float> verify_logits(vm::kVocab);
                    size_t drift=0;
''' + src[b:]
i=src.index('                    auto one=',i)
j=src.index('                    return got;',i)
frag=src[i:j]
frag=frag.replace('out.write((char*)meta,sizeof meta);','''if(width==1)out.write((char*)meta,sizeof meta);
                        else {
                            uint32_t ids[2];
                            prior.seekg(size_t(t*10+i)*(8+4*vm::kVocab));
                            prior.read((char*)ids,8);
                            prior.read((char*)verify_logits.data(),4*vm::kVocab);
                            if(!prior || ids[0]!=unsigned(i) || ids[1]!=unsigned(t))die("logit ordering");
                        }''')
frag=frag.replace('out.write((char*)x,len*4);','''if(width==1)out.write((char*)x,len*4);
                            else drift+=std::memcmp(x,verify_logits.data()+n,len*4)!=0;''')
frag=frag.replace('out.close();if(!out||total!=640)die("teacher length");','''if(width==1)out.close();if(!out||total!=640)die("teacher length");
                    fprintf(stderr,"BYTECHECK %s width %d mismatched rank-position pairs %zu\\n",name.c_str(),width,drift);''')
src=src[:i]+frag+src[j:]
a=src.index('                for(int pol:{-1,5,0})')
b=src.index('                auto prose=test;',a)
src=src[:a]+'''                // Side 1 standalone, side 2 experts+latent, side 3 all, side 4 FFN output alone.
                for(int k:{2,1}){
                    for(int side:{0,3,2,4,4,2,3,0})play256(side,k==2?5:0,k);
                    pause_between();
                }
                for(int side:{2,3,4}){
                    mode_arm(side,5);
                    for(int n:{1,2,3})teacher(n,folder+"/teacher"+std::to_string(side));
                    if(side!=4)pause_between();
                }
                pause_between();
''' +src[b:]
a=src.index('                mode_arm(0,5);')
b=src.index('                test=prose;',a)
src=src[:a]+'''                for(int side:{0,1,2,3,4}) {
                    mode_arm(0,5);
                    for(int i=0;i<10;i++){
                        e.prefill_lane(i,prose[i].ids,32);
                        if(e.cached!=Engine::boundary) die("missed common prefix");
                    }
                    e.set_lane(0);
                    mode_arm(side,5);
                    fprintf(stderr,"RECALL %d\\n",side);
                    serve_lanes(e,test,lanes,eos_list,32,2,false,false,stderr);
                    if(side==1||side==3)pause_between();
                }
''' +src[b:]
repl('                for(int c:{0,1,1,0}){','''                for(int c:{0,2,3,4,4,3,2,0}){
                    if(rep==4)pause_between();''')
repl('if(rep<2)arm("profile",m,12,true,0);','if(rep<4)arm("profile",m,12,true,0);')
a=src.index('                fprintf(stderr,"FINISH paused',src.index('                for(int c:{0,2,3,4,4,3,2,0})'))
src=src[:a]+'''                mode_arm(0,5);
                std::ofstream snapshot(folder+"/scores.bin",std::ios::binary);
                for(unsigned m:{15,20,30}) {
                    std::vector<vm::LaneRow> rows;
                    std::vector<int> tok;
                    for(unsigned i=0;i<10;i++){
                        e.prefill_lane(i,test[i].ids,32);
                        if(e.cached!=Engine::boundary)die("capture prefix");
                        for(unsigned j=0;j<m/10+(i<m%10);j++){
                            rows.push_back({i,uint32_t(test[i].ids.size()+j)});
                            tok.push_back(oracle[i].at(j));
                        }
                    }
                    e.set_lane(0); e.flush();e.stay_cool();
                    e.idx_capture_begin(m);
                    auto out=e.step_rows(rows,tok,{});
                    e.flush();
                    e.idx_capture_end(snapshot);
                    int diff=0;
                    for(unsigned j=0;j<m;j++) {
                        auto r=rows.at(j);
                        diff+=out.at(j)!=oracle[r.lane].at(1+r.pos-test[r.lane].ids.size());
                    }
                    fprintf(stderr,"SCORES M%u diff %d\\n",m,diff);
                }
                snapshot.close();if(!snapshot)die("score file");
''' +src[a:]
Path('more.cpp').write_text(src)
for suffix in ['check','wave','measure.py','launch']:
 f=Path('wire-'+suffix)
 t=f.read_text().replace('wire','more').replace('"$W/modules"','"$W/all8/modules"')
 Path('more-'+suffix).write_text(t)
Path('bmore').write_text(Path('bwire').read_text().replace('wire','more'))
