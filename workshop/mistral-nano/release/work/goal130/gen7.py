from pathlib import Path
src=Path('radix.cpp').read_text()
def repl(a,b):
 global src
 assert src.count(a)==1,(a,src.count(a))
 src=src.replace(a,b)
repl('static bool use_idx=false;','static bool use_idx=true, use_score=false, use_chunk=false;')
repl('vjhsa::Kernel row_mix, recent, wire8, stacked_select,','vjhsa::Kernel row_mix, recent, wire8, packed_score[2], full_chunk, stacked_select,')
repl('s.stacked_select=K("vj_m5n_stacked_select","vj_m5n_stacked_select");','''s.stacked_select=K("vj_m5n_stacked_select","vj_m5n_stacked_select");
        s.packed_score[0]=K("vj_m5n_packed_score_coarse","vj_m5n_packed_score");
        s.packed_score[1]=K("vj_m5n_packed_score_fine","vj_m5n_packed_score");
        s.full_chunk=K("vj_m5n_full_chunk","vj_m5n_full_chunk");''')
repl('            s.q.dispatch(s.k.block_score,vm::IdxScoreLanesKA{{b.ikey,s.iqrow,s.iw,dst,fine,cols},span},true,M,cols/64,1,64);','''            const vm::IdxScoreLanesKA query{{b.ikey,s.iqrow,s.iw,dst,fine,cols},span};
            bool packed=use_score && lane_step && span.m==M && M<=vm::kLaneMaxRows &&
                        span.runs && index_mode==stacked && topk==2048u;
            for(unsigned i=0;packed && i<span.runs;++i)
                packed=(span.run[i]>>8)>=1u && (span.run[i]>>8)<=3u;
            if(packed) s.q.dispatch(s.packed_score[fine],query,true,fine?M:span.runs,cols/(fine?128:64),1,128);
            else s.q.dispatch(s.k.block_score,query,true,M,cols/64,1,64);''')
chunk='''            bool full_chunk=use_chunk && !draft && !paired && topk==2048 && nchunk==16 &&
                            (nh==5 || nh==6) && M>=9 && M<=vm::kLaneMaxRows;
            for(unsigned t=0;full_chunk && t<M;++t)
                full_chunk=(hist.row[t]&vm::kPositionMask)>=topk;
            if(full_chunk)
                s.q.dispatch(s.full_chunk,vm::AttnChunkLanesKA{{s.qrow,b.kv,chosen,s.apart,s.astat,0,nh,nchunk,topk},hist},true,M,16,1,256);
            else
'''
start='            s.q.dispatch(\n                s.k.attn_chunk_lanes,'
repl(start,chunk+start)
Path('att/dispatch.inc').write_text(chunk)
repl('int8wire=side>=2?3:0; use_idx=side&1;','''int8wire=(side&2)?3:0; use_idx=true;
                    use_score=(side&1);
                    use_chunk=((side&5)==1 || (side&5)==4);''')
repl('''                    for(int side:{0,1,1,0})play256(base+side,5,2);
                    for(int k:{1,2,2,1})play256(base+1, 0,k);
                    pause_between();''','''                    for(int side:{0,4,5,1,1,5,4,0}){
                        play256(base+side,5,2);
                        if(trial_no%4==0)pause_between();
                    }
                    for(int k:{1,2,2,1})play256(base+1, 0,k);
                    pause_between();''')
repl('for(int c:{0,1,2,3,3,2,1,0})','for(int c:{0,4,5,1,2,6,7,3,3,7,6,2,1,5,4,0})')
repl('if(rep==4)pause_between();','if(rep && !(rep%4))pause_between();')
repl('if(rep<4)arm("profile"','if(rep<8)arm("profile"')
Path('focus.cpp').write_text(src)
for suffix in ['check','wave','measure.py','launch']:
 f=Path('radix-'+suffix)
 t=f.read_text().replace('radix','focus').replace('"$W/selector"','"$W/fullset"').replace('--max-sec 560','--max-sec 640')
 if suffix=='wave':assert 'test ! -e "$W/$1.jsonl"' in t
 Path('focus-'+suffix).write_text(t)
Path('bfocus').write_text(Path('bradix').read_text().replace('radix','focus'))
w=Path.cwd()
modules=w/'fullset'
modules.mkdir(exist_ok=True)
def register(name,path):
 link=modules/name
 if link.is_symlink():assert link.resolve()==path.resolve()
 else:link.symlink_to(path)
 assert link.is_file()
for f in (w/'selector').glob('*.co'):register(f.name,f)
for name,path in [('packed_score_coarse','index2/s2k64.co'),('packed_score_fine','index2/s1k128.co'),('full_chunk','att/l2f2h3.co')]:
 register('long20_vj_m5n_'+name+'.co',w/path)
