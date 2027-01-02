from pathlib import Path
src=Path('more.cpp').read_text()
def repl(a,b):
 global src
 assert src.count(a)==1,(a,src.count(a))
 src=src.replace(a,b)
repl('static int int8wire=0;', 'static int int8wire=0;static bool use_idx=false;')
repl('wire8, rowdown[2],','wire8, stacked_select, rowdown[2],')
repl('        s.lat8=K(','''        s.stacked_select=K("vj_m5n_stacked_select","vj_m5n_stacked_select");
        s.lat8=K(''')
repl('            s.q.dispatch(s.k.idx_select,mk::IdxSelectArgs{dst,fine?s.sel:block_ids,cols-1,cols,topk},true,M);','''            const auto arg=mk::IdxSelectArgs{dst,fine?s.sel:block_ids,cols-1,cols,topk};
            if(use_idx && lane_step && M<=vm::kLaneMaxRows && index_mode==stacked && topk==2048u)
                s.q.dispatch(s.stacked_select,arg,true,M,1,1,1024);
            else s.q.dispatch(s.k.idx_select,arg,true,M);''')
repl('int8wire=turbo?side:0;','int8wire=side>=2?3:0; use_idx=side&1;')
i=src.index('                // Side 1 standalone')
j=src.index('                auto prose=test;',i)
src=src[:i]+'''                // Even controls. 0/1 Q8, 2/3 full INT8.
                for (int base : {0,2}) {
                    for(int side:{0,1,1,0})play256(base+side,5,2);
                    for(int k:{1,2,2,1})play256(base+1, k==2?0:0,k);
                    pause_between();
                }
                for(int side:{1,3}){
                    mode_arm(side,5);
                    for(int n:{1,2,3})teacher(n,folder+"/teacher"+std::to_string(side));
                    pause_between();
                }
''' +src[j:]
repl('for(int side:{0,1,2,3,4})','for(int side:{1,3})')
repl('if(side==1||side==3)pause_between();','if(side==1)pause_between();')
repl('for(int c:{0,2,3,4,4,3,2,0})','for(int c:{0,1,2,3,3,2,1,0})')
i=src.index('                mode_arm(0,5);\n                std::ofstream snapshot')
j=src.index('                fprintf(stderr,"FINISH paused',i)
p=Path('phase.cpp').read_text()
x=p[p.index('                  for(unsigned count:{143456,8160})'):p.index('                fprintf(stderr,"FINISH paused',p.index('                  for(unsigned count:{143456,8160})'))]
x=x[:x.index('                    for(int k:{1,2,2,1})')]+'''                    for(int k:{1,2,2,1})play256(1,k==2?5:0,k);
                    play256(1,0,2);
                  }
'''
src=src[:i]+x+src[j:]
src=src.replace('k==2?0:0,k','0,k')
Path('radix.cpp').write_text(src)
for suffix in ['check','wave','measure.py','launch']:
 f=Path('more-'+suffix)
 t=f.read_text().replace('more','radix').replace('"$W/all8/modules"','"$W/selector"').replace('--max-sec 480','--max-sec 560')
 if suffix=='wave': t=t.replace('gpuq explain', 'test ! -e "$W/$1"\ntest ! -e "$W/$1.jsonl"\ngpuq explain')
 Path('radix-'+suffix).write_text(t)
Path('bradix').write_text(Path('bmore').read_text().replace('more','radix'))
