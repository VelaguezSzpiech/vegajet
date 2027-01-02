from pathlib import Path
src=Path('finish/tools/m5n/vj_m5n_engine.cpp').read_text()
trial=Path('radar.cpp').read_text()
# Only the comparison binary has an exchange override and profiler records.
src=src.replace('struct Rank {','static bool enable_rows=false;\nstruct Rank {',1)
src=src.replace('const bool row_mix = kCompact','const bool row_mix = enable_rows && kCompact')
a=trial.index('            if(mode=="final"){')
b=trial.index('                auto shorter=',a)
head=trial[a:b]
head+='''
                enable_rows=true;
                auto small=teacher(1,"w4_10");
                auto two=teacher(2,"w4_20");
                auto three=teacher(3,"w4_30");
                fprintf(stderr,"WEIGHTS 1 %zu %zu %zu\\n",small,two,three);
                if(std::min({small,two,three})<634)fprintf(stderr,"NO PROMOTION: teacher gate\\n");
                unsigned trial_no=0;
                auto play=[&](int n,int size,int k,bool candidate){
                    e.flush();
                    enable_rows=candidate;
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group) q.max_new=size;
                    fprintf(stderr,"ROUND %u %d %d %d %d\\n",trial_no++,n,size,k,int(candidate));
                    serve_lanes(e,group,lanes,eos_list,32,k,false,false,stderr);
                    e.flush();
                };
                // Raw target replay for 256-token autoregressive parity, then balanced ABBA / BAAB.
                play(10,256,0,false);
                play(10,256,0,true);
                for(int c:{0,1,1,0})play(10,64,2,c);
                for(int c:{0,1,1,0,1,0,0,1})play(10,256,2,c);
                for(int size:{64,256})for(int c:{0,1})play(8,size,2,c);
                auto prose=test;
                std::ifstream recall("../packed/one/recall.bin",std::ios::binary);
                for(auto& q:test){
                    uint32_t n=0;if(!recall.read(reinterpret_cast<char*>(&n),4)||n<1||n>64)die("bad tail");
                    q.ids.resize(Engine::boundary+n);
                    if(!recall.read(reinterpret_cast<char*>(q.ids.data()+Engine::boundary),4*n))die("tail");
                    q.max_new=844;
                }
                for(int c:{0,1}){
                    e.flush();enable_rows=c;
                    fprintf(stderr,"row probe depth %d\\n",c);
                    serve_lanes(e,test,lanes,eos_list,32,2,false,false,stderr);
                }
                test=prose;
'''
a=trial.index('                std::vector<std::vector<int>> oracle(10);',b)
b=trial.index('                for(int m:{10,20,30})',a)
head+=trial[a:b].replace('tail_cut=flag==22;','')
head+='''
                for(int c:{0,1}){
                    e.flush();enable_rows=c;
                    fprintf(stderr,"CLOCKS %d\\n",c);
                    for(int m:{10,20,30}){
                        arm("wall",m,m==10?96:32,false,0);
                        arm("clock",m,16,false,7);
                        arm("profile",m,12,true,0);
                    }
                }
                fprintf(stderr,"FINISH paused %.1f junc %.1f\\n",e.heat.paused_ms(),e.heat.peak_junction());
                return 0;
            }
'''
i=src.index('            if(mode=="final"){')
j=src.index('            if(mode=="arms"',i)
src=src[:i]+head+src[j:]
assert src.count('static bool enable_rows')==1 and src.count('row_mix = enable_rows')==1
Path('finalab.cpp').write_text(src)
Path('bfinalab').write_text(Path('bradar').read_text().replace(' -DM5N_SUFFIX ', ' -Ibank ').replace('radar','finalab'))
Path('finalab-launch.sh').write_text(Path('radar-launch.sh').read_text().replace('./radar --kernels ./ship','./finalab --kernels ./finish/run').replace('max-k 3','max-k 2'))
for n in ('measureradar.py','checkradar','liveradar'):
 Path(n.replace('radar','finalab')).write_text(Path(n).read_text().replace('radar','finalab').replace('Measure split projections and speculative decoding on ten private Nano contexts with quality checks.', 'Compare FP16 exchanges with paired 64- and 256-token decodes, full vocabulary replay, recall and rank timings.'))
