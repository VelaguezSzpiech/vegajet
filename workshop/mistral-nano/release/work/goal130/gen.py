from pathlib import Path
import os
s=Path('probe.cpp').read_text()
h=Path('wide.hpp').read_text()
s=s.replace('static bool enable_rows=false;', '''static bool enable_rows=false, fused=false, int8wire=false;
static int sched_policy=0;''')
s=s.replace('vjhsa::Kernel row_mix, recent;', 'vjhsa::Kernel row_mix, recent, wire8, rowdown[2];')
s=s.replace('s.row_mix = K(','''s.wire8=K("vj_m5n_row_mix_i8","vj_m5n_row_mix_i8");
        s.rowdown[0]=K("rowdown4","vj_m5n_compact_down");
        s.rowdown[1]=K("rowdown8","vj_m5n_compact_down");
        s.row_mix = K(''')
s=s.replace('row_mix ? s.row_mix :','row_mix ? (int8wire?s.wire8:s.row_mix) :')
s=s.replace('const uint32_t up_rg = 8, items = mk::item_capacity(M), l_mix = mix_layout(M)', '''const bool rows_down=fused && kCompact && lanes>1 && M>=9 && M<=vm::kLaneMaxRows && fast_m() && cells && half && merged();
        const uint32_t up_rg = 8, items = mk::item_capacity(M), l_mix = rows_down?kLaneCellClasses+M-9:mix_layout(M)''')
s=s.replace('s.q.dispatch(s.fuse8[M > 17], a,', 's.q.dispatch(rows_down?s.rowdown[M>17]:s.fuse8[M > 17], a,')
s=s.replace('const auto out = forward(ids.data() + base, rows, base,','if(rows>32)die("prefill rows"); const auto out = forward(ids.data() + base, rows, base,')
s=s.replace('#include "wide.hpp"', '#include "pol.hpp"')
h=h.replace('    LanePool<Backend, Done> pool', '''    if(sched_policy>=1)curve.ms={0,6.6,8.2,9.1,10,10.7,11.3,11.7,12.4,13,13.55,14.54,15.4,16.3,16.8,16.8,18.1,19.1,19.7,19.9,19.95,20.74,21.13,21.77,22.01,23.51,23.97,24.7,25.09,25.3,25.73};
    LanePool<Backend, Done> pool''')
h=h.replace('if (go.empty() ||','''if (sched_policy==2 && d==1 && active.size()>=9 && go.size()<4)break;
                if (go.empty() ||''')
Path('pol.hpp').write_text(h)
i=s.index('                auto run=[&](unsigned w')
j=s.index('                std::vector<std::vector<int>> oracle',i)
s=s[:i]+'''                const bool turbo=getenv("GOAL_TURBO");
                const bool base_fused=getenv("GOAL_BASE_FUSED");
                const std::string folder=getenv("GOAL_DIR");
                auto mode_arm=[&](int side,int pol){
                    e.flush();
                    if(e.heat.paused_ms()>0)die("pause disqualifies");
                    fused=turbo?base_fused:side;
                    int8wire=turbo&&side;
                    sched_policy=pol;
                    goal_conf=.80;
                };
                auto play256=[&](int side,int pol,int k){
                    mode_arm(side,pol);
                    fprintf(stderr,"ARMGO %zu %d %d %d\\n",test.front().ids.size(),side,k,pol);
                    play(10,256,k,true);
                };
                auto pause_between=[&](){e.flush();std::this_thread::sleep_for(std::chrono::seconds(7));};
                for(int side:{0,1,1,0})play256(side,0,2);
                for(int k:{1,2})for(int side:{1,0})play256(side,k==2?2:0,k);
                for(int side:{0,1})play256(side,1,2);
                pause_between();
                mode_arm(1,0);
                for(int n:{1,2,3})teacher(n,folder+"/teacher"+std::to_string(n*10));
                auto prose=test;
                std::ifstream recall("../packed/one/recall.bin",std::ios::binary);
                for(auto& q:test){
                    uint32_t n=0;if(!recall.read(reinterpret_cast<char*>(&n),4)||n<1||n>64)die("bad tail");
                    q.ids.resize(Engine::boundary+n);
                    if(!recall.read(reinterpret_cast<char*>(q.ids.data()+Engine::boundary),4*n))die("tail");
                    q.max_new=844;
                }
                fprintf(stderr,"RECALL\\n");
                serve_lanes(e,test,lanes,eos_list,32,2,false,false,stderr);
                test=prose;
                pause_between();
''' + s[j:]
i=s.index('                for(int c:{1}){',s.index('                auto prose=test;',i))
j=s.index('                fprintf(stderr,"FINISH paused',i)
s=s[:i]+'''                int rep=0;
                for(int c:{0,1,1,0}){
                    mode_arm(c,0);
                    fprintf(stderr,"CLOCKS %d\\n",c);
                    if(!rep)arm("wall",10,96,false,0);
                    for(int m:{20,30}){
                        arm("wall",m,32,false,0);
                        if(rep<2)arm("profile",m,12,true,0);
                    }
                    ++rep;
                }
                if(!turbo){
                  for(unsigned count:{143456,8160}){
                    pause_between();
                    mode_arm(0,0);
                    e.common.tokens.clear();
                    for(int i=0;i<10;i++)e.resident[i].tokens.clear();
                    test=prose;
                    std::vector<int> head(count);
                    std::ifstream input("../packed/lane0.prefix",std::ios::binary);
                    input.seekg(24);if(!input.read((char*)head.data(),count*4))die("prefix token source");
                    for(int i=0;i<10;i++){
                        auto& q=test[i];auto ids=head;
                        ids.insert(ids.end(),q.ids.begin()+Engine::boundary,q.ids.end());q.ids=ids;
                        e.set_lane(i);
                        if(i){if(!e.clone_prefix(q.ids))die("fork");continue;}
                        if(count==8160){e.prefill_lane(0,q.ids,32);e.flush();}
                        else{
                            vm::PrefixFile file;file.path="../packed/lane0.prefix";
                            Engine::Resting saved;saved.prefix.save(q.ids,count);
                            e.full_fixture=true;
                            if(!file.image(saved,false,e.layout(count)))die("143k digest");
                            size_t idx=0;
                            e.visit_resting(count,[&](void* ptr,size_t bytes){
                               saved.restore(idx++,ptr,bytes,[&](void* dst,void* src,size_t len){e.import_plane(dst,src,len);});
                            });
                            e.full_fixture=false;e.resident[0]=std::move(saved.prefix);
                        }
                    }
                    e.set_lane(0);
                    for(int k:{1,2,2,1})play256(1,0,k);
                    play256(1,2,2);
                  }
                }
''' +s[j:]
Path('phase.cpp').write_text(s)
