from pathlib import Path
s=Path('arhost.cpp').read_text().replace('struct Rank {','''struct Rank {
    vjhsa::Kernel split[4][3], pure[4];
    int8_t* norm_q;float* norm_d;float* partial;''')
s=s.replace('bool paired_ar=false;','''unsigned tuned=0;
    std::vector<std::array<int,5>> choices;
    bool paired_ar=false;''')
s=s.replace('        k.pair40=K','''        static const char* names[]={"split4","split6","split3","split7"};
        for(unsigned j=0;j<4;j++){
            for(unsigned z=0;z<3;z++)s.split[j][z]=K(names[j],z==0?"wave64":z==1?"merge64":"norm64");
            s.pure[j]=K(("pure"+std::to_string(j)).c_str(),"pure5");
        }
        s.norm_q=(int8_t*)s.q.alloc(16384);s.norm_d=f(s,512);s.partial=f(s,3072*30*4);
        k.pair40=K''')
s=s.replace('        if (t.a.m > 8) {',Path('dispatch.inc').read_text()+'        if (t.a.m > 8) {')
i=s.index('                arm("reference"')
j=s.index('            if(mode=="profile"',i)
s=s[:i]+'''                std::ifstream sel(std::getenv("NANO_SELECT"));
                std::array<int,5> choice;
                while(sel>>choice[0]>>choice[1]>>choice[2]>>choice[3]>>choice[4])e.choices.push_back(choice);
                arm("reference",10,96,false,0);
                for(int w:{10,20,30}){
                    for(int t:{0,1,2,4,7,0}){
                        if((t==2&&w==10)||(t==4&&e.choices.empty()))continue;
                        e.tuned=t;
                        arm(t==1?"up":t==2?"out":t==4?"pure":t==7?"bank":"base",w,32,false,0);
                        if(t==0||t==7)arm(t?"bankMRI":"stockMRI",w,32,false,7);
                    }
                }
                e.index_mode=Engine::stacked;e.fast_read=true;
                for(int t:{0,7}){
                    e.tuned=t;
                    for(int n:{8,10})for(int d:{0,1,2}){
                        if(!t&&n==8)continue;
                        std::deque<Req> group(test.begin(),test.begin()+n);
                        for(auto& q:group)q.max_new=64;
                        fprintf(stderr,"GROUP %d %d %d\\n",t,n,d);
                        serve_lanes(e,group,lanes,eos_list,32,d,false,false,stderr);
                    }
                }
                fprintf(stderr,"shape pause %.1f peak %.1f\\n",e.heat.paused_ms(),e.heat.peak_junction());
                return 0;
            }
'''+s[j:]
Path('bank.cpp').write_text(s)
