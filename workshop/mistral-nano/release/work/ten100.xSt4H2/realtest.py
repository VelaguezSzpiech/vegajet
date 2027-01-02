from pathlib import Path
src=Path('staged/tools/m5n')
p=Path('../facts/prep.py').read_text();p=p[p.index("s=(src"):p.index("i=s.index('                for(int d:")]
p=p.replace('if(pm && q.dev==0){','if(pm){').replace('fprintf(stderr," idle=%.5f",q.idle_us);','fprintf(stderr," rank%u=%.5f",q.dev,q.idle_us);')
exec(p)
i=s.index('                for(int d:{0,1}){',s.index('if(mode=="final")'))
j=s.index('                mode="pi";',i)
tr=Path('sixth.cpp').read_text()
k=tr.index('                std::ifstream recall')
m=tr.index('                return 0;',k)
s=s[:i]+Path('teach.inc').read_text()+Path('decay.inc').read_text()+'''
                teacher(1,"real10");teacher(2,"real20");teacher(3,"real30");
                for(int n:{10,8})for(int kind=0;kind<10;kind++){
                    if(n==8&&!(kind==0||kind==1||kind==2||kind==6||kind==7))continue;
                    e.flush();
                    force_width=kind==3||kind==4||kind==6||kind==7;
                    int depth=kind==0||kind==5?0:kind==2||kind==4||kind==7||kind==9?2:1;
                    pm=kind==5||kind==6||kind==7;measure_round=true;
                    for(auto& r:e.r)r.q.set_profile(pm);
                    fprintf(stderr,"CASE %d %d\\nMETA mtpv 1 planv 1 forced %d k %d\\n",n,kind,force_width,depth);
                    std::deque<Req> group(test.begin(),test.begin()+n);
                    for(auto& q:group)q.max_new=64;
                    serve_lanes(e,group,lanes,eos_list,32,depth,false,false,stderr);
                    e.flush();
                    for(auto& r:e.r)r.q.set_profile(false);
                    force_width=pm=measure_round=false;
                }
                auto prose=test;
'''+tr[k:m]+'''
                test=prose;
                for(auto& q:test)q.max_new=96;
                for(int d:{0,1,2}){
                    fprintf(stderr,"LENGTH 249984 depth %d\\n",d);
                    serve_lanes(e,test,lanes,eos_list,32,d,false,false,stderr);
                }
                shorter(8192,"",true);
                shorter(143456,"../packed/lane0.prefix",true);
                return 0;
'''+s[j:]
Path('actual.cpp').write_text(s)
