exec(open('../facts/prep.py').read())
i=s.index('                for(auto& r:e.r)fprintf(stderr,"KA')
j=s.index('                mode="pi";',i)
s=s[:i]+Path('teach.inc').read_text()+Path('decay.inc').read_text()+'''
                teacher(1,"stock");
                teacher(2,"pairbase");
                teacher(3,"triplebase");
                for(int d:{0,1,2}){
                    fprintf(stderr,"LENGTH 249984 depth %d\\n",d);
                    serve_lanes(e,test,lanes,eos_list,32,d,false,false,stderr);
                }
                shorter(8192,"",true);
                shorter(143456,"../packed/lane0.prefix",true);
                return 0;
'''+s[j:]
Path('ref.cpp').write_text(s)
