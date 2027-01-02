from pathlib import Path
s=Path('../../src/tools/m5n/vj_m5n_engine.cpp').read_text()
s=s.replace('ar_mix_fast, write_mix_fast','ar_mix_fast, pair40, write_mix_fast').replace('k.ar_mix_fast = K','k.pair40=K("vj_m5n_pair40","pair40");\n        k.ar_mix_fast = K').replace('unsigned abl=0;', 'bool paired_ar=false; unsigned abl=0;')
s=s.replace('                s.q.dispatch(s.k.ar_mix_fast,','''                if(paired_ar && lane_step){
                    auto a=cell_args(ar_args(k,s.*buf,M*D),layout);
                    if(a.tag==vm::kNoTag||!a.half||M>vm::kLaneMaxRows)die("pair40 layout");
                    auto w=mix(s);w.u=a.x;
                    s.q.dispatch(s.k.pair40,a,true,4*M,1,1,128,0,ar_system);
                    s.q.dispatch(s.k.write_mix_fast,w,true,M,1,1,1024);
                    continue;
                }
                s.q.dispatch(s.k.ar_mix_fast,''')
s=s.replace('if(mode=="arms"||mode=="tags"||mode=="finish"||mode=="shapes")','if(mode=="shapes")')
i=s.index('                arm("reference"')
j=s.index('            if(mode=="profile"||mode=="suite")',i)
s=s[:i]+'''                arm("reference",10,96,false,0);
                for(int w:{8,10,20,30}){
                    for(int t:{0,1,0}){
                        e.paired_ar=t;
                        arm(t?"burst":"stock",w,32,false,0);
                        arm(t?"burstMRI":"stockMRI",w,32,false,7);
                    }
                }
                fprintf(stderr,"shape pause %.1f peak %.1f\\n",e.heat.paused_ms(),e.heat.peak_junction());
                mode="pi";
            }
'''+s[j:]
s=s.replace('                    e.flush();\n                    double ms=', '                    e.flush(); if(diff)die("AR token mismatch");\n                    double ms=')
Path('arhost.cpp').write_text(s)
