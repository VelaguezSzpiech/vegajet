from pathlib import Path
src=Path('confirm.cpp').read_text()
a=src.index('                if(!turbo){\n                    for(int i:')
b=src.index('                auto prose=test;',a)
src=src[:a]+'''                if(!turbo || !base_fused) die("need both fused ranks for the wire test");
                for(int pol:{-1,5,0}) {
                    for(int side:{0,1,1,0})play256(side,pol<0?0:pol,pol<0?1:2);
                    pause_between();
                }
                mode_arm(1,5);
                for(int n:{1,2,3})teacher(n,folder+"/teacher"+std::to_string(n*10));
                pause_between();
''' +src[b:]
src=src.replace('                fprintf(stderr,"RECALL\\n");', '''                mode_arm(0,5);
                fprintf(stderr,"Q8RECALL\\n");
                serve_lanes(e,test,lanes,eos_list,32,2,false,false,stderr);
                mode_arm(1,5);
                fprintf(stderr,"RECALL\\n");''')
src=src.replace('std::chrono::seconds(7)','std::chrono::seconds(10)')
Path('wire.cpp').write_text(src)
for suffix in ['check','wave','measure.py','launch']:
 f=Path('confirm-'+suffix)
 Path('wire-'+suffix).write_text(f.read_text().replace('confirm','wire'))
Path('bwire').write_text(Path('bconfirm').read_text().replace('confirm','wire'))
