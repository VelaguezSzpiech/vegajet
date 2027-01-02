from pathlib import Path
import os
w=Path.cwd();t=Path(os.environ['T'])
src=Path('focus.cpp').read_text()
inc=(t/'m5n_spec_engine.inc').read_text()
def rep(s,a,b):
 assert s.count(a)==1,(a,s.count(a))
 return s.replace(a,b)
src=rep(src,'struct Rank {','''struct Rank {
    Mat roster[4];''')
src=rep(src,'    std::vector<uint32_t> draft_map;', '''    std::vector<uint32_t> draft_map;
    std::vector<uint32_t> roster[4];
    unsigned which_map=0;
    void read_roster(){
        roster[0]=draft_map;
        const char* names[]={"english","mixed","ascii"};
        for(unsigned j=0;j<3;++j) {
            std::ifstream in(std::string(getenv("W"))+"/lex/"+names[j]+".ids");
            roster[j+1]=vm::read_draft_map(in,vm::kVocab);
            if(roster[j+1].size()!=65536 || roster[j+1].size()!=roster[0].size())die("roster width");
        }
    }
    void switch_map(unsigned which) {
        if(which_map==which)return;
        if(which>=4 || !has_screen)die("unknown roster");
        flush();stay_cool();
        draft_map=roster[which];
        for(auto& s:r){
            const auto& m=s.roster[which];
            if(!m.q || !m.d || m.rows!=s.out_short.rows || m.cols!=D)die("roster activation shape");
            s.out_short=m;
            s.q.dispatch(s.k.draft_pack,vm::DraftPackKA{m.q,m.d,s.wbits,s.wscale,m.rows},true,m.rows);
        }
        flush();
        which_map=which;
        fprintf(stderr,"ROSTER %u\\n",which);
    }''')
src=rep(src,'    e.shortlist = uint32_t(shortlist);','    e.shortlist = uint32_t(shortlist);e.read_roster();')
mark='        for (size_t b = 0; b < size_t(m.rows) * D / 32; ++b) {'
inc=rep(inc,mark,'        for(unsigned j=0;j<4;++j){\n'+mark)
inc=rep(inc,'const size_t token = draft_map.empty() ? row : draft_map.at(row);','const size_t token = roster[j].at(row);')
inc=rep(inc,'''        L.done("output.weight", src);
        s.out_short = mat(s, m);''','''            s.roster[j]=mat(s,m);
        }
        L.done("output.weight", src);
        s.out_short=s.roster[0];''')
Path('lex/choice.inc').write_text(inc)
src=rep(src,'#include "tools/m5n/m5n_spec_engine.inc"','#include "lex/choice.inc"')
src=rep(src,'                    sched_policy=pol;','''                    sched_policy=pol%10;
                    e.switch_map(pol/10);''')
a=src.index('                // Even controls.')
b=src.index('                auto prose=test;',a)
src=src[:a]+'''                // 5 = installed, 15 = English, 25 = mixed, 35 = ASCII.
                for (int side : {1,3}){
                    for(int pol:{5,25,35,15,15,35,25,5}){
                        play256(side,pol,2);
                        if(trial_no%4==0) pause_between();
                    }
                    for(int k:{1,2,2,1})play256(side,10,k);
                    pause_between();
                }
                for (int side:{1,3}) {
                    mode_arm(side,15);
                    for(int n:{1,2,3}) teacher(n,std::string(getenv("W"))+"/sparse7/teacher"+std::to_string(side));
                    pause_between();
                }
'''+src[b:]
# Every width compares to existing full logits read-only.
a=src.index('                    std::ofstream out;',src.index('auto teacher='))
b=src.index('                    std::vector<float> verify_logits',a)
src=src[:a]+'''                    std::ifstream prior(name+".f32",std::ios::binary);
                    if(!prior)die("load width-one logits");
'''+src[b:]
src=rep(src,'''                        uint32_t meta[2]={uint32_t(i),uint32_t(t)};
                        if(width==1)out.write((char*)meta,sizeof meta);
                        else {''','''                        {''')
src=rep(src,'if(width==1)out.write((char*)x,len*4);\n                            else drift+=','drift+=')
src=rep(src,'if(width==1)out.close();if(!out||total!=640)die("teacher length");','if(!prior || total!=640 || drift)die("teacher mismatch");')
src=rep(src,'''                    mode_arm(side,5);
                    fprintf(stderr,"RECALL %d\\n",side);''','''                    mode_arm(side,15);
                    fprintf(stderr,"RECALL %d\\n",side);''')
src=rep(src,'for(int c:{0,4,5,1,2,6,7,3,3,7,6,2,1,5,4,0})','for(int c:{1,3,3,1})')
src=rep(src,'if(rep<8)arm("profile"','if(rep<2)arm("profile"')
src=rep(src,'play256(1,k==2?5:0,k);','play256(1,k==2?15:10,k);')
src=rep(src,'play256(1,0,2);','play256(1,10,2);')
src=rep(src,'||best!=token||!out)','||best!=token||!prior)')
Path('budget.cpp').write_text(src)
for suffix in ['check','wave','measure.py','launch']:
 f=Path('focus-'+suffix)
 t=f.read_text().replace('focus','budget')
 Path('budget-'+suffix).write_text(t)
Path('bbudget').write_text(Path('bfocus').read_text().replace('focus','budget'))
