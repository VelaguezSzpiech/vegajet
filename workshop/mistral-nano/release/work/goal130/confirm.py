from pathlib import Path
s=Path('phase.cpp').read_text()
h=Path('pol.hpp').read_text()
h=h.replace('if(sched_policy>=1)curve.ms','if(sched_policy==1||sched_policy==2)curve.ms')
h=h.replace('if (sched_policy==2', '''if (sched_policy==3 && d==1 && active.size()>=9 && go.size()<6)break;
                if (sched_policy==4 && d==1 && active.size()>=9 && !gate.worth_drafting(1,reach,go.size()))break;
                if (sched_policy==5 && d==1 && active.size()>=9 && go.size()*5<active.size()*4)break;
                if (sched_policy==2''')
s=s.replace('"pol.hpp"','"conf.hpp"')
i=s.index('                for(int side:{0,1,1,0})play256')
j=s.index('                pause_between();',i)
s=s[:i]+'''                if(!turbo){
                    for(int i:{0,1,1,0}) {
                        play256(i,0,i?1:2);
                        play256(i,0,i?2:1);
                    }
                    pause_between();
                    for(int p:{3,4,5,5,4,3})play256(1,p,2);
                    for(int side:{1,0,0,1})play256(side,0,1);
                } else {
                    for(int k:{1,2})for(int side:{0,1,1,0})play256(side,0,k);
                }
''' +s[j:]
i=s.index('                if(!turbo){\n                  for(unsigned count:')
j=s.index('                fprintf(stderr,"FINISH paused',i)
s=s[:i]+s[j:]
s=s.replace('for(int n:{1,2,3})teacher','if(turbo)for(int n:{1,2,3})teacher')
Path('conf.hpp').write_text(h)
Path('confirm.cpp').write_text(s)
