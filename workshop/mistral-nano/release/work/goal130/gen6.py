from pathlib import Path
src=Path('radix.cpp').read_text().replace('#include "conf.hpp"','#include "econ.hpp"')
src=src.replace('    void coarse_scan(',Path('index2/capture.inc').read_text()+Path('att_capture.inc').read_text()+'    void coarse_scan(')
mark='0,0,topk},true,M,8);'
assert src.count(mark)==1
src=src.replace(mark,mark+'\n        score_capture_record(s,b,span);')
start=src.index('                // Even controls.')
end=src.index('                std::vector<std::vector<int>> oracle(10);',start)
src=src[:start]+'''                auto prose=test;
                // New feedback controller. Invert arm order within precision.
                for (int side : {1,3}) {
                    for(int pol:{5,6,7,8,9,9,8,7,6,5}) {
                        play256(side,pol,2);
                        if(trial_no%5==0) pause_between();
                    }
                }
'''+src[end:]
src=src.replace('for(int c:{0,1,2,3,3,2,1,0})','for(int c:{1,3,3,1})').replace('if(rep<4)arm("profile"','if(rep<2)arm("profile"')
a=src.index('                  for(unsigned count:{143456,8160})')
b=src.index('                fprintf(stderr,"FINISH paused',a)
prev=Path('more.cpp').read_text()
s=prev[prev.index('                for(unsigned m:{15,20,30}) {',prev.index('std::ofstream snapshot(folder')):]
s=s[:s.index('                snapshot.close();')].replace('{15,20,30}','{30}').replace('e.idx_capture_begin(m);','e.score_capture_begin();').replace('e.idx_capture_end(snapshot);','''e.score_capture_end(folder+"/blocks.bin");
                    e.attention_capture(0,folder+"/att0.bin");
                    e.attention_capture(1,folder+"/att1.bin");''')
src=src[:a]+'                mode_arm(1,5);\n'+s+src[b:]
Path('sched.cpp').write_text(src)
s=Path('conf.hpp').read_text().replace('sched_policy==5','sched_policy>=5')
s=s.replace('        ms[n] += 0.12 * (t - ms[n]);','''        if ((sched_policy==6 || sched_policy==8 || sched_policy==9) && n>=10 && t>=5 && t<40) {
            // Share the measured multiplicative residual with nearby stale widths.
            const double error=std::clamp(t/ms[n]-1.0,-0.25,0.25);
            for(size_t j=10; j<ms.size();++j)
                if (j!=n) ms[j]*=1.0+error*(measured[j]?0.028:0.115);
            ms[n]+=0.24*(t-ms[n]);
        } else ms[n] += 0.12 * (t - ms[n]);''')
s=s.replace('            for (auto& c : active)\n                for (int j = 1; j <= c.depth; ++j)\n                    c.reach[j] *= std::clamp(1.0 + 0.65 * (avg - rate(c.lane)), 0.60, 1.4);','''            for (auto& c : active) {
                const auto& a=pool.at[c.lane].r;
                double n=4+a.k_hist[0]+a.k_hist[1]+a.k_hist[2];
                double credit=(sched_policy==7 || sched_policy==8) ? std::min(n*0.047,4.0) : .65;
                for(int j=1; j<=c.depth;++j) {
                    const double p=c.reach[j];
                    // Discount uncertain first-draft survival when pricing the extra tile.
                    if(sched_policy==9)c.reach[j]*=0.6+0.4*p;
                    c.reach[j]*=std::clamp(1.0+credit*(avg-rate(c.lane)),.60,1.4);
                }
            }''')
assert 'credit=' in s
s=s.replace('                    if (!c.suffix && i < c.depth) gate.odds.learn',r'''                    if (i<c.depth) fprintf(stderr,"ODDS %llu %u %d %d %.5f %.6f %d\n",(unsigned long long)counts.rounds,c.lane,k,i,c.margin[i],c.reach[i+1],int(match));
                    if (!c.suffix && i < c.depth) gate.odds.learn''')
Path('econ.hpp').write_text(s)
Path('st.cpp').write_text(Path('ct.cpp').read_text().replace('"conf.hpp"','"econ.hpp"'))
for suffix in ['check','wave','measure.py','launch']:
 f=Path('radix-'+suffix)
 t=f.read_text().replace('radix','sched')
 if suffix=='wave':assert 'test ! -e "$W/$1.jsonl"' in t
 Path('sched-'+suffix).write_text(t)
Path('bsched').write_text(Path('bradix').read_text().replace('radix','sched'))
