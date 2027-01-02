exec(open('ediff').read().split("if __name__")[0])
out=Path('bank/tools/m5n');out.mkdir(parents=True,exist_ok=True)
def guard(a,b):
 return ("#ifdef M5N_PACKED\n"+b+("#else\n"+a if a else "")+"#endif\n") if b else "#ifndef M5N_PACKED\n"+a+"#endif\n"
def cut(z,a,b,k=''):
 return z[:z.index(a)]+k+z[z.index(b,z.index(a)):]
name='vj_m5n_engine.cpp'
s=''
for i,a,b,t in ops(name,'stack.cpp'):
 if t=='equal' or i==1549 or (i>1844 and i not in (2474,3602,3603,3647,3650,3652,3680,3683,3685)):s+=a;continue
 if i==274:
  b=guard('',cut(b,'static unsigned spmode','struct MultiIn','// Only the draft block uses a sliding window. Target attention keeps all positions.\nstatic constexpr unsigned dwindow=128;\n').replace('static unsigned headmode=0;\n',''))
 if i==275:b=b.replace(',duo','').replace(',push[2],pull','')
 if i==460:
  b=b.replace('1,2,3,6,7,8,9,10,11,12,30,31,34,35,38,39,42','2,3,6,7,9,10,11,30,34,38,42').replace('5,11,14,17,21,23,29,34','5,11,17,21,23,29,34')
  b=cut(b,'s.duo=','\n')
  b=cut(b,'        s.push[0]=','        s.packed32')
 if i in (372,645,868,955,1590,1655,1693,1764,1769,3602,3603,3647,3650,3652,3680,3683,3685):
  b=guard(a,b)
 if i==664:b=b.replace('vocab,!draft_map.empty()', 'vocab,kCompact && !draft_map.empty()')
 if i==810:b=b.replace('proj=i!=','proj=kCompact && i!=')
 if i==1212:
  b=cut(b,'            unsigned v;','            if(a.gate_wgs)a.gate_wgs=',"""            // Keep each projection's partition count fixed across verify widths.
            // A change in the K reduction changes rounding after a rejected draft.
            unsigned v,h,splits;
            bool fixed=m>=8;
            for(unsigned j=0;j<a.nseg;++j)
                fixed&=a.seg[j].cols==3072 && !a.seg[j].xd;
            if(fixed){
                // K=3072, inline activation scales. Shape-specific register tiles.
                unsigned code;
                if(a.gate_wgs && a.router_wgs)
                    code=m==10||m==18||m==20?17:m==12||m==24?29:5;
                else if(a.router_wgs)
                    code=m==17||m==19||m==20?21:m%4==0||m==30?11:34;
                else if(a.gate_wgs)
                    code=m<=16?11:m<=21?23:m<=24?34:m<=27?21:11;
                else if(g.rows==4096)
                    code=m<=10||m==20?23:m<=14||m>=28?11:m<=16?23:34;
                else code=m==16?11:m<=21||m>=27?23:34;
                v=44+code; h=4+code/12; splits=code%12>=6?8:4;
            }else{
                // Dynamic K or separate row scales. b0..23 specialize K=3072.
                if(g.cols==3072){
                    if(a.gate_wgs)v=!a.router_wgs?11:m<=8?3:m<=10?7:10;
                    else if(a.router_wgs)v=m<=8?2:m<=10?7:m<=16?10:11;
                    else if(g.rows==4096)v=m>=25?9:11;
                    else v=m<=10?7:11;
                    if(m<8)v=(v&~3u)|(a.gate_wgs&&a.router_wgs?2:3);
                }else if(g.cols==1536)v=m<=16?34:38;
                else if(g.cols==4096)v=m>=12&&m<=16?42:34;
                else if(g.cols==512)v=m<=8?30:m<=13?42:m<=16?34:m<=20?38:42;
                else v=m<=4?30:m<=10?34:m<=23?38:42;
                h=2+v%24/4;splits=1u<<(v&3);
            }
""")
 if i==2474:
  b=b.replace('if(!draft&&!draft_map.empty()){','if(w.packed){')
  b=cut(b,'                unsigned v=','                if(fast && rows','                unsigned v=rows<=4?6:10;const unsigned split=4;unsigned h=2+v/4;\n')
  b=cut(b,'                if(variant==','                FastSet').replace('h=4+code/12;split=4;','h=4+code/12;')
  b=guard(a,b)
 s+=b
(out/name).write_text(s)
for n,e in [('m5n_spec_engine.inc','mnine.inc'),('m5n_cache_engine.inc','safe_cache.inc'),('m5n_retained.inc','safe_retain.inc')]:
 s=''
 for i,a,b,t in ops(n,e):
  if t=='equal':s+=a;continue
  if e=='mnine.inc':
   b=b.replace('(headmode&1) && ','').replace('(headmode&2)&&','')
  s+=guard(a,b)
 (out/n).write_text(s)
n='m5n_wide_sched.hpp';s=(base/n).read_text()
init=next(l for l in Path('wide11.hpp').read_text().splitlines() if 'if(price>=2)curve' in l).replace('if(price>=2)','')
s=s.replace('    wide::Curve curve;\n','    wide::Curve curve;\n'+guard('',init+'\n'))
s=s.replace('                std::vector<double> reach;\n','                std::vector<double> reach;\n'+guard('                constexpr double confidence=0;\n','                const double confidence=active.size()>=9?0.80:0;\n'))
s=s.replace('c.reach[d] <= gate.row_cost()', 'c.reach[d] <= (confidence>0?confidence:gate.row_cost())').replace('(d && !gate.worth_drafting','(d && confidence==0 && !gate.worth_drafting')
(out/n).write_text(s)
path=out/name
path.write_text(path.read_text().replace('"fanup"','"vj_m5n_up8"').replace('"fandown"','"vj_m5n_down8"'))
(out/'nano-swarm').write_text((base/'nano-swarm').read_text().replace('--depth 1','--depth 2').replace('../regbank/','../n32bank/'))
p=out/name
txt=p.read_text()
where='        e.tune = {uint32_t(t[0])'
assert txt.count(where)==1
p.write_text(txt.replace(where,'''#ifdef M5N_PACKED
        if(t[5]!=1 || t[6]!=1) die("--tune: packed experts require one reduction chunk for both single and batched rows");
#endif
'''+where))
