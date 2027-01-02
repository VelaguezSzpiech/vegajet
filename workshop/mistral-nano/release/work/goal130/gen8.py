from pathlib import Path
import os
w=Path.cwd(); t=Path(os.environ['T'])
src=Path('focus.cpp').read_text()
inc=(t/'m5n_spec_engine.inc').read_text()
extra=(w/'lex/lexical.hip').read_text()
extra=extra[extra.index('struct Recent {'):extra.index('static_assert(sizeof(Recent)')]
def rep(s,a,b):
 assert s.count(a)==1,(a,s.count(a))
 return s.replace(a,b)
src=rep(src,'struct Rank {',extra+'''
static_assert(sizeof(Recent)==96);
static int word_policy=5;
static bool prompt_words(){return word_policy==10 || word_policy==14;}
static bool more_words(){return word_policy>=10;}
struct Rank {
    uint32_t* rare=nullptr;
    vjhsa::Kernel wpair, xpair;''')
src=rep(src,'    std::vector<uint32_t> draft_map;', '    std::vector<uint32_t> draft_map;\n'+Path('lex/pool.inc').read_text())
src=rep(src,'    e.shortlist = uint32_t(shortlist);','    e.shortlist = uint32_t(shortlist);e.configure_words();')
mark='        s.pair = K("head8", "batch_pick");'
src=rep(src,mark,mark+'''
        s.wpair=K("lexical","batch_wide");
        s.xpair=K("lexical","batch_recent");''')
inc=rep(inc,'        m.rows = end - begin;', '''        m.rows=vm::kVocabSplit[L.rank];
        const unsigned offset=L.rank*vm::kVocabSplit[0];
        if(end-begin+65536!=m.rows)die("lexical rank size");
        s.rare=(uint32_t*)sys.host_alloc(10*64*4);
        std::fill_n(s.rare,10*64,~0u);''')
inc=rep(inc,'''            const size_t row = begin + b / (D / 32);
            const size_t token = draft_map.empty() ? row : draft_map.at(row);''','''            const size_t row=offset+b/(D/32);
            const size_t token=lexical_map.at(row);''')
inc=rep(inc,'        s.out_short = mat(s, m);','        s.out_short = mat(s, m); s.out_short.rows=end-begin;')
inc=rep(inc,'            const auto& w = screen_head(s);','''            auto w = screen_head(s);
            const bool expand=n>=8 && more_words();
            const bool context=expand && prompt_words();
            if(expand && !context) w.rows+=word_policy==11?10912u:word_policy==12?32768u:65536u;
            if(w.rows>vm::kVocabSplit[&s-r])die("lexical span");''')
inc=rep(inc,'if (n >= 8 && w.rows <= 24576 && w.rows % 8 == 0)', 'if (n >= 8 && w.rows % 8 == 0)')
inc=rep(inc,'                s.q.dispatch(s.pair, MultiPick{s.logits, s.cand, s.cand_lg, w.rows}, true, 96, n, 1, 64);','''                const MultiPick p{s.logits,s.cand,s.cand_lg,w.rows};
                if(context){
                    if(w.rows>22528 || n>10)die("dynamic word span");
                    Recent ext{s.hq,w.q,w.d,s.rare,s.cand,s.cand_lg,{},w.rows,vm::kVocabSplit[&s-r]};
                    for(unsigned i=0;i<n;++i)ext.lane[i]=rows[i].lane;
                    s.q.dispatch(s.pair,p,true,88,n,1,64);
                    s.q.dispatch(s.xpair,ext,false,8,n,1,512);
                }else s.q.dispatch(expand?s.wpair:s.pair,p,true,96,n,1,64);''')
inc=rep(inc,'            base += screen_head(s).rows;', '            base += n>=8 && more_words()?vm::kVocabSplit[&s-r]:screen_head(s).rows;')
inc=rep(inc,'            if (!draft_map.empty() && size_t(row) >= draft_map.size()) die("invalid draft index");','''            if(n>=8 && more_words()){
                out[t].token=int(lexical_map.at(row));
                continue;
            }
            if (!draft_map.empty() && size_t(row) >= draft_map.size()) die("invalid draft index");''')
Path('lex/driver.inc').write_text(inc)
src=rep(src,'#include "tools/m5n/m5n_spec_engine.inc"','#include "lex/driver.inc"')
src=rep(src,'            serving[lane] = i;', '''            serving[lane] = i;
            if(start && prompt_words())e.reset_words(lane,reqs[i].ids);''')
src=rep(src,'            const auto got = e.draft_lanes(rows, toks, before);','''            if(depth==0 && word_policy==10)for(size_t t=0;t<rows.size();++t)e.add_word(rows[t].lane,toks[t]);
            const auto got = e.draft_lanes(rows, toks, before);''')
src=rep(src,'                e.lane_prev[c.lane] = e.hidden(c.first + c.keep - 1);','''                if(word_policy==10) for(unsigned j=1;j<c.keep;++j)e.add_word(c.lane,c.fed[j]);
                e.lane_prev[c.lane] = e.hidden(c.first + c.keep - 1);''')
src=rep(src,'                    sched_policy=pol;','                    word_policy=pol; sched_policy=pol>=10?5:pol;')
a=src.index('                // Even controls.')
b=src.index('                auto prose=test;',a)
src=src[:a]+'''                // Natural static expansions, private prompt and committed output words.
                for (int side : {1,3}){
                    for(int pol:{5,10,11,12,13,14,14,13,12,11,10,5}){
                        play256(side,pol,2);
                        if(trial_no%6==0) pause_between();
                    }
                }
'''+src[b:]
src=rep(src,'''                    mode_arm(side,5);
                    fprintf(stderr,"RECALL %d\\n",side);''','''                    mode_arm(side,10);
                    fprintf(stderr,"RECALL %d\\n",side);''')
src=rep(src,'for(int c:{0,4,5,1,2,6,7,3,3,7,6,2,1,5,4,0})','for(int c:{1,3,3,1})')
src=rep(src,'if(rep<8)arm("profile"','if(rep<2)arm("profile"')
a=src.index('                  for(unsigned count:{143456,8160})')
b=src.index('                fprintf(stderr,"FINISH paused',a)
src=src[:a]+src[b:]
Path('words.cpp').write_text(src)
for suffix in ['check','wave','measure.py','launch']:
 f=Path('focus-'+suffix)
 t=f.read_text().replace('focus','words').replace('"$W/fullset"','"$W/wordset"')
 Path('words-'+suffix).write_text(t)
Path('bwords').write_text(Path('bfocus').read_text().replace('focus','words'))
modules=w/'wordset';modules.mkdir(exist_ok=True)
for path in list((w/'fullset').glob('*.co'))+[w/'lex/lexical.co']:
 name='long20_lexical.co' if path.stem=='lexical' else path.name
 link=modules/name
 if link.is_symlink():assert link.resolve()==path.resolve()
 else:link.symlink_to(path)
